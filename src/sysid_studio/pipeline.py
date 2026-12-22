"""End-to-end System Identification & Auto-Model-Selection orchestration pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sysid_studio.audit import run_identification_audit
from sysid_studio.core.io import load_csv_dataset
from sysid_studio.core.types import IdentificationArtifact, IdentificationReport, ModelComparisonRow
from sysid_studio.matlab_export import export_matlab_script
from sysid_studio.models.base import (
    FitOutcome,
    ModelRegistry,
    build_default_registry,
    compute_train_val_split,
)
from sysid_studio.plotting import generate_identification_plots
from sysid_studio.reporting import compile_typst_report


def _load_datasheet_spec(spec_path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    if spec_path is None:
        return None, None
    resolved = spec_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Datasheet spec JSON not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"Datasheet spec JSON '{resolved.name}' must be a JSON object, got {type(data).__name__}."
        )
    return data, resolved.name


def _finalize_report(
    outcome: FitOutcome,
    dataset_file: str,
    dataset_sha256: str,
    n_total: int,
    dt_median_s: float,
    train_fraction: float,
    out_dir: Path,
    datasheet_ref_name: str | None = None,
    model_comparison: list[ModelComparisonRow] | None = None,
    do_export_matlab: bool = False,
    generate_pdf: bool = True,
) -> IdentificationReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    overall, checks = run_identification_audit(outcome)

    artifacts = generate_identification_plots(outcome, out_dir)
    if do_export_matlab:
        artifacts.append(export_matlab_script(outcome, out_dir, dataset_file, overall_status=overall))

    report = IdentificationReport(
        dataset_file=dataset_file,
        dataset_sha256=dataset_sha256,
        model_type=outcome.model_type,
        model_display_name=outcome.display_name,
        n_total_samples=n_total,
        n_train_samples=outcome.split_index,
        n_val_samples=n_total - outcome.split_index,
        dt_median_s=dt_median_s,
        train_fraction=train_fraction,
        overall_status=overall,
        parameters=outcome.parameters,
        derived_properties=outcome.derived_properties,
        poles_real_imag=outcome.poles_real_imag,
        train_metrics=outcome.train_metrics,
        val_metrics=outcome.val_metrics,
        channel_train_metrics=outcome.channel_train_metrics,
        channel_val_metrics=outcome.channel_val_metrics,
        model_comparison=model_comparison or [],
        audit_checks=checks,
        datasheet_reference_file=datasheet_ref_name,
        artifacts=artifacts,
    )

    if generate_pdf:
        pdf_path = compile_typst_report(report, out_dir)
        if pdf_path is not None:
            report.artifacts.append(
                IdentificationArtifact(kind="pdf_report", title="Typst Engineering Verification PDF", path=pdf_path)
            )

    # Persist machine-readable JSON artifacts (after PDF compilation so report.pdf is recorded in audit_report.json)
    model_json = out_dir / "identified_model.json"
    model_payload = {
        "model_type": report.model_type,
        "model_display_name": report.model_display_name,
        "dataset_file": report.dataset_file,
        "dataset_sha256": report.dataset_sha256,
        "parameters": [p.model_dump() for p in report.parameters],
        "derived_properties": report.derived_properties,
        "poles_real_imag": report.poles_real_imag,
        "export_payload": outcome.export_payload,
    }
    model_json.write_text(json.dumps(model_payload, indent=2), encoding="utf-8")

    audit_json = out_dir / "audit_report.json"
    audit_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def run_identification(
    csv_path: Path,
    model_type: str,
    out_dir: Path,
    train_fraction: float = 0.7,
    time_col: str | None = None,
    input_col: str | None = None,
    output_col: str | None = None,
    compare_spec: Path | None = None,
    do_export_matlab: bool = False,
    generate_pdf: bool = True,
    registry: ModelRegistry | None = None,
) -> IdentificationReport:
    """Run System Identification for a single explicit model family."""
    reg = registry or build_default_registry()
    dataset = load_csv_dataset(csv_path, time_col=time_col)
    spec_dict, spec_name = _load_datasheet_spec(compare_spec)
    model = reg.get(model_type)

    if spec_dict is not None and model_type != "dc_motor":
        raise ValueError(
            f"--compare-spec is only supported for model 'dc_motor', not '{model_type}'."
        )

    outcome = model.fit(
        dataset,
        train_fraction=train_fraction,
        input_col=input_col,
        output_col=output_col,
        datasheet_spec=spec_dict,
    )
    if spec_dict is not None and not any(p.datasheet_value is not None for p in outcome.parameters):
        raise ValueError(
            f"Datasheet spec '{spec_name}' contained 0 matching DC-motor parameters (expected terminal_resistance / "
            "terminal_inductance / torque_constant / rotor_inertia)."
        )

    return _finalize_report(
        outcome=outcome,
        dataset_file=dataset.file_name,
        dataset_sha256=dataset.sha256,
        n_total=dataset.n_samples,
        dt_median_s=dataset.dt_median_s,
        train_fraction=train_fraction,
        out_dir=out_dir,
        datasheet_ref_name=spec_name,
        model_comparison=None,
        do_export_matlab=do_export_matlab,
        generate_pdf=generate_pdf,
    )


def run_auto_identification(
    csv_path: Path,
    out_dir: Path,
    train_fraction: float = 0.7,
    time_col: str | None = None,
    input_col: str | None = None,
    output_col: str | None = None,
    do_export_matlab: bool = False,
    generate_pdf: bool = True,
    registry: ModelRegistry | None = None,
) -> IdentificationReport:
    """Fit all registered SISO candidates (PT1, PT2, SOPDT) and select the best model via In-Sample Training BIC."""
    reg = registry or build_default_registry()
    dataset = load_csv_dataset(csv_path, time_col=time_col)
    candidates = reg.siso_models()
    if not candidates:
        raise RuntimeError("No SISO candidate models registered.")

    # Use one identical split_idx across all SISO candidates so in-sample BIC compares identical training windows
    shared_split = compute_train_val_split(
        dataset.n_samples, train_fraction, min_train=10, min_val=5, model_name="auto"
    )
    outcomes: list[FitOutcome] = []
    for model in candidates:
        outcomes.append(
            model.fit(
                dataset,
                train_fraction=train_fraction,
                input_col=input_col,
                output_col=output_col,
                datasheet_spec=None,
                split_idx=shared_split,
            )
        )

    # Select parsimonious winner by theoretically sound In-Sample Training BIC (n_tr*ln(RSS_tr/n_tr) + k*ln(n_tr))
    winner = min(outcomes, key=lambda o: o.train_metrics.bic)

    comparison = [
        ModelComparisonRow(
            model_type=o.model_type,
            display_name=o.display_name,
            n_params=len(o.parameters),
            train_fit_pct=o.train_metrics.nrmse_fit_pct,
            val_fit_pct=o.val_metrics.nrmse_fit_pct,
            val_r2=o.val_metrics.r2,
            aic=o.train_metrics.aic,
            bic=o.train_metrics.bic,
            val_lag1_acf=o.val_metrics.lag1_autocorr,
            selected=(o.model_type == winner.model_type),
        )
        for o in sorted(outcomes, key=lambda x: x.train_metrics.bic)
    ]

    return _finalize_report(
        outcome=winner,
        dataset_file=dataset.file_name,
        dataset_sha256=dataset.sha256,
        n_total=dataset.n_samples,
        dt_median_s=dataset.dt_median_s,
        train_fraction=train_fraction,
        out_dir=out_dir,
        datasheet_ref_name=None,
        model_comparison=comparison,
        do_export_matlab=do_export_matlab,
        generate_pdf=generate_pdf,
    )
