"""Tests for coupled 2-output DC motor identification, clean x0, Pint/SI spec import & multi-channel audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sysid_studio.audit import run_identification_audit
from sysid_studio.benchmarks import generate_all_benchmarks
from sysid_studio.core.metrics import compute_fit_metrics
from sysid_studio.core.types import AuditStatus, IdentifiedParameter
from sysid_studio.models.base import FitOutcome
from sysid_studio.models.dc_motor import DcMotorIdModel, _parse_phase1_dc_motor_spec
from sysid_studio.pipeline import run_identification


def test_dc_motor_identification_and_phase1_drift_warn(tmp_path: Path) -> None:
    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    report = run_identification(
        csv_path=bmarks["dc_motor_drifted"],
        model_type="dc_motor",
        out_dir=tmp_path / "out_dc",
        compare_spec=bmarks["maxon_phase1_spec"],
        do_export_matlab=True,
        generate_pdf=False,
    )

    pm = {p.symbol: p for p in report.parameters}
    assert abs(pm["R"].value - 3.4608) / 3.4608 < 0.02
    assert abs(pm["L"].value - 0.87) / 0.87 < 0.04
    assert abs(pm["k_t"].value - 62.2) / 62.2 < 0.02
    assert abs(pm["J"].value - 65.0) / 65.0 < 0.02

    assert report.channel_val_metrics["speed_rpm"].nrmse_fit_pct > 95.0
    assert report.channel_val_metrics["current_A"].nrmse_fit_pct > 95.0

    assert pm["R"].datasheet_value == 3.09
    assert pm["R"].drift_pct is not None
    assert 10.0 <= pm["R"].drift_pct <= 14.0

    aud7 = next(c for c in report.audit_checks if c.check_id == "AUD-07")
    assert aud7.status == AuditStatus.WARN
    assert report.overall_status == AuditStatus.WARN

    m_file = tmp_path / "out_dc" / "identified_model.m"
    assert m_file.is_file()
    assert "sys = ss(A, B, C, D" in m_file.read_text(encoding="utf-8")


def test_dc_motor_rest_startup_initializes_cleanly_at_zero_not_noisy_sample0(tmp_path: Path) -> None:
    """P2 regression: noisy sample y[0] must not corrupt initial state x0 when starting from rest."""
    from sysid_studio.core.io import load_csv_dataset

    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    ds = load_csv_dataset(bmarks["dc_motor_drifted"])
    outcome = DcMotorIdModel().fit(ds)
    _, speed_pred, _ = outcome.channels["speed_rpm"]
    _, curr_pred, _ = outcome.channels["current_A"]
    assert speed_pred[0] == pytest.approx(0.0, abs=1e-9)
    assert curr_pred[0] == pytest.approx(0.0, abs=1e-9)


def test_phase1_spec_parser_supports_audit_report_si_and_case_sensitive_pint() -> None:
    """P2 regression: parse Phase-1 audit_report.json SI values AND case-sensitive Pint units."""
    # Format A: Phase-1 audit_report.json
    audit_json = {
        "parameters": [
            {"key": "terminal_resistance", "si_value": 3.09},
            {"key": "terminal_inductance", "si_value": 8.7e-4},
            {"key": "torque_constant", "si_value": 0.0622},
            {"key": "rotor_inertia", "si_value": 6.5e-6},
        ]
    }
    refs_a = _parse_phase1_dc_motor_spec(audit_json)
    assert refs_a["R"] == pytest.approx(3.09)
    assert refs_a["L"] == pytest.approx(8.7e-4)
    assert refs_a["k_t"] == pytest.approx(0.0622)
    assert refs_a["J"] == pytest.approx(6.5e-6)

    # Format B: extracted_spec.json with Pint case-sensitivity (MOhm != mOhm!)
    raw_spec = {
        "terminal_resistance": {"value": 2.0, "unit": "MOhm"},
        "terminal_inductance": {"value": 264.0, "unit": "µH"},
        "torque_constant": {"value": 28.6, "unit": "mNm/A"},
        "rotor_inertia": {"value": 5.8, "unit": "g·cm²"},
    }
    refs_b = _parse_phase1_dc_motor_spec(raw_spec)
    assert refs_b["R"] == pytest.approx(2.0e6, rel=1e-9)
    assert refs_b["L"] == pytest.approx(2.64e-4, rel=1e-9)
    assert refs_b["k_t"] == pytest.approx(0.0286, rel=1e-9)
    assert refs_b["J"] == pytest.approx(5.8e-7, rel=1e-9)


def test_multichannel_audit_catches_current_channel_bias_and_overfit() -> None:
    """P2 regression: AUD-02 & AUD-03 must audit current_A too, not only speed_rpm."""
    rng = np.random.default_rng(5)
    t = np.arange(200) * 0.001
    y_good = np.sin(20.0 * t) * 100.0
    m_good = compute_fit_metrics(y_good, y_good + rng.normal(0.0, 0.5, size=200), n_params=5)

    # Current channel has good train fit but terrible biased validation fit!
    i_val = np.sin(20.0 * t) * 2.0
    i_pred_biased = i_val - 0.6 + rng.normal(0.0, 0.05, size=200)
    m_i_val_bad = compute_fit_metrics(i_val, i_pred_biased, n_params=5)

    outcome = FitOutcome(
        model_type="dc_motor",
        display_name="Multi-Channel Audit Test",
        parameters=[IdentifiedParameter(name="R", symbol="R", value=3.0, ci95_halfwidth=0.05, rel_ci95_pct=1.7, unit="Ohm")],
        derived_properties={},
        poles_real_imag=[(-50.0, 0.0), (-200.0, 0.0)],
        train_metrics=m_good,
        val_metrics=m_good,
        channel_train_metrics={"speed_rpm": m_good, "current_A": m_good},
        channel_val_metrics={"speed_rpm": m_good, "current_A": m_i_val_bad},
        time_s=t,
        split_index=100,
        channels={"speed_rpm": (y_good, y_good, "rpm"), "current_A": (i_val, i_pred_biased, "A")},
        val_residuals_primary=np.zeros(100),
        export_payload={"kind": "dc_motor"},
        dt_median_s=0.001,
    )
    overall, checks = run_identification_audit(outcome)
    aud2 = next(c for c in checks if c.check_id == "AUD-02")
    aud3 = next(c for c in checks if c.check_id == "AUD-03")
    assert aud2.status == AuditStatus.FAIL
    assert aud3.status == AuditStatus.FAIL
    assert "Current" in aud2.observed
    assert "Current" in aud3.observed
    assert overall == AuditStatus.FAIL


def test_compare_spec_guards_and_aud07_pass_and_fail(tmp_path: Path) -> None:
    """Round-2 P0/P1 regression: --compare-spec rejected on SISO/corrupt specs; AUD-07 PASS & FAIL verified."""
    import json

    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)

    # Unsupported model with --compare-spec must raise ValueError, never silently stamp PDF
    with pytest.raises(ValueError, match="only supported for model 'dc_motor'"):
        run_identification(
            csv_path=bmarks["thermal_pt1"],
            model_type="pt1",
            out_dir=tmp_path / "out_bad_spec",
            compare_spec=bmarks["maxon_phase1_spec"],
            generate_pdf=False,
        )

    # Corrupt spec with null or non-positive values must raise ValueError
    with pytest.raises(ValueError, match="strictly positive"):
        _parse_phase1_dc_motor_spec({"terminal_resistance": {"value": -3.0, "unit": "Ohm"}})
    with pytest.raises(ValueError, match="Invalid Phase-1 spec"):
        _parse_phase1_dc_motor_spec({"terminal_resistance": {"value": None, "unit": "Ohm"}})

    # AUD-07 PASS (<= 8% drift: spec matches drifted R=3.46 Ohm)
    spec_pass = tmp_path / "spec_pass.json"
    spec_pass.write_text(
        json.dumps(
            {
                "parameters": [
                    {"key": "terminal_resistance", "si_value": 3.46},
                    {"key": "terminal_inductance", "si_value": 8.7e-4},
                    {"key": "torque_constant", "si_value": 0.0622},
                    {"key": "rotor_inertia", "si_value": 6.5e-6},
                ]
            }
        ),
        encoding="utf-8",
    )
    rep_pass = run_identification(
        csv_path=bmarks["dc_motor_drifted"],
        model_type="dc_motor",
        out_dir=tmp_path / "out_dc_pass",
        compare_spec=spec_pass,
        generate_pdf=False,
    )
    assert next(c for c in rep_pass.audit_checks if c.check_id == "AUD-07").status == AuditStatus.PASS

    # AUD-07 FAIL (> 20% drift: wrong motor resistance 1.0 Ohm vs 3.46 Ohm)
    spec_fail = tmp_path / "spec_fail.json"
    spec_fail.write_text(
        json.dumps({"terminal_resistance": {"value": 1.0, "unit": "Ohm"}}),
        encoding="utf-8",
    )
    rep_fail = run_identification(
        csv_path=bmarks["dc_motor_drifted"],
        model_type="dc_motor",
        out_dir=tmp_path / "out_dc_fail",
        compare_spec=spec_fail,
        generate_pdf=False,
    )
    assert next(c for c in rep_fail.audit_checks if c.check_id == "AUD-07").status == AuditStatus.FAIL
    assert rep_fail.overall_status == AuditStatus.FAIL


def test_dc_motor_explicit_output_col_honored_over_omega_rad_s(tmp_path: Path) -> None:
    """Round-2 P1 regression: explicit output_col='speed_rpm' takes priority even if omega_rad_s exists."""
    import math

    from sysid_studio.core.io import load_csv_dataset

    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    ds = load_csv_dataset(bmarks["dc_motor_drifted"])
    # Add an omega_rad_s column alongside speed_rpm
    cols = dict(ds.columns)
    cols["omega_rad_s"] = ds.columns["speed_rpm"] * (2.0 * math.pi / 60.0)
    ds_both = type(ds)(
        source_path=ds.source_path,
        file_name=ds.file_name,
        sha256=ds.sha256,
        time_s=ds.time_s,
        columns=cols,
        dt_median_s=ds.dt_median_s,
        is_uniform=ds.is_uniform,
    )
    outcome = DcMotorIdModel().fit(ds_both, output_col="speed_rpm")
    assert "speed_rpm" in outcome.channels
    assert "omega_rad_s" not in outcome.channels
