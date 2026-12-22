"""Typer + Rich command-line interface (`sysid`) for Automated System Identification."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sysid_studio import __version__
from sysid_studio.benchmarks import generate_all_benchmarks
from sysid_studio.core.formatting import format_unit_unicode, parse_channel_meta, symbol_unicode
from sysid_studio.core.types import AuditStatus, IdentificationReport
from sysid_studio.models.base import build_default_registry
from sysid_studio.pipeline import run_auto_identification, run_identification

app = typer.Typer(
    name="sysid",
    help="Automated System Identification & Residual Verification Engine (Measurement CSV -> Dynamic Model).",
    no_args_is_help=True,
)
console = Console()


def _status_style(status: AuditStatus) -> str:
    if status == AuditStatus.PASS:
        return "bold green"
    if status == AuditStatus.WARN:
        return "bold yellow"
    return "bold red"


def _print_report_summary(report: IdentificationReport, out_dir: Path) -> None:
    has_drift = any(p.datasheet_value is not None for p in report.parameters)

    # Parameters Table
    ptab = Table(title=f"Identified Parameters — {report.model_display_name}", header_style="bold cyan")
    ptab.add_column("Parameter")
    ptab.add_column("Sym", justify="center")
    ptab.add_column("Value", justify="right")
    ptab.add_column("±95% CI", justify="right")
    ptab.add_column("Rel. CI", justify="right")
    ptab.add_column("Unit")
    if has_drift:
        ptab.add_column("Datasheet", justify="right")
        ptab.add_column("Drift", justify="right")

    for p in report.parameters:
        if p.ci95_halfwidth is None:
            ci_abs = "unidentifiable"
            ci_rel = "∞"
        elif p.rel_ci95_pct is None:
            ci_abs = f"±{p.ci95_halfwidth:g}"
            ci_rel = p.ci_note or "grid step"
        else:
            ci_abs = f"±{p.ci95_halfwidth:g}"
            ci_rel = f"{p.rel_ci95_pct:.2f}%"
        row = [
            p.name,
            symbol_unicode(p.symbol),
            f"{p.value:g}",
            ci_abs,
            ci_rel,
            format_unit_unicode(p.unit),
        ]
        if has_drift:
            row.append(f"{p.datasheet_value:g}" if p.datasheet_value is not None else "—")
            if p.drift_pct is not None:
                c = "red" if abs(p.drift_pct) > 20.0 else "yellow" if abs(p.drift_pct) > 8.0 else "green"
                row.append(f"[{c}]{p.drift_pct:+.2f}%[/{c}]")
            else:
                row.append("—")
        ptab.add_row(*row)
    console.print(ptab)

    # Candidate Model Comparison Table (sysid auto)
    if report.model_comparison:
        ctab = Table(title="Candidate Model Selection (In-Sample BIC)", header_style="bold cyan")
        ctab.add_column("Model")
        ctab.add_column("p", justify="center")
        ctab.add_column("Train FIT%", justify="right")
        ctab.add_column("Val FIT%", justify="right")
        ctab.add_column("Train BIC", justify="right")
        ctab.add_column("Val r1", justify="right")
        ctab.add_column("Pick", justify="center")
        for m in report.model_comparison:
            pick = "[bold green]SELECTED[/bold green]" if m.selected else ""
            ctab.add_row(
                m.display_name,
                str(m.n_params),
                f"{m.train_fit_pct:.2f}%",
                f"{m.val_fit_pct:.2f}%",
                f"{m.bic:.1f}",
                f"{m.val_lag1_acf:+.3f}",
                pick,
            )
        console.print(ctab)

    # Audit Checks Table
    atab = Table(title="Deterministic Verification & Whiteness Audit", header_style="bold cyan")
    atab.add_column("ID", justify="center")
    atab.add_column("Check")
    atab.add_column("Observed")
    atab.add_column("Status", justify="center")
    atab.add_column("Assessment")
    for chk in report.audit_checks:
        st = _status_style(chk.status)
        atab.add_row(chk.check_id, chk.name, chk.observed, f"[{st}]{chk.status.value}[/{st}]", chk.notes)
    console.print(atab)

    st = _status_style(report.overall_status)
    if len(report.channel_val_metrics) > 1:
        ch_lines = []
        for ch_key, m in report.channel_val_metrics.items():
            ch_lbl, _ = parse_channel_meta(ch_key)
            ch_lines.append(
                f"Hold-Out Val ({ch_lbl}): FIT% [bold]{m.nrmse_fit_pct:.2f}%[/bold]  |  "
                f"R² [bold]{m.r2:.4f}[/bold]  |  Lag-1 ACF [bold]{m.lag1_autocorr:+.3f}[/bold]"
            )
        metrics_block = "\n".join(ch_lines)
    else:
        metrics_block = (
            f"Hold-Out Val FIT%: [bold]{report.val_metrics.nrmse_fit_pct:.2f}%[/bold]  |  "
            f"R²: [bold]{report.val_metrics.r2:.4f}[/bold]  |  "
            f"Lag-1 ACF: [bold]{report.val_metrics.lag1_autocorr:+.3f}[/bold]"
        )

    console.print(
        Panel(
            f"[{st}]Overall Verdict: {report.overall_status.value}[/{st}]  "
            f"({report.passed_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL)\n"
            f"{metrics_block}\n"
            f"Output directory: {out_dir.resolve()}",
            title="sysid-studio Summary",
            border_style="blue",
        )
    )


@app.command("models")
def cmd_models() -> None:
    """List all registered dynamic model families."""
    reg = build_default_registry()
    tab = Table(title="Registered Dynamic Model Families", header_style="bold cyan")
    tab.add_column("Slug", style="bold")
    tab.add_column("Display Name")
    tab.add_column("SISO Auto?", justify="center")
    tab.add_column("Description")
    for m in reg.list_models():
        tab.add_row(m.model_type, m.display_name, "Yes" if m.is_siso else "Explicit", m.description)
    console.print(tab)


@app.command("generate-benchmarks")
def cmd_generate_benchmarks(
    out: Annotated[Path, typer.Option("--out", "-o", help="Target directory for benchmark CSVs.")] = Path("benchmarks"),
    seed: Annotated[int, typer.Option("--seed", help="Random seed for deterministic measurement noise.")] = 42,
) -> None:
    """Generate deterministic noisy test-bench CSV datasets + Phase-1 maxon RE 35 spec JSON."""
    paths = generate_all_benchmarks(out_dir=out, seed=seed)
    for label, p in paths.items():
        console.print(f"[green]Created[/green] {label:20s} -> {p.resolve()}")


@app.command("run")
def cmd_run(
    csv_path: Annotated[Path, typer.Argument(help="Path to measurement time-series CSV.")],
    model: Annotated[str, typer.Option("--model", "-m", help="Model family slug: pt1, pt2, sopdt, or dc_motor.")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    train_frac: Annotated[float, typer.Option("--train-frac", help="Chronological training fraction (0.4..0.9).")] = 0.7,
    time_col: Annotated[str | None, typer.Option("--time-col", help="Explicit time column name.")] = None,
    input_col: Annotated[str | None, typer.Option("--input-col", help="Explicit input column name.")] = None,
    output_col: Annotated[str | None, typer.Option("--output-col", help="Explicit output column name.")] = None,
    compare_spec: Annotated[
        Path | None,
        typer.Option("--compare-spec", help="Optional Phase-1 extracted_spec.json for physical drift auditing."),
    ] = None,
    export_matlab: Annotated[bool, typer.Option("--export-matlab", help="Export runnable MATLAB .m script.")] = False,
    no_report: Annotated[bool, typer.Option("--no-report", help="Skip Typst PDF report compilation.")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="Exit with code 2 if overall audit status is FAIL.")] = False,
) -> None:
    """Identify an explicit dynamic model family from a measurement CSV and run the verification audit."""
    out_dir = out or (Path("out") / f"{csv_path.stem}_{model}")
    report = run_identification(
        csv_path=csv_path,
        model_type=model,
        out_dir=out_dir,
        train_fraction=train_frac,
        time_col=time_col,
        input_col=input_col,
        output_col=output_col,
        compare_spec=compare_spec,
        do_export_matlab=export_matlab,
        generate_pdf=not no_report,
    )
    _print_report_summary(report, out_dir)
    if not no_report and not any(a.kind == "pdf_report" for a in report.artifacts):
        console.print("[yellow]Warning:[/yellow] 'typst' binary not found on PATH — wrote report.typ but skipped report.pdf.")
    if strict and report.overall_status == AuditStatus.FAIL:
        raise typer.Exit(code=2)


@app.command("auto")
def cmd_auto(
    csv_path: Annotated[Path, typer.Argument(help="Path to SISO measurement time-series CSV.")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Output directory.")] = None,
    train_frac: Annotated[float, typer.Option("--train-frac", help="Chronological training fraction (0.4..0.9).")] = 0.7,
    time_col: Annotated[str | None, typer.Option("--time-col", help="Explicit time column name.")] = None,
    input_col: Annotated[str | None, typer.Option("--input-col", help="Explicit input column name.")] = None,
    output_col: Annotated[str | None, typer.Option("--output-col", help="Explicit output column name.")] = None,
    export_matlab: Annotated[bool, typer.Option("--export-matlab", help="Export runnable MATLAB .m script.")] = False,
    no_report: Annotated[bool, typer.Option("--no-report", help="Skip Typst PDF report compilation.")] = False,
    strict: Annotated[bool, typer.Option("--strict", help="Exit with code 2 if overall audit status is FAIL.")] = False,
) -> None:
    """Automatically fit SISO candidates (PT1, PT2, SOPDT) and pick the best model via In-Sample BIC."""
    out_dir = out or (Path("out") / f"{csv_path.stem}_auto")
    report = run_auto_identification(
        csv_path=csv_path,
        out_dir=out_dir,
        train_fraction=train_frac,
        time_col=time_col,
        input_col=input_col,
        output_col=output_col,
        do_export_matlab=export_matlab,
        generate_pdf=not no_report,
    )
    _print_report_summary(report, out_dir)
    if not no_report and not any(a.kind == "pdf_report" for a in report.artifacts):
        console.print("[yellow]Warning:[/yellow] 'typst' binary not found on PATH — wrote report.typ but skipped report.pdf.")
    if strict and report.overall_status == AuditStatus.FAIL:
        raise typer.Exit(code=2)


@app.command("version")
def cmd_version() -> None:
    """Print sysid-studio version."""
    console.print(f"sysid-studio {__version__}")


if __name__ == "__main__":
    app()
