"""End-to-end CLI tests including real Typst PDF compilation in CI and --strict exit code 2."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from sysid_studio.benchmarks import generate_all_benchmarks
from sysid_studio.cli import app

runner = CliRunner()
REAL_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "real"


def test_cli_models_and_version() -> None:
    r1 = runner.invoke(app, ["version"])
    assert r1.exit_code == 0
    assert "sysid-studio" in r1.stdout

    r2 = runner.invoke(app, ["models"])
    assert r2.exit_code == 0
    assert "pt1" in r2.stdout
    assert "pt2" in r2.stdout
    assert "sopdt" in r2.stdout
    assert "dc_motor" in r2.stdout


def test_cli_auto_with_typst_pdf_and_strict_failure_exit_code(tmp_path: Path) -> None:
    """P2 CI regression: verify Typst PDF compilation runs end-to-end in CI (not only --no-report)."""
    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)

    # Auto selection on resonant PT2 WITH full Typst PDF report compilation!
    out_ok = tmp_path / "cli_ok"
    r_ok = runner.invoke(
        app,
        [
            "auto",
            str(bmarks["resonant_pt2"]),
            "--out",
            str(out_ok),
            "--export-matlab",
            "--strict",
        ],
    )
    assert r_ok.exit_code == 0
    assert "Train BIC" in r_ok.stdout
    assert "Val BIC" not in r_ok.stdout
    assert (out_ok / "identified_model.json").is_file()
    assert (out_ok / "audit_report.json").is_file()
    assert (out_ok / "fit_train_val.png").is_file()
    assert (out_ok / "residual_diagnostics.png").is_file()
    assert (out_ok / "identified_model.m").is_file()
    pdf_ok = out_ok / "report.pdf"
    assert pdf_ok.is_file() and pdf_ok.stat().st_size > 15_000
    assert pdf_ok.read_bytes().startswith(b"%PDF-")
    # audit_report.json must include the compiled pdf_report artifact (written AFTER PDF compile!)
    assert "pdf_report" in (out_ok / "audit_report.json").read_text(encoding="utf-8")

    # Coupled 2-channel DC motor report WITH Typst PDF (verifies 2x2 residual plot, BOTH channels in Table 3 & drift table!)
    out_dc = tmp_path / "cli_dc"
    r_dc = runner.invoke(
        app,
        [
            "run",
            str(bmarks["dc_motor_drifted"]),
            "--model",
            "dc_motor",
            "--compare-spec",
            str(bmarks["maxon_phase1_spec"]),
            "--out",
            str(out_dc),
        ],
    )
    assert r_dc.exit_code == 0
    assert "Hold-Out Val (Current)" in r_dc.stdout
    pdf_dc = out_dc / "report.pdf"
    assert pdf_dc.is_file() and pdf_dc.stat().st_size > 15_000
    assert pdf_dc.read_bytes().startswith(b"%PDF-")
    typ_dc = (out_dc / "report.typ").read_text(encoding="utf-8")
    assert "Speed — Val" in typ_dc
    assert "Current — Val" in typ_dc

    # Forcing PT1 onto resonant PT2 data fails whiteness check -> exit code 2 under --strict!
    out_fail = tmp_path / "cli_fail"
    r_fail = runner.invoke(
        app,
        [
            "run",
            str(bmarks["resonant_pt2"]),
            "--model",
            "pt1",
            "--out",
            str(out_fail),
            "--no-report",
            "--strict",
        ],
    )
    assert r_fail.exit_code == 2


def test_round3_security_poles_auto_split_csv_validation_spec_guard_and_micromotor_fgls(tmp_path: Path) -> None:
    """Round-3 P0/P1/P2 regressions:
    1. Special Typst chars in CSV headers ('#', '[', ']', '/') are escaped in format_unit_typst and compile cleanly to PDF.
    2. Slow process pole (-3.33e-6 rad/s) retains full precision and passes AUD-05 stability check.
    3. sysid auto uses an identical shared split_idx across PT1/PT2/SOPDT even on small CSVs (N=18).
    4. CSV loader rejects duplicate headers and extra non-empty row tokens while allowing trailing empty delimiters.
    5. --compare-spec rejects JSON null, JSON arrays, and non-dict Format-B parameter entries.
    6. Scale-invariant log-space Pass-2 FGLS + chain-rule Jacobian accurately identifies micro-motors (J=1e-7, b=1e-8).
    7. Typst report formats <1e-3 values with clean '× 10^−k' (no raw 'e-06') and MATLAB export includes Audit Verdict & channels.
    """
    import numpy as np
    import pytest

    from sysid_studio.audit import run_identification_audit
    from sysid_studio.core.formatting import format_unit_typst
    from sysid_studio.core.io import TimeSeriesDataset, load_csv_dataset
    from sysid_studio.core.types import AuditStatus
    from sysid_studio.models.dc_motor import DcMotorIdModel, simulate_dc_motor_states
    from sysid_studio.models.pt1 import Pt1Model, simulate_pt1
    from sysid_studio.pipeline import run_auto_identification, run_identification

    # 1. Typst escaping on adversarial CSV headers + live Typst PDF compile
    esc = format_unit_typst("Temp [°C] #panic() /*c*/")
    assert r"\#panic()" in esc and r"\[°C\]" in esc
    t = np.linspace(0.0, 20.0, 120)
    u = np.where(t >= 2.0, 10.0, 0.0)
    y = simulate_pt1(t, u, K=2.0, tau=3.0, y0=20.0)
    adv_csv = tmp_path / "adv_headers.csv"
    adv_csv.write_text(
        "time_s,Channel #1 [V],Temp [°C] #panic()\n"
        + "\n".join(f"{ti:.4f},{ui:.4f},{yi:.4f}" for ti, ui, yi in zip(t, u, y, strict=True)),
        encoding="utf-8",
    )
    run_identification(
        adv_csv,
        model_type="pt1",
        out_dir=tmp_path / "adv_out",
        input_col="Channel #1 [V]",
        output_col="Temp [°C] #panic()",
        do_export_matlab=True,
        generate_pdf=True,
    )
    assert (tmp_path / "adv_out" / "report.pdf").is_file()
    mat_txt = (tmp_path / "adv_out" / "identified_model.m").read_text(encoding="utf-8")
    assert "% Audit Verdict:" in mat_txt

    # 2. Slow thermal/geological process (tau = 300,000 s -> pole = -3.33e-6 rad/s): must NOT round to -0.0!
    t_slow = np.linspace(0.0, 1_000_000.0, 100)
    u_slow = np.where(t_slow >= 50_000.0, 5.0, 0.0)
    y_slow = simulate_pt1(t_slow, u_slow, K=1.5, tau=300_000.0, y0=10.0)
    ds_slow = TimeSeriesDataset(
        source_path=tmp_path / "slow.csv",
        file_name="slow.csv",
        sha256="0" * 64,
        time_s=t_slow,
        columns={"time_s": t_slow, "u": u_slow, "y": y_slow},
        dt_median_s=float(t_slow[1] - t_slow[0]),
        is_uniform=True,
    )
    out_slow = Pt1Model().fit(ds_slow)
    assert out_slow.poles_real_imag[0][0] < 0.0
    _, slow_checks = run_identification_audit(out_slow)
    aud5 = next(c for c in slow_checks if c.check_id == "AUD-05")
    assert aud5.status != AuditStatus.FAIL

    # 3. Small CSV (N=18) with sysid auto compares all SISO models on identical training window
    t_sm = np.linspace(0.0, 17.0, 18)
    u_sm = np.where(t_sm >= 3.0, 5.0, 0.0)
    y_sm = simulate_pt1(t_sm, u_sm, K=1.8, tau=2.5, y0=10.0)
    sm_csv = tmp_path / "small18.csv"
    sm_csv.write_text(
        "time_s,u,y\n" + "\n".join(f"{a:.2f},{b:.2f},{c:.5f}" for a, b, c in zip(t_sm, u_sm, y_sm, strict=True)),
        encoding="utf-8",
    )
    rep_sm = run_auto_identification(sm_csv, out_dir=tmp_path / "sm_out", train_fraction=0.5, generate_pdf=False)
    assert rep_sm.n_train_samples == 10 and rep_sm.n_val_samples == 8

    # 4. CSV duplicate headers & extra row tokens rejected; empty trailing semicolon accepted
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text("time_s,u,u\n" + "\n".join(f"{i},1,2" for i in range(12)), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate header"):
        load_csv_dataset(dup_csv)

    extra_csv = tmp_path / "extra.csv"
    extra_csv.write_text("time_s,u,y\n0,1,2,999\n" + "\n".join(f"{i},1,2" for i in range(1, 12)), encoding="utf-8")
    with pytest.raises(ValueError, match="extra column"):
        load_csv_dataset(extra_csv)

    trail_csv = tmp_path / "trail.csv"
    trail_csv.write_text("time_s;u;y;\n" + "\n".join(f"{i};1,5;2,5;" for i in range(12)), encoding="utf-8")
    ds_trail = load_csv_dataset(trail_csv)
    assert ds_trail.n_samples == 12

    # 5. --compare-spec rejects JSON null, JSON array, and non-dict Format-B entry
    bmarks = generate_all_benchmarks(tmp_path / "bm", seed=42)
    for idx, content in enumerate(("null", "[]", '{"terminal_resistance": 3.09}')):
        bad_json = tmp_path / f"bad_spec_{idx}.json"
        bad_json.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            run_identification(
                bmarks["dc_motor_drifted"],
                model_type="dc_motor",
                out_dir=tmp_path / f"bad_spec_out_{idx}",
                compare_spec=bad_json,
                generate_pdf=False,
            )

    # 6. Scale-invariant log-space Pass-2 FGLS on micro-motor (J=1e-7, b=1e-8)
    tm = np.linspace(0.0, 0.25, 1000)
    um = np.where((tm >= 0.02) & (tm < 0.18), 6.0, 0.0)
    mm = np.where((tm >= 0.10) & (tm < 0.15), 2e-4, 0.0)
    i_m, w_m = simulate_dc_motor_states(tm, um, mm, 12.0, 4e-4, 5e-3, 1e-7, 1e-8, is_uniform=True)
    rng = np.random.default_rng(7)
    ds_micro = TimeSeriesDataset(
        source_path=tmp_path / "micro.csv",
        file_name="micro.csv",
        sha256="0" * 64,
        time_s=tm,
        columns={
            "time_s": tm,
            "voltage_V": um,
            "load_torque_Nm": mm,
            "current_A": i_m + rng.normal(0.0, 1e-3, len(tm)),
            "omega_rad_s": w_m + rng.normal(0.0, 2.0, len(tm)),
        },
        dt_median_s=float(tm[1] - tm[0]),
        is_uniform=True,
    )
    out_micro = DcMotorIdModel().fit(ds_micro)
    assert out_micro.val_metrics.nrmse_fit_pct > 98.0
    b_param = next(p for p in out_micro.parameters if p.symbol == "b")
    assert b_param.value == pytest.approx(1e-8, rel=0.15)
    assert b_param.ci95_halfwidth is not None and b_param.ci95_halfwidth > 0.0

    # 7. Typst report uses clean scientific notation (no raw 'e-06') & MATLAB DC motor lists both channels
    dc_out = tmp_path / "dc_fmt"
    run_identification(
        bmarks["dc_motor_drifted"],
        model_type="dc_motor",
        out_dir=dc_out,
        compare_spec=bmarks["maxon_phase1_spec"],
        do_export_matlab=True,
        generate_pdf=True,
    )
    typ_txt = (dc_out / "report.typ").read_text(encoding="utf-8")
    assert "e-06" not in typ_txt and "e-07" not in typ_txt
    assert "× 10#super[−" in typ_txt
    mat_dc = (dc_out / "identified_model.m").read_text(encoding="utf-8")
    assert "% Audit Verdict:" in mat_dc and "Speed" in mat_dc and "Current" in mat_dc
