"""Integration tests for PT1/PT2/SOPDT, real KU Leuven DaISy lab data, Ljung-Box & AUD-05 gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sysid_studio.audit import run_identification_audit
from sysid_studio.benchmarks import generate_all_benchmarks
from sysid_studio.core.metrics import compute_fit_metrics
from sysid_studio.core.types import AuditStatus, IdentifiedParameter
from sysid_studio.models.base import FitOutcome
from sysid_studio.pipeline import run_auto_identification, run_identification

REAL_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "real"


def _param_map(report) -> dict[str, float]:
    return {p.symbol: p.value for p in report.parameters}


def test_pt1_auto_recovery_and_pass(tmp_path: Path) -> None:
    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    report = run_auto_identification(
        csv_path=bmarks["thermal_pt1"],
        out_dir=tmp_path / "out_pt1",
        generate_pdf=False,
    )
    assert report.model_type == "pt1"
    assert report.overall_status == AuditStatus.PASS
    assert len(report.model_comparison) == 3

    pm = _param_map(report)
    assert abs(pm["K"] - 2.8) / 2.8 < 0.03
    assert abs(pm["tau"] - 42.0) / 42.0 < 0.04
    assert abs(pm["y_0"] - 22.0) < 0.5
    assert report.val_metrics.nrmse_fit_pct > 94.0
    assert report.val_metrics.r2 > 0.995
    assert abs(report.val_metrics.lag1_autocorr) < 0.25


def test_pt2_auto_recovery_and_pass(tmp_path: Path) -> None:
    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    report = run_auto_identification(
        csv_path=bmarks["resonant_pt2"],
        out_dir=tmp_path / "out_pt2",
        generate_pdf=False,
    )
    assert report.model_type == "pt2"
    assert report.overall_status == AuditStatus.PASS

    pm = _param_map(report)
    assert abs(pm["K"] - 1.5) / 1.5 < 0.02
    assert abs(pm["omega_n"] - 18.0) / 18.0 < 0.02
    assert abs(pm["zeta"] - 0.22) / 0.22 < 0.05
    assert report.val_metrics.nrmse_fit_pct > 95.0


def test_undermodeled_pt1_on_pt2_triggers_whiteness_fail(tmp_path: Path) -> None:
    bmarks = generate_all_benchmarks(tmp_path / "benchmarks", seed=42)
    report = run_identification(
        csv_path=bmarks["resonant_pt2"],
        model_type="pt1",
        out_dir=tmp_path / "out_pt1_bad",
        generate_pdf=False,
    )
    assert report.overall_status == AuditStatus.FAIL
    aud4 = next(c for c in report.audit_checks if c.check_id == "AUD-04")
    assert aud4.status == AuditStatus.FAIL
    assert abs(report.val_metrics.lag1_autocorr) > 0.45


def test_real_daisy_hair_dryer_laboratory_benchmark(tmp_path: Path) -> None:
    """P1 real-data test: unmodified KU Leuven DaISy [96-006] laboratory hair-dryer dataset (N=1000)."""
    daisy_csv = REAL_BENCHMARKS_DIR / "daisy_hair_dryer_96_006.csv"
    assert daisy_csv.is_file(), "Real DaISy [96-006] benchmark CSV missing!"

    report = run_auto_identification(
        csv_path=daisy_csv,
        out_dir=tmp_path / "out_daisy",
        do_export_matlab=True,
        generate_pdf=False,
    )
    # Auto-selection via In-Sample BIC must prefer SOPDT (handles real 0.16s transport lag & live PRBS start)
    assert report.model_type == "sopdt"
    assert report.val_metrics.nrmse_fit_pct >= 85.0
    assert report.val_metrics.r2 >= 0.975
    pm = _param_map(report)
    assert 0.08 <= pm["T_d"] <= 0.32
    # Honest whiteness audit: real laboratory air turbulence has correlated residuals -> AUD-04 must NOT fake PASS!
    aud4 = next(c for c in report.audit_checks if c.check_id == "AUD-04")
    assert aud4.status == AuditStatus.FAIL
    assert (tmp_path / "out_daisy" / "identified_model.m").is_file()
    assert "InputDelay" in (tmp_path / "out_daisy" / "identified_model.m").read_text(encoding="utf-8")


def test_periodic_hum_with_small_lag1_acf_is_caught_by_ljung_box_in_aud04() -> None:
    """P1 audit regression: periodic quarter-sample hum has |r1| ~ 0 yet LB p << 0.001 -> AUD-04 MUST FAIL."""
    rng = np.random.default_rng(99)
    n = 300
    k = np.arange(n, dtype=float)
    y_true = 10.0 * np.sin(0.05 * k)
    # Period-4 sinusoidal hum: cos(pi/2 * k) has lag-1 autocorrelation == 0, lag-2 == -1, lag-4 == +1!
    hum = 0.55 * np.cos(0.5 * np.pi * k) + rng.normal(0.0, 0.25, size=n)
    y_pred = y_true - hum

    m = compute_fit_metrics(y_true, y_pred, n_params=2)
    assert abs(m.lag1_autocorr) < 0.20  # Lag-1 alone would have been fooled!
    assert m.ljung_box_p < 1e-6

    outcome = FitOutcome(
        model_type="pt1",
        display_name="Hum-Test",
        parameters=[IdentifiedParameter(name="Gain", symbol="K", value=1.0, ci95_halfwidth=0.01, rel_ci95_pct=1.0, unit="-")],
        derived_properties={},
        poles_real_imag=[(-1.0, 0.0)],
        train_metrics=m,
        val_metrics=m,
        channel_train_metrics={"y": m},
        channel_val_metrics={"y": m},
        time_s=k * 0.01,
        split_index=150,
        channels={"y": (y_true, y_pred, "-")},
        val_residuals_primary=hum,
        export_payload={"kind": "pt1"},
        dt_median_s=0.01,
    )
    overall, checks = run_identification_audit(outcome)
    aud4 = next(c for c in checks if c.check_id == "AUD-04")
    assert aud4.status == AuditStatus.FAIL
    assert overall == AuditStatus.FAIL


def test_aud05_is_falsifiable_for_unstable_poles_and_bound_saturation() -> None:
    """P1 audit regression: AUD-05 genuinely fails on RHP poles and flags optimizer bound saturation."""
    rng = np.random.default_rng(11)
    y_true = np.linspace(0.0, 10.0, 200)
    y_pred = y_true + rng.normal(0.0, 0.05, size=200)
    m = compute_fit_metrics(y_true, y_pred, n_params=2)

    base_kwargs = dict(
        model_type="pt2",
        display_name="AUD05-Test",
        parameters=[IdentifiedParameter(name="Gain", symbol="K", value=1.0, ci95_halfwidth=0.01, rel_ci95_pct=1.0, unit="-")],
        derived_properties={},
        train_metrics=m,
        val_metrics=m,
        channel_train_metrics={"y": m},
        channel_val_metrics={"y": m},
        time_s=np.arange(200) * 0.01,
        split_index=100,
        channels={"y": (y_true, y_pred, "-")},
        val_residuals_primary=y_true - y_pred,
        export_payload={"kind": "pt2"},
        dt_median_s=0.01,
    )

    # Case 1: Unstable right-half-plane pole -> FAIL
    _, chk_unstable = run_identification_audit(FitOutcome(poles_real_imag=[(0.25, 0.0)], **base_kwargs))
    assert next(c for c in chk_unstable if c.check_id == "AUD-05").status == AuditStatus.FAIL

    # Case 2: Single parameter pinned at optimizer bound -> WARN
    _, chk_sat1 = run_identification_audit(
        FitOutcome(poles_real_imag=[(-2.0, 0.0)], bound_saturated_params=["zeta"], **base_kwargs)
    )
    assert next(c for c in chk_sat1 if c.check_id == "AUD-05").status == AuditStatus.WARN

    # Case 3: Multiple parameters pinned at bounds -> FAIL
    _, chk_sat2 = run_identification_audit(
        FitOutcome(poles_real_imag=[(-2.0, 0.0)], bound_saturated_params=["omega_n", "zeta"], **base_kwargs)
    )
    assert next(c for c in chk_sat2 if c.check_id == "AUD-05").status == AuditStatus.FAIL

    # Case 4: Fastest pole exceeds Nyquist frequency pi/dt -> WARN
    _, chk_nyq = run_identification_audit(
        FitOutcome(poles_real_imag=[(-400.0, 0.0)], **base_kwargs)
    )
    aud5_nyq = next(c for c in chk_nyq if c.check_id == "AUD-05")
    assert aud5_nyq.status == AuditStatus.WARN
    assert "Nyq" in aud5_nyq.observed


def test_small_csv_and_invalid_train_fraction_guards(tmp_path: Path) -> None:
    """Round-2 P0 regression: 10-sample CSV must not crash plotting with IndexError or produce NaN."""
    import pytest

    from sysid_studio.models.pt1 import simulate_pt1

    t = np.arange(10, dtype=float) * 1.0
    u = np.where(t >= 2.0, 5.0, 0.0)
    y = simulate_pt1(t, u, K=2.0, tau=3.0, y0=10.0)
    csv_path = tmp_path / "tiny10.csv"
    lines = ["time_s,u,y"] + [f"{ti:.3f},{ui:.3f},{yi:.5f}" for ti, ui, yi in zip(t, u, y, strict=True)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # PT1 works cleanly on 10 samples (6 train + 4 val) including plot generation!
    rep = run_identification(csv_path, model_type="pt1", out_dir=tmp_path / "out_tiny", generate_pdf=False)
    assert rep.n_train_samples == 6
    assert rep.n_val_samples == 4
    assert np.isfinite(rep.val_metrics.nrmse_fit_pct)

    # SOPDT needs >= 15 samples -> clean ValueError instead of IndexError
    with pytest.raises(ValueError, match="requires at least"):
        run_identification(csv_path, model_type="sopdt", out_dir=tmp_path / "out_tiny_s", generate_pdf=False)

    # Invalid train_fraction -> clean ValueError
    with pytest.raises(ValueError, match="train_fraction"):
        run_identification(
            csv_path, model_type="pt1", out_dir=tmp_path / "out_bad_tf", train_fraction=1.2, generate_pdf=False
        )


def test_slow_process_dt_400s_no_bound_inversion_and_nonuniform_sopdt(tmp_path: Path) -> None:
    """Round-2 P0/P1 regression: dt > 157 s never inverts wn_min >= wn_max; non-uniform SOPDT fits cleanly."""
    from sysid_studio.models.pt2 import simulate_pt2
    from sysid_studio.models.sopdt import simulate_sopdt

    # Very slow industrial batch/thermal process: dt = 400 s (wn_max = pi/400 = 0.00785 < old wn_min=0.01!)
    t_slow = np.arange(60, dtype=float) * 400.0
    u_slow = np.where(t_slow >= 2000.0, 1.0, 0.0) + np.where(t_slow >= 12000.0, -0.5, 0.0)
    y_slow = simulate_pt2(t_slow, u_slow, K=3.0, wn=0.0012, zeta=0.6, y0=20.0)
    csv_slow = tmp_path / "slow_pt2.csv"
    lines = ["time_s,u,y"] + [
        f"{ti:.1f},{ui:.3f},{yi:.6f}" for ti, ui, yi in zip(t_slow, u_slow, y_slow, strict=True)
    ]
    csv_slow.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rep_pt2 = run_identification(csv_slow, model_type="pt2", out_dir=tmp_path / "out_slow_pt2", generate_pdf=False)
    assert rep_pt2.val_metrics.nrmse_fit_pct > 95.0

    rep_sopdt = run_identification(
        csv_slow, model_type="sopdt", out_dir=tmp_path / "out_slow_sopdt", generate_pdf=False
    )
    assert rep_sopdt.val_metrics.nrmse_fit_pct > 95.0

    # Non-uniform time grid with real transport delay (1 sample -> must NOT false-FAIL AUD-06 via grid step!)
    rng = np.random.default_rng(7)
    dts = 0.1 + rng.uniform(-0.015, 0.015, size=149)
    t_nu = np.concatenate([[0.0], np.cumsum(dts)])
    u_nu = np.sin(0.6 * t_nu) + np.where(t_nu > 4.0, 1.0, 0.0)
    y_nu = simulate_sopdt(
        t_nu, u_nu, K=2.0, wn=2.5, zeta=0.5, y0=5.0, z0=0.0, delay_samples=1, is_uniform=False, dt_median_s=0.1
    )
    csv_nu = tmp_path / "nonuniform_sopdt.csv"
    nu_lines = ["time_s,u,y"] + [
        f"{ti:.5f},{ui:.5f},{yi:.6f}" for ti, ui, yi in zip(t_nu, u_nu, y_nu, strict=True)
    ]
    csv_nu.write_text("\n".join(nu_lines) + "\n", encoding="utf-8")

    rep_nu = run_identification(csv_nu, model_type="sopdt", out_dir=tmp_path / "out_nu", generate_pdf=False)
    assert rep_nu.val_metrics.nrmse_fit_pct > 95.0
    aud6 = next(c for c in rep_nu.audit_checks if c.check_id == "AUD-06")
    # 1-sample delay T_d has ci_note="±0.5 Δt grid", so it must NOT trigger a false 50% CI FAIL!
    assert aud6.status == AuditStatus.PASS


def test_aud06_fails_on_unidentifiable_and_wide_ci() -> None:
    """Round-2 P0 regression: AUD-06 must FAIL when Jacobian is rank-deficient (rel_ci95_pct=None)."""
    y = np.linspace(0.0, 10.0, 50)
    m = compute_fit_metrics(y, y, n_params=2)
    base = dict(
        model_type="pt1",
        display_name="AUD06-Test",
        derived_properties={},
        poles_real_imag=[(-1.0, 0.0)],
        train_metrics=m,
        val_metrics=m,
        channel_train_metrics={"y": m},
        channel_val_metrics={"y": m},
        time_s=np.arange(50) * 0.1,
        split_index=35,
        channels={"y": (y, y, "-")},
        val_residuals_primary=np.zeros(15),
        export_payload={"kind": "pt1"},
        dt_median_s=0.1,
    )
    # Unidentifiable dynamic param -> FAIL
    p_unid = IdentifiedParameter(
        name="Time constant", symbol="tau", value=1.0, ci95_halfwidth=None, rel_ci95_pct=None, ci_note="unidentifiable", unit="s"
    )
    overall_u, chks_u = run_identification_audit(FitOutcome(parameters=[p_unid], **base))
    aud6_u = next(c for c in chks_u if c.check_id == "AUD-06")
    assert aud6_u.status == AuditStatus.FAIL
    assert "unidentifiable" in aud6_u.observed
    assert overall_u == AuditStatus.FAIL

    # Wide CI (> 30%) -> FAIL
    p_wide = IdentifiedParameter(
        name="Time constant", symbol="tau", value=1.0, ci95_halfwidth=0.45, rel_ci95_pct=45.0, unit="s"
    )
    _, chks_w = run_identification_audit(FitOutcome(parameters=[p_wide], **base))
    assert next(c for c in chks_w if c.check_id == "AUD-06").status == AuditStatus.FAIL
