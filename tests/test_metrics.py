"""Unit tests for FIT%, R^2, AIC/BIC, autocorrelation whiteness, Ljung-Box, SVD Jacobian CIs & CSV formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sysid_studio.core.io import load_csv_dataset
from sysid_studio.core.metrics import (
    compute_acf,
    compute_fit_metrics,
    compute_jacobian_ci95,
    compute_ljung_box,
)


def test_perfect_fit_metrics() -> None:
    y = np.sin(np.linspace(0, 6.0, 200)) * 5.0
    m = compute_fit_metrics(y, y, n_params=2)
    assert m.nrmse_fit_pct == 100.0
    assert m.r2 == 1.0
    assert m.rmse == 0.0


def test_white_noise_vs_correlated_residuals() -> None:
    rng = np.random.default_rng(123)
    white = rng.normal(0.0, 1.0, size=400)
    acf_w = compute_acf(white, max_lag=10)
    _, p_w = compute_ljung_box(white, lags=10)
    assert abs(acf_w[0]) < 0.15
    assert p_w > 0.05

    corr = np.zeros(400)
    for k in range(1, 400):
        corr[k] = 0.85 * corr[k - 1] + rng.normal(0.0, 0.3)
    acf_c = compute_acf(corr, max_lag=10)
    _, p_c = compute_ljung_box(corr, lags=10)
    assert acf_c[0] > 0.70
    assert p_c < 1e-6


def test_svd_jacobian_ci95_handles_multiscale_ill_conditioned_columns() -> None:
    """P2 regression: column-scaled SVD covariance stays accurate across 9 orders of magnitude."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 10.0, 300)
    # Column 0 scaled by 1e+3, Column 1 scaled by 1e-6 -> cond(J) ~ 1e9 (J^T J would have cond ~ 1e18!)
    c0 = x * 1e3
    c1 = np.ones_like(x) * 1e-6
    J = np.column_stack([c0, c1])
    y_true = 2.5e-3 * c0 + 1.0e6 * c1
    y_obs = y_true + rng.normal(0.0, 0.2, size=len(x))
    # Exact analytical reference via well-conditioned scaled coordinates
    J_ref = np.column_stack([x, np.ones_like(x)])
    theta_ref, *_ = np.linalg.lstsq(J_ref, y_obs, rcond=None)
    res = J_ref @ theta_ref - y_obs
    ci_ref = compute_jacobian_ci95(J_ref, res, already_noise_normalized=False)
    ci_multi = compute_jacobian_ci95(J, res, already_noise_normalized=False)

    assert ci_multi[0] == pytest.approx(ci_ref[0] * 1e-3, rel=1e-6)
    assert ci_multi[1] == pytest.approx(ci_ref[1] * 1e6, rel=1e-6)


def test_german_semicolon_csv_with_decimal_commas_and_comments(tmp_path: Path) -> None:
    """P1 regression: load German LabVIEW/Dewesoft/Excel `;`-delimited CSV with `,` decimals."""
    csv_file = tmp_path / "dewesoft_export.csv"
    lines = [
        "# Exported from LabVIEW Test Bench",
        "time_s;voltage_V;temp_C",
    ]
    for k in range(25):
        t_s = f"{k * 0.5:.2f}".replace(".", ",")
        u_v = f"{(10.0 if k >= 5 else 0.0):.2f}".replace(".", ",")
        y_c = f"{22.5 + 0.4 * k:.3f}".replace(".", ",")
        lines.append(f"{t_s};{u_v};{y_c}")
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    ds = load_csv_dataset(csv_file)
    assert ds.n_samples == 25
    assert ds.dt_median_s == pytest.approx(0.5, rel=1e-6)
    assert ds.columns["voltage_V"][5] == pytest.approx(10.0)
    assert ds.columns["temp_C"][10] == pytest.approx(26.5)


def test_rank_deficient_jacobian_returns_inf_never_zero() -> None:
    """Round-2 P0 regression: zero-norm or collinear Jacobian columns must return inf, never 0.0."""
    import math

    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 5.0, 100)
    res = rng.normal(0.0, 0.1, size=100)

    # Case 1: Zero-sensitivity column (e.g. unexcited parameter)
    J_zero = np.column_stack([x, np.zeros_like(x)])
    ci_zero = compute_jacobian_ci95(J_zero, res)
    assert math.isfinite(ci_zero[0]) and ci_zero[0] > 0.0
    assert math.isinf(ci_zero[1])

    # Case 2: Collinear columns -> both collinear params in nullspace must be inf!
    J_collinear = np.column_stack([x, 2.0 * x, np.ones_like(x)])
    ci_col = compute_jacobian_ci95(J_collinear, res)
    assert math.isinf(ci_col[0])
    assert math.isinf(ci_col[1])
    assert math.isfinite(ci_col[2])

    # Case 3: m <= p (zero degrees of freedom)
    J_under = np.eye(3)
    ci_under = compute_jacobian_ci95(J_under, np.zeros(3))
    assert np.all(np.isinf(ci_under))


def test_cp1252_encoded_german_csv_loads_without_unicode_error(tmp_path: Path) -> None:
    """Round-2 P1 regression: legacy Windows-1252 Dewesoft/LabVIEW CSV with °C/µs loads cleanly."""
    csv_file = tmp_path / "labview_cp1252.csv"
    lines = ["# Messung °C / µs", "time_s;voltage_V;temp_°C"]
    for k in range(15):
        lines.append(f"{k * 0.5:.2f};{5.0 if k >= 3 else 0.0:.1f};{20.0 + 0.5 * k:.2f}".replace(".", ","))
    csv_file.write_bytes(("\n".join(lines) + "\n").encode("cp1252"))

    ds = load_csv_dataset(csv_file)
    assert ds.n_samples == 15
    assert "temp_°C" in ds.columns
    assert ds.columns["temp_°C"][4] == pytest.approx(22.0)
