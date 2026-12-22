"""System Identification metrics: NRMSE FIT%, R^2, AIC/BIC, Ljung-Box whiteness, and SVD Jacobian 95% CIs."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2
from scipy.stats import t as student_t

from sysid_studio.core.types import FitMetrics


def compute_acf(residuals: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Compute normalized autocorrelation function r[1..max_lag] of a residual vector."""
    r = np.asarray(residuals, dtype=float)
    r = r - np.mean(r)
    denom = float(np.dot(r, r))
    if denom <= 1e-18 or len(r) < 3:
        return np.zeros(max_lag, dtype=float)
    n = len(r)
    effective_max = min(max_lag, n - 2)
    acf = np.zeros(max_lag, dtype=float)
    for k in range(1, effective_max + 1):
        acf[k - 1] = float(np.dot(r[:-k], r[k:]) / denom)
    return acf


def compute_ljung_box(residuals: np.ndarray, lags: int = 10) -> tuple[float, float]:
    """Compute Ljung-Box Q statistic and p-value testing residual whiteness (H0: white noise)."""
    n = len(residuals)
    eff_lags = max(1, min(lags, n // 5, 15))
    acf = compute_acf(residuals, max_lag=eff_lags)
    q_stat = 0.0
    for k in range(1, eff_lags + 1):
        rk = float(acf[k - 1])
        q_stat += (rk * rk) / max(n - k, 1)
    q_stat *= n * (n + 2)
    p_val = float(chi2.sf(q_stat, df=eff_lags))
    return float(q_stat), p_val


def compute_fit_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_params: int,
) -> FitMetrics:
    """Compute NRMSE FIT%, R^2, RMSE, MAE, AIC, BIC, Lag-1 ACF, and Ljung-Box whiteness."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    n = len(yt)
    res = yt - yp

    ss_res = float(np.dot(res, res))
    centered = yt - float(np.mean(yt))
    ss_tot = float(np.dot(centered, centered))

    rmse = math.sqrt(ss_res / max(n, 1))
    mae = float(np.mean(np.abs(res)))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-18))
    nrmse_fit = 100.0 * (1.0 - math.sqrt(ss_res / max(ss_tot, 1e-18)))

    acf = compute_acf(res, max_lag=10)
    lag1 = float(acf[0]) if len(acf) > 0 else 0.0
    q_stat, p_val = compute_ljung_box(res, lags=10)

    # Gaussian log-likelihood AIC / BIC: n * ln(RSS / n) + penalty
    rss_floor = max(ss_res / max(n, 1), 1e-18)
    aic = n * math.log(rss_floor) + 2.0 * n_params
    bic = n * math.log(rss_floor) + n_params * math.log(max(n, 2))

    return FitMetrics(
        n_samples=n,
        nrmse_fit_pct=round(nrmse_fit, 3),
        r2=round(r2, 5),
        rmse=float(f"{rmse:.6g}"),
        mae=float(f"{mae:.6g}"),
        residual_mean=float(f"{float(np.mean(res)):.5g}"),
        residual_std=float(f"{float(np.std(res, ddof=1) if n > 1 else 0.0):.6g}"),
        lag1_autocorr=round(lag1, 4),
        ljung_box_q=round(q_stat, 3),
        ljung_box_p=round(p_val, 5),
        aic=round(aic, 2),
        bic=round(bic, 2),
    )


def compute_jacobian_ci95(
    jac: np.ndarray,
    residuals: np.ndarray,
    already_noise_normalized: bool = False,
    rcond: float = 1e-10,
) -> np.ndarray:
    """Compute 95% confidence-interval half-widths via column-scaled thin SVD of Jacobian J.

    Avoids forming normal equations `J^T J` (which squares the condition number across multi-scale
    physical parameters such as L ~ 1e-4 H vs J ~ 1e-6 kg*m^2 vs R ~ 3 Ohm).

    Any parameter that is structurally unidentifiable (zero-norm column, rank-deficient nullspace
    projection, or non-positive degrees of freedom `m <= p`) receives `math.inf` — NEVER a fake
    `0.0` confidence width!
    """
    J = np.asarray(jac, dtype=float)
    m, p = J.shape
    if m <= p or p == 0:
        return np.full(p, math.inf, dtype=float)
    dof = m - p

    # Column scaling equilibrates parameters spanning many orders of magnitude before SVD
    col_norms = np.linalg.norm(J, axis=0)
    zero_cols = (~np.isfinite(col_norms)) | (col_norms <= 1e-15)
    scale = np.where(~zero_cols, col_norms, 1.0)
    J_scaled = np.where(np.isfinite(J), J, 0.0) / scale[None, :]

    _, s, vt = np.linalg.svd(J_scaled, full_matrices=False)
    s_max = float(s[0]) if len(s) > 0 else 0.0
    if not math.isfinite(s_max) or s_max <= 1e-15:
        return np.full(p, math.inf, dtype=float)

    threshold = rcond * s_max
    rank_ok = s > threshold
    inv_s2 = np.where(rank_ok, 1.0 / np.maximum(s, 1e-30) ** 2, 0.0)

    # Identify any parameter with non-trivial support in the Jacobian's numerical nullspace
    null_mask = ~rank_ok
    in_nullspace = (
        np.any(np.abs(vt[null_mask, :]) > 1e-6, axis=0)
        if np.any(null_mask)
        else np.zeros(p, dtype=bool)
    )
    unidentifiable = zero_cols | in_nullspace

    # Cov(theta_scaled) = V * diag(1 / s^2) * V^T  ->  diag(Cov) = sum_k (V_jk^2 / s_k^2) / scale_j^2
    diag_scaled = np.sum((vt.T**2) * inv_s2[None, :], axis=1)
    diag_cov = np.maximum(diag_scaled / (scale**2), 0.0)
    if not already_noise_normalized:
        s2 = float(np.dot(residuals, residuals)) / dof
        diag_cov = diag_cov * s2

    se = np.sqrt(diag_cov)
    t_crit = float(student_t.ppf(0.975, df=dof))
    ci95 = t_crit * se
    ci95 = np.where(unidentifiable, math.inf, ci95)
    return ci95
