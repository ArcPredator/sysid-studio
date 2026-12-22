"""1st-Order LTI Process / Thermal Plant (PT1): tau * dy/dt + (y - y0) = K * u(t)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from sysid_studio.core.formatting import infer_output_unit, infer_ratio_unit
from sysid_studio.core.io import TimeSeriesDataset, resolve_column
from sysid_studio.core.metrics import compute_fit_metrics, compute_jacobian_ci95
from sysid_studio.core.types import IdentifiedParameter
from sysid_studio.models.base import (
    FitOutcome,
    clip_initial_guess,
    compute_train_val_split,
    detect_bound_saturation,
)


def simulate_pt1(
    time_s: np.ndarray,
    u: np.ndarray,
    K: float,
    tau: float,
    y0: float,
) -> np.ndarray:
    """Exact Zero-Order-Hold integration of PT1: dy/dt = (K*u - (y - y0)) / tau."""
    n = len(time_s)
    z = np.empty(n, dtype=float)
    z[0] = 0.0
    dts = np.diff(time_s)
    decays = np.exp(-dts / max(tau, 1e-9))
    for k in range(n - 1):
        a = decays[k]
        z[k + 1] = a * z[k] + (1.0 - a) * K * u[k]
    return y0 + z


class Pt1Model:
    """First-order lag system (thermal heaters, RC filters, level processes)."""

    model_type: str = "pt1"
    display_name: str = "1st-Order Lag System (PT1)"
    description: str = "First-order process / thermal model G(s) = K / (tau*s + 1) with offset y0."
    is_siso: bool = True

    def fit(
        self,
        dataset: TimeSeriesDataset,
        train_fraction: float = 0.7,
        input_col: str | None = None,
        output_col: str | None = None,
        datasheet_spec: dict[str, Any] | None = None,
        split_idx: int | None = None,
    ) -> FitOutcome:
        u_col = resolve_column(
            dataset.columns,
            input_col,
            ("u", "input", "power_W", "voltage_V", "heater_voltage_V", "force_N", "torque_Nm"),
            "Input",
        )
        y_col = resolve_column(
            dataset.columns,
            output_col,
            ("y", "output", "temp_C", "outlet_temp_V", "position_mm", "voltage_out_V", "speed_rpm", "velocity_m_s"),
            "Output",
        )

        t = dataset.time_s
        u = dataset.columns[u_col]
        y = dataset.columns[y_col]

        if split_idx is None:
            split_idx = compute_train_val_split(len(t), train_fraction, min_train=6, min_val=4, model_name="pt1")
        elif not (6 <= split_idx <= len(t) - 4):
            raise ValueError(f"split_idx={split_idx} out of valid range for pt1 (N={len(t)}).")
        t_tr, u_tr, y_tr = t[:split_idx], u[:split_idx], y[:split_idx]

        # Data-driven initial guesses
        y0_init = float(np.median(y_tr[: max(2, min(10, split_idx // 5))]))
        u_span = float(np.max(np.abs(u_tr))) or 1.0
        y_span = float(np.max(y_tr) - np.min(y_tr))
        k_init = max(0.05, y_span / u_span)
        t_span = max(float(t_tr[-1] - t_tr[0]), dataset.dt_median_s)
        tau_min = max(dataset.dt_median_s * 0.2, 1e-6)
        tau_max = max(t_span * 20.0, tau_min * 10.0)
        tau_init = max(dataset.dt_median_s * 2.0, 0.15 * t_span)

        lb = np.array([-1e6, tau_min, -1e6], dtype=float)
        ub = np.array([1e6, tau_max, 1e6], dtype=float)
        x0 = clip_initial_guess(np.array([k_init, tau_init, y0_init], dtype=float), lb, ub)

        def residuals_fn(theta: np.ndarray) -> np.ndarray:
            K_v, tau_v, y0_v = float(theta[0]), float(theta[1]), float(theta[2])
            return simulate_pt1(t_tr, u_tr, K_v, tau_v, y0_v) - y_tr

        res = least_squares(
            residuals_fn,
            x0=x0,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
        )

        K_hat, tau_hat, y0_hat = (float(v) for v in res.x)
        ci95 = compute_jacobian_ci95(res.jac, res.fun, already_noise_normalized=False)
        saturated = detect_bound_saturation(res.x, lb, ub, ["K", "tau", "y_0"])

        y_pred_all = simulate_pt1(t, u, K_hat, tau_hat, y0_hat)
        train_metrics = compute_fit_metrics(y[:split_idx], y_pred_all[:split_idx], n_params=3)
        val_metrics = compute_fit_metrics(y[split_idx:], y_pred_all[split_idx:], n_params=3)

        def mk_param(name: str, sym: str, val: float, ci: float, unit: str) -> IdentifiedParameter:
            if not math.isfinite(ci):
                return IdentifiedParameter(
                    name=name,
                    symbol=sym,
                    value=float(f"{val:.6g}"),
                    ci95_halfwidth=None,
                    rel_ci95_pct=None,
                    ci_note="unidentifiable",
                    unit=unit,
                )
            rel = (ci / max(abs(val), 1e-12)) * 100.0
            return IdentifiedParameter(
                name=name,
                symbol=sym,
                value=float(f"{val:.6g}"),
                ci95_halfwidth=float(f"{ci:.4g}"),
                rel_ci95_pct=round(rel, 2),
                unit=unit,
            )

        params = [
            mk_param("Static DC gain", "K", K_hat, float(ci95[0]), infer_ratio_unit(y_col, u_col)),
            mk_param("Time constant", "tau", tau_hat, float(ci95[1]), "s"),
            mk_param("Baseline offset", "y_0", y0_hat, float(ci95[2]), infer_output_unit(y_col)),
        ]

        pole = -1.0 / tau_hat
        cutoff_hz = 1.0 / (2.0 * math.pi * tau_hat)

        return FitOutcome(
            model_type=self.model_type,
            display_name=self.display_name,
            parameters=params,
            derived_properties={
                "cutoff_frequency_Hz": round(cutoff_hz, 5),
                "settling_time_95pct_s": round(3.0 * tau_hat, 3),
                "dominant_pole_rad_s": round(pole, 5),
            },
            poles_real_imag=[(float(pole), 0.0)],
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            channel_train_metrics={y_col: train_metrics},
            channel_val_metrics={y_col: val_metrics},
            time_s=t,
            split_index=split_idx,
            channels={y_col: (y, y_pred_all, y_col)},
            val_residuals_primary=y[split_idx:] - y_pred_all[split_idx:],
            bound_saturated_params=saturated,
            dt_median_s=dataset.dt_median_s,
            export_payload={
                "kind": "pt1",
                "K": K_hat,
                "tau": tau_hat,
                "y0": y0_hat,
                "input_col": u_col,
                "output_col": y_col,
            },
        )
