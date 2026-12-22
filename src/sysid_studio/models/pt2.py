"""2nd-Order LTI Oscillatory / Damped System (PT2): d2y/dt2 + 2*zeta*wn*dy/dt + wn^2*(y - y0) = K*wn^2*u(t)."""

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
    propagate_lti_zoh,
)


def simulate_pt2(
    time_s: np.ndarray,
    u: np.ndarray,
    K: float,
    wn: float,
    zeta: float,
    y0: float,
    is_uniform: bool = True,
) -> np.ndarray:
    """Exact Zero-Order-Hold integration of PT2 state-space model."""
    A = np.array([[0.0, 1.0], [-(wn**2), -2.0 * zeta * wn]], dtype=float)
    B = np.array([[0.0], [K * (wn**2)]], dtype=float)
    X = propagate_lti_zoh(
        A=A,
        B=B,
        time_s=time_s,
        u_matrix=u.reshape(-1, 1),
        x0=np.array([0.0, 0.0], dtype=float),
        is_uniform=is_uniform,
    )
    return y0 + X[:, 0]


class Pt2Model:
    """Second-order resonant/damped system (electromechanical axes, RLC filters, spring-mass-dampers)."""

    model_type: str = "pt2"
    display_name: str = "2nd-Order Dynamic System (PT2)"
    description: str = "Second-order system G(s) = K*wn^2 / (s^2 + 2*zeta*wn*s + wn^2) with multi-start fit."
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
            ("u", "input", "voltage_V", "power_W", "heater_voltage_V", "force_N", "torque_Nm"),
            "Input",
        )
        y_col = resolve_column(
            dataset.columns,
            output_col,
            ("y", "output", "position_mm", "temp_C", "outlet_temp_V", "voltage_out_V", "speed_rpm", "velocity_m_s"),
            "Output",
        )

        t = dataset.time_s
        u = dataset.columns[u_col]
        y = dataset.columns[y_col]

        if split_idx is None:
            split_idx = compute_train_val_split(len(t), train_fraction, min_train=8, min_val=4, model_name="pt2")
        elif not (8 <= split_idx <= len(t) - 4):
            raise ValueError(f"split_idx={split_idx} out of valid range for pt2 (N={len(t)}).")
        t_tr, u_tr, y_tr = t[:split_idx], u[:split_idx], y[:split_idx]

        y0_init = float(np.median(y_tr[: max(2, min(10, split_idx // 5))]))
        u_span = float(np.max(np.abs(u_tr))) or 1.0
        y_span = float(np.max(y_tr) - np.min(y_tr))
        k_init = max(0.05, y_span / u_span * 0.7)
        t_span = max(float(t_tr[-1] - t_tr[0]), dataset.dt_median_s)
        dt = dataset.dt_median_s
        wn_max = min(math.pi / max(dt, 1e-9), 5000.0)
        wn_min = min(max(1e-6, 0.2 / max(t_span, 1e-6)), wn_max * 0.05)

        lb = np.array([-1e6, wn_min, 0.01, -1e6], dtype=float)
        ub = np.array([1e6, wn_max, 10.0, 1e6], dtype=float)

        def residuals_fn(theta: np.ndarray) -> np.ndarray:
            K_v, wn_v, zeta_v, y0_v = (float(v) for v in theta)
            return simulate_pt2(t_tr, u_tr, K_v, wn_v, zeta_v, y0_v, is_uniform=dataset.is_uniform) - y_tr

        # Multi-start over underdamped / moderate / overdamped seeds to guarantee global optimum
        wn_seeds = [
            max(wn_min * 2.0, min(wn_max * 0.5, 6.0 / max(t_span, 1e-6))),
            max(wn_min * 2.0, min(wn_max * 0.5, 25.0 / max(t_span, 1e-6))),
            max(wn_min * 2.0, min(wn_max * 0.5, 80.0 / max(t_span, 1e-6))),
        ]
        best_res = None
        for wn_s in wn_seeds:
            for zeta_s in (0.25, 0.75, 1.4):
                x0_cand = clip_initial_guess(np.array([k_init, wn_s, zeta_s, y0_init], dtype=float), lb, ub)
                cand = least_squares(
                    residuals_fn,
                    x0=x0_cand,
                    bounds=(lb, ub),
                    method="trf",
                    ftol=1e-9,
                    xtol=1e-9,
                    max_nfev=120,
                )
                if best_res is None or cand.cost < best_res.cost:
                    best_res = cand

        assert best_res is not None
        res = least_squares(
            residuals_fn,
            x0=clip_initial_guess(best_res.x, lb, ub),
            bounds=(lb, ub),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
        )

        K_hat, wn_hat, zeta_hat, y0_hat = (float(v) for v in res.x)
        ci95 = compute_jacobian_ci95(res.jac, res.fun, already_noise_normalized=False)
        saturated = detect_bound_saturation(res.x, lb, ub, ["K", "omega_n", "zeta", "y_0"])

        y_pred_all = simulate_pt2(t, u, K_hat, wn_hat, zeta_hat, y0_hat, is_uniform=dataset.is_uniform)
        train_metrics = compute_fit_metrics(y[:split_idx], y_pred_all[:split_idx], n_params=4)
        val_metrics = compute_fit_metrics(y[split_idx:], y_pred_all[split_idx:], n_params=4)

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
            mk_param("Natural angular frequency", "omega_n", wn_hat, float(ci95[1]), "rad/s"),
            mk_param("Damping ratio", "zeta", zeta_hat, float(ci95[2]), "-"),
            mk_param("Baseline offset", "y_0", y0_hat, float(ci95[3]), infer_output_unit(y_col)),
        ]

        if zeta_hat < 1.0:
            re_p = -zeta_hat * wn_hat
            im_p = wn_hat * math.sqrt(1.0 - zeta_hat**2)
            poles = [(float(re_p), float(im_p)), (float(re_p), float(-im_p))]
            regime = "underdamped"
            overshoot_pct = 100.0 * math.exp(-math.pi * zeta_hat / math.sqrt(1.0 - zeta_hat**2))
        else:
            rad_z = math.sqrt(max(zeta_hat**2 - 1.0, 0.0))
            slow_p = -wn_hat / (zeta_hat + rad_z)
            fast_p = -wn_hat * (zeta_hat + rad_z)
            poles = [(float(slow_p), 0.0), (float(fast_p), 0.0)]
            regime = "critically damped" if zeta_hat <= 1.02 else "overdamped"
            overshoot_pct = 0.0

        f0_hz = wn_hat / (2.0 * math.pi)

        return FitOutcome(
            model_type=self.model_type,
            display_name=self.display_name,
            parameters=params,
            derived_properties={
                "natural_frequency_Hz": round(f0_hz, 4),
                "damping_regime": regime,
                "analytical_overshoot_pct": round(overshoot_pct, 2),
                "quality_factor_Q": round(1.0 / (2.0 * zeta_hat), 3),
            },
            poles_real_imag=poles,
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
                "kind": "pt2",
                "K": K_hat,
                "wn": wn_hat,
                "zeta": zeta_hat,
                "y0": y0_hat,
                "input_col": u_col,
                "output_col": y_col,
            },
        )
