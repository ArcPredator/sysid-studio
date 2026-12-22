"""2nd-Order Plus Dead-Time (SOPDT) with non-zero initial state: G(s) = K*wn^2*exp(-Td*s)/(s^2+2*zeta*wn*s+wn^2)."""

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


def _apply_input_delay(
    time_s: np.ndarray,
    u: np.ndarray,
    delay_samples: int,
    dt_median_s: float | None = None,
    is_uniform: bool = True,
) -> np.ndarray:
    """Shift input signal causally by `delay_samples` (exact index shift if uniform, time-interpolated otherwise)."""
    if delay_samples <= 0:
        return u
    if is_uniform:
        shifted = np.empty_like(u, dtype=float)
        shifted[:delay_samples] = float(u[0])
        shifted[delay_samples:] = u[:-delay_samples]
        return shifted
    dt_ref = dt_median_s if dt_median_s is not None else float(np.median(np.diff(time_s)))
    td = delay_samples * dt_ref
    return np.interp(time_s - td, time_s, u, left=float(u[0]), right=float(u[-1]))


def simulate_sopdt(
    time_s: np.ndarray,
    u: np.ndarray,
    K: float,
    wn: float,
    zeta: float,
    y0: float,
    z0: float,
    delay_samples: int = 0,
    is_uniform: bool = True,
    dt_median_s: float | None = None,
) -> np.ndarray:
    """Exact ZOH integration of SOPDT model with transport dead-time and arbitrary initial state z0."""
    u_del = _apply_input_delay(time_s, u, delay_samples, dt_median_s=dt_median_s, is_uniform=is_uniform)
    A = np.array([[0.0, 1.0], [-(wn**2), -2.0 * zeta * wn]], dtype=float)
    B = np.array([[0.0], [K * (wn**2)]], dtype=float)
    X = propagate_lti_zoh(
        A=A,
        B=B,
        time_s=time_s,
        u_matrix=u_del.reshape(-1, 1),
        x0=np.array([z0, 0.0], dtype=float),
        is_uniform=is_uniform,
    )
    return y0 + X[:, 0]


class SopdtModel:
    """Industrial 2nd-Order Plus Dead-Time model (handles transport lags and mid-operation recordings)."""

    model_type: str = "sopdt"
    display_name: str = "2nd-Order Plus Dead-Time (SOPDT)"
    description: str = (
        "Industrial SOPDT model G(s) = K*wn^2*exp(-T_d*s)/(s^2+2*zeta*wn*s+wn^2) with transport delay "
        "search and free initial operating state (ideal for thermal tubes, pipes, and live PRBS data)."
    )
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
            ("u", "input", "heater_voltage_V", "voltage_V", "power_W", "force_N", "torque_Nm"),
            "Input",
        )
        y_col = resolve_column(
            dataset.columns,
            output_col,
            ("y", "output", "outlet_temp_V", "temp_C", "position_mm", "voltage_out_V", "speed_rpm", "velocity_m_s"),
            "Output",
        )

        t = dataset.time_s
        u = dataset.columns[u_col]
        y = dataset.columns[y_col]

        if split_idx is None:
            split_idx = compute_train_val_split(len(t), train_fraction, min_train=10, min_val=5, model_name="sopdt")
        elif not (10 <= split_idx <= len(t) - 5):
            raise ValueError(f"split_idx={split_idx} out of valid range for sopdt (N={len(t)}).")
        t_tr, u_tr, y_tr = t[:split_idx], u[:split_idx], y[:split_idx]

        t_span = max(float(t_tr[-1] - t_tr[0]), dataset.dt_median_s)
        dt = dataset.dt_median_s
        wn_max = min(math.pi / max(dt, 1e-9), 5000.0)
        wn_min = min(max(1e-6, 0.2 / max(t_span, 1e-6)), wn_max * 0.05)

        u_span = float(np.max(u_tr) - np.min(u_tr)) or float(np.max(np.abs(u_tr))) or 1.0
        y_span = float(np.max(y_tr) - np.min(y_tr))
        k_init = max(0.05, y_span / u_span * 0.7)
        y0_init = float(np.mean(y_tr) - k_init * np.mean(u_tr))
        z0_init = float(y_tr[0] - y0_init)

        lb = np.array([-1e6, wn_min, 0.02, -1e6, -1e6], dtype=float)
        ub = np.array([1e6, wn_max, 8.0, 1e6, 1e6], dtype=float)

        # Sweep causal integer transport lags d = 0..max_delay (covers typical industrial dead-times)
        max_delay = min(8, max(2, split_idx // 40))
        wn_seed = max(wn_min * 2.0, min(wn_max * 0.4, 8.0 / max(t_span * 0.1, dt * 4.0)))

        best_tuple: tuple[float, int, Any] | None = None
        for d_samp in range(0, max_delay + 1):
            for zeta_s in (0.4, 1.1):
                x0_cand = clip_initial_guess(
                    np.array([k_init, wn_seed, zeta_s, y0_init, z0_init], dtype=float), lb, ub
                )
                cand = least_squares(
                    lambda th, ds=d_samp: simulate_sopdt(
                        t_tr, u_tr, float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]),
                        delay_samples=ds, is_uniform=dataset.is_uniform, dt_median_s=dt,
                    )
                    - y_tr,
                    x0=x0_cand,
                    bounds=(lb, ub),
                    method="trf",
                    ftol=1e-8,
                    xtol=1e-8,
                    max_nfev=120,
                )
                if best_tuple is None or cand.cost < best_tuple[0]:
                    best_tuple = (cand.cost, d_samp, cand)

        assert best_tuple is not None
        _, best_delay, best_cand = best_tuple
        res = least_squares(
            lambda th: simulate_sopdt(
                t_tr, u_tr, float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4]),
                delay_samples=best_delay, is_uniform=dataset.is_uniform, dt_median_s=dt,
            )
            - y_tr,
            x0=clip_initial_guess(best_cand.x, lb, ub),
            bounds=(lb, ub),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
        )

        K_hat, wn_hat, zeta_hat, y0_hat, z0_hat = (float(v) for v in res.x)
        td_hat = best_delay * dt
        ci95 = compute_jacobian_ci95(res.jac, res.fun, already_noise_normalized=False)
        saturated = detect_bound_saturation(res.x, lb, ub, ["K", "omega_n", "zeta", "y_0", "z_0"])
        if best_delay >= max_delay:
            saturated.append("T_d")

        # Effective parameter count: 5 continuous + 1 discrete dead-time lag -> 6 (fair BIC penalty!)
        n_params = 6
        y_pred_all = simulate_sopdt(
            t, u, K_hat, wn_hat, zeta_hat, y0_hat, z0_hat,
            delay_samples=best_delay, is_uniform=dataset.is_uniform, dt_median_s=dt,
        )
        train_metrics = compute_fit_metrics(y[:split_idx], y_pred_all[:split_idx], n_params=n_params)
        val_metrics = compute_fit_metrics(y[split_idx:], y_pred_all[split_idx:], n_params=n_params)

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

        td_grid_half = 0.5 * dt
        params = [
            mk_param("Static DC gain", "K", K_hat, float(ci95[0]), infer_ratio_unit(y_col, u_col)),
            mk_param("Natural angular frequency", "omega_n", wn_hat, float(ci95[1]), "rad/s"),
            mk_param("Damping ratio", "zeta", zeta_hat, float(ci95[2]), "-"),
            IdentifiedParameter(
                name="Transport dead-time",
                symbol="T_d",
                value=float(f"{td_hat:.5g}"),
                ci95_halfwidth=float(f"{td_grid_half:.4g}"),
                rel_ci95_pct=None,
                ci_note="±0.5 Δt grid",
                unit="s",
            ),
            mk_param("Baseline offset", "y_0", y0_hat, float(ci95[3]), infer_output_unit(y_col)),
            mk_param("Initial state offset", "z_0", z0_hat, float(ci95[4]), infer_output_unit(y_col)),
        ]

        if zeta_hat < 1.0:
            re_p = -zeta_hat * wn_hat
            im_p = wn_hat * math.sqrt(1.0 - zeta_hat**2)
            poles = [(float(re_p), float(im_p)), (float(re_p), float(-im_p))]
            regime = "underdamped"
        else:
            rad_z = math.sqrt(max(zeta_hat**2 - 1.0, 0.0))
            slow_p = -wn_hat / (zeta_hat + rad_z)
            fast_p = -wn_hat * (zeta_hat + rad_z)
            poles = [(float(slow_p), 0.0), (float(fast_p), 0.0)]
            regime = "critically damped" if zeta_hat <= 1.02 else "overdamped"

        return FitOutcome(
            model_type=self.model_type,
            display_name=self.display_name,
            parameters=params,
            derived_properties={
                "natural_frequency_Hz": round(wn_hat / (2.0 * math.pi), 4),
                "damping_regime": regime,
                "dead_time_s": round(td_hat, 4),
                "dead_time_samples": best_delay,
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
            dt_median_s=dt,
            export_payload={
                "kind": "sopdt",
                "K": K_hat,
                "wn": wn_hat,
                "zeta": zeta_hat,
                "Td": td_hat,
                "y0": y0_hat,
                "z0": z0_hat,
                "input_col": u_col,
                "output_col": y_col,
            },
        )
