"""Coupled 2-Output Permanent-Magnet DC Motor State-Space Identification (Phase-1 Cross-Audit Ready)."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pint
from scipy.optimize import least_squares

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

_UREG = pint.UnitRegistry()

# Case-sensitive datasheet unit mapping (never `.lower()` before lookup: MOhm != mOhm, Nm != nm!)
_PINT_UNIT_MAP: dict[str, str] = {
    "Ohm": "ohm",
    "ohm": "ohm",
    "mOhm": "milliohm",
    "mohm": "milliohm",
    "kOhm": "kiloohm",
    "kohm": "kiloohm",
    "MOhm": "megaohm",
    "Mohm": "megaohm",
    "H": "henry",
    "mH": "millihenry",
    "uH": "microhenry",
    "nH": "nanohenry",
    "Nm/A": "newton * meter / ampere",
    "N*m/A": "newton * meter / ampere",
    "mNm/A": "millinewton * meter / ampere",
    "mN*m/A": "millinewton * meter / ampere",
    "g*cm^2": "gram * centimeter**2",
    "gcm^2": "gram * centimeter**2",
    "g*cm2": "gram * centimeter**2",
    "gcm2": "gram * centimeter**2",
    "kg*m^2": "kilogram * meter**2",
    "kgm^2": "kilogram * meter**2",
}


def _pint_to_si(value: float, raw_unit: str, target_si: str) -> float:
    """Convert a datasheet (value, unit) strictly to SI via Pint while preserving SI prefix case."""
    u = (
        raw_unit.strip()
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("²", "^2")
        .replace("Ω", "Ohm")
        .replace("Ω", "Ohm")
        .replace("µ", "u")
        .replace("μ", "u")
    )
    u = re.sub(r"\s+", "", u)
    expr = _PINT_UNIT_MAP.get(u, re.sub(r"Ohm\b", "ohm", u).replace("^", "**"))
    return float(_UREG.Quantity(value, expr).to(target_si).magnitude)


def simulate_dc_motor_states(
    time_s: np.ndarray,
    u_v: np.ndarray,
    load_nm: np.ndarray,
    R: float,
    L: float,
    k_t: float,
    J: float,
    b: float,
    x0: np.ndarray | None = None,
    is_uniform: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ZOH propagation of coupled DC motor ODE (enforcing SI energy conservation k_e == k_t)."""
    A = np.array([[-R / L, -k_t / L], [k_t / J, -b / J]], dtype=float)
    B = np.array([[1.0 / L, 0.0], [0.0, -1.0 / J]], dtype=float)
    u_mat = np.column_stack([u_v, load_nm])
    init = np.array([0.0, 0.0], dtype=float) if x0 is None else x0
    X = propagate_lti_zoh(A=A, B=B, time_s=time_s, u_matrix=u_mat, x0=init, is_uniform=is_uniform)
    return X[:, 0], X[:, 1]


def _parse_phase1_dc_motor_spec(spec: dict[str, Any] | None) -> dict[str, float]:
    """Extract strictly positive SI datasheet baselines (R, L, k_t, J) from Phase-1 JSONs."""
    if not spec:
        return {}
    if not isinstance(spec, dict):
        raise ValueError("Phase-1 datasheet spec JSON must be a JSON object.")
    refs: dict[str, float] = {}

    def _validate_pos(key: str, raw: float) -> float:
        if not math.isfinite(raw) or raw <= 0.0:
            raise ValueError(f"Phase-1 datasheet parameter '{key}' must be finite and strictly positive, got {raw}.")
        return raw

    # Format A: Phase-1 `audit_report.json` (already Pint-normalized SI parameters!)
    if isinstance(spec.get("parameters"), list):
        key_map = {
            "terminal_resistance": "R",
            "terminal_inductance": "L",
            "torque_constant": "k_t",
            "rotor_inertia": "J",
        }
        for item in spec["parameters"]:
            if isinstance(item, dict) and item.get("key") in key_map:
                si_val = item.get("si_value")
                if si_val is None or isinstance(si_val, bool):
                    raise ValueError(f"Missing or invalid 'si_value' for '{item.get('key')}' in Phase-1 spec.")
                refs[key_map[item["key"]]] = _validate_pos(key_map[item["key"]], float(si_val))
        if refs:
            return refs

    # Format B: Phase-1 `extracted_spec.json` (raw {value, unit} -> convert via case-sensitive Pint)
    field_targets = [
        ("terminal_resistance", "R", "ohm"),
        ("terminal_inductance", "L", "henry"),
        ("torque_constant", "k_t", "newton * meter / ampere"),
        ("rotor_inertia", "J", "kilogram * meter**2"),
    ]
    for json_key, ref_key, target_unit in field_targets:
        item = spec.get(json_key)
        if item is None:
            continue
        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid Phase-1 spec entry for '{json_key}': expected object {{'value': ..., 'unit': ...}}, got {type(item).__name__}."
            )
        raw_v = item.get("value")
        raw_u = item.get("unit")
        if raw_v is None or isinstance(raw_v, bool) or not isinstance(raw_u, str) or not raw_u.strip():
            raise ValueError(f"Invalid Phase-1 spec entry for '{json_key}': expected numeric 'value' and non-empty 'unit'.")
        si_v = _pint_to_si(float(raw_v), raw_u, target_unit)
        refs[ref_key] = _validate_pos(ref_key, si_v)

    return refs


def _estimate_initial_state(
    u_tr: np.ndarray, load_tr: np.ndarray, i_tr: np.ndarray, w_tr: np.ndarray
) -> np.ndarray:
    """Estimate clean initial state [i0, omega0] without locking onto a single noisy sample at k=0."""
    # Detect leading quiescent window where input voltage & load are zero
    quiescent = (np.abs(u_tr) < 1e-6) & (np.abs(load_tr) < 1e-6)
    k_quiet = 0
    for flag in quiescent:
        if flag:
            k_quiet += 1
        else:
            break

    i_span = max(float(np.max(np.abs(i_tr))), 1e-3)
    w_span = max(float(np.max(np.abs(w_tr))), 1.0)

    if k_quiet >= 2:
        i_med = float(np.median(i_tr[:k_quiet]))
        w_med = float(np.median(w_tr[:k_quiet]))
        # If leading quiet window is consistent with physical rest (within 2% full-scale noise), snap to exact rest
        if abs(i_med) < 0.02 * i_span and abs(w_med) < 0.02 * w_span:
            return np.array([0.0, 0.0], dtype=float)
        return np.array([i_med, w_med], dtype=float)

    # Otherwise use robust 3-sample median rather than raw single sample y[0]
    k_win = min(3, len(i_tr))
    return np.array([float(np.median(i_tr[:k_win])), float(np.median(w_tr[:k_win]))], dtype=float)


class DcMotorIdModel:
    """Joint 2-channel state-space identifier for Permanent-Magnet DC Motors (u, M_L -> i, omega)."""

    model_type: str = "dc_motor"
    display_name: str = "Permanent-Magnet DC Motor (Coupled 2-State)"
    description: str = (
        "Jointly identifies R, L, k_t (=k_e), J, b from noisy current & speed bench measurements; "
        "supports Phase-1 datasheet drift auditing (--compare-spec)."
    )
    is_siso: bool = False

    def fit(
        self,
        dataset: TimeSeriesDataset,
        train_fraction: float = 0.7,
        input_col: str | None = None,
        output_col: str | None = None,
        datasheet_spec: dict[str, Any] | None = None,
        split_idx: int | None = None,
    ) -> FitOutcome:
        u_col = resolve_column(dataset.columns, input_col, ("voltage_V", "u_V", "u", "voltage"), "Voltage input")
        i_col = resolve_column(dataset.columns, None, ("current_A", "i_A", "current", "i"), "Current output")

        # Honor explicit --output-col BEFORE auto-detecting omega_rad_s
        if output_col is not None:
            w_col = resolve_column(dataset.columns, output_col, (), "Speed output")
            if "rad" in w_col.lower() or "omega" in w_col.lower():
                omega_all = dataset.columns[w_col].copy()
                speed_is_rpm = False
            else:
                omega_all = dataset.columns[w_col] * (2.0 * math.pi / 60.0)
                speed_is_rpm = True
        elif "omega_rad_s" in dataset.columns:
            w_col = "omega_rad_s"
            omega_all = dataset.columns[w_col].copy()
            speed_is_rpm = False
        else:
            w_col = resolve_column(dataset.columns, None, ("speed_rpm", "n_rpm", "speed"), "Speed output")
            omega_all = dataset.columns[w_col] * (2.0 * math.pi / 60.0)
            speed_is_rpm = True

        if "load_torque_Nm" in dataset.columns:
            load_all = dataset.columns["load_torque_Nm"].copy()
        elif "load_torque_mNm" in dataset.columns:
            load_all = dataset.columns["load_torque_mNm"] * 1e-3
        else:
            load_all = np.zeros_like(dataset.time_s)

        t = dataset.time_s
        u_all = dataset.columns[u_col]
        i_all = dataset.columns[i_col]

        if split_idx is None:
            split_idx = compute_train_val_split(len(t), train_fraction, min_train=10, min_val=5, model_name="dc_motor")
        elif not (10 <= split_idx <= len(t) - 5):
            raise ValueError(f"split_idx={split_idx} out of valid range for dc_motor (N={len(t)}).")
        t_tr, u_tr, load_tr = t[:split_idx], u_all[:split_idx], load_all[:split_idx]
        i_tr, w_tr = i_all[:split_idx], omega_all[:split_idx]

        # Scale channels by empirical std for balanced initial optimization
        scale_i = max(float(np.std(i_tr)), 1e-3)
        scale_w = max(float(np.std(w_tr)), 1.0)
        x0_init = _estimate_initial_state(u_tr, load_tr, i_tr, w_tr)

        # Physics-informed initial guess (uses datasheet refs if supplied, otherwise estimates from data)
        refs = _parse_phase1_dc_motor_spec(datasheet_spec)
        u_max = float(np.max(np.abs(u_tr))) or 24.0
        w_max = max(float(np.max(np.abs(w_tr))), 10.0)
        i_max = max(float(np.max(np.abs(i_tr))), 0.1)

        R_0 = refs.get("R", max(0.2, u_max / max(i_max * 1.15, 0.2)))
        L_0 = refs.get("L", R_0 * max(dataset.dt_median_s * 1.5, 1e-4))
        kt_0 = refs.get("k_t", max(0.005, (u_max * 0.92) / w_max))
        J_0 = refs.get("J", max(1e-7, (kt_0**2 / max(R_0, 0.1)) * 0.006))
        b_0 = max(1e-7, (kt_0 * float(np.percentile(np.abs(i_tr), 15))) / w_max)

        # Optimize in log-space for strictly positive multi-scale parameters (R ~ 3, L ~ 1e-3, J ~ 1e-5, b ~ 1e-6)
        lb_lin = np.array([1e-3, 1e-6, 1e-4, 1e-9, 1e-9], dtype=float)
        ub_lin = np.array([1e3, 1.0, 10.0, 1.0, 1e-1], dtype=float)
        lb = np.log(lb_lin)
        ub = np.log(ub_lin)
        log_x0 = clip_initial_guess(np.log(np.array([R_0, L_0, kt_0, J_0, b_0], dtype=float)), lb, ub)

        def weighted_res_log(log_theta: np.ndarray, si: float, sw: float) -> np.ndarray:
            R_v, L_v, kt_v, J_v, b_v = (float(v) for v in np.exp(log_theta))
            i_p, w_p = simulate_dc_motor_states(
                t_tr, u_tr, load_tr, R_v, L_v, kt_v, J_v, b_v, x0=x0_init, is_uniform=dataset.is_uniform
            )
            return np.concatenate([(i_p - i_tr) / si, (w_p - w_tr) / sw])

        # Pass 1: Fit with empirical std weighting
        res1 = least_squares(
            lambda lt: weighted_res_log(lt, scale_i, scale_w),
            x0=log_x0,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
        )

        # Estimate per-channel noise sigma for Feasible Generalized Least Squares (FGLS)
        R_1, L_1, kt_1, J_1, b_1 = (float(v) for v in np.exp(res1.x))
        i_p1, w_p1 = simulate_dc_motor_states(
            t_tr, u_tr, load_tr, R_1, L_1, kt_1, J_1, b_1, x0=x0_init, is_uniform=dataset.is_uniform
        )
        sig_i = max(float(np.std(i_tr - i_p1, ddof=1)), 1e-6)
        sig_w = max(float(np.std(w_tr - w_p1, ddof=1)), 1e-4)

        # Pass 2: Scale-invariant FGLS refinement in log-space (handles micro-motors down to J~1e-9, b~1e-9),
        # then exact chain-rule Jacobian transformation d r / d theta = (d r / d ln(theta)) / theta for linear CIs.
        res2_log = least_squares(
            lambda lt: weighted_res_log(lt, sig_i, sig_w),
            x0=clip_initial_guess(res1.x, lb, ub),
            bounds=(lb, ub),
            method="trf",
            ftol=1e-11,
            xtol=1e-11,
        )

        theta_hat = np.exp(res2_log.x)
        R_hat, L_hat, kt_hat, J_hat, b_hat = (float(v) for v in theta_hat)
        jac_linear = res2_log.jac / theta_hat[None, :]
        ci95 = compute_jacobian_ci95(jac_linear, res2_log.fun, already_noise_normalized=False)
        saturated = detect_bound_saturation(theta_hat, lb_lin, ub_lin, ["R", "L", "k_t", "J", "b"])

        # Simulate across complete Train + Hold-Out Validation trajectory
        i_pred_all, w_pred_all = simulate_dc_motor_states(
            t, u_all, load_all, R_hat, L_hat, kt_hat, J_hat, b_hat, x0=x0_init, is_uniform=dataset.is_uniform
        )

        rpm_factor = (60.0 / (2.0 * math.pi)) if speed_is_rpm else 1.0
        w_unit = "rpm" if speed_is_rpm else "rad/s"
        y_w_true = omega_all * rpm_factor
        y_w_pred = w_pred_all * rpm_factor

        m_tr_w = compute_fit_metrics(y_w_true[:split_idx], y_w_pred[:split_idx], n_params=5)
        m_tr_i = compute_fit_metrics(i_all[:split_idx], i_pred_all[:split_idx], n_params=5)
        m_val_w = compute_fit_metrics(y_w_true[split_idx:], y_w_pred[split_idx:], n_params=5)
        m_val_i = compute_fit_metrics(i_all[split_idx:], i_pred_all[split_idx:], n_params=5)

        def mk_param(
            name: str, sym: str, val: float, ci: float, unit: str, scale: float = 1.0, ref_key: str | None = None
        ) -> IdentifiedParameter:
            disp_v = val * scale
            ds_val = None
            drift = None
            if ref_key and ref_key in refs:
                ds_val = float(f"{refs[ref_key] * scale:.6g}")
                drift = round(((val - refs[ref_key]) / max(abs(refs[ref_key]), 1e-12)) * 100.0, 2)
            if not math.isfinite(ci):
                return IdentifiedParameter(
                    name=name,
                    symbol=sym,
                    value=float(f"{disp_v:.6g}"),
                    ci95_halfwidth=None,
                    rel_ci95_pct=None,
                    ci_note="unidentifiable",
                    unit=unit,
                    datasheet_value=ds_val,
                    drift_pct=drift,
                )
            disp_ci = ci * scale
            rel_ci = (disp_ci / max(abs(disp_v), 1e-12)) * 100.0
            return IdentifiedParameter(
                name=name,
                symbol=sym,
                value=float(f"{disp_v:.6g}"),
                ci95_halfwidth=float(f"{disp_ci:.4g}"),
                rel_ci95_pct=round(rel_ci, 2),
                unit=unit,
                datasheet_value=ds_val,
                drift_pct=drift,
            )

        params = [
            mk_param("Terminal resistance", "R", R_hat, float(ci95[0]), "Ohm", scale=1.0, ref_key="R"),
            mk_param("Terminal inductance", "L", L_hat, float(ci95[1]), "mH", scale=1e3, ref_key="L"),
            mk_param("Torque / back-EMF constant", "k_t", kt_hat, float(ci95[2]), "mNm/A", scale=1e3, ref_key="k_t"),
            mk_param("Rotor inertia", "J", J_hat, float(ci95[3]), "g*cm^2", scale=1e7, ref_key="J"),
            mk_param("Viscous friction", "b", b_hat, float(ci95[4]), "N*m*s/rad", scale=1.0, ref_key=None),
        ]

        A_hat = np.array([[-R_hat / L_hat, -kt_hat / L_hat], [kt_hat / J_hat, -b_hat / J_hat]], dtype=float)
        eigvals = np.linalg.eigvals(A_hat)
        poles = [(float(ev.real), float(ev.imag)) for ev in eigvals]

        tau_e_ms = (L_hat / R_hat) * 1e3
        tau_m_ms = ((R_hat * J_hat) / (kt_hat**2)) * 1e3

        return FitOutcome(
            model_type=self.model_type,
            display_name=self.display_name,
            parameters=params,
            derived_properties={
                "electrical_time_constant_ms": round(tau_e_ms, 4),
                "mechanical_time_constant_ms": round(tau_m_ms, 3),
                "val_fit_speed_pct": m_val_w.nrmse_fit_pct,
                "val_fit_current_pct": m_val_i.nrmse_fit_pct,
            },
            poles_real_imag=poles,
            train_metrics=m_tr_w,
            val_metrics=m_val_w,
            channel_train_metrics={w_col: m_tr_w, i_col: m_tr_i},
            channel_val_metrics={w_col: m_val_w, i_col: m_val_i},
            time_s=t,
            split_index=split_idx,
            channels={
                w_col: (y_w_true, y_w_pred, w_unit),
                i_col: (i_all, i_pred_all, "A"),
            },
            val_residuals_primary=y_w_true[split_idx:] - y_w_pred[split_idx:],
            bound_saturated_params=saturated,
            dt_median_s=dataset.dt_median_s,
            export_payload={
                "kind": "dc_motor",
                "R": R_hat,
                "L": L_hat,
                "k_t": kt_hat,
                "J": J_hat,
                "b": b_hat,
            },
        )
