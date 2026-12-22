"""Deterministic Multi-Channel Residual Whiteness (ACF + Ljung-Box), Stability, CI95, and Datasheet Drift Audit."""

from __future__ import annotations

import math

from sysid_studio.core.formatting import format_unit_unicode, parse_channel_meta, symbol_unicode
from sysid_studio.core.types import AuditCheck, AuditStatus
from sysid_studio.models.base import FitOutcome


def run_identification_audit(
    outcome: FitOutcome,
    drift_warn_pct: float = 8.0,
    drift_fail_pct: float = 20.0,
) -> tuple[AuditStatus, list[AuditCheck]]:
    """Run deterministic engineering verification checks across ALL output channels."""
    checks: list[AuditCheck] = []

    val_channels = outcome.channel_val_metrics or {"primary": outcome.val_metrics}
    train_channels = outcome.channel_train_metrics or {
        k: outcome.train_metrics for k in val_channels
    }

    # AUD-01: Hold-out Validation FIT% (worst channel across multi-output models)
    worst_fit_ch = min(val_channels, key=lambda k: val_channels[k].nrmse_fit_pct)
    min_val_fit = val_channels[worst_fit_ch].nrmse_fit_pct
    worst_fit_name, _ = parse_channel_meta(worst_fit_ch)
    if min_val_fit >= 85.0:
        s1 = AuditStatus.PASS
        n1 = "Strong hold-out generalization on unseen excitation across all channels."
    elif min_val_fit >= 70.0:
        s1 = AuditStatus.WARN
        n1 = "Moderate hold-out fit; inspect excitation richness or model order."
    else:
        s1 = AuditStatus.FAIL
        n1 = "Poor hold-out fit (< 70%); model structure or data quality insufficient."
    checks.append(
        AuditCheck(
            check_id="AUD-01",
            name="Hold-Out Validation FIT%",
            criterion=">= 85% PASS | 70-85% WARN | < 70% FAIL",
            observed=f"{min_val_fit:.2f}% ({worst_fit_name})",
            status=s1,
            notes=n1,
        )
    )

    # AUD-02: Generalization / Overfit Gap (Train FIT% - Val FIT%, worst channel!)
    gaps = {
        ch: train_channels[ch].nrmse_fit_pct - val_channels[ch].nrmse_fit_pct
        for ch in val_channels
        if ch in train_channels
    }
    worst_gap_ch = max(gaps, key=lambda k: gaps[k])
    gap = gaps[worst_gap_ch]
    worst_gap_name, _ = parse_channel_meta(worst_gap_ch)
    tr_f = train_channels[worst_gap_ch].nrmse_fit_pct
    va_f = val_channels[worst_gap_ch].nrmse_fit_pct
    if gap <= 5.0:
        s2 = AuditStatus.PASS
        n2 = "No overfitting detected between training and hold-out windows across all channels."
    elif gap <= 12.0:
        s2 = AuditStatus.WARN
        n2 = f"Noticeable accuracy drop on {worst_gap_name}; check non-stationarity or excitation."
    else:
        s2 = AuditStatus.FAIL
        n2 = f"Severe generalization gap (> 12 pp FIT drop on {worst_gap_name}); model overfits training segment."
    ch_tag = f", {worst_gap_name}" if len(val_channels) > 1 else ""
    checks.append(
        AuditCheck(
            check_id="AUD-02",
            name="Train/Val Overfit Gap",
            criterion="<= 5.0 pp PASS | <= 12.0 pp WARN | > 12.0 pp FAIL",
            observed=f"{gap:+.2f} pp (Tr {tr_f:.1f}% vs. Val {va_f:.1f}%{ch_tag})",
            status=s2,
            notes=n2,
        )
    )

    # AUD-03: Residual Zero-Mean / Unbiasedness (|mean(r)| / std(r), worst channel!)
    bias_ratios = {
        ch: abs(m.residual_mean) / max(m.residual_std, 1e-12) for ch, m in val_channels.items()
    }
    worst_bias_ch = max(bias_ratios, key=lambda k: bias_ratios[k])
    bias_ratio = bias_ratios[worst_bias_ch]
    worst_bias_mean = val_channels[worst_bias_ch].residual_mean
    worst_bias_name, _ = parse_channel_meta(worst_bias_ch)
    if bias_ratio <= 0.25:
        s3 = AuditStatus.PASS
        n3 = "Validation residuals are centered near zero across all channels (no DC offset bias)."
    elif bias_ratio <= 0.50:
        s3 = AuditStatus.WARN
        n3 = f"Slight systematic bias in {worst_bias_name} residuals; verify steady-state gain or sensor drift."
    else:
        s3 = AuditStatus.FAIL
        n3 = f"Strong DC residual bias (> 0.5 σ on {worst_bias_name}); unmodeled offset or load disturbance."
    b_tag = f", {worst_bias_name}" if len(val_channels) > 1 else ""
    checks.append(
        AuditCheck(
            check_id="AUD-03",
            name="Residual Unbiasedness",
            criterion="|mean(r)|/σ <= 0.25 PASS | <= 0.50 WARN",
            observed=f"{bias_ratio:.3f} (mean = {worst_bias_mean:+.3g}{b_tag})",
            status=s3,
            notes=n3,
        )
    )

    # AUD-04: Residual Whiteness — enforces BOTH Lag-1 ACF AND Ljung-Box p-value across ALL channels!
    # Catches both undermodeled slow dynamics (high |r1|) AND periodic disturbances / hum (low LB p)!
    worst_acf_ch = max(val_channels, key=lambda k: abs(val_channels[k].lag1_autocorr))
    max_abs_acf1 = abs(val_channels[worst_acf_ch].lag1_autocorr)
    worst_lb_ch = min(val_channels, key=lambda k: val_channels[k].ljung_box_p)
    min_lb_p = val_channels[worst_lb_ch].ljung_box_p
    worst_w_name, _ = parse_channel_meta(worst_lb_ch)

    p_fmt = "< 1e-5" if min_lb_p < 1e-5 else f"= {min_lb_p:.3g}"
    if max_abs_acf1 > 0.45 or min_lb_p < 0.001:
        s4 = AuditStatus.FAIL
        if max_abs_acf1 > 0.45:
            n4 = f"Strongly correlated residuals (|r₁| = {max_abs_acf1:.2f}, LB p {p_fmt}): unmodeled dynamics!"
        else:
            n4 = (
                f"Ljung-Box whiteness test rejected on {worst_w_name} (p {p_fmt} < 0.001 despite |r₁| = {max_abs_acf1:.2f}): "
                "higher-lag periodic disturbance, hum, or colored noise detected."
            )
    elif max_abs_acf1 > 0.25 or min_lb_p < 0.05:
        s4 = AuditStatus.WARN
        n4 = f"Mild residual correlation on {worst_w_name} (|r₁| = {max_abs_acf1:.2f}, LB p {p_fmt}); inspect noise color."
    else:
        s4 = AuditStatus.PASS
        n4 = "Residuals pass both Lag-1 ACF and Ljung-Box whiteness tests across all channels."

    checks.append(
        AuditCheck(
            check_id="AUD-04",
            name="Residual Whiteness (ACF & Ljung-Box)",
            criterion="|r₁| <= 0.25 & LB p >= 0.05 PASS | FAIL if |r₁| > 0.45 or p < 0.001",
            observed=f"|r₁| = {max_abs_acf1:.3f}, min LB p {p_fmt}",
            status=s4,
            notes=n4,
        )
    )

    # AUD-05: Dynamic Stability, Optimizer Bound Saturation & Nyquist Pole Resolvability
    max_real_pole = max((re for re, _ in outcome.poles_real_imag), default=-1.0)
    max_abs_pole = max((math.hypot(re, im) for re, im in outcome.poles_real_imag), default=0.0)
    nyquist_rad_s = math.pi / max(outcome.dt_median_s, 1e-9)
    saturated = list(outcome.bound_saturated_params)

    if max_real_pole >= 0.0:
        s5 = AuditStatus.FAIL
        obs5 = f"max Re(s) = {max_real_pole:.4g} rad/s"
        n5 = "Unstable or marginally stable pole detected (Re(s) >= 0)."
    elif len(saturated) >= 2:
        s5 = AuditStatus.FAIL
        sat_syms = ", ".join(symbol_unicode(p) for p in saturated)
        obs5 = f"Bounds hit: {sat_syms}"
        n5 = f"Multiple parameters ({sat_syms}) pinned at optimizer box-bounds; excitation or model order invalid."
    elif len(saturated) == 1:
        s5 = AuditStatus.WARN
        sat_sym = symbol_unicode(saturated[0])
        obs5 = f"max Re(s) = {max_real_pole:.4g}, bound: {sat_sym}"
        n5 = f"Parameter {sat_sym} hit optimizer bound; verify physical bounds or excitation richness."
    elif max_abs_pole > nyquist_rad_s:
        s5 = AuditStatus.WARN
        obs5 = f"|s|_max = {max_abs_pole:.4g} > ω_Nyq = {nyquist_rad_s:.4g}"
        n5 = "Fastest identified pole exceeds Nyquist frequency π/Δt; faster sampling recommended."
    else:
        s5 = AuditStatus.PASS
        obs5 = f"max Re(s) = {max_real_pole:.4g} rad/s (0 bounds hit)"
        n5 = "All poles strictly stable, interior to optimizer bounds, and below Nyquist frequency."

    checks.append(
        AuditCheck(
            check_id="AUD-05",
            name="Stability, Bounds & Nyquist Check",
            criterion="Re(s) < 0, no bound saturation, |s| <= π/Δt",
            observed=obs5,
            status=s5,
            notes=n5,
        )
    )

    # AUD-06: Parameter Identifiability / 95% Confidence Interval Width
    # Excludes zero-crossing baseline offsets (y_0, z_0) and discrete grid-resolution delays (e.g. T_d ±0.5 Δt).
    # Unidentifiable (rank-deficient / nullspace) continuous parameters ALWAYS FAIL AUD-06!
    dyn_params = [
        p
        for p in outcome.parameters
        if p.symbol not in ("y_0", "z_0") and not (p.ci_note and "grid" in p.ci_note)
    ]
    if not dyn_params:
        dyn_params = list(outcome.parameters)

    unidentifiable = [p for p in dyn_params if p.rel_ci95_pct is None]
    if unidentifiable:
        u_syms = ", ".join(symbol_unicode(p.symbol) for p in unidentifiable)
        s6 = AuditStatus.FAIL
        obs6 = f"unidentifiable ({u_syms})"
        n6 = (
            f"Rank-deficient Jacobian on {u_syms} (zero sensitivity or collinear columns); "
            "parameters cannot be uniquely identified from this excitation."
        )
    else:
        worst_p = max(dyn_params, key=lambda p: p.rel_ci95_pct or 0.0)
        worst_rel = worst_p.rel_ci95_pct or 0.0
        worst_sym = symbol_unicode(worst_p.symbol)
        obs6 = f"max ±{worst_rel:.2f}% ({worst_sym})"
        if worst_rel <= 12.0:
            s6 = AuditStatus.PASS
            n6 = "All dynamic parameters are tightly identifiable within 95% confidence bounds."
        elif worst_rel <= 30.0:
            s6 = AuditStatus.WARN
            n6 = f"Parameter {worst_sym} has moderate 95% CI; richer excitation or finer Δt recommended."
        else:
            s6 = AuditStatus.FAIL
            n6 = f"Parameter {worst_sym} poorly identifiable (> 30% relative CI95)."
    checks.append(
        AuditCheck(
            check_id="AUD-06",
            name="Parameter Identifiability (95% CI)",
            criterion="max rel. CI95 <= 12% PASS | <= 30% WARN | rank-deficient FAIL",
            observed=obs6,
            status=s6,
            notes=n6,
        )
    )

    # AUD-07: Optional Phase-1 Datasheet Cross-Audit (Physical Parameter Drift Check)
    drifted = [p for p in outcome.parameters if p.drift_pct is not None]
    if drifted:
        worst_d = max(drifted, key=lambda p: abs(p.drift_pct or 0.0))
        abs_drift = abs(worst_d.drift_pct or 0.0)
        d_sym = symbol_unicode(worst_d.symbol)
        d_unit = format_unit_unicode(worst_d.unit)
        if abs_drift <= drift_warn_pct:
            s7 = AuditStatus.PASS
            n7 = "Identified plant parameters match Phase-1 datasheet spec within nominal tolerance."
        elif abs_drift <= drift_fail_pct:
            s7 = AuditStatus.WARN
            n7 = (
                f"{worst_d.name} ({d_sym}) drifted {worst_d.drift_pct:+.2f}% vs. datasheet "
                f"(e.g. winding heating / manufacturing tolerance)."
            )
        else:
            s7 = AuditStatus.FAIL
            n7 = (
                f"Severe parameter deviation on {d_sym} ({worst_d.drift_pct:+.2f}% vs. datasheet): "
                f"suspect hardware fault, wrong motor variant, or sensor calibration error."
            )
        checks.append(
            AuditCheck(
                check_id="AUD-07",
                name="Phase-1 Datasheet Drift Check",
                criterion=f"|drift| <= {drift_warn_pct:.0f}% PASS | <= {drift_fail_pct:.0f}% WARN",
                observed=f"{d_sym}: {worst_d.drift_pct:+.2f}% (ID {worst_d.value:g} vs. DS {worst_d.datasheet_value:g} {d_unit})",
                status=s7,
                notes=n7,
            )
        )

    if any(c.status == AuditStatus.FAIL for c in checks):
        overall = AuditStatus.FAIL
    elif any(c.status == AuditStatus.WARN for c in checks):
        overall = AuditStatus.WARN
    else:
        overall = AuditStatus.PASS

    return overall, checks
