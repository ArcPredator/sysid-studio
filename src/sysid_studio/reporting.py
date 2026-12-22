"""Reproducible 2-page Typst engineering PDF report generator for System Identification audits."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from sysid_studio import __version__
from sysid_studio.core.formatting import format_unit_typst, parse_channel_meta, symbol_typst
from sysid_studio.core.types import AuditStatus, IdentificationReport


def _typst_escape(text: str) -> str:
    """Escape prose strings for safe interpolation into Typst markup (including `/` comments and newlines)."""
    s = re.sub(r"[\r\n]+", " ", str(text))
    for ch in ("\\", "#", "$", "@", "[", "]", "<", ">", "*", "_", "`", "/"):
        s = s.replace(ch, f"\\{ch}")
    return s


def _fmt_num_typst(val: float, digits: int = 4) -> str:
    """Format floating-point numbers cleanly with true Typst × 10^k exponents (never raw 'e-06')."""
    if val == 0.0:
        return "0"
    abs_v = abs(val)
    if abs_v < 1e-3 or abs_v >= 1e5:
        mant, exp_str = f"{val:.{max(digits - 1, 1)}e}".split("e")
        exp_i = int(exp_str)
        exp_disp = f"−{abs(exp_i)}" if exp_i < 0 else str(exp_i)
        mant_clean = f"{float(mant):.{digits}g}"
        return f"{mant_clean} × 10#super[{exp_disp}]"
    return f"{val:.{digits + 1}g}"


def _fmt_p_val(p: float) -> str:
    """Format Ljung-Box p-value cleanly without printing literal '0' for underflowed values."""
    if p < 1e-5:
        return r"\< 10#super[−5]"
    return f"{p:.3g}"


def _typst_raw(text: str) -> str:
    """Render an inline monospace Typst `#raw(...)` string without double-escaping underscores."""
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"')
    return f'#raw("{escaped}")'


def _badge_style(status: AuditStatus) -> tuple[str, str, str]:
    if status == AuditStatus.PASS:
        return ("#DCFCE7", "#166534", "PASS")
    if status == AuditStatus.WARN:
        return ("#FEF3C7", "#92400E", "WARN")
    return ("#FEE2E2", "#991B1B", "FAIL")


def _banner_status(status: AuditStatus) -> tuple[str, str, str]:
    if status == AuditStatus.PASS:
        return ("#15803D", "#DCFCE7", "VERIFIED — AUDIT PASS")
    if status == AuditStatus.WARN:
        return ("#B45309", "#FEF3C7", "REVIEW — AUDIT WARNING")
    return ("#B91C1C", "#FEE2E2", "REJECTED — AUDIT FAIL")


def _format_poles_typst(poles: list[tuple[float, float]]) -> str:
    """Format continuous-time poles cleanly with conjugate collapse (−3.97 ± 17.55j)."""
    if not poles:
        return "n/a"
    # Collapse exact complex conjugate pairs into a single compact ± notation
    if (
        len(poles) == 2
        and abs(poles[0][0] - poles[1][0]) < 1e-4
        and abs(poles[0][1] + poles[1][1]) < 1e-4
        and abs(poles[0][1]) > 1e-6
    ):
        re, im = poles[0][0], abs(poles[0][1])
        return f"${re:.4g} plus.minus {im:.4g}j$ rad/s"

    parts: list[str] = []
    for re, im in poles:
        if abs(im) < 1e-6:
            parts.append(f"${re:.4g}$")
        else:
            sign = "+" if im >= 0 else "-"
            parts.append(f"${re:.4g} {sign} {abs(im):.4g}j$")
    return ", ".join(parts) + " rad/s"


def _format_derived_typst(report: IdentificationReport) -> str:
    """Build publication-grade Typst inline summary for derived plant characteristics."""
    items: list[str] = [f"*Poles:* {_format_poles_typst(report.poles_real_imag)}"]
    dp = report.derived_properties

    if report.model_type == "pt1":
        if "cutoff_frequency_Hz" in dp:
            items.append(f"*Cutoff* $f_c$: {dp['cutoff_frequency_Hz']:g} Hz")
        if "settling_time_95pct_s" in dp:
            items.append(f"*Settling* $t_(95%)$: {dp['settling_time_95pct_s']:g} s")
    elif report.model_type == "pt2":
        if "natural_frequency_Hz" in dp:
            items.append(f"*Natural freq.* $f_0$: {dp['natural_frequency_Hz']:g} Hz")
        if "damping_regime" in dp:
            items.append(f"*Regime:* {_typst_escape(str(dp['damping_regime']))}")
        if "analytical_overshoot_pct" in dp:
            items.append(f"*Overshoot* $M_p$: {dp['analytical_overshoot_pct']:g}%")
        if "quality_factor_Q" in dp:
            items.append(f"*Quality* $Q$: {dp['quality_factor_Q']:g}")
    elif report.model_type == "sopdt":
        if "natural_frequency_Hz" in dp:
            items.append(f"*Natural freq.* $f_0$: {dp['natural_frequency_Hz']:g} Hz")
        if "damping_regime" in dp:
            items.append(f"*Regime:* {_typst_escape(str(dp['damping_regime']))}")
        if "dead_time_s" in dp:
            items.append(f"*Dead-time* $T_d$: {dp['dead_time_s']:g} s ({dp.get('dead_time_samples', 0)} samples)")
    elif report.model_type == "dc_motor":
        if "electrical_time_constant_ms" in dp:
            items.append(f"*Electrical* $tau_e$: {dp['electrical_time_constant_ms']:g} ms")
        if "mechanical_time_constant_ms" in dp:
            items.append(f"*Mechanical* $tau_m$: {dp['mechanical_time_constant_ms']:g} ms")
        if "val_fit_speed_pct" in dp and "val_fit_current_pct" in dp:
            items.append(
                f"*Hold-Out FIT (Speed / Current):* {dp['val_fit_speed_pct']:.2f}% / {dp['val_fit_current_pct']:.2f}%"
            )
    else:
        for k, v in dp.items():
            items.append(f"*{_typst_escape(k.replace('_', ' '))}:* {_typst_escape(str(v))}")

    return " #h(6pt) · #h(6pt) ".join(items)


def _format_audit_prose_typst(text: str) -> str:
    """Escape audit prose while upgrading mathematical glyphs into crisp Typst math."""
    s = _typst_escape(text)
    # Upgrade Unicode subscript/Greek notations into crisp Typst math where helpful
    replacements = [
        ("|r₁|", "$|r_1|$"),
        (r"|s|\_max", "$|s|_max$"),
        (r"ω\_Nyq", '$omega_"Nyq"$'),
        ("ωₙ", "$omega_n$"),
        ("kₜ", "$k_t$"),
        ("y₀", "$y_0$"),
        ("z₀", "$z_0$"),
        (r"T\_d", "$T_d$"),
        ("τ", "$tau$"),
        ("ζ", "$zeta$"),
        ("σ", "$sigma$"),
        ("LB p =", "LB $p$ ="),
        (r"LB p \< 1e-5", r"LB $p < 10^(-5)$"),
        (r"p \< 1e-5", r"$p < 10^(-5)$"),
        ("max Re(s)", '$max "Re"(s)$'),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def render_typst_source(report: IdentificationReport, out_dir: Path) -> str:
    """Generate clean, deterministic 2-page Typst markup for an IdentificationReport."""
    b_fg, b_bg, b_label = _banner_status(report.overall_status)
    has_drift = any(p.datasheet_value is not None for p in report.parameters)

    # Parameter rows with true Typst math symbols & superscripted physical units
    param_rows: list[str] = []
    for p in report.parameters:
        sym_cell = symbol_typst(p.symbol)
        unit_cell = format_unit_typst(p.unit)
        val_disp = _fmt_num_typst(p.value, digits=4)
        if p.ci95_halfwidth is None:
            ci_abs_str = "unidentifiable"
            ci_rel_str = "∞"
            ci_combined_str = "unidentifiable"
        elif p.rel_ci95_pct is None:
            note_tag = p.ci_note or "grid step"
            ci_disp = _fmt_num_typst(p.ci95_halfwidth, digits=3)
            ci_abs_str = f"±{ci_disp}"
            ci_rel_str = _typst_escape(note_tag)
            ci_combined_str = f"±{ci_disp} ({_typst_escape(note_tag)})"
        else:
            ci_disp = _fmt_num_typst(p.ci95_halfwidth, digits=3)
            ci_abs_str = f"±{ci_disp}"
            ci_rel_str = f"{p.rel_ci95_pct:.2f}%"
            ci_combined_str = f"±{ci_disp} ({p.rel_ci95_pct:.2f}%)"

        if has_drift:
            ds_str = _fmt_num_typst(p.datasheet_value, digits=4) if p.datasheet_value is not None else "—"
            if p.drift_pct is not None:
                drift_color = "#B91C1C" if abs(p.drift_pct) > 20.0 else "#B45309" if abs(p.drift_pct) > 8.0 else "#166534"
                drift_cell = f'#text(fill: rgb("{drift_color}"), weight: "bold")[{_typst_escape(f"{p.drift_pct:+.2f}%")}]'
            else:
                drift_cell = "—"
            param_rows.append(
                f"    [{_typst_escape(p.name)}], [{sym_cell}], "
                f"[*{val_disp}*], [{ci_combined_str}], "
                f"[{unit_cell}], [{ds_str}], [{drift_cell}],"
            )
        else:
            param_rows.append(
                f"    [{_typst_escape(p.name)}], [{sym_cell}], "
                f"[*{val_disp}*], [{ci_abs_str}], "
                f"[{ci_rel_str}], [{unit_cell}],"
            )

    if has_drift:
        param_table = f"""#table(
  columns: (2.2fr, 0.65fr, 0.9fr, 1.45fr, 0.95fr, 0.85fr, 0.85fr),
  inset: 4.5pt,
  align: (left, center, right, right, left, right, right),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([Parameter], [Sym], [Identified], [95% CI], [Unit], [Datasheet], [Drift]).map(h => text(fill: white, weight: "bold", size: 7.8pt)[#h]),
{chr(10).join(param_rows)}
)"""
    else:
        param_table = f"""#table(
  columns: (2.35fr, 0.75fr, 1.0fr, 1.15fr, 0.9fr, 1.05fr),
  inset: 4.5pt,
  align: (left, center, right, right, right, left),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([Parameter], [Sym], [Identified], [95% CI], [Rel. CI], [Unit]).map(h => text(fill: white, weight: "bold", size: 7.8pt)[#h]),
{chr(10).join(param_rows)}
)"""

    # Optional Model Comparison Section (sysid auto)
    sec_num = 2
    comparison_block = ""
    if report.model_comparison:
        comp_rows: list[str] = []
        for row in report.model_comparison:
            tag = '#text(fill: rgb("#1D4ED8"), weight: "bold")[SELECTED]' if row.selected else "candidate"
            comp_rows.append(
                f"    [{_typst_escape(row.display_name)}], [{row.n_params}], "
                f"[{row.train_fit_pct:.2f}%], [*{row.val_fit_pct:.2f}%*], "
                f"[{row.bic:.1f}], [{row.val_lag1_acf:+.3f}], [{tag}],"
            )
        comparison_block = f"""
== {sec_num}. Candidate Model Selection (In-Sample BIC & Hold-Out Validation)
#table(
  columns: (2.4fr, 0.45fr, 0.85fr, 0.85fr, 0.8fr, 0.85fr, 0.85fr),
  inset: 4.5pt,
  align: (left, center, right, right, right, right, center),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([Candidate Model], [$p$], [Train FIT], [Val FIT], [Train BIC], [Val $r_1$], [Decision]).map(h => text(fill: white, weight: "bold", size: 7.8pt)[#h]),
{chr(10).join(comp_rows)}
)
"""
        sec_num += 1

    # Audit Table
    audit_rows: list[str] = []
    for chk in report.audit_checks:
        bg, fg, lbl = _badge_style(chk.status)
        pill = f'#box(fill: rgb("{bg}"), inset: (x: 4pt, y: 1.5pt), radius: 2pt)[#text(fill: rgb("{fg}"), weight: "bold", size: 7.2pt)[{lbl}]]'
        audit_rows.append(
            f"    [{_typst_raw(chk.check_id)}], [{_typst_escape(chk.name)}], "
            f"[{_format_audit_prose_typst(chk.observed)}], [{pill}], [{_format_audit_prose_typst(chk.notes)}],"
        )

    audit_table = f"""#table(
  columns: (0.68fr, 1.55fr, 1.55fr, 0.62fr, 2.6fr),
  inset: 4.2pt,
  align: (center, left, left, center, left),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([ID], [Verification Check], [Observed], [Status], [Engineering Assessment]).map(h => text(fill: white, weight: "bold", size: 7.8pt)[#h]),
{chr(10).join(audit_rows)}
)"""

    # Page 2 Metrics & Derived Properties (include EVERY channel for multi-output models like DC Motor!)
    metrics_sec = sec_num + 1
    plots_sec = sec_num + 2
    tr = report.train_metrics
    va = report.val_metrics
    derived_typst = _format_derived_typst(report)

    metric_rows: list[str] = []
    if len(report.channel_val_metrics) > 1:
        for ch_key, m_va in report.channel_val_metrics.items():
            ch_label, _ = parse_channel_meta(ch_key)
            m_tr = report.channel_train_metrics.get(ch_key)
            if m_tr is not None:
                metric_rows.append(
                    f"  [{_typst_escape(ch_label)} — Train ({m_tr.n_samples})], [{m_tr.nrmse_fit_pct:.2f}%], "
                    f"[{m_tr.r2:.4f}], [{m_tr.rmse:g}], [{m_tr.lag1_autocorr:+.3f}], "
                    f"[{_fmt_p_val(m_tr.ljung_box_p)}], [{m_tr.aic:.1f}], [{m_tr.bic:.1f}],"
                )
            metric_rows.append(
                f"  [*{_typst_escape(ch_label)} — Val ({m_va.n_samples})*], [*{m_va.nrmse_fit_pct:.2f}%*], "
                f"[*{m_va.r2:.4f}*], [*{m_va.rmse:g}*], [*{m_va.lag1_autocorr:+.3f}*], "
                f"[*{_fmt_p_val(m_va.ljung_box_p)}*], [{m_va.aic:.1f}], [{m_va.bic:.1f}],"
            )
    else:
        metric_rows.append(
            f"  [Training ({tr.n_samples})], [{tr.nrmse_fit_pct:.2f}%], [{tr.r2:.4f}], "
            f"[{tr.rmse:g}], [{tr.lag1_autocorr:+.3f}], [{_fmt_p_val(tr.ljung_box_p)}], [{tr.aic:.1f}], [{tr.bic:.1f}],"
        )
        metric_rows.append(
            f"  [*Hold-Out Val ({va.n_samples})*], [*{va.nrmse_fit_pct:.2f}%*], [*{va.r2:.4f}*], "
            f"[*{va.rmse:g}*], [*{va.lag1_autocorr:+.3f}*], [*{_fmt_p_val(va.ljung_box_p)}*], [{va.aic:.1f}], [{va.bic:.1f}],"
        )
    metric_rows_typ = "\n".join(metric_rows)

    # Locate plot relative paths
    plot_blocks: list[str] = []
    for idx, art in enumerate(report.artifacts):
        if art.kind == "plot":
            rel_img = art.path.name
            is_multi = len(report.channel_val_metrics) > 1
            width_pct = "66%" if is_multi else "79%"
            if idx == 1 and not is_multi:
                width_pct = "79%"
            plot_blocks.append(
                f"""#figure(
  image("{rel_img}", width: {width_pct}),
  caption: text(size: 7.8pt, fill: rgb("#475569"))[{_typst_escape(art.title)}],
)"""
            )

    ds_ref_line = (
        f"  [*Phase-1 Datasheet Ref:*], [{_typst_raw(report.datasheet_reference_file)}],"
        if report.datasheet_reference_file
        else ""
    )

    dt_ms = report.dt_median_s * 1e3
    fs_hz = 1.0 / report.dt_median_s
    if report.dt_median_s < 0.1:
        fs_str = f"{fs_hz / 1e3:.4g} kHz" if fs_hz >= 1000.0 else f"{fs_hz:.4g} Hz"
        dt_label = f"{dt_ms:.3g} ms ({fs_str})"
    else:
        dt_label = f"{report.dt_median_s:.4g} s"

    return f"""#set page(
  paper: "a4",
  margin: (top: 13mm, bottom: 13mm, left: 13mm, right: 13mm),
  footer: context [
    #set text(size: 7.2pt, fill: rgb("#64748B"))
    #line(length: 100%, stroke: 0.4pt + rgb("#CBD5E1"))
    #v(2pt)
    sysid-studio v{__version__} — Automated System Identification & Audit Report #h(1fr)
    Generated {report.created_at_utc} #h(1fr)
    Page #counter(page).display("1 / 1", both: true)
  ]
)
#set text(font: ("Segoe UI", "DejaVu Sans", "Liberation Sans"), size: 8.3pt, fill: rgb("#0F172A"))
#show heading.where(level: 2): it => {{
  v(6pt)
  text(size: 9.8pt, weight: "bold", fill: rgb("#1B365D"))[#it.body]
  v(2pt)
}}

// Header Banner
#block(
  width: 100%,
  fill: rgb("#1B365D"),
  inset: (x: 11pt, y: 9pt),
  radius: 4pt,
)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [
      #text(fill: rgb("#93C5FD"), size: 7.4pt, weight: "bold", tracking: 0.8pt)[SYSTEM IDENTIFICATION & VERIFICATION REPORT]
      #linebreak()
      #text(fill: white, size: 13pt, weight: "bold")[{_typst_escape(report.model_display_name)}]
    ],
    [
      #box(fill: rgb("{b_bg}"), inset: (x: 8pt, y: 4pt), radius: 3pt)[
        #text(fill: rgb("{b_fg}"), size: 8.2pt, weight: "bold")[{b_label}]
      ]
    ]
  )
]

#v(5pt)

// Provenance Box
#block(
  width: 100%,
  fill: rgb("#F8FAFC"),
  stroke: 0.5pt + rgb("#CBD5E1"),
  inset: 7pt,
  radius: 3pt,
)[
  #grid(
    columns: (auto, 1fr, auto, 1fr),
    column-gutter: 8pt,
    row-gutter: 3.5pt,
    [*Dataset CSV:*], [{_typst_raw(report.dataset_file)}],
    [*Samples (Tr / Val):*], [{report.n_total_samples} ({report.n_train_samples} / {report.n_val_samples}, {int(round(100.0 * report.n_train_samples / max(report.n_total_samples, 1)))}% / {100 - int(round(100.0 * report.n_train_samples / max(report.n_total_samples, 1)))}%)],
    [*SHA-256 Digest:*], [{_typst_raw(report.dataset_sha256[:24] + "...")}],
    [*Sampling* $Delta t$*:*], [{_typst_escape(dt_label)}],
    [*Audit Verdict:*], [{report.passed_count} PASS / {report.warn_count} WARN / {report.fail_count} FAIL],
    {ds_ref_line if ds_ref_line else "[*Hold-Out Val FIT%:*], [*" + f"{va.nrmse_fit_pct:.2f}%" + "* ($R^2 = " + f"{va.r2:.4f}" + "$)],"}
  )
]

== 1. Identified Physical Parameters & 95% Confidence Intervals
{param_table}
{comparison_block}
== {sec_num}. Deterministic Identification, Whiteness & Plausibility Audit
{audit_table}

#pagebreak()

== {metrics_sec}. Hold-Out Generalization Metrics & Dynamic Properties
#table(
  columns: (1.7fr, 0.95fr, 0.85fr, 0.95fr, 0.95fr, 1.0fr, 0.9fr, 0.9fr),
  inset: 4.2pt,
  align: (left, right, right, right, right, right, right, right),
  fill: (_, row) => if row == 0 {{ rgb("#1B365D") }} else if calc.odd(row) {{ rgb("#F8FAFC") }} else {{ white }},
  stroke: 0.4pt + rgb("#CBD5E1"),
  ..([Segment], [FIT% (NRMSE)], [$R^2$], [RMSE], [Lag-1 ACF], [Ljung-Box $p$], [AIC], [BIC]).map(h => text(fill: white, weight: "bold", size: 7.6pt)[#h]),
{metric_rows_typ}
)

#v(3pt)
#block(
  width: 100%,
  fill: rgb("#EFF6FF"),
  stroke: 0.5pt + rgb("#BFDBFE"),
  inset: 6.5pt,
  radius: 3pt,
)[
  #text(size: 7.9pt)[{derived_typst}]
]

== {plots_sec}. Trajectory Verification & Residual Whiteness Diagnostics
#v(2pt)
{chr(10).join(plot_blocks)}
"""


def compile_typst_report(report: IdentificationReport, out_dir: Path) -> Path | None:
    """Write `report.typ` and compile `report.pdf` via `typst` CLI if available."""
    out_dir.mkdir(parents=True, exist_ok=True)
    typ_path = out_dir / "report.typ"
    pdf_path = out_dir / "report.pdf"
    typ_src = render_typst_source(report, out_dir)
    typ_path.write_text(typ_src, encoding="utf-8")

    typst_bin = shutil.which("typst")
    if typst_bin is None:
        return None

    proc = subprocess.run(
        [typst_bin, "compile", typ_path.name, pdf_path.name],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Typst compilation failed (exit {proc.returncode}):\n{proc.stderr}")
    return pdf_path
