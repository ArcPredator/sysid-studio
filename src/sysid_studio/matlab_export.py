"""MATLAB (.m) Control System Toolbox model export from identified LTI parameters."""

from __future__ import annotations

import re
from pathlib import Path

from sysid_studio.core.types import AuditStatus, IdentificationArtifact
from sysid_studio.models.base import FitOutcome


def _matlab_comment(text: str) -> str:
    return re.sub(r"[\r\n]+", " ", str(text)).strip()


def export_matlab_script(
    outcome: FitOutcome,
    out_dir: Path,
    dataset_name: str,
    overall_status: AuditStatus | None = None,
) -> IdentificationArtifact:
    """Write a self-contained MATLAB script defining the identified tf()/ss() plant and 95% CIs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = outcome.export_payload
    kind = payload["kind"]

    verdict_line = f"% Audit Verdict: {overall_status.value}" if overall_status is not None else "% Audit Verdict: N/A"
    if len(outcome.channel_val_metrics) > 1:
        ch_fit = " | ".join(
            f"{_matlab_comment(ch)} FIT%: {m.nrmse_fit_pct:.2f}% (R^2={m.r2:.4f})"
            for ch, m in outcome.channel_val_metrics.items()
        )
        fit_line = f"% Hold-Out Validation: {ch_fit}"
    else:
        fit_line = (
            f"% Hold-Out Validation FIT%: {outcome.val_metrics.nrmse_fit_pct:.2f}% | "
            f"R^2: {outcome.val_metrics.r2:.4f}"
        )

    lines = [
        "% =========================================================================",
        f"% Identified Dynamic Model: {_matlab_comment(outcome.display_name)}",
        f"% Source CSV: {_matlab_comment(dataset_name)}",
        verdict_line,
        fit_line,
        "% Generated automatically by sysid-studio",
        "% =========================================================================",
        "clear; clc;",
        "",
        "% Identified parameters (+/- 95% confidence interval):",
    ]
    for p in outcome.parameters:
        drift_note = f" | drift vs datasheet: {p.drift_pct:+.2f}%" if p.drift_pct is not None else ""
        if p.ci95_halfwidth is None:
            ci_txt = "unidentifiable (rank-deficient)"
        elif p.rel_ci95_pct is None:
            ci_txt = f"+/- {p.ci95_halfwidth:g} {p.unit} ({p.ci_note or 'grid step'})"
        else:
            ci_txt = f"+/- {p.ci95_halfwidth:g} {p.unit} ({p.rel_ci95_pct:.2f}%)"
        lines.append(f"%   {p.symbol:8s} = {p.value:g} {ci_txt}{drift_note}")
    lines.append("")

    if kind == "pt1":
        K = payload["K"]
        tau = payload["tau"]
        y0 = payload["y0"]
        lines.extend(
            [
                f"K   = {K:.8g};",
                f"tau = {tau:.8g};   % s",
                f"y0  = {y0:.8g};",
                "",
                "s = tf('s');",
                "G = K / (tau * s + 1);",
                "disp('Identified PT1 Transfer Function:');",
                "G",
                "figure; step(G); grid on; title('Identified PT1 Step Response (delta y)');",
            ]
        )
    elif kind == "pt2":
        K = payload["K"]
        wn = payload["wn"]
        zeta = payload["zeta"]
        y0 = payload["y0"]
        lines.extend(
            [
                f"K    = {K:.8g};",
                f"wn   = {wn:.8g};    % rad/s",
                f"zeta = {zeta:.8g};",
                f"y0   = {y0:.8g};",
                "",
                "s = tf('s');",
                "G = (K * wn^2) / (s^2 + 2*zeta*wn*s + wn^2);",
                "disp('Identified PT2 Transfer Function:');",
                "G",
                "figure; step(G); grid on; title('Identified PT2 Step Response (delta y)');",
            ]
        )
    elif kind == "sopdt":
        K = payload["K"]
        wn = payload["wn"]
        zeta = payload["zeta"]
        Td = payload["Td"]
        y0 = payload["y0"]
        lines.extend(
            [
                f"K    = {K:.8g};",
                f"wn   = {wn:.8g};    % rad/s",
                f"zeta = {zeta:.8g};",
                f"Td   = {Td:.8g};    % s (transport dead-time)",
                f"y0   = {y0:.8g};",
                "",
                "s = tf('s');",
                "G = (K * wn^2) / (s^2 + 2*zeta*wn*s + wn^2);",
                "G.InputDelay = Td;",
                "disp('Identified SOPDT Transfer Function (with InputDelay):');",
                "G",
                "figure; step(G); grid on; title('Identified SOPDT Step Response (delta y)');",
            ]
        )
    elif kind == "dc_motor":
        R = payload["R"]
        L = payload["L"]
        kt = payload["k_t"]
        J = payload["J"]
        b = payload["b"]
        lines.extend(
            [
                f"R   = {R:.8g};      % Ohm",
                f"L   = {L:.8g};      % H",
                f"k_t = {kt:.8g};     % N*m/A (= k_e in V*s/rad)",
                f"J   = {J:.8g};      % kg*m^2",
                f"b   = {b:.8g};      % N*m*s/rad",
                "",
                "% State vector x = [i (A); omega (rad/s)], Input u = [U (V); M_L (N*m)]",
                "A = [-R/L, -k_t/L; k_t/J, -b/J];",
                "B = [1/L, 0; 0, -1/J];",
                "C = [1, 0; 0, 60/(2*pi)];  % Outputs: [current (A); speed (rpm)]",
                "D = zeros(2, 2);",
                "sys = ss(A, B, C, D, ...",
                "    'InputName', {'Voltage_V', 'LoadTorque_Nm'}, ...",
                "    'OutputName', {'Current_A', 'Speed_rpm'});",
                "disp('Identified DC Motor State-Space Poles (rad/s):');",
                "disp(pole(sys));",
                "figure; step(sys(:, 1)); grid on; title('Identified DC Motor Unit Voltage Step');",
            ]
        )
    else:
        raise ValueError(f"Unsupported MATLAB export kind: {kind}")

    out_path = out_dir / "identified_model.m"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return IdentificationArtifact(
        kind="matlab",
        title="Runnable MATLAB LTI Model Script",
        path=out_path,
    )
