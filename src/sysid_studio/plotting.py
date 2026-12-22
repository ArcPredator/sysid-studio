"""Publication-grade 240-DPI Matplotlib diagnostics for Train/Validation fit and Residual Whiteness."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sysid_studio.core.formatting import format_axis_label, format_residual_axis_label
from sysid_studio.core.metrics import compute_acf
from sysid_studio.core.types import IdentificationArtifact
from sysid_studio.models.base import FitOutcome

NAVY = "#1B365D"
BLUE = "#2563EB"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
MEAS_EDGE = "#334155"
MEAS_LINE = "#94A3B8"
VAL_SHADE = "#FEF3C7"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 8.5,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "legend.fontsize": 7.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def generate_identification_plots(outcome: FitOutcome, out_dir: Path) -> list[IdentificationArtifact]:
    """Create Train/Validation Fit plot and Residual Whiteness (Time + ACF) diagnostic plot."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[IdentificationArtifact] = []

    t = outcome.time_s
    split_t = float(t[outcome.split_index])
    use_ms = float(t[-1] - t[0]) < 1.0
    t_disp = t * 1e3 if use_ms else t
    split_disp = split_t * 1e3 if use_ms else split_t
    t_label = "Time (ms)" if use_ms else "Time (s)"

    # Marker stride so measured circles are crisp and clearly distinguishable across all trace lengths
    marker_stride = max(1, len(t) // 85)

    # --- Figure 1: Measured vs. Identified Model Output (Train + Hold-Out Validation) ---
    ch_items = list(outcome.channels.items())
    n_ch = len(ch_items)
    fig_h = 3.35 if n_ch == 1 else 4.65
    fig, axes = plt.subplots(n_ch, 1, figsize=(7.6, fig_h), sharex=True, squeeze=False)
    fig.suptitle(
        f"{outcome.display_name} — Measured vs. Simulated (Train / Hold-Out Split)",
        fontweight="bold",
        color=NAVY,
        fontsize=9.6,
        y=0.985,
    )

    for idx, (ch_name, (y_true, y_pred, unit)) in enumerate(ch_items):
        ax = axes[idx, 0]
        ax.axvspan(split_disp, float(t_disp[-1]), color=VAL_SHADE, alpha=0.45, label="Hold-out Validation", zorder=1)
        ax.axvline(split_disp, color=AMBER, linestyle="--", linewidth=1.2, zorder=2)

        # Clearly visible measured trace: soft noisy underlay + crisp open circles along trajectory
        ax.plot(
            t_disp,
            y_true,
            color=MEAS_LINE,
            linewidth=0.9,
            alpha=0.75,
            marker="o",
            markevery=marker_stride,
            markersize=3.7,
            markerfacecolor="none",
            markeredgecolor=MEAS_EDGE,
            markeredgewidth=0.85,
            label="Measured (CSV)",
            zorder=3,
        )

        ch_fit = outcome.channel_val_metrics[ch_name].nrmse_fit_pct
        ax.plot(
            t_disp,
            y_pred,
            color=BLUE,
            linewidth=1.35,
            label=f"Identified Model (Val FIT {ch_fit:.1f}%)",
            zorder=4,
        )

        ax.set_ylabel(format_axis_label(ch_name, unit))
        # Place legend cleanly above each subplot so it NEVER collides with curves or step edges
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            framealpha=0.96,
            fontsize=7.6,
            borderaxespad=0.0,
        )

    axes[-1, 0].set_xlabel(t_label)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), h_pad=1.6)
    fit_path = out_dir / "fit_train_val.png"
    fig.savefig(fit_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    artifacts.append(
        IdentificationArtifact(
            kind="plot",
            title="Train & Hold-Out Validation Trajectory Fit",
            path=fit_path,
        )
    )

    # --- Figure 2: Hold-Out Residual Time Series & Autocorrelation Whiteness (ACF) for ALL channels ---
    t_val = t_disp[outcome.split_index :]
    n_val = len(t_val)
    max_lag = max(1, min(20, max(1, n_val - 2), max(5, n_val // 4)))
    lags = np.arange(1, max_lag + 1)
    conf_bound = 1.96 / math.sqrt(max(n_val, 1))

    fig2_h = 2.95 if n_ch == 1 else 4.05
    fig2, axes2 = plt.subplots(n_ch, 2, figsize=(7.6, fig2_h), squeeze=False)

    for idx, (ch_name, (y_true, y_pred, unit)) in enumerate(ch_items):
        ax1, ax2 = axes2[idx, 0], axes2[idx, 1]
        res_val = y_true[outcome.split_index :] - y_pred[outcome.split_index :]
        acf = compute_acf(res_val, max_lag=max_lag)
        sigma = float(np.std(res_val, ddof=1)) if n_val > 1 else 0.0
        ch_m = outcome.channel_val_metrics.get(ch_name, outcome.val_metrics)
        ch_label = format_axis_label(ch_name, unit)

        # Left panel: validation residuals over time (with upper headroom so ±2σ legend never hits spikes)
        ax1.axhline(0.0, color=NAVY, linewidth=0.9)
        if sigma > 0:
            ax1.axhline(2.0 * sigma, color=RED, linestyle=":", linewidth=0.95, label=r"$\pm 2\sigma$")
            ax1.axhline(-2.0 * sigma, color=RED, linestyle=":", linewidth=0.95)
        ax1.plot(t_val, res_val, color=BLUE, linewidth=0.9)
        y_abs = max(float(np.max(np.abs(res_val))) if len(res_val) else 1.0, 2.2 * sigma, 1e-9)
        ax1.set_ylim(-y_abs * 1.15, y_abs * 1.48)
        title_prefix = f"{ch_label} " if n_ch > 1 else ""
        ax1.set_title(rf"{title_prefix}Hold-Out Residuals ($y - \hat{{y}}$)", fontweight="bold", color=NAVY, fontsize=8.8)
        if idx == n_ch - 1:
            ax1.set_xlabel(t_label)
        ax1.set_ylabel(format_residual_axis_label(ch_name, unit))
        if sigma > 0:
            ax1.legend(loc="upper right", framealpha=0.94, fontsize=7.5)

        # Right panel: Autocorrelation Function (ACF) whiteness plot (upper headroom > 1.0 keeps legend collision-free)
        ax2.axhspan(-conf_bound, conf_bound, color="#DBEAFE", alpha=0.75, label="95% White-Noise Band")
        ax2.axhline(0.0, color=NAVY, linewidth=0.8)
        ax2.axhline(conf_bound, color=BLUE, linestyle="--", linewidth=0.8)
        ax2.axhline(-conf_bound, color=BLUE, linestyle="--", linewidth=0.8)
        markerline, stemlines, _ = ax2.stem(lags, acf, linefmt=SLATE, markerfmt="o", basefmt=" ")
        plt.setp(markerline, markersize=3.8, color=NAVY)
        plt.setp(stemlines, linewidth=1.05, color=SLATE)
        if abs(acf[0]) > 0.25:
            ax2.plot([1], [acf[0]], marker="o", markersize=5.8, color=RED, label=rf"$r_1 = {acf[0]:.2f}$")
        ax2.set_ylim(-1.05, 1.42)
        ax2.set_xlim(0.3, max_lag + 0.7)
        p_disp = "< 10^{-5}" if ch_m.ljung_box_p < 1e-5 else f"= {ch_m.ljung_box_p:.2g}"
        ax2.set_title(
            rf"{title_prefix}ACF ($|r_1| = {abs(acf[0]):.2f}$, LB $p {p_disp}$)",
            fontweight="bold",
            color=NAVY,
            fontsize=8.6,
        )
        if idx == n_ch - 1:
            ax2.set_xlabel(r"Lag $k$")
        ax2.set_ylabel(r"$r(k)$")
        ax2.legend(loc="upper right", ncol=2 if abs(acf[0]) > 0.25 else 1, framealpha=0.94, fontsize=7.3)

    fig2.tight_layout()
    res_path = out_dir / "residual_diagnostics.png"
    fig2.savefig(res_path, dpi=240, bbox_inches="tight")
    plt.close(fig2)
    artifacts.append(
        IdentificationArtifact(
            kind="plot",
            title="Hold-Out Residual Time Series & Whiteness ACF (All Channels)",
            path=res_path,
        )
    )

    return artifacts
