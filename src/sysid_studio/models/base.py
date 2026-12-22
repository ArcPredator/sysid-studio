"""Base model protocol, shared ZOH matrix-exponential LTI propagator, bound check & ModelRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy.linalg import expm

from sysid_studio.core.io import TimeSeriesDataset
from sysid_studio.core.types import FitMetrics, IdentifiedParameter


def compute_train_val_split(
    n_samples: int,
    train_fraction: float,
    min_train: int,
    min_val: int,
    model_name: str,
) -> int:
    """Validate `train_fraction` and compute a strictly interior chronological split index."""
    if not (0.4 <= train_fraction <= 0.9):
        raise ValueError(
            f"train_fraction must lie within [0.4, 0.9], got {train_fraction}."
        )
    min_total = min_train + min_val
    if n_samples < min_total:
        raise ValueError(
            f"Model '{model_name}' requires at least {min_total} samples "
            f"({min_train} train + {min_val} hold-out validation), got {n_samples}."
        )
    return max(min_train, min(n_samples - min_val, int(round(n_samples * train_fraction))))


def clip_initial_guess(x0: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Clip an optimizer initial guess strictly inside (lb, ub) so SciPy never fails on boundary seeds."""
    span = ub - lb
    eps = np.minimum(1e-7 * np.maximum(span, 1.0), 0.05 * span)
    return np.clip(x0, lb + eps, ub - eps)


def detect_bound_saturation(
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    param_names: list[str],
    rtol: float = 1e-3,
) -> list[str]:
    """Return parameter symbols pinned at their lower or upper optimization bounds (scale-invariant)."""
    saturated: list[str] = []
    for val, lo, hi, sym in zip(x, lb, ub, param_names, strict=True):
        v, lo_f, hi_f = float(val), float(lo), float(hi)
        span = max(abs(hi_f - lo_f), 1e-12)
        if lo_f > 0.0 and hi_f > 0.0:
            # Strictly positive multi-scale parameters (e.g. J ~ 1e-6 vs lb=1e-9): compare multiplicatively!
            at_lo = v <= lo_f * (1.0 + rtol)
            at_hi = v >= hi_f * (1.0 - rtol)
        else:
            at_lo = v <= lo_f + rtol * span
            at_hi = v >= hi_f - rtol * span
        if at_lo or at_hi:
            saturated.append(sym)
    return saturated


@dataclass
class FitOutcome:
    """Internal result returned by a candidate model after fitting and hold-out evaluation."""

    model_type: str
    display_name: str
    parameters: list[IdentifiedParameter]
    derived_properties: dict[str, Any]
    poles_real_imag: list[tuple[float, float]]
    train_metrics: FitMetrics
    val_metrics: FitMetrics
    channel_val_metrics: dict[str, FitMetrics]
    time_s: np.ndarray
    split_index: int
    # Channel trajectories for plotting: dict[channel_name -> (y_true, y_pred, unit)]
    channels: dict[str, tuple[np.ndarray, np.ndarray, str]]
    # Primary residual vector on validation set for whiteness plotting
    val_residuals_primary: np.ndarray
    # Raw state-space / transfer-function payload for MATLAB export
    export_payload: dict[str, Any]
    # Per-channel training metrics for multi-channel generalization gap audit
    channel_train_metrics: dict[str, FitMetrics] = field(default_factory=dict)
    # Parameter symbols that hit optimizer box-bounds (identifiability / excitation warning)
    bound_saturated_params: list[str] = field(default_factory=list)
    # Sampling interval for Nyquist resolvability check in AUD-05
    dt_median_s: float = 0.01


def propagate_lti_zoh(
    A: np.ndarray,
    B: np.ndarray,
    time_s: np.ndarray,
    u_matrix: np.ndarray,
    x0: np.ndarray,
    is_uniform: bool = True,
) -> np.ndarray:
    """Exact Zero-Order-Hold state-space propagation x[k+1] = Ad x[k] + Bd u[k] using expm."""
    n_samples = len(time_s)
    n_states = A.shape[0]
    n_inputs = B.shape[1]
    X = np.empty((n_samples, n_states), dtype=float)
    X[0] = x0

    def discretize(dt: float) -> tuple[np.ndarray, np.ndarray]:
        aug = np.zeros((n_states + n_inputs, n_states + n_inputs), dtype=float)
        aug[:n_states, :n_states] = A * dt
        aug[:n_states, n_states:] = B * dt
        eM = expm(aug)
        return eM[:n_states, :n_states], eM[:n_states, n_states:]

    if is_uniform:
        dt = float(np.median(np.diff(time_s)))
        Ad, Bd = discretize(dt)
        x = x0.copy()
        for k in range(n_samples - 1):
            x = Ad @ x + Bd @ u_matrix[k]
            X[k + 1] = x
    else:
        x = x0.copy()
        for k in range(n_samples - 1):
            dt = float(time_s[k + 1] - time_s[k])
            Ad, Bd = discretize(dt)
            x = Ad @ x + Bd @ u_matrix[k]
            X[k + 1] = x
    return X


class CandidateModel(Protocol):
    """Contract implemented by every identifiable dynamic model family."""

    model_type: str
    display_name: str
    description: str
    is_siso: bool

    def fit(
        self,
        dataset: TimeSeriesDataset,
        train_fraction: float = 0.7,
        input_col: str | None = None,
        output_col: str | None = None,
        datasheet_spec: dict[str, Any] | None = None,
        split_idx: int | None = None,
    ) -> FitOutcome:
        ...


class ModelRegistry:
    """Registry mapping model slugs to CandidateModel implementations."""

    def __init__(self) -> None:
        self._models: dict[str, CandidateModel] = {}

    def register(self, model: CandidateModel) -> None:
        self._models[model.model_type] = model

    def get(self, model_type: str) -> CandidateModel:
        if model_type not in self._models:
            avail = ", ".join(sorted(self._models))
            raise KeyError(f"Unknown model '{model_type}'. Available: {avail}")
        return self._models[model_type]

    def list_models(self) -> list[CandidateModel]:
        return [self._models[k] for k in sorted(self._models)]

    def siso_models(self) -> list[CandidateModel]:
        return [m for m in self.list_models() if m.is_siso]


def build_default_registry() -> ModelRegistry:
    from sysid_studio.models.dc_motor import DcMotorIdModel
    from sysid_studio.models.pt1 import Pt1Model
    from sysid_studio.models.pt2 import Pt2Model
    from sysid_studio.models.sopdt import SopdtModel

    reg = ModelRegistry()
    reg.register(Pt1Model())
    reg.register(Pt2Model())
    reg.register(SopdtModel())
    reg.register(DcMotorIdModel())
    return reg
