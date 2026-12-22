"""Pydantic domain models for time-series ingestion, parameter identification, audits, and reporting."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AuditStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class IdentifiedParameter(BaseModel):
    """Single identified physical parameter with 95% confidence interval and optional Phase-1 drift check."""

    name: str
    symbol: str
    value: float
    ci95_halfwidth: float | None = None
    rel_ci95_pct: float | None = None
    ci_note: str | None = None
    unit: str
    datasheet_value: float | None = None
    drift_pct: float | None = None


class FitMetrics(BaseModel):
    """Goodness-of-fit and residual statistics on a dataset segment (train or hold-out validation)."""

    n_samples: int
    nrmse_fit_pct: float = Field(..., description="MATLAB compare()-style FIT%: 100*(1 - ||y-yhat||/||y-ybar||).")
    r2: float
    rmse: float
    mae: float
    residual_mean: float
    residual_std: float
    lag1_autocorr: float
    ljung_box_q: float
    ljung_box_p: float
    aic: float
    bic: float


class ModelComparisonRow(BaseModel):
    """Summary row when comparing multiple candidate model structures (e.g. PT1 vs. PT2)."""

    model_type: str
    display_name: str
    n_params: int
    train_fit_pct: float
    val_fit_pct: float
    val_r2: float
    aic: float
    bic: float
    val_lag1_acf: float
    selected: bool = False


class AuditCheck(BaseModel):
    """Result of one deterministic identification, whiteness, stability, or drift check."""

    check_id: str
    name: str
    criterion: str
    observed: str
    status: AuditStatus
    notes: str


class IdentificationArtifact(BaseModel):
    """Generated plot, MATLAB script, or data file."""

    kind: str
    title: str
    path: Path


class IdentificationReport(BaseModel):
    """Complete auditable System Identification report."""

    dataset_file: str
    dataset_sha256: str
    model_type: str
    model_display_name: str
    created_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    n_total_samples: int
    n_train_samples: int
    n_val_samples: int
    dt_median_s: float
    train_fraction: float
    overall_status: AuditStatus
    parameters: list[IdentifiedParameter]
    derived_properties: dict[str, Any] = Field(default_factory=dict)
    poles_real_imag: list[tuple[float, float]] = Field(default_factory=list)
    train_metrics: FitMetrics
    val_metrics: FitMetrics
    channel_train_metrics: dict[str, FitMetrics] = Field(default_factory=dict)
    channel_val_metrics: dict[str, FitMetrics] = Field(default_factory=dict)
    model_comparison: list[ModelComparisonRow] = Field(default_factory=list)
    audit_checks: list[AuditCheck] = Field(default_factory=list)
    datasheet_reference_file: str | None = None
    artifacts: list[IdentificationArtifact] = Field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.PASS)

    @property
    def warn_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.WARN)

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.audit_checks if c.status == AuditStatus.FAIL)
