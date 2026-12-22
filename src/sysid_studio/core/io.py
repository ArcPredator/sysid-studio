"""CSV measurement dataset loading (`,` / `;` / tab, German decimal commas), SHA-256 hashing & validation."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TimeSeriesDataset:
    """Loaded time-series measurement table with SHA-256 audit digest."""

    source_path: Path
    file_name: str
    sha256: str
    time_s: np.ndarray
    columns: dict[str, np.ndarray]
    dt_median_s: float
    is_uniform: bool

    @property
    def n_samples(self) -> int:
        return int(len(self.time_s))


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_csv_delimiter(header_line: str) -> str:
    """Detect column delimiter (`,` vs `;` vs `\t`) reliably from the header line."""
    counts = {sep: header_line.count(sep) for sep in (";", ",", "\t")}
    best_sep = max(counts, key=lambda k: counts[k])
    if counts[best_sep] > 0:
        return best_sep
    return ","


def _parse_numeric_cell(raw: str, decimal_comma: bool, file_name: str, row_idx: int, col: str) -> float:
    s = raw.strip()
    if not s:
        raise ValueError(f"Missing value in '{file_name}' row {row_idx}, col '{col}'.")
    if decimal_comma and "," in s and "." not in s:
        s = s.replace(",", ".")
    try:
        val = float(s)
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric value '{raw.strip()}' in '{file_name}' row {row_idx}, col '{col}'."
        ) from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value '{raw.strip()}' in '{file_name}' row {row_idx}, col '{col}'.")
    return val


def load_csv_dataset(
    csv_path: Path,
    time_col: str | None = None,
) -> TimeSeriesDataset:
    """Load numeric time-series CSV supporting `,`, `;`, tab delimiters & European decimal commas."""
    resolved = csv_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Measurement CSV not found: {resolved}")

    sha256 = compute_sha256(resolved)
    try:
        raw_text = resolved.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        # Fallback for legacy Windows / German LabVIEW / Dewesoft / Excel CSV exports (°C, µs, Ω)
        raw_text = resolved.read_text(encoding="cp1252")
    # Skip optional leading blank lines or `#` metadata comments (common in LabVIEW / Dewesoft exports)
    data_lines = [ln for ln in raw_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

    if len(data_lines) < 2:
        raise ValueError(f"CSV file '{resolved.name}' has no header/data rows.")

    delimiter = _detect_csv_delimiter(data_lines[0])
    decimal_comma = delimiter in (";", "\t")

    reader = csv.DictReader(data_lines, delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"CSV file '{resolved.name}' has no header row.")
    raw_fields = [h.strip() if h is not None else "" for h in reader.fieldnames]
    while raw_fields and raw_fields[-1] == "":
        raw_fields.pop()
    if not raw_fields or any(h == "" for h in raw_fields):
        raise ValueError(f"CSV file '{resolved.name}' contains an empty column header.")
    seen_headers: set[str] = set()
    dup_headers: list[str] = []
    for h in raw_fields:
        if h in seen_headers:
            dup_headers.append(h)
        seen_headers.add(h)
    if dup_headers:
        raise ValueError(
            f"CSV file '{resolved.name}' contains duplicate header(s): {', '.join(sorted(set(dup_headers)))}."
        )
    headers = raw_fields
    raw_cols: dict[str, list[float]] = {h: [] for h in headers}

    for row_idx, row in enumerate(reader, start=2):
        extra_tokens = row.get(None)
        if extra_tokens and any(str(tok).strip() for tok in extra_tokens):
            raise ValueError(
                f"CSV file '{resolved.name}' row {row_idx} has unexpected extra column value(s) "
                f"beyond the {len(headers)} declared header(s)."
            )
        # Match stripped header keys safely
        norm_row = {(k.strip() if k else ""): (v or "") for k, v in row.items() if k is not None}
        for h in headers:
            raw_cols[h].append(_parse_numeric_cell(norm_row.get(h, ""), decimal_comma, resolved.name, row_idx, h))

    columns = {h: np.asarray(vals, dtype=float) for h, vals in raw_cols.items()}

    # Auto-detect time column
    chosen_time = time_col
    if chosen_time is None:
        for cand in ("time_s", "t_s", "time", "t", "time_ms", "t_ms", "zeit_s", "zeit_ms"):
            if cand in columns:
                chosen_time = cand
                break
        if chosen_time is None:
            chosen_time = headers[0]
    if chosen_time not in columns:
        raise KeyError(f"Time column '{chosen_time}' not found. Available columns: {', '.join(headers)}")

    time_arr = columns[chosen_time].copy()
    if chosen_time.lower().endswith("_ms"):
        time_arr = time_arr * 1e-3

    if len(time_arr) < 10:
        raise ValueError(f"Dataset must have at least 10 samples, found {len(time_arr)}.")
    diffs = np.diff(time_arr)
    if np.any(diffs <= 0):
        raise ValueError(f"Time column '{chosen_time}' must be strictly monotonically increasing.")

    dt_med = float(np.median(diffs))
    is_uniform = bool(np.allclose(diffs, dt_med, rtol=1e-3, atol=1e-9))

    return TimeSeriesDataset(
        source_path=resolved,
        file_name=resolved.name,
        sha256=sha256,
        time_s=time_arr,
        columns=columns,
        dt_median_s=dt_med,
        is_uniform=is_uniform,
    )


def resolve_column(
    columns: dict[str, np.ndarray], explicit: str | None, candidates: tuple[str, ...], label: str
) -> str:
    """Resolve an explicit or auto-detected numeric CSV column name."""
    if explicit is not None:
        if explicit not in columns:
            raise KeyError(f"{label} column '{explicit}' not found. Available: {', '.join(columns)}")
        return explicit
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(
        f"Could not auto-detect {label} column (tried {', '.join(candidates)}). "
        f"Available columns: {', '.join(columns)}"
    )
