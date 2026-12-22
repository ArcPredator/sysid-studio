"""Deterministic seeded benchmark generator for realistic noisy System Identification CSV datasets."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from sysid_studio.models.dc_motor import simulate_dc_motor_states
from sysid_studio.models.pt1 import simulate_pt1
from sysid_studio.models.pt2 import simulate_pt2

# Bundled Phase-1 reference spec (real maxon RE 35 48V [273755] extracted by datasheet-to-sim)
MAXON_RE35_273755_PHASE1_SPEC: dict[str, Any] = {
    "component_name": "maxon RE 35 [273755, 48 V]",
    "manufacturer": "maxon",
    "part_number": "273755",
    "nominal_voltage": {"value": 48.0, "unit": "Volt", "source_page": 1},
    "terminal_resistance": {"value": 3.09, "unit": "Ohm", "source_page": 1},
    "terminal_inductance": {"value": 0.87, "unit": "mH", "source_page": 1},
    "torque_constant": {"value": 62.2, "unit": "mNm/A", "source_page": 1},
    "speed_constant": {"value": 154.0, "unit": "rpm/V", "source_page": 1},
    "rotor_inertia": {"value": 65.0, "unit": "gcm2", "source_page": 1},
    "no_load_speed": {"value": 7270.0, "unit": "rpm", "source_page": 1},
    "no_load_current": {"value": 77.0, "unit": "mA", "source_page": 1},
    "nominal_torque": {"value": 111.0, "unit": "mNm", "source_page": 1},
    "nominal_current": {"value": 1.78, "unit": "A", "source_page": 1},
    "stall_torque": {"value": 966.0, "unit": "mNm", "source_page": 1},
    "stall_current": {"value": 15.5, "unit": "A", "source_page": 1},
    "mechanical_time_constant": {"value": 5.0, "unit": "ms", "source_page": 1},
}


def _write_csv(path: Path, headers: list[str], columns: list[np.ndarray], fmt: str = "{:.6f}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(columns[0])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i in range(n):
            writer.writerow([fmt.format(float(col[i])) for col in columns])
    return path


def generate_all_benchmarks(out_dir: Path, seed: int = 42) -> dict[str, Path]:
    """Generate 3 realistic noisy test-bench CSVs + Phase-1 maxon RE 35 reference JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Thermal PT1 Heater (K = 2.8 K/W, tau = 42.0 s, y0 = 22.0 C, sigma = 0.35 C)
    t1 = np.arange(0, 400, 1.0, dtype=float)
    u1 = np.zeros_like(t1)
    u1[(t1 >= 15.0) & (t1 < 130.0)] = 18.0
    u1[(t1 >= 130.0) & (t1 < 200.0)] = 6.0
    u1[(t1 >= 200.0) & (t1 < 280.0)] = 24.0
    # Hold-out validation excitation (t >= 280 s)
    u1[(t1 >= 280.0) & (t1 < 340.0)] = 8.0
    u1[t1 >= 340.0] = 20.0
    y1_clean = simulate_pt1(t1, u1, K=2.8, tau=42.0, y0=22.0)
    y1_noisy = y1_clean + rng.normal(0.0, 0.35, size=len(t1))
    pt1_path = _write_csv(
        out_dir / "thermal_pt1_heater.csv",
        ["time_s", "power_W", "temp_C"],
        [t1, u1, y1_noisy],
        fmt="{:.4f}",
    )

    # 2. Resonant PT2 Electromechanical Actuator (K = 1.5 mm/V, wn = 18.0 rad/s, zeta = 0.22, y0 = 0.0 mm)
    t2 = np.arange(0, 600, dtype=float) * 0.005
    u2 = np.zeros_like(t2)
    u2[(t2 >= 0.10) & (t2 < 0.90)] = 4.0
    u2[(t2 >= 0.90) & (t2 < 1.50)] = 1.5
    u2[(t2 >= 1.50) & (t2 < 2.10)] = 5.0
    # Hold-out validation excitation (t >= 2.10 s)
    u2[(t2 >= 2.10) & (t2 < 2.55)] = 2.0
    u2[t2 >= 2.55] = 4.5
    y2_clean = simulate_pt2(t2, u2, K=1.5, wn=18.0, zeta=0.22, y0=0.0, is_uniform=True)
    y2_noisy = y2_clean + rng.normal(0.0, 0.06, size=len(t2))
    pt2_path = _write_csv(
        out_dir / "resonant_pt2_actuator.csv",
        ["time_s", "voltage_V", "position_mm"],
        [t2, u2, y2_noisy],
        fmt="{:.5f}",
    )

    # 3. Real maxon RE 35 [273755] DC Motor bench trace with +12% hot-winding resistance drift!
    # Datasheet: R=3.09 Ohm, L=0.87 mH, k_t=62.2 mNm/A, J=65.0 gcm2
    # Bench plant (hot copper winding ~55 C): R_true = 3.4608 Ohm (+12.0% drift!)
    dt3 = 0.0001  # 10 kHz industrial DAQ
    t3 = np.arange(0, 1200, dtype=float) * dt3
    u3 = np.zeros_like(t3)
    load3_mnm = np.zeros_like(t3)
    # Train window (0 .. 0.084 s)
    u3[(t3 >= 0.003) & (t3 < 0.055)] = 48.0
    load3_mnm[(t3 >= 0.030) & (t3 < 0.070)] = 100.0
    u3[(t3 >= 0.055) & (t3 < 0.070)] = 18.0
    u3[(t3 >= 0.070) & (t3 < 0.084)] = 36.0
    # Validation window (0.084 .. 0.120 s)
    u3[(t3 >= 0.084) & (t3 < 0.102)] = 24.0
    load3_mnm[(t3 >= 0.084) & (t3 < 0.102)] = 60.0
    u3[t3 >= 0.102] = 42.0

    R_hot = 3.09 * 1.12  # 3.4608 Ohm (+12% copper thermal drift)
    L_true = 0.87e-3
    kt_true = 62.2e-3
    J_true = 65.0e-7
    b_true = 6.3e-6

    i3_clean, w3_clean = simulate_dc_motor_states(
        t3,
        u3,
        load3_mnm * 1e-3,
        R=R_hot,
        L=L_true,
        k_t=kt_true,
        J=J_true,
        b=b_true,
        is_uniform=True,
    )
    i3_noisy = i3_clean + rng.normal(0.0, 0.025, size=len(t3))
    rpm3_noisy = w3_clean * (60.0 / (2.0 * math.pi)) + rng.normal(0.0, 15.0, size=len(t3))

    dc_path = _write_csv(
        out_dir / "dc_motor_maxon_drifted.csv",
        ["time_s", "voltage_V", "load_torque_mNm", "current_A", "speed_rpm"],
        [t3, u3, load3_mnm, i3_noisy, rpm3_noisy],
        fmt="{:.5f}",
    )

    spec_path = out_dir / "maxon_re35_273755_spec.json"
    spec_path.write_text(json.dumps(MAXON_RE35_273755_PHASE1_SPEC, indent=2), encoding="utf-8")

    return {
        "thermal_pt1": pt1_path,
        "resonant_pt2": pt2_path,
        "dc_motor_drifted": dc_path,
        "maxon_phase1_spec": spec_path,
    }
