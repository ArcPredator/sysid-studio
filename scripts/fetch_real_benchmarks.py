"""Reproducibly download and convert the public KU Leuven DaISy [96-006] Hair Dryer lab benchmark.

Citation (required by DaISy terms of use):
    De Moor B.L.R. (ed.), DaISy: Database for the Identification of Systems,
    Department of Electrical Engineering, ESAT/STADIUS, KU Leuven, Belgium,
    URL: http://homes.esat.kuleuven.be/~smc/daisy/
    [Used dataset: Hair Dryer (Laboratory Setup), Mechanical Systems, code 96-006]
    Reference: L. Ljung, System Identification: Theory for the User, Prentice Hall, 1987.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import urllib.request
from pathlib import Path

from sysid_studio import __version__

DAISY_DRYER_URL = "https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/dryer.dat.gz"
DT_SECONDS = 0.08  # Standard Ljung / DaISy 96-006 laboratory sampling period (12.5 Hz)


def fetch_daisy_hair_dryer(out_dir: Path) -> Path:
    """Download `dryer.dat.gz` from KU Leuven ESAT/SISTA and write a clean CSV with time_s column."""
    out_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(DAISY_DRYER_URL, headers={"User-Agent": f"sysid-studio/{__version__}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw_gz = resp.read()

    raw_sha = hashlib.sha256(raw_gz).hexdigest()
    raw_text = gzip.decompress(raw_gz).decode("ascii")
    rows: list[tuple[float, float]] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))

    csv_path = out_dir / "daisy_hair_dryer_96_006.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "heater_voltage_V", "outlet_temp_V"])
        for idx, (u_val, y_val) in enumerate(rows):
            writer.writerow([f"{idx * DT_SECONDS:.2f}", f"{u_val:.6g}", f"{y_val:.6g}"])

    print(f"Wrote {len(rows)} real laboratory samples -> {csv_path}")
    print(f"Raw dryer.dat.gz SHA-256: {raw_sha}")
    return csv_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    fetch_daisy_hair_dryer(repo_root / "benchmarks" / "real")
