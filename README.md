# sysid-studio (`sysid`)

[![CI](https://github.com/ArcPredator/sysid-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/ArcPredator/sysid-studio/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Automated System Identification & Deterministic Residual Verification Engine (`Measurement CSV -> Dynamic Model`)**

`sysid-studio` turns noisy laboratory or industrial test-bench CSV time-series recordings (supporting `,`, `;`, tab delimiters & European decimal commas from LabVIEW/Dewesoft/Excel) into **verified, physically consistent dynamic models** with column-scaled SVD 95% parameter confidence intervals, chronological hold-out validation, multi-channel residual whiteness diagnostics (Lag-1 ACF & Ljung-Box), MATLAB export, and a publication-grade 2-page Typst engineering PDF report.

It is tested against **both** controlled synthetic benchmarks **and** the real laboratory **KU Leuven DaISy `[96-006]` Hair Dryer** benchmark (`N = 1000`, `Δt = 0.08 s`, Lennart Ljung's textbook heating-tube plant with genuine transport lag and turbulence), and integrates directly with **Phase 1 ([`datasheet-to-sim`](https://github.com/ArcPredator/datasheet-to-sim))** via Pint-validated SI spec / `audit_report.json` drift cross-auditing.

## Report & Verification Preview

<table>
  <tr>
    <td align="center"><b>DC Motor SysID + Phase-1 Datasheet Drift Audit (+12% R Drift)</b><br/><img src="docs/images/dc_motor_drift_p1.png" width="420" alt="DC Motor SysID Audit Page 1"/></td>
    <td align="center"><b>2-Channel Hold-Out Fit (98.7%) & Residual Whiteness ACF</b><br/><img src="docs/images/dc_motor_drift_p2.png" width="420" alt="DC Motor SysID Plots Page 2"/></td>
  </tr>
</table>

<details>
<summary>More previews: Real KU Leuven DaISy [96-006] Lab Hair Dryer (SOPDT, 86.05% Val FIT) & Undermodeled PT1 Rejection</summary>
<table>
  <tr>
    <td align="center"><b>Real Lab Data: KU Leuven DaISy [96-006] (SOPDT + Honest Drift/Turbulence Audit)</b><br/><img src="docs/images/daisy_real_lab_p2.png" width="400" alt="KU Leuven DaISy Lab SOPDT Fit"/></td>
    <td align="center"><b>Undermodeled PT1 Rejection (Lag-1 ACF = 0.99 FAIL)</b><br/><img src="docs/images/undermodeled_fail_p2.png" width="400" alt="Undermodeled PT1 Whiteness FAIL"/></td>
  </tr>
</table>
</details>

---

## Architecture

```mermaid
flowchart LR
    CSV["Noisy Bench CSV\n(SHA-256 Digest)"] --> SPLIT["Chronological Split\n(70% Train / 30% Hold-Out)"]
    DS["Optional Phase-1 JSON\n(datasheet-to-sim)"] --> FIT
    SPLIT --> FIT["Exact ZOH expm + FGLS\nNonlinear Least Squares"]
    FIT --> AUTO["In-Sample BIC Selection\n(PT1 vs. PT2 vs. SOPDT) & 95% CI"]
    AUTO --> AUDIT["Deterministic Audit\n(FIT%, Overfit, Bias, ACF,\nStability, CI95, Drift)"]
    AUDIT --> PLOTS["240-DPI Matplotlib Plots\n(Fit + Whiteness ACF)"]
    AUDIT --> MAT["MATLAB Export (.m)\ntf() / ss()"]
    AUDIT --> PDF["2-Page Typst PDF\n(PASS / WARN / FAIL)"]
```

## Supported Model Families

| Slug | Model Structure | Parameters Identified | Use Cases |
| :--- | :--- | :--- | :--- |
| `pt1` | 1st-Order Lag $G(s) = \frac{K}{\tau s + 1}$ | $K, \tau, y_0$ (+95% CI) | Thermal heaters, RC filters, level tanks |
| `pt2` | 2nd-Order System $G(s) = \frac{K\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}$ | $K, \omega_n, \zeta, y_0$ (+95% CI, multi-start) | Resonant actuators, RLC circuits, spring-mass-dampers |
| `sopdt` | 2nd-Order Plus Dead-Time $G(s) = \frac{K\omega_n^2 e^{-T_d s}}{s^2 + 2\zeta\omega_n s + \omega_n^2}$ | $K, \omega_n, \zeta, T_d, y_0, z_0$ | Thermal tubes, pipes, live mid-operation PRBS data (e.g. DaISy `[96-006]`) |
| `dc_motor` | Coupled 2-Output PM DC Motor State Space | $R, L, k_t (= k_e), J, b$ (+GLS SVD 95% CI) | Electric drives, test-bench parameter drift vs. datasheet |

## Deterministic Verification Checks (`AUD-01` – `AUD-07`)

- **AUD-01 Hold-Out Validation FIT%:** MATLAB `compare()`-style NRMSE FIT% on unseen hold-out excitation across all output channels (`>= 85%` PASS).
- **AUD-02 Train/Val Overfit Gap:** Multi-channel generalization gap across all outputs (`<= 5 pp` PASS).
- **AUD-03 Residual Unbiasedness:** Multi-channel zero-mean residual balance (`|mean(r)|/std(r) <= 0.25` PASS).
- **AUD-04 Residual Whiteness (Lag-1 ACF & Ljung-Box $p$):** Enforces **both** `|r1| <= 0.25` **and** Ljung-Box `p >= 0.05` across all channels — catching both undermodeled dynamics (`|r1| > 0.45`) and periodic hum / colored lab noise (`p < 0.001`).
- **AUD-05 Stability, Bounds & Nyquist Check:** Verifies $\max \text{Re}(s) < 0$, checks optimizer box-bound saturation, and checks fastest pole vs. Nyquist frequency $\pi / \Delta t$.
- **AUD-06 Parameter Identifiability (95% CI):** Column-scaled thin-SVD Jacobian 95% confidence widths (no normal-equation condition-number squaring).
- **AUD-07 Phase-1 Datasheet Drift Check:** Optional cross-audit against Phase-1 `audit_report.json` or `extracted_spec.json` via case-sensitive Pint SI conversion (`<= 8%` PASS, `8–20%` WARN, `> 20%` FAIL).

---

## Quickstart

> **Optional Prerequisite for PDF Reports:** Install the open-source [Typst](https://github.com/typst/typst) CLI on `PATH` (automatically installed in GitHub Actions CI via `typst-community/setup-typst`). Without `typst`, `sysid` writes `report.typ` and all plots/JSON/MATLAB outputs cleanly or accepts `--no-report`.

```bash
# 1. Install in editable mode
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Generate reproducible noisy test-bench CSV datasets
sysid generate-benchmarks

# 3. Automatic SISO model selection (PT1 vs. PT2 vs. SOPDT via In-Sample BIC)
sysid auto benchmarks/thermal_pt1_heater.csv --export-matlab
sysid auto benchmarks/resonant_pt2_actuator.csv --export-matlab

# 3b. Real physical laboratory benchmark (KU Leuven DaISy [96-006] Hair Dryer — 1000 samples, dt=0.08s)
sysid auto benchmarks/real/daisy_hair_dryer_96_006.csv --export-matlab

# 4. Coupled DC Motor identification + Phase-1 maxon RE 35 datasheet drift audit
sysid run benchmarks/dc_motor_maxon_drifted.csv \
    --model dc_motor \
    --compare-spec benchmarks/maxon_re35_273755_spec.json \
    --export-matlab

# 5. CI/CD strict mode (returns exit code 2 on audit FAIL — e.g., undermodeled PT1 on PT2)
sysid run benchmarks/resonant_pt2_actuator.csv --model pt1 --strict
```

## Development & Verification

```bash
ruff check src tests
pytest -v
```
