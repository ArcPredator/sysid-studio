# Real Laboratory System Identification Benchmarks

This folder contains unmodified real-world physical laboratory measurement data used to test `sysid-studio` beyond synthetic ("inverse-crime") fixtures.

## 1. `daisy_hair_dryer_96_006.csv` — Hair Dryer Laboratory Heating Tube (`DaISy [96-006]`)

- **Physical Plant:** Laboratory setup acting like a hair dryer — air is blown through a tube and heated at the inlet by a mesh of resistor wires; outlet air temperature is measured by a thermocouple downstream (includes genuine physical transport lag, turbulence, and real sensor noise).
- **Sampling:** `N = 1000` samples at `Δt = 0.08 s` (`12.5 Hz`).
- **Columns:** `time_s`, `heater_voltage_V` (input $u$), `outlet_temp_V` (thermocouple output $y$).
- **Reproducible Fetch Script:** `python scripts/fetch_real_benchmarks.py` (downloads directly from `https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/dryer.dat.gz`).

### Mandatory Academic Citation (KU Leuven DaISy Terms of Use)
> De Moor B.L.R. (ed.), *DaISy: Database for the Identification of Systems*, Department of Electrical Engineering, ESAT/STADIUS, KU Leuven, Belgium, URL: `http://homes.esat.kuleuven.be/~smc/daisy/`.  
> **[Used dataset: Hair Dryer (Laboratory Setup), Mechanical Systems, code 96-006]**  
> Original reference: L. Ljung, *System Identification: Theory for the User*, Prentice Hall, Englewood Cliffs, NJ, 1987.
