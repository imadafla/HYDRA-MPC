<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo/HYDRA-MPC_logo_dark.png">
    <img src="logo/HYDRA-MPC_logo.png" alt="HYDRA-MPC" width="480">
  </picture>
</p>

# HYDRA-MPC

**HYdrogen District Receding-horizon Allocation: mixed-integer MPC of a district hydrogen plant**

Developed by **Dr. Imad AIT LAASRI** and **Dr. Niima ES-SAKALI**.

Repository: https://github.com/imadafla/HYDRA-MPC

## 📌 Overview

HYDRA-MPC computes the hourly operation of a photovoltaic-driven district hydrogen plant, made of an electrolyser,
a hydrogen tank and a fuel cell, with mixed-integer linear model predictive control (MILP-MPC). It uses:

* a linear image of the plant with on/off decisions, minimum stable loads and start-up counting
* the import price of every hour (flat, two-band or read from the input file) and an optional feed-in tariff
* a value on the hydrogen left in the tank at the end of the horizon, so that the store is not emptied blindly
* Pyomo with HiGHS (free) or Gurobi, re-solved every hour in a receding horizon

The forecast is read from the input file: supply your own forecast columns, or leave them out to run with perfect
foresight as a benchmark.

## 🧠 Concept

1. The hourly generation, demand and (optionally) forecast and price are read for the whole period.
2. Every hour, the next *H* hours (48 h by default) are optimised for minimum grid cost, start-ups and cycling.
3. Only the first hour is applied; the tank is advanced on the measured generation and demand of that hour.
4. The hourly set-points and the resulting grid exchange are written to a CSV file.

## 📦 Requirements

* Python 3.10 or later
* NumPy, pandas, Pyomo
* one MILP solver: HiGHS (free) or Gurobi (licence required)

```
pip install numpy pandas pyomo highspy
pip install gurobipy      # optional: set CONFIG["solver"]["name"] = "gurobi" and use your own licence
```

No solver licence is included in this repository.

## 📂 Repository content

```
hydra_mpc.py        controller, configuration and run in one file
data/outputs.csv    output of an example run (one summer week, low-rise residential district)
logo/               HYDRA-MPC logo and icon
LICENSE             GNU AGPL v3.0
```

## 📥 Input file

The input file is not distributed: create `inputs.csv` next to `hydra_mpc.py` with one row per hour.

| Column | Unit | Required | Meaning |
|---|---|---|---|
| `time` | – | yes | timestamp (`2023-06-05 00:00:00`), hourly and ascending |
| `pv_kwh` | kWh | yes | measured photovoltaic generation of the hour |
| `load_kwh` | kWh | yes | measured electrical demand of the hour |
| `pv_forecast_kwh` | kWh | no | generation forecast used by the controller (defaults to `pv_kwh`) |
| `load_forecast_kwh` | kWh | no | demand forecast used by the controller (defaults to `load_kwh`) |
| `price_eur_per_kwh` | EUR/kWh | no | import price of the hour (defaults to the tariff in `CONFIG`) |

```
time,pv_kwh,load_kwh
2023-06-05 00:00:00,0.0,53.80
2023-06-05 01:00:00,0.0,54.05
2023-06-05 02:00:00,0.0,53.78
```

## ⚙️ Configuration

All settings are in the `CONFIG` dictionary at the top of `hydra_mpc.py`:

* `plant`: electrolyser and fuel-cell ratings and minimum loads, tank capacity and initial level, efficiencies
* `tariff`: flat import price, feed-in tariff and an optional two-band import tariff (hours and days of the high band)
* `objective`: cost per start, per kilogram cycled and per spilled kilowatt-hour, and the weight of the terminal
  hydrogen value
* `solver`: solver name, prediction horizon, MIP gap and time limit per hourly problem

The shipped values are an illustrative example; replace them with the ratings and tariff of your own plant.

## ▶️ Run

```
python hydra_mpc.py       # inputs.csv -> data/outputs.csv
```

A week takes a few seconds with HiGHS; a full year takes a few minutes.

## 📤 Output

`data/outputs.csv`, one row per hour:

| Column | Unit | Meaning |
|---|---|---|
| `time` | – | hour to which the set-points apply |
| `electrolyser_kw` | kW | electrolyser input |
| `fuel_cell_kw` | kW | fuel-cell output |
| `tank_kg` | kg | hydrogen in the tank at the end of the hour |
| `tank_soc_pct` | % | tank state of charge |
| `grid_import_kwh` | kWh | energy bought from the grid |
| `grid_export_kwh` | kWh | surplus exported (or spilled when the feed-in tariff is zero) |
| `grid_cost_eur` | EUR | import cost minus feed-in revenue |

A one-line summary (generation, demand, import, self-sufficiency and grid cost) is printed at the end of the run.

## Controller functionality

The controller:

* reads the measured series, the forecasts and the prices
* builds one MILP per hour with the electrolyser and fuel-cell on/off states as binary decisions
* minimises grid cost, start-ups and cycling while valuing the hydrogen kept for later
* applies the first hour and advances the tank on measured data
* writes the hourly set-points and the grid exchange

The internal plant image is linear with fixed efficiencies; apply the schedule in your own plant model when part-load
efficiency, standby losses or degradation matter.

## 👥 Developers

* **Dr. Imad AIT LAASRI**
* **Dr. Niima ES-SAKALI**

## License

This project is licensed under the **GNU Affero General Public License v3.0** (see `LICENSE`).

* Free to use, study and modify for research and personal projects
* Modified versions must be distributed under the same licence
* Modified versions made available over a network must also make their source code available
* Citation is requested in academic publications

## Disclaimer

This software is provided for research purposes only. No warranty is provided for commercial or safety-critical
applications.

## Citation

If you use HYDRA-MPC in academic work, please cite the accompanying article:

*[Reference to be added after publication.]*
