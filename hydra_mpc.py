# hydra_mpc.py | HYDRA-MPC | GNU Affero General Public License v3.0
# Developers: Dr. Imad AIT LAASRI and Dr. Niima ES-SAKALI
"""Hourly operation of a district hydrogen plant (electrolyser, tank, fuel cell) by mixed-integer MPC.

One file holds everything: the configuration (section 1), the receding-horizon MILP (section 2) and
the run that reads inputs.csv and writes data/outputs.csv (section 3). Every hour the controller
optimises the next H hours from the forecast columns of the input file, applies the first hour only,
and advances the tank on the measured generation and demand of that hour.

    python hydra_mpc.py          inputs.csv -> data/outputs.csv with the configuration below
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo

__version__ = "1.0.0"

# 1. Configuration
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(HERE, "inputs.csv")
OUTPUT_FILE = os.path.join(HERE, "data", "outputs.csv")

# Example: a low-rise residential district with a single central hub (replace with your plant)
CONFIG = {
    "plant": {
        "electrolyser_kw": 25.0,              # kW, rated electrical input
        "electrolyser_min_load": 0.10,        # -, minimum stable load as a share of rating
        "fuel_cell_kw": 2.5,                  # kW, rated electrical output
        "fuel_cell_min_load": 0.10,           # -, minimum stable load as a share of rating
        "tank_kg": 6.7,                       # kg H2, usable capacity
        "tank_initial_kg": 0.0,               # kg H2
        "eta_electrolyser": 0.60,             # -, electricity to H2 (HHV)
        "eta_fuel_cell": 0.50,                # -, H2 (HHV) to electricity
        "hhv_kwh_per_kg": 39.4,               # kWh/kg
    },
    "tariff": {
        "import_eur_per_kwh": 0.15,           # used when the input has no price column
        "export_eur_per_kwh": 0.0,            # feed-in remuneration (0 = surplus is spilled)
        "high_band": {                        # optional two-band import tariff
            "enabled": False,
            "hours": list(range(6, 22)),      # hours of day in the high band
            "days": [0, 1, 2, 3, 4, 5],       # Monday = 0
            "high_eur_per_kwh": 0.20,
            "low_eur_per_kwh": 0.12,
        },
    },
    "objective": {
        "start_eur": 0.5,                     # per start of either converter
        "cycling_eur_per_kg": 0.02,           # per kg of H2 produced or consumed
        "spill_eur_per_kwh": 0.001,           # small penalty on unused surplus
        "terminal_value": 1.0,                # weight of the H2 left in the tank at the horizon end
    },
    "solver": {
        "name": "highs",                      # "highs" (free) or "gurobi" (licence required)
        "horizon_h": 48,                      # h, prediction horizon
        "mip_gap": 0.001,
        "time_limit_s": 30,                   # s per hourly problem
    },
}

# 2. Receding-horizon MILP
REQUIRED = ["time", "pv_kwh", "load_kwh"]
OPTIONAL = ["pv_forecast_kwh", "load_forecast_kwh", "price_eur_per_kwh"]


def read_inputs(path):
    """Hourly input table; forecast columns default to the measured ones (perfect foresight)."""
    if not os.path.exists(path):
        sys.exit(f"Input file not found: {path}  (see README.md for the expected columns)")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"Missing column(s) in {os.path.basename(path)}: {', '.join(missing)}")
    df["time"] = pd.to_datetime(df["time"])
    for c in ("pv_kwh", "load_kwh"):
        df[c] = df[c].astype(float).clip(lower=0.0)
    df["pv_forecast_kwh"] = df.get("pv_forecast_kwh", df["pv_kwh"]).astype(float).clip(lower=0.0)
    df["load_forecast_kwh"] = df.get("load_forecast_kwh", df["load_kwh"]).astype(float).clip(lower=0.0)
    if "price_eur_per_kwh" not in df.columns:
        df["price_eur_per_kwh"] = import_price(df["time"], CONFIG["tariff"])
    return df.reset_index(drop=True)


def import_price(times, tariff):
    band = tariff["high_band"]
    if not band["enabled"]:
        return np.full(len(times), tariff["import_eur_per_kwh"])
    high = times.dt.hour.isin(band["hours"]) & times.dt.dayofweek.isin(band["days"])
    return np.where(high, band["high_eur_per_kwh"], band["low_eur_per_kwh"])


def build_model(cfg):
    """One horizon problem; data enter as mutable parameters so the model is re-solved hourly."""
    p, o, H = cfg["plant"], cfg["objective"], cfg["solver"]["horizon_h"]
    e_el, e_fc, hhv = p["eta_electrolyser"], p["eta_fuel_cell"], p["hhv_kwh_per_kg"]
    Pe, Pf, M = p["electrolyser_kw"], p["fuel_cell_kw"], p["tank_kg"]
    x_out = cfg["tariff"]["export_eur_per_kwh"]

    m = pyo.ConcreteModel("hydra_mpc")
    m.T = pyo.RangeSet(0, H - 1)
    m.pv = pyo.Param(m.T, mutable=True, initialize=0.0)
    m.ld = pyo.Param(m.T, mutable=True, initialize=0.0)
    m.pr = pyo.Param(m.T, mutable=True, initialize=0.0)
    m.s0 = pyo.Param(mutable=True, initialize=0.0)
    m.ue0 = pyo.Param(mutable=True, initialize=0.0)
    m.uf0 = pyo.Param(mutable=True, initialize=0.0)
    m.pr_mean = pyo.Param(mutable=True, initialize=0.0)

    m.ue = pyo.Var(m.T, domain=pyo.Binary)              # electrolyser on/off
    m.uf = pyo.Var(m.T, domain=pyo.Binary)              # fuel cell on/off
    m.pe = pyo.Var(m.T, bounds=(0, Pe))                 # electrolyser input [kW]
    m.pf = pyo.Var(m.T, bounds=(0, Pf))                 # fuel-cell output [kW]
    m.gi = pyo.Var(m.T, domain=pyo.NonNegativeReals)    # grid import [kWh]
    m.gx = pyo.Var(m.T, domain=pyo.NonNegativeReals)    # export or spill [kWh]
    m.s = pyo.Var(m.T, bounds=(0, M))                   # tank level [kg]
    m.se = pyo.Var(m.T, bounds=(0, 1))                  # electrolyser start
    m.sf = pyo.Var(m.T, bounds=(0, 1))                  # fuel-cell start

    prev = lambda var, init, k: init if k == 0 else var[k - 1]
    m.balance = pyo.Constraint(m.T, rule=lambda m, k:
                               m.pv[k] + m.pf[k] + m.gi[k] == m.ld[k] + m.pe[k] + m.gx[k])
    m.el_pv = pyo.Constraint(m.T, rule=lambda m, k: m.pe[k] <= m.pv[k])
    m.el_hi = pyo.Constraint(m.T, rule=lambda m, k: m.pe[k] <= Pe * m.ue[k])
    m.el_lo = pyo.Constraint(m.T, rule=lambda m, k: m.pe[k] >= p["electrolyser_min_load"] * Pe * m.ue[k])
    m.fc_hi = pyo.Constraint(m.T, rule=lambda m, k: m.pf[k] <= Pf * m.uf[k])
    m.fc_lo = pyo.Constraint(m.T, rule=lambda m, k: m.pf[k] >= p["fuel_cell_min_load"] * Pf * m.uf[k])
    m.excl = pyo.Constraint(m.T, rule=lambda m, k: m.ue[k] + m.uf[k] <= 1)
    m.tank = pyo.Constraint(m.T, rule=lambda m, k: m.s[k] == prev(m.s, m.s0, k)
                            + e_el * m.pe[k] / hhv - m.pf[k] / (e_fc * hhv))
    m.st_e = pyo.Constraint(m.T, rule=lambda m, k: m.se[k] >= m.ue[k] - prev(m.ue, m.ue0, k))
    m.st_f = pyo.Constraint(m.T, rule=lambda m, k: m.sf[k] >= m.uf[k] - prev(m.uf, m.uf0, k))

    m.cost = pyo.Objective(sense=pyo.minimize, expr=sum(
        m.pr[k] * m.gi[k] - x_out * m.gx[k] + o["spill_eur_per_kwh"] * m.gx[k]
        + o["start_eur"] * (m.se[k] + m.sf[k])
        + o["cycling_eur_per_kg"] * (e_el * m.pe[k] / hhv + m.pf[k] / (e_fc * hhv))
        for k in m.T) - o["terminal_value"] * m.pr_mean * e_fc * hhv * m.s[H - 1])
    return m


def make_solver(cfg):
    s = cfg["solver"]
    name = {"highs": "appsi_highs", "gurobi": "appsi_gurobi"}.get(s["name"], s["name"])
    opt = pyo.SolverFactory(name)
    if not opt.available(exception_flag=False):
        sys.exit(f"Solver '{s['name']}' is not available (pip install highspy, or gurobipy with a licence)")
    opt.config.time_limit = s["time_limit_s"]
    opt.config.mip_gap = s["mip_gap"]
    opt.config.load_solution = True
    return opt


def run(df, cfg):
    p, H = cfg["plant"], cfg["solver"]["horizon_h"]
    e_el, e_fc, hhv, M = p["eta_electrolyser"], p["eta_fuel_cell"], p["hhv_kwh_per_kg"], p["tank_kg"]
    n = len(df)
    pad = lambda a: np.concatenate([a, np.repeat(a[-1:], H)])     # hold the last value past the end
    fpv, fld, pr = (pad(df[c].to_numpy(float)) for c in
                    ("pv_forecast_kwh", "load_forecast_kwh", "price_eur_per_kwh"))
    model, opt = build_model(cfg), make_solver(cfg)
    s, ue, uf, rows, t0 = p["tank_initial_kg"], 0, 0, [], time.perf_counter()

    for t in range(n):
        for k in range(H):
            model.pv[k], model.ld[k], model.pr[k] = fpv[t + k], fld[t + k], pr[t + k]
        model.s0, model.ue0, model.uf0 = s, ue, uf
        model.pr_mean = float(pr[t:t + H].mean())
        opt.solve(model)

        # apply the first hour on the measured data, within what the plant can physically do
        pv, ld = df.at[t, "pv_kwh"], df.at[t, "load_kwh"]
        pe = min(max(pyo.value(model.pe[0]), 0.0), pv, (M - s) * hhv / e_el)
        pf = min(max(pyo.value(model.pf[0]), 0.0), s * e_fc * hhv)
        ue, uf = int(pe > 1e-6), int(pf > 1e-6)
        s = min(max(s + e_el * pe / hhv - pf / (e_fc * hhv), 0.0), M)
        net = ld + pe - pv - pf
        gi, gx = max(net, 0.0), max(-net, 0.0)
        rows.append((df.at[t, "time"], round(pe, 4), round(pf, 4), round(s, 4),
                     round(100 * s / M if M > 0 else 0.0, 2), round(gi, 4), round(gx, 4),
                     round(gi * df.at[t, "price_eur_per_kwh"]
                           - gx * cfg["tariff"]["export_eur_per_kwh"], 4)))
        if (t + 1) % max(1, n // 10) == 0 or t == n - 1:
            print(f"  hour {t + 1:5d}/{n}  tank {s:6.2f} kg  ({time.perf_counter() - t0:5.0f} s)")

    return pd.DataFrame(rows, columns=["time", "electrolyser_kw", "fuel_cell_kw", "tank_kg",
                                       "tank_soc_pct", "grid_import_kwh", "grid_export_kwh",
                                       "grid_cost_eur"])


# 3. Run
def main():
    df = read_inputs(INPUT_FILE)
    print(f"HYDRA-MPC {__version__}: {len(df)} h, horizon {CONFIG['solver']['horizon_h']} h, "
          f"solver {CONFIG['solver']['name']}")
    out = run(df, CONFIG)
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    out.to_csv(OUTPUT_FILE, index=False)
    pv, ld = df["pv_kwh"].sum(), df["load_kwh"].sum()
    imp = out["grid_import_kwh"].sum()
    print(f"\nPV {pv:,.0f} kWh | load {ld:,.0f} kWh | import {imp:,.0f} kWh | "
          f"self-sufficiency {100 * (1 - imp / ld) if ld else 0:.1f} % | "
          f"grid cost {out['grid_cost_eur'].sum():,.2f} EUR")
    print(f"wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
