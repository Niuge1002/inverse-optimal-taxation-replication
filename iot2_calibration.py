"""Delta-R scenario calculation for the laboratory vote slope.
usage: python3 iot2_calibration.py <data_dir> <out_dir>
Koster et al. (2022) apply the logistic slope s = 1.4 to relative gains SUMMED over a
ten-round game; a per-round (or per-year) change therefore maps to an effective slope of
roughly 10 x 1.4 = 14 if each year is treated as one round.  The mapping of laboratory
units to annual tax reforms is not identified; we report the curvature ratio
sigma'(s dR)/sigma'(0) for a grid of slopes as a scenario map, not as a calibration."""
import os, sys, json
import numpy as np, pandas as pd
DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
twc = pd.read_csv(f"{DATA}/tw_comp_panel.csv")
npa = twc[twc.MEASURE == "NPATR"].pivot_table(index=["REF_AREA", "TIME_PERIOD"], columns="INCOME_PRINCIPAL", values="OBS_VALUE")
dr = []
for c in sorted(set(npa.index.get_level_values(0)) - {"OECD_REP"}):
    s = npa.loc[c].sort_index()
    for col in ["AW67", "AW100", "AW167"]:
        if col not in s: continue
        v = s[col].dropna() / 100
        for k, lab in ((1, "annual"), (5, "five_year")):
            for yr in v.index:
                if yr - k in v.index:   # explicit calendar-year differences (no row shifts)
                    dr.append(dict(country=c, level=col, horizon=lab, year=int(yr), dR=-(v[yr] - v[yr - k])))
DR = pd.DataFrame(dr); DR.to_csv(f"{OUT}/deltaR_reforms.csv", index=False)
sig = lambda x: 1 / (1 + np.exp(-x)); ds = lambda x: sig(x) * (1 - sig(x)) / 0.25
out = {}
for hz, g in DR.groupby("horizon"):
    a = np.abs(g.dR.values)
    row = dict(n=int(len(a)), med_abs_dR=float(np.median(a)), p95_abs_dR=float(np.quantile(a, .95)), max_abs_dR=float(a.max()))
    for s in (1.4, 14, 50, 150):
        row[f"ratio_med_s{s}"] = float(ds(s * np.median(a))); row[f"ratio_p95_s{s}"] = float(ds(s * np.quantile(a, .95)))
    out[hz] = row
json.dump(out, open(f"{OUT}/deltaR_scenarios.json", "w"), indent=1)
print(json.dumps(out, indent=1))
