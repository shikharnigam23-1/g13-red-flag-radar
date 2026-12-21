"""Build the dashboard's derived score file (app/data/scores.csv.gz).

Usage (from the project root, after running notebooks/01_...ipynb):
    python src/g13/build_scores.py

It refits the India-weighted Altman Z'' logit exactly as in Notebook 1, section 2
(healthy firms at t, distress within 2 years, train FY2000-2015, winsorised at the
training-year 1st/99th percentiles), checks the coefficients against
reports/tables/t2a_altman_india_coefs.csv, and scores every firm-year FY2000-2025.

Only derived scores and labels are written (no raw Prowess fields), so the file can
be shared with the dashboard. Colour bands:
  Altman Z'' (EM version): red < 1.10 (distress zone), amber 1.10-2.60 (grey), green > 2.60
  Beneish M: red > -1.78 (Beneish 1999 cut-off), amber -2.22 to -1.78 (the 8-variable
             cut-off often quoted), green < -2.22
  India risk (probability of distress within 2 years): red above the probability at which
             the India model flags as many training firm-years as Altman's distress zone
             (the same like-for-like rule as the RQ4 backtest); amber above half that.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
OUT = ROOT / "app/data"
OUT.mkdir(parents=True, exist_ok=True)
Z_VARS = ["x1", "x2", "x3", "x4"]

panel = pd.read_csv(PROC / "panel_firm_year_v3.csv", low_memory=False).sort_values(["co_code", "fy"])
ibbi = pd.read_csv(PROC / "ibbi_matched_to_panel.csv", parse_dates=["cirp_start"])
manip = pd.read_csv(PROC / "manipulation_firm_years_v2.csv")

# Target, as in Notebook 1 section 0
g1, g2 = panel.groupby("co_code").shift(-1), panel.groupby("co_code").shift(-2)
ok1, ok2 = (g1.fy - panel.fy) == 1, (g2.fy - panel.fy) == 2
panel["distress_2y"] = np.where(ok1 & ok2, ((g1.distress == 1) | (g2.distress == 1)).astype(float), np.nan)
healthy = (panel.distress == 0) & ~(panel.icr < 1) & (panel.nw > 0)
panel["healthy"] = healthy
dz_raw = panel[healthy & panel.fy.between(2000, 2023) & panel.distress_2y.notna()].dropna(subset=Z_VARS + ["z2"])

tr0 = dz_raw[dz_raw.fy <= 2015]
lims = {c: tr0[c].quantile([0.01, 0.99]).values for c in Z_VARS}
def clip(df):
    df = df.copy()
    for c in Z_VARS:
        df[c] = df[c].clip(*lims[c])
    return df

tr = clip(tr0).assign(y=lambda x: x.distress_2y.astype(int))
fit = sm.Logit(tr.y, sm.add_constant(tr[Z_VARS])).fit(disp=0, cov_type="cluster",
                                                        cov_kwds={"groups": tr.co_code}, maxiter=200)

# Check against Notebook 1's table
t2a = pd.read_csv(ROOT / "reports/tables/t2a_altman_india_coefs.csv", index_col=0)
assert np.allclose(fit.params[Z_VARS].round(3).values, t2a["India coef (raw)"].values, atol=1e-3), \
    "coefficients differ from Notebook 1 (t2a) - re-run notebooks/01 first"

# Score all firm-years with the training limits
s = panel[panel.fy.between(2000, 2025)].copy()
ok = s[Z_VARS].notna().all(axis=1)
s.loc[ok, "p_india"] = fit.predict(sm.add_constant(clip(s.loc[ok])[Z_VARS], has_constant="add"))

# Red-zone threshold: match the share of training firm-years in Altman's distress zone
tr_p = fit.predict(sm.add_constant(tr[Z_VARS]))
share = (tr.z2 < 1.10).mean()
red_cut = float(np.quantile(tr_p, 1 - share))
amber_cut = red_cut / 2

def band(x, red, amber, higher_is_risk=True):
    if pd.isna(x):
        return ""
    if higher_is_risk:
        return "red" if x >= red else "amber" if x >= amber else "green"
    return "red" if x < red else "amber" if x < amber else "green"

s["india_band"] = [band(x, red_cut, amber_cut) for x in s.p_india]
s["z_band"] = [band(x, 1.10, 2.60, higher_is_risk=False) for x in s.z2]
s["m_band"] = [band(x, -1.78, -2.22) for x in s.m_score]

first_cirp = ibbi.sort_values("cirp_start").drop_duplicates("co_code")[["co_code", "cirp_start"]]
s = s.merge(first_cirp, on="co_code", how="left")
s["cirp_year"] = np.where(s.cirp_start.notna(),
                          np.where(s.cirp_start.dt.month <= 3, s.cirp_start.dt.year, s.cirp_start.dt.year + 1), np.nan)
s = s.merge(manip[["co_code", "fy"]].drop_duplicates().assign(manip_case=1), on=["co_code", "fy"], how="left")
s["manip_case"] = s.manip_case.fillna(0).astype(int)

cols = ["co_code", "company", "fy", "industry", "regime", "listed_now", "z2", "m_score", "p_india",
        "z_band", "m_band", "india_band", "distress", "healthy", "cirp_year", "manip_case"]
out = s[cols].copy()
out["z2"] = out.z2.round(3); out["m_score"] = out.m_score.round(3); out["p_india"] = out.p_india.round(4)
out["healthy"] = out.healthy.astype(int)
out.to_csv(OUT / "scores.csv.gz", index=False, compression="gzip")

meta = {"model": "India-weighted Altman Z'' logit, train FY2000-2015 (Notebook 1, RQ2)",
        "coefficients": {k: round(float(v), 4) for k, v in fit.params.items()},
        "red_cut": round(red_cut, 4), "amber_cut": round(amber_cut, 4),
        "altman_zone_share_train": round(float(share), 4),
        "firms": int(out.co_code.nunique()), "firm_years": int(len(out))}
(OUT / "scores_meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
