"""Generator for notebooks/01_rq1_rq3_model_fit_and_regimes.ipynb (21 Dec 2026, after the critical review).
Run from the project root: python src/g13/notebook_builders/make_nb01.py, then run the notebook from notebooks/."""
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Group 13: Do Western red-flag models fit India? (RQ1–RQ3), version 2

**Notebook 1 of 2.** Uses the firm-year panel built by `build_panel_v3.py` from CMIE Prowess (FY1999–2025).

| RQ | Question | Section |
|---|---|---|
| RQ1 Fit | How well do the original Altman Z″ and Beneish M flag Indian distress and manipulation? | 1 |
| RQ2 Recalibrate | Does re-estimating them on Indian data predict better on unseen years, and against which benchmarks? | 2 |
| RQ3 Stability | Do the model weights change across India's four regimes, is the change significant, and does it matter for prediction? | 3 |

**What changed from version 1** (details in `CHANGELOG.md`)
1. Working capital / TA now uses Prowess's own net working capital field. The old version mixed an old-format current-assets field with a new-format current-liabilities field, so WC/TA fell from a median 0.13 to 0.04 in FY2011 purely because of the Revised Schedule VI format.
2. Coefficients are also shown per 1 standard deviation, so ratios on different scales can be compared.
3. New external target: insolvency (CIRP) admissions from IBBI, 2016 onward.
4. New benchmarks: EBIT/TA alone, an Ohlson-type and a Zmijewski-type logit, a Shumway-type model with market variables, and the India model with size and industry controls.
5. Winsorising limits for out-of-sample tests come from the training years only.
6. RQ3 adds a prediction test (does a model from the last regime predict the next one worse than a pooled model?) and an Ind AS test.
7. Beneish: reasons for missing scores, a penalised and a 3-index model, a full grade-A test, and an accruals-only score.
8. The top-500 robustness sample is ranked by market capitalisation at the end of March.

**Targets**
- *Distress:* a firm that is **healthy in year t** (not distressed, interest cover ≥ 1, net worth positive) and becomes distressed in **t+1 or t+2**. Distress = net worth ≤ 0 with negative retained profits (SICA "sick" test) or interest cover below 1 two years running. Starting from healthy firms stops EBIT/TA from predicting the label mechanically.
- *Insolvency (external check):* the firm's CIRP starts within 2 years after its March year-end (IBBI data, 2016 onward).
- *Manipulation:* the 213 misstated firm-years of 56 firms in `manipulation_firm_years_v2.csv` (SEBI orders, scandals, restatements).

Every number in the report should be reproducible by running this notebook top to bottom.
""")

code(r"""
# Colab: put the files from data/processed in one Drive folder and set G13_DATA, e.g.
#   from google.colab import drive; drive.mount('/content/drive')
#   import os; os.environ['G13_DATA'] = '/content/drive/MyDrive/g13-red-flag-radar/data/processed'
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
pd.set_option("display.width", 170); pd.set_option("display.max_columns", 30)

DATA_DIR = os.environ.get("G13_DATA", "../data/processed")
OUT_DIR = os.environ.get("G13_OUT", "../reports/tables"); os.makedirs(OUT_DIR, exist_ok=True)
FIG_DIR = os.environ.get("G13_FIG", "../reports/figures"); os.makedirs(FIG_DIR, exist_ok=True)
panel = pd.read_csv(f"{DATA_DIR}/panel_firm_year_v3.csv", low_memory=False)
manip = pd.read_csv(f"{DATA_DIR}/manipulation_firm_years_v2.csv")
ibbi = pd.read_csv(f"{DATA_DIR}/ibbi_matched_to_panel.csv", parse_dates=["cirp_start"])
mret = pd.read_csv(f"{DATA_DIR}/monthly_returns.csv")
REGIMES = ["2000-07", "2008-15", "2016-19", "2020-25"]
print(f"{len(panel):,} firm-years, {panel.co_code.nunique():,} firms, FY{panel.fy.min()}–{panel.fy.max()}")
print(f"{len(manip)} manipulation firm-years, {manip.co_code.nunique()} firms; {ibbi.co_code.nunique()} IBBI firms")
""")

md(r"""
## 0. Sample, variables and the working-capital fix

- FY2000–2023 are prediction years for distress (FY2024–25 have no full 2-year outcome window). Beneish uses FY2000–2025.
- Ratios are winsorised at the 1st and 99th percentile. For out-of-sample tests the limits come from the training years only.
- The chart below shows why working capital was rebuilt.
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.6))
med = panel.groupby("fy")[["x1_old", "x1"]].median()
ax.plot(med.index, med.x1_old, "o-", c="#d62728", label="Version 1: current assets − current liabilities (mixed formats)")
ax.plot(med.index, med.x1, "o-", c="#1f77b4", label="Version 2: Prowess net working capital field")
ax.axvline(2011, ls=":", c="grey"); ax.text(2011.2, med.values.max(), "Revised Schedule VI", fontsize=9, color="dimgrey", va="top")
ax.set(title="Median working capital / total assets", xlabel="Fiscal year"); ax.legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/f0_wc_fix.png", dpi=160); plt.show()
med.round(3).to_csv(f"{OUT_DIR}/t0b_wc_fix.csv")
""")

code(r"""
Z_VARS = ["x1", "x2", "x3", "x4"]                       # WC/TA, RE/TA, EBIT/TA, BVE/TL
M_VARS = ["dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi"]
NAMES = {"x1": "Working capital / TA", "x2": "Retained earnings / TA", "x3": "EBIT / TA",
         "x4": "Book equity / liabilities", "dsri": "DSRI receivables", "gmi": "GMI gross margin",
         "aqi": "AQI asset quality", "sgi": "SGI sales growth", "depi": "DEPI depreciation",
         "sgai": "SGAI SG&A", "tata": "TATA accruals", "lvgi": "LVGI leverage",
         "nita": "Net income / TA", "tlta": "Total liabilities / TA", "size": "Size (log TA vs year median)",
         "futl": "Operating cash flow / liabilities", "intwo": "Loss in both of last 2 years",
         "oeneg": "Liabilities > assets", "chin": "Change in net income",
         "rsize": "Relative market size", "exret": "Past 12-month excess return", "sigma": "Return volatility"}

def winsor(df, cols, ref=None, lo=0.01, hi=0.99):
    # clip each column at the 1st/99th percentile of `ref` (default: df itself)
    ref = df if ref is None else ref
    df = df.copy()
    for c in cols:
        a, b = ref[c].quantile([lo, hi]); df[c] = df[c].clip(a, b)
    return df

panel = panel.sort_values(["co_code", "fy"])
g1, g2 = panel.groupby("co_code").shift(-1), panel.groupby("co_code").shift(-2)
lag = panel.groupby("co_code").shift(1)
ok1, ok2 = (g1.fy - panel.fy) == 1, (g2.fy - panel.fy) == 2
okl = (panel.fy - lag.fy) == 1
panel["distress_2y"] = np.where(ok1 & ok2, ((g1.distress == 1) | (g2.distress == 1)).astype(float), np.nan)

# Benchmark variables (Ohlson 1980, Zmijewski 1984, Shumway 2001). CL/CA is left out: the
# current-liabilities field changes definition in FY2011.
panel["nita"] = panel.pat / panel.ta
panel["tlta"] = panel.liab / panel.ta
panel["size"] = np.log(panel.ta) - np.log(panel.ta).groupby(panel.fy).transform("median")
panel["futl"] = panel.cfo / panel.liab.where(panel.liab > 0)
panel["intwo"] = ((panel.pat < 0) & (lag.pat < 0) & okl).astype(float)
panel["oeneg"] = (panel.liab > panel.ta).astype(float)
panel["chin"] = np.where(okl, (panel.pat - lag.pat) / (panel.pat.abs() + lag.pat.abs()).replace(0, np.nan), np.nan)

# Market variables at the end of March of year t (Shumway 2001): relative size, past 12-month
# return minus the equal-weight market, monthly return volatility over those 12 months.
mret["fy"] = np.where(mret.ym % 100 <= 3, mret.ym // 100, mret.ym // 100 + 1)
mret["lr"] = np.log1p(mret.ret)
mk = mret.groupby("ym").ret.mean().rename("mkt")
mret = mret.join(mk, on="ym")
mret["lmk"] = np.log1p(mret.mkt)
yr = mret.groupby(["co_code", "fy"]).agg(n=("ret", "count"), lr=("lr", "sum"), lmk=("lmk", "sum"), sigma=("ret", "std")).reset_index()
mar = mret[mret.ym % 100 == 3][["co_code", "fy", "mcap"]]
mar = mar[mar.mcap > 0]
mar["rsize"] = np.log(mar.mcap / mar.groupby("fy").mcap.transform("sum"))
mvars = yr[yr.n >= 6].merge(mar, on=["co_code", "fy"])
mvars["exret"] = mvars.lr - mvars.lmk
panel = panel.merge(mvars[["co_code", "fy", "rsize", "exret", "sigma", "mcap"]], on=["co_code", "fy"], how="left")

# IBBI insolvency target: CIRP starts within 2 years after the March year-end of FY t
first_cirp = ibbi.sort_values("cirp_start").drop_duplicates("co_code")[["co_code", "cirp_start"]]
panel = panel.merge(first_cirp, on="co_code", how="left")
yend = pd.to_datetime(panel.fy.astype(str) + "-03-31")
panel["cirp_2y"] = ((panel.cirp_start > yend) & (panel.cirp_start <= yend + pd.DateOffset(years=2))).astype(int)
panel["in_cirp"] = panel.cirp_start <= yend

# Industry groups for controls: the 25 largest Prowess industries, the rest pooled
top_ind = panel.industry.value_counts().index[:25]
panel["ind_grp"] = np.where(panel.industry.isin(top_ind), panel.industry, "Other")

healthy = (panel.distress == 0) & ~(panel.icr < 1) & (panel.nw > 0)
B_VARS = ["nita", "tlta", "size", "futl", "intwo", "oeneg", "chin", "rsize", "exret", "sigma"]
dz_raw = panel[healthy & panel.fy.between(2000, 2023) & panel.distress_2y.notna()].dropna(subset=Z_VARS + ["z2"]).copy()
dz = winsor(dz_raw, Z_VARS + B_VARS)
dz["y"] = dz.distress_2y.astype(int)

d = panel[(panel.fy >= 2000) & (panel.fy <= 2025)].copy()
dm = d.merge(manip[["co_code", "fy", "grade"]].assign(manip=1), on=["co_code", "fy"], how="left")
dm["manip"] = dm.manip.fillna(0).astype(int)
dm_all = dm.copy()
dm = dm.dropna(subset=M_VARS + ["m_score"])
dm = winsor(dm, M_VARS)

summary = dz.groupby("regime", observed=True).agg(firm_years=("y", "size"), firms=("co_code", "nunique"),
                                                   distress_within_2y=("y", "sum"), rate=("y", "mean"))
summary["manip_years_scored"] = dm[dm.manip == 1].groupby("regime", observed=True).size()
summary.loc["All"] = [len(dz), dz.co_code.nunique(), dz.y.sum(), dz.y.mean(), dm.manip.sum()]
summary.round(3).to_csv(f"{OUT_DIR}/t0_sample.csv"); summary.round(3)
""")

md(r"""
## 1. RQ1 Fit: the original models on Indian firms

**Altman Z″ (emerging-market version):** Z″ = 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4, distress zone below 1.10.
**Beneish M:** published 8-index weights, flag above −1.78.

AUC: 0.5 = coin toss, 1 = perfect ranking. Hit rate = share of bad cases flagged; false-alarm rate = share of good cases flagged. The accruals index alone (TATA) is added as a simple reference for Beneish.
""")

code(r"""
def fit_stats(y, score, flag):
    y = np.asarray(y); flag = np.asarray(flag).astype(bool)
    return pd.Series({"n": len(y), "events": int(y.sum()), "AUC": roc_auc_score(y, score),
                      "hit_rate": flag[y == 1].mean(), "false_alarm": flag[y == 0].mean()})

rows = []
for r in REGIMES + ["All"]:
    g = dz if r == "All" else dz[dz.regime == r]
    rows.append(fit_stats(g.y, -g.z2, g.z2 < 1.10).rename(("Altman Z''", r)))
    h = dm if r == "All" else dm[dm.regime == r]
    if h.manip.sum() >= 5:
        rows.append(fit_stats(h.manip, h.m_score, h.m_score > -1.78).rename(("Beneish M", r)))
rows.append(fit_stats(dm.manip, dm.tata, dm.tata > dm.tata.quantile(.75)).rename(("Accruals (TATA) only, top quartile", "All")))
t1 = pd.DataFrame(rows); t1.index.names = ["model", "regime"]
t1.round(3).to_csv(f"{OUT_DIR}/t1_rq1_original_fit.csv"); t1.round(3)
""")

md(r"""
### 1b. External check: does the score rank real insolvency cases?

The accounting distress label is broad (about a fifth of firm-years). Here the target is an IBBI insolvency admission (CIRP) within 2 years, FY2015–2022, firms not already in CIRP. We report it for all firms and for firms that look healthy at t.
""")

code(r"""
ib = panel[panel.fy.between(2015, 2022) & ~panel.in_cirp].dropna(subset=["z2"])
ibh = ib[(ib.distress == 0) & ~(ib.icr < 1) & (ib.nw > 0)]
dist_firms = panel[(panel.distress == 1) & panel.fy.between(2015, 2022)].co_code.unique()
t1b = pd.DataFrame([
    {"sample": "All firms", "firm_years": len(ib), "CIRP events": int(ib.cirp_2y.sum()),
     "Z'' AUC": roc_auc_score(ib.cirp_2y, -ib.z2),
     "label hit rate": ib[ib.cirp_2y == 1].distress.mean(), "label false alarm": ib[ib.cirp_2y == 0].distress.mean()},
    {"sample": "Healthy at t", "firm_years": len(ibh), "CIRP events": int(ibh.cirp_2y.sum()),
     "Z'' AUC": roc_auc_score(ibh.cirp_2y, -ibh.z2), "label hit rate": np.nan, "label false alarm": np.nan},
]).set_index("sample")
share = pd.Series(dist_firms).isin(first_cirp.co_code).mean()
print(f"Firms labelled distressed in FY2015–22 that ever entered CIRP: {share:.1%}")
t1b.round(3).to_csv(f"{OUT_DIR}/t1b_ibbi_external.csv"); t1b.round(3)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, (title, y, s) in zip(ax, [("Altman Z'' → distress within 2 years", dz.y, -dz.z2),
                                ("Beneish M → manipulation year", dm.manip, dm.m_score)]):
    fpr, tpr, _ = roc_curve(y, s)
    a.plot(fpr, tpr, lw=2, label=f"Original model, AUC {roc_auc_score(y, s):.2f}")
    a.plot([0, 1], [0, 1], "--", c="grey", lw=1, label="Coin toss")
    a.set(title=title, xlabel="False-alarm rate", ylabel="Hit rate"); a.legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/f1_rq1_roc.png", dpi=160); plt.show()
""")

md(r"""
## 2. RQ2 Recalibrate: India re-estimated models, tested out of sample

- **Altman:** logit of distress within 2 years on the same four ratios. Train on FY2000–2015 (outcomes up to FY2017), test on FY2018–2023, so no test outcome is seen in training. Winsorising limits come from the training years.
- **Why logit, not Altman's discriminant analysis:** logit gives probabilities, does not assume normal ratios with equal covariance (Indian ratios are heavily skewed), and allows clustered standard errors and formal tests (Ohlson 1980).
- **Benchmarks**, all re-estimated on the same training years: EBIT/TA alone; Ohlson-type (size, liabilities/TA, WC/TA, NI/TA, cash flow/liabilities, two-year loss, change in NI; liabilities > assets is always false for healthy firms and CL/CA breaks in FY2011, so both are left out); Zmijewski-type (NI/TA, liabilities/TA); the India model plus size and industry controls; and a Shumway-type hazard model adding market variables (only for firms with share prices).
- Standard errors are clustered by firm. AUCs are compared on the **same test rows** with a DeLong test.
""")

code(r"""
def logit(df, y, X, cluster="co_code"):
    Xc = sm.add_constant(df[X], has_constant="add")
    return sm.Logit(df[y], Xc).fit(disp=0, cov_type="cluster", cov_kwds={"groups": df[cluster]}, maxiter=200)

def delong(y, s1, s2):
    # DeLong (1988) test for two correlated AUCs; returns auc1, auc2, z, p
    y = np.asarray(y); pos, neg = y == 1, y == 0
    def comps(s):
        s = np.asarray(s); X, Y = s[pos], s[neg]
        order = np.sort(Y)
        v10 = (np.searchsorted(order, X, "left") + np.searchsorted(order, X, "right")) / 2 / len(Y)
        orderX = np.sort(X)
        v01 = 1 - (np.searchsorted(orderX, Y, "left") + np.searchsorted(orderX, Y, "right")) / 2 / len(X)
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(s1); a2, v10b, v01b = comps(s2)
    s10 = np.cov(np.vstack([v10a, v10b])); s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / pos.sum() + s01 / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var); return a1, a2, z, 2 * stats.norm.sf(abs(z))

def dummies(df, col, ref):
    return pd.get_dummies(df[col], prefix="IND", dtype=float).drop(columns=f"IND_{ref}", errors="ignore")

# Train / test split with training-only winsorising
tr0 = dz_raw[dz_raw.fy <= 2015]; te0 = dz_raw[dz_raw.fy >= 2018]
ALLV = Z_VARS + B_VARS
tr = winsor(tr0, ALLV, ref=tr0).assign(y=lambda x: x.distress_2y.astype(int))
te = winsor(te0, ALLV, ref=tr0).assign(y=lambda x: x.distress_2y.astype(int))
IND = dummies(pd.concat([tr, te]), "ind_grp", "Other").columns
tr = pd.concat([tr, dummies(tr, "ind_grp", "Other").reindex(columns=IND, fill_value=0)], axis=1)
te = pd.concat([te, dummies(te, "ind_grp", "Other").reindex(columns=IND, fill_value=0)], axis=1)

SPECS = {
    "India Z'' (4 ratios)": Z_VARS,
    "EBIT/TA only": ["x3"],
    "Ohlson-type": ["size", "tlta", "x1", "nita", "futl", "intwo", "chin"],   # OENEG is always 0 for healthy firms
    "Zmijewski-type": ["nita", "tlta"],
    "India Z'' + size + industry": Z_VARS + ["size"] + list(IND),
}
fits, preds = {}, pd.DataFrame(index=te.index)
for name, X in SPECS.items():
    trn = tr.dropna(subset=X)
    fits[name] = logit(trn, "y", X)
    preds[name] = fits[name].predict(sm.add_constant(te[X], has_constant="add"))
preds["Original Z''"] = -te.z2
m_z = fits["India Z'' (4 ratios)"]

common = preds.dropna().index
rows = []
for name in preds.columns:
    a_m, a_o, zst, p = delong(te.loc[common, "y"], preds.loc[common, name], preds.loc[common, "Original Z''"])
    a_i, _, z2s, p2 = delong(te.loc[common, "y"], preds.loc[common, name], preds.loc[common, "India Z'' (4 ratios)"])
    rows.append({"model": name, "test AUC": a_m, "vs original Z'': p": np.nan if name == "Original Z''" else p,
                 "vs India Z'': p": np.nan if name == "India Z'' (4 ratios)" else p2})
t2 = pd.DataFrame(rows).set_index("model").sort_values("test AUC", ascending=False)
t2.insert(0, "test events", int(te.loc[common, "y"].sum())); t2.insert(0, "test rows", len(common))
print(m_z.summary2().tables[1].round(3))
t2.round(4).to_csv(f"{OUT_DIR}/t2_rq2_out_of_sample.csv"); t2.round(3)
""")

md(r"""
### 2b. Adding market variables (Shumway-type hazard model)

Only firms with share prices at the end of March have market variables, so all models are re-scored on that subset.
""")

code(r"""
MKT = ["nita", "tlta", "rsize", "exret", "sigma"]
trm = tr.dropna(subset=MKT + Z_VARS); tem = te.dropna(subset=MKT + Z_VARS)
fits["Shumway-type (accounting + market)"] = logit(trm, "y", MKT)
fits["India Z'' + market"] = logit(trm, "y", Z_VARS + ["rsize", "exret", "sigma"])
sc = pd.DataFrame({"Original Z''": -tem.z2,
                   "India Z'' (4 ratios)": m_z.predict(sm.add_constant(tem[Z_VARS], has_constant="add")),
                   "Shumway-type (accounting + market)": fits["Shumway-type (accounting + market)"].predict(sm.add_constant(tem[MKT], has_constant="add")),
                   "India Z'' + market": fits["India Z'' + market"].predict(sm.add_constant(tem[Z_VARS + ["rsize", "exret", "sigma"]], has_constant="add"))})
rows = []
for name in sc:
    a, _, _, p = delong(tem.y, sc[name], sc["India Z'' (4 ratios)"])
    rows.append({"model": name, "test rows": len(tem), "test events": int(tem.y.sum()), "test AUC": a,
                 "vs India Z'': p": np.nan if name == "India Z'' (4 ratios)" else p})
t2m = pd.DataFrame(rows).set_index("model")
t2m.round(4).to_csv(f"{OUT_DIR}/t2m_rq2_market_models.csv"); t2m.round(3)
""")

md(r"""
### 2c. Coefficients on one scale, and with controls

Raw logit coefficients depend on each ratio's units (book equity / liabilities runs from about −1 to over 100), so we also show the effect of a **1 standard-deviation** move. Altman's published weights are discriminant weights for *safety*; multiplied by the ratio's standard deviation they show how much each ratio moves the published score. Signs for India distress should be negative.

The controls model adds firm size and 25 industry dummies, estimated on all years (FY2000–2023) with year dummies too, to check that the ratios still matter once size, industry and year are held fixed.
""")

code(r"""
pub_z = {"x1": 6.56, "x2": 3.26, "x3": 6.72, "x4": 1.05}
sd = tr[Z_VARS].std()
t2a = pd.DataFrame({"India coef (raw)": m_z.params[Z_VARS], "p-value": m_z.pvalues[Z_VARS],
                    "India coef per 1 s.d.": m_z.params[Z_VARS] * sd,
                    "Published weight": pd.Series(pub_z), "Published weight per 1 s.d.": pd.Series(pub_z) * sd})
t2a["India share of |s.d. effects|"] = t2a["India coef per 1 s.d."].abs() / t2a["India coef per 1 s.d."].abs().sum()
t2a["Published share"] = t2a["Published weight per 1 s.d."].abs() / t2a["Published weight per 1 s.d."].abs().sum()
t2a.index = [NAMES[i] for i in t2a.index]

# Controls: size + industry + year dummies, all years
dc = winsor(dz_raw, Z_VARS + ["size"]).assign(y=lambda x: x.distress_2y.astype(int))
dc = pd.concat([dc, dummies(dc, "ind_grp", "Other"), pd.get_dummies(dc.fy, prefix="fy", dtype=float).iloc[:, 1:]], axis=1)
ctrl_cols = Z_VARS + ["size"] + [c for c in dc.columns if c.startswith("IND_") or c.startswith("fy_")]
m_c = logit(dc, "y", ctrl_cols)
sd_all = dc[Z_VARS + ["size"]].std()
t2c = pd.DataFrame({"coef per 1 s.d.": m_c.params[Z_VARS + ["size"]] * sd_all, "p-value": m_c.pvalues[Z_VARS + ["size"]]})
t2c.index = [NAMES[i] for i in t2c.index]
t2a.round(3).to_csv(f"{OUT_DIR}/t2a_altman_india_coefs.csv"); t2c.round(4).to_csv(f"{OUT_DIR}/t2c_altman_with_controls.csv")
display(t2a.round(3)); t2c.round(3)
""")

md(r"""
### 2d. Out-of-sample check on real insolvency cases

The models above are trained on the accounting label (FY2000–2015). Here they are scored on FY2016–2022 against the IBBI target, so the gain is tested on a label we did not build.
""")

code(r"""
ibt0 = panel[panel.fy.between(2016, 2022) & ~panel.in_cirp].dropna(subset=Z_VARS + ["z2"] + SPECS["Ohlson-type"])
ibt = winsor(ibt0, ALLV, ref=tr0)
ibt = pd.concat([ibt, dummies(ibt, "ind_grp", "Other").reindex(columns=IND, fill_value=0)], axis=1)
rows = []
for samp, g in [("All firms", ibt), ("Healthy at t", ibt[(ibt.distress == 0) & ~(ibt.icr < 1) & (ibt.nw > 0)])]:
    s_org = -g.z2
    for name, X in SPECS.items():
        s = fits[name].predict(sm.add_constant(g[X], has_constant="add"))
        a, a0, _, p = delong(g.cirp_2y, s, s_org)
        rows.append({"sample": samp, "model": name, "rows": len(g), "CIRP events": int(g.cirp_2y.sum()),
                     "AUC": a, "original Z'' AUC": a0, "DeLong p vs original": p})
t2d = pd.DataFrame(rows).set_index(["sample", "model"])
t2d.round(4).to_csv(f"{OUT_DIR}/t2d_ibbi_out_of_sample.csv"); t2d.round(3)
""")

md(r"""
### 2e. Beneish M re-estimated

Manipulation cases are few, so we use Beneish's design: each manipulation year is matched to 3 clean firm-years from the same year and industry, closest in total assets. Train FY2000–2015, test FY2016–2025. With about 110 training cases, 8 free coefficients is a lot, so we also fit a penalised (ridge) logit and a 3-index model (DSRI, SGI, TATA: the indices with the largest weights in Beneish 1999).

First: why 50 of the 213 manipulation years have no M-score.
""")

code(r"""
mi = dm_all[dm_all.manip == 1]
miss = mi[M_VARS].isna()
why = pd.Series({"scored": int(mi.m_score.notna().sum()), "no score": int(mi.m_score.isna().sum()),
                 **{f"missing {NAMES[v]}": int(miss[v].sum()) for v in M_VARS},
                 "missing previous year (first year in data)": int((mi.dsri.isna() & mi.sgi.isna()).sum())})
nos = mi[mi.m_score.isna()]
print(f"{len(manip)} listed manipulation years; {len(mi)} fall in the panel's FY2000–2025 rows")
print(why.to_string()); print("\nUnscored manipulation years by firm (Prowess code):"); print(nos.co_code.value_counts().head(10).to_string())
why.to_csv(f"{OUT_DIR}/t2e0_beneish_missing.csv")
""")

code(r"""
def match_controls(df, k=3):
    cases = df[df.manip == 1]; pool = df[df.manip == 0]
    pool = pool[~pool.co_code.isin(set(cases.co_code))]
    out = []
    for _, c in cases.iterrows():
        cand = pool[(pool.fy == c.fy) & (pool.industry == c.industry)]
        if len(cand) < k: cand = pool[pool.fy == c.fy]           # fall back to same year only
        cand = cand.assign(gap=(np.log(cand.ta) - np.log(c.ta)).abs()).nsmallest(k, "gap")
        out.append(cand.drop(columns="gap"))
    return pd.concat([cases] + out, ignore_index=True)

mm = match_controls(dm)
print(f"Matched sample: {mm.manip.sum()} manipulation years + {(mm.manip == 0).sum()} controls")
trb, teb = mm[mm.fy <= 2015], mm[mm.fy >= 2016]
m_b = logit(trb, "manip", M_VARS)
M3 = ["dsri", "sgi", "tata"]
m_b3 = logit(trb, "manip", M3)
scl = StandardScaler().fit(trb[M_VARS])
ridge = LogisticRegressionCV(Cs=20, cv=5, scoring="roc_auc", max_iter=2000).fit(scl.transform(trb[M_VARS]), trb.manip)
sb = pd.DataFrame({"Original M": teb.m_score,
                   "India M (8 indices)": m_b.predict(sm.add_constant(teb[M_VARS])),
                   "India M, ridge": ridge.predict_proba(scl.transform(teb[M_VARS]))[:, 1],
                   "India M, 3 indices": m_b3.predict(sm.add_constant(teb[M3])),
                   "Accruals (TATA) only": teb.tata}, index=teb.index)
gA = teb.manip.eq(0) | teb.grade.eq("A")
rows = []
for name in sb:
    a, a0, _, p = delong(teb.manip, sb[name], sb["Original M"])
    aA, aA0, _, pA = delong(teb[gA].manip, sb.loc[gA, name], sb.loc[gA, "Original M"])
    rows.append({"model": name, "test cases": int(teb.manip.sum()), "AUC": a, "p vs original": np.nan if name == "Original M" else p,
                 "grade-A cases": int(teb[gA].manip.sum()), "AUC grade-A only": aA,
                 "p vs original (grade A)": np.nan if name == "Original M" else pA})
t2e = pd.DataFrame(rows).set_index("model")
pub_m = {"dsri": .920, "gmi": .528, "aqi": .404, "sgi": .892, "depi": .115, "sgai": -.172, "tata": 4.679, "lvgi": -.327}
t2b = pd.DataFrame({"India coef": m_b.params[M_VARS], "p-value": m_b.pvalues[M_VARS],
                    "India coef per 1 s.d.": m_b.params[M_VARS] * trb[M_VARS].std(),
                    "Ridge coef per 1 s.d.": ridge.coef_[0], "Published weight": pd.Series(pub_m)})
t2b.index = [NAMES[i] for i in t2b.index]
t2b.round(3).to_csv(f"{OUT_DIR}/t2b_beneish_india_coefs.csv"); t2e.round(4).to_csv(f"{OUT_DIR}/t2e_beneish_out_of_sample.csv")
display(t2b.round(3)); t2e.round(3)
""")

md(r"""
## 3. RQ3 Stability: do the weights change across regimes, and does it matter?

| Regime | What changed in India |
|---|---|
| 2000–07 | Credit boom; sick firms protected from creditors under SICA/BIFR |
| 2008–15 | Global financial crisis, infrastructure over-borrowing, bad-loan build-up, RBI asset quality review (2015); Revised Schedule VI balance-sheet format (FY2011–12) |
| 2016–19 | IBC 2016 puts creditors in control; Ind AS accounting from FY2017 (large firms) and FY2018; demonetisation (2016) and GST (2017); IL&FS collapse (2018) |
| 2020–25 | COVID moratorium; companies cut debt |

The 2016–19 regime bundles several changes, so a break there cannot be pinned on IBC alone. Section 3d separates Ind AS.

**Tests**
1. Estimate the Altman logit separately in each regime (raw and per 1 s.d.).
2. *Break test:* a pooled model with regime dummies × each ratio; a firm-clustered Wald test asks whether all interaction terms are zero. Also break by break (2008, 2016, 2020), and the same tests with the version-1 working capital to show what the reporting artefact did.
3. *Does it matter?* With 72,000 firm-years a Wald test rejects even tiny differences, and logit coefficients from samples with different base rates are not strictly comparable (Allison 1999). So we also ask the investor's question: for each regime, does a model trained only on the previous regime predict worse than a model trained on all earlier years? A 2-year gap between training and test years avoids overlapping outcomes.
4. *Rolling chart:* 5-year windows, standardised weights with 95% bands.
5. *Beneish:* too few manipulation years before 2008, so pre- vs post-2016.
""")

code(r"""
rows = []
for r in REGIMES:
    g = dz[dz.regime == r]; m = logit(g, "y", Z_VARS)
    for v in Z_VARS:
        rows.append({"regime": r, "ratio": NAMES[v], "coef": m.params[v], "coef_per_sd": m.params[v] * dz[v].std(),
                     "se": m.bse[v], "p": m.pvalues[v], "base_rate": g.y.mean()})
t3a = pd.DataFrame(rows)
t3a_wide = t3a.pivot(index="ratio", columns="regime", values="coef_per_sd")[REGIMES]
t3a.round(4).to_csv(f"{OUT_DIR}/t3a_altman_by_regime.csv")
print("Logit weight per 1 s.d. of each ratio (negative = higher ratio, lower distress risk)")
t3a_wide.round(3)
""")

code(r"""
def break_test(df, y, X, groups, label, extra=()):
    # Wald test that slopes are equal across the groups listed (firm-clustered)
    g = df[df.regime.isin(groups)].copy()
    cols = list(X) + list(extra)
    for r in groups[1:]:
        g[f"D_{r}"] = (g.regime == r).astype(float); cols.append(f"D_{r}")
        for v in X:
            g[f"{v}_x_{r}"] = g[v] * g[f"D_{r}"]; cols.append(f"{v}_x_{r}")
    m = logit(g, y, cols)
    inter = [c for c in cols if "_x_" in c]
    R = np.zeros((len(inter), len(m.params)))
    for i, c in enumerate(inter): R[i, list(m.params.index).index(c)] = 1
    w = m.wald_test(R, scalar=True)
    return {"test": label, "chi2": float(w.statistic), "df": len(inter), "p-value": float(w.pvalue)}

dz_old = winsor(dz_raw.assign(x1=dz_raw.x1_old), Z_VARS).assign(y=lambda x: x.distress_2y.astype(int))
tests = [("All four regimes equal", REGIMES), ("Break at 2008", REGIMES[0:2]),
         ("Break at 2016", REGIMES[1:3]), ("Break at 2020", REGIMES[2:4])]
rows = []
for label, grp in tests:
    a = break_test(dz, "y", Z_VARS, grp, label)
    b = break_test(dz, "y", ["x2", "x3", "x4"], grp, label)
    c = break_test(dz_old.dropna(subset=Z_VARS), "y", Z_VARS, grp, label)
    rows.append({"test": label, "chi2": a["chi2"], "df": a["df"], "p-value": a["p-value"],
                 "p without WC/TA": b["p-value"], "p with version-1 WC/TA": c["p-value"]})
t3b = pd.DataFrame(rows).set_index("test")
t3b.round(4).to_csv(f"{OUT_DIR}/t3b_altman_break_tests.csv"); t3b.round(4)
""")

code(r"""
# 3c. Does the change matter for prediction? Previous-regime model vs all-earlier-years model
bounds = {"2008-15": (2008, 2015), "2016-19": (2016, 2019), "2020-25": (2020, 2023)}
prev = {"2008-15": (2000, 2005), "2016-19": (2008, 2013), "2020-25": (2016, 2017)}
rows = []
for r, (a, b) in bounds.items():
    test0 = dz_raw[dz_raw.fy.between(a, b)]
    for lab, (lo, hi) in [("previous regime only", prev[r]), ("all earlier years", (2000, prev[r][1]))]:
        trn0 = dz_raw[dz_raw.fy.between(lo, hi)]
        trn = winsor(trn0, Z_VARS, ref=trn0).assign(y=lambda x: x.distress_2y.astype(int))
        tst = winsor(test0, Z_VARS, ref=trn0).assign(y=lambda x: x.distress_2y.astype(int))
        m = logit(trn, "y", Z_VARS)
        rows.append({"test regime": r, "trained on": f"{lab} (FY{lo}–{hi})", "_s": m.predict(sm.add_constant(tst[Z_VARS])), "_y": tst.y})
t3c = []
for r in bounds:
    pr, al = [x for x in rows if x["test regime"] == r]
    a1, a2, z, p = delong(pr["_y"], pr["_s"], al["_s"])
    a0 = roc_auc_score(pr["_y"], -dz_raw.loc[pr["_y"].index, "z2"])
    same = pr["trained on"].split("(")[1] == al["trained on"].split("(")[1]   # 2008-15: both are FY2000-05
    t3c.append({"test regime": r, "AUC: previous regime only": a1, "AUC: all earlier years": np.nan if same else a2,
                "AUC: original Z''": a0, "DeLong p (previous vs all)": np.nan if same else p,
                "trained on (previous)": pr["trained on"], "trained on (all)": al["trained on"]})
t3c = pd.DataFrame(t3c).set_index("test regime")
t3c.round(4).to_csv(f"{OUT_DIR}/t3c_regime_prediction_test.csv"); t3c.round(3)
""")

code(r"""
# 3d. Ind AS vs IBC: within FY2014–2021, do weights differ for Ind AS statements, holding year fixed?
ia = dz[dz.fy.between(2014, 2021)].copy()
ia["regime"] = np.where(ia.format.astype(str).str.contains("INDAS"), "IndAS", "IGAAP")
yd = pd.get_dummies(ia.fy, prefix="fy", dtype=float).iloc[:, 1:]
ia = pd.concat([ia, yd], axis=1)
t3d_ias = pd.DataFrame([break_test(ia, "y", Z_VARS, ["IGAAP", "IndAS"], "Ind AS vs Indian GAAP, FY2014–21, year dummies", extra=list(yd.columns))]).set_index("test")
t3d_ias["Ind AS firm-years"] = int((ia.regime == "IndAS").sum())
t3d_ias.round(4).to_csv(f"{OUT_DIR}/t3d_indas_test.csv"); t3d_ias.round(4)
""")

code(r"""
# 3e. Rolling 5-year windows, standardised ratios so weights are comparable on one chart
std = dz.copy()
for v in Z_VARS: std[v] = (std[v] - std[v].mean()) / std[v].std()
roll = []
for start in range(2000, 2020):
    g = std[std.fy.between(start, start + 4)]
    if g.y.sum() < 50: continue
    m = logit(g, "y", Z_VARS)
    for v in Z_VARS:
        roll.append({"mid": start + 2, "ratio": NAMES[v], "coef": m.params[v], "se": m.bse[v]})
roll = pd.DataFrame(roll); roll.to_csv(f"{OUT_DIR}/t3e_rolling_weights.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 5))
for (lo, hi), c in zip([(2000, 2007.5), (2007.5, 2015.5), (2015.5, 2019.5), (2019.5, 2025)], ["#f2f2f2", "#ffffff"] * 2):
    ax.axvspan(lo, hi, color=c, zorder=0)
for name, g in roll.groupby("ratio"):
    ax.plot(g.mid, g.coef, lw=2, label=name)
    ax.fill_between(g.mid, g.coef - 1.96 * g.se, g.coef + 1.96 * g.se, alpha=.15)
ax.axhline(0, c="black", lw=.8)
top = ax.get_ylim()[1]
for x, lab in [(2008, "GFC"), (2016, "IBC + Ind AS"), (2020, "COVID")]:
    ax.axvline(x, ls=":", c="grey"); ax.text(x + .15, top, lab, fontsize=9, color="dimgrey", va="top")
ax.set(title="How each Altman ratio's weight on distress (within 2 years) has drifted: rolling 5-year logit",
       xlabel="Window centre (fiscal year)", ylabel="Logit weight per 1 s.d. of the ratio")
ax.legend(loc="lower left", fontsize=9); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/f2_rq3_rolling_weights.png", dpi=160); plt.show()
""")

code(r"""
# 3f. Beneish: pre-2016 vs post-2016 on the matched sample
mm["post16"] = np.where(mm.fy >= 2016, "2016-25", "2000-15")
rows = []
for per, g in mm.groupby("post16"):
    m = logit(g, "manip", M_VARS)
    for v in M_VARS: rows.append({"period": per, "index": NAMES[v], "coef": m.params[v], "p": m.pvalues[v]})
t3f = pd.DataFrame(rows).pivot(index="index", columns="period", values="coef")
mm2 = mm.assign(regime=mm.post16)
t3g = pd.DataFrame([break_test(mm2, "manip", M_VARS, ["2000-15", "2016-25"], "Beneish: break at 2016 (Ind AS)")]).set_index("test")
t3f.round(3).to_csv(f"{OUT_DIR}/t3f_beneish_pre_post_2016.csv"); t3g.round(4).to_csv(f"{OUT_DIR}/t3g_beneish_break_test.csv")
display(t3f.round(3)); t3g.round(4)
""")

md(r"""
## 4. Robustness

1. **Drop estimated interest:** remove firm-years where interest was imputed (`interest_src == "imputed"`).
2. **Large firms only:** each year's 500 largest firms by **market capitalisation at the end of March** (a Nifty 500 look-alike).
3. **Version-1 working capital:** the main results with the old WC/TA, to show how much the fix moved them.
""")

code(r"""
def altman_rob(g0, label):
    tr0_, te0_ = g0[g0.fy <= 2015], g0[g0.fy >= 2018]
    trr = winsor(tr0_, Z_VARS, ref=tr0_).assign(y=lambda x: x.distress_2y.astype(int))
    ter = winsor(te0_, Z_VARS, ref=tr0_).assign(y=lambda x: x.distress_2y.astype(int))
    m = logit(trr, "y", Z_VARS); p = m.predict(sm.add_constant(ter[Z_VARS]))
    a1, a0, _, pv = delong(ter.y, p, -ter.z2)
    gw = winsor(g0, Z_VARS).assign(y=lambda x: x.distress_2y.astype(int))
    wt = break_test(gw, "y", Z_VARS, REGIMES, "x"); w8 = break_test(gw, "y", Z_VARS, REGIMES[:2], "x")
    return {"sample": label, "firm_years": len(g0), "events": int(g0.distress_2y.sum()),
            "original AUC (test)": a0, "India AUC (test)": a1, "DeLong p": pv,
            "all-regimes break p": wt["p-value"], "2008 break p": w8["p-value"]}

top500 = dz_raw[dz_raw.groupby("fy").mcap.rank(ascending=False) <= 500]
old = dz_raw.assign(x1=dz_raw.x1_old, z2=6.56 * dz_raw.x1_old + 3.26 * dz_raw.x2 + 6.72 * dz_raw.x3 + 1.05 * dz_raw.x4).dropna(subset=["x1", "z2"])
t4 = pd.DataFrame([altman_rob(dz_raw, "Main sample"),
                   altman_rob(dz_raw[dz_raw.interest_src != "imputed"], "Excluding imputed interest"),
                   altman_rob(top500, "Top 500 by market cap (March)"),
                   altman_rob(old, "Version-1 working capital")]).set_index("sample")
t4.round(4).to_csv(f"{OUT_DIR}/t4_robustness.csv"); t4.round(3)
""")

md(r"""
## 5. Key results in one place

The cell below prints the headline numbers used on the slides.
""")

code(r"""
o = t2.loc["Original Z''", "test AUC"]; i = t2.loc["India Z'' (4 ratios)", "test AUC"]
print("RQ1  Original Altman Z'' AUC (all years):", round(t1.loc[("Altman Z''", "All"), "AUC"], 3),
      "| hit", round(t1.loc[("Altman Z''", "All"), "hit_rate"], 3), "| false alarm", round(t1.loc[("Altman Z''", "All"), "false_alarm"], 3))
print("RQ1  Original Beneish M AUC (all years):", round(t1.loc[("Beneish M", "All"), "AUC"], 3),
      "| hit", round(t1.loc[("Beneish M", "All"), "hit_rate"], 3), "| false alarm", round(t1.loc[("Beneish M", "All"), "false_alarm"], 3))
print("RQ1  IBBI check, Z'' AUC all firms / healthy:", round(t1b.iloc[0]["Z'' AUC"], 3), "/", round(t1b.iloc[1]["Z'' AUC"], 3))
print("RQ2  Altman test AUC original vs India:", round(o, 3), "vs", round(i, 3), "| DeLong p", round(t2.loc["India Z'' (4 ratios)", "vs original Z'': p"], 4))
print("RQ2  Benchmarks (test AUC):", t2["test AUC"].round(3).to_dict())
print("RQ2  With market variables:", t2m["test AUC"].round(3).to_dict())
print("RQ2  On IBBI cases (all firms):", t2d.loc["All firms", "AUC"].round(3).to_dict())
print("RQ2  Beneish test AUC:", t2e.AUC.round(3).to_dict())
print("RQ3  Altman break tests:", t3b["p-value"].round(4).to_dict())
print("RQ3  ... with version-1 WC/TA:", t3b["p with version-1 WC/TA"].round(4).to_dict())
print("RQ3  Prediction test:", t3c[["AUC: previous regime only", "AUC: all earlier years", "DeLong p (previous vs all)"]].round(3).to_dict("index"))
print("RQ3  Ind AS test p =", round(t3d_ias.iloc[0]["p-value"], 4), "| Beneish 2016 break p =", round(t3g.iloc[0]["p-value"], 4))
""")

md(r"""
## 6. What the results say

The interpretation for the slides and report is written in `RESULTS_v2.md` next to this notebook, from the numbers printed above. *Check every number against the tables before it goes on a slide.*
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
from pathlib import Path
NB_PATH = Path(__file__).resolve().parents[3] / "notebooks" / "01_rq1_rq3_model_fit_and_regimes.ipynb"
nbf.write(nb, str(NB_PATH))
print(f"wrote {NB_PATH}")
