"""Generator for notebooks/03_rq5_governance.ipynb (21 Dec 2026).
Run from the project root: python src/g13/notebook_builders/make_nb03.py, then run the notebook from notebooks/."""
from pathlib import Path
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Group 13: RQ5. Do governance signals add warning power? (Notebook 3 of 3)

**Question.** On top of the India-weighted Altman Z″ model from RQ2, do governance signals from Prowess help predict distress, out of sample?

**Signals** (built by `src/g13/build_governance.py`, all measured at the March year-end of year t, so they are public when the accounts are):
| Signal | Why it might warn | Source |
|---|---|---|
| Promoter pledge (% of promoter shares pledged, and any pledge) | Promoters borrowing against their shares signals cash strain and a risk of forced selling | Shareholding pattern, FY2009+ (SEBI made pledge disclosure mandatory in 2009) |
| Promoter holding (%) and its change over the year | Low or falling insider ownership: weaker alignment, or insiders leaving early | Shareholding pattern |
| Early auditor change (new audit firm after less than 5 years) | Auditor resignations and removals often precede trouble; 5-year terms and rotation since FY2018 make on-schedule changes routine, so only early ones count | Auditor history |
| Big Four auditor | Audit quality | Auditor history |

Prowess has **no field for audit opinion, qualification or going-concern** (checked by the group in the 4,777-page data dictionary), so audit qualifications are left out. Auditor-report text is future work.

**Design.** Same target as RQ2: a firm **healthy in year t** that becomes distressed in t+1 or t+2. Because pledge data start in FY2009, the models are trained on **FY2009–2015** and tested on **FY2018–2023** (no test outcome is seen in training). Each model is compared with the India Z″ model re-trained on the same rows, using a DeLong test. As in Notebook 1, ratios are winsorised at training-year percentiles and standard errors are clustered by firm.
""")

code(r"""
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); pd.set_option("display.width", 170)

DATA_DIR = os.environ.get("G13_DATA", "../data/processed")
OUT_DIR = os.environ.get("G13_OUT", "../reports/tables"); os.makedirs(OUT_DIR, exist_ok=True)
FIG_DIR = os.environ.get("G13_FIG", "../reports/figures"); os.makedirs(FIG_DIR, exist_ok=True)
panel = pd.read_csv(f"{DATA_DIR}/panel_firm_year_v3.csv", low_memory=False).sort_values(["co_code", "fy"])
gov = pd.read_csv(f"{DATA_DIR}/governance_firm_year.csv")
ibbi = pd.read_csv(f"{DATA_DIR}/ibbi_matched_to_panel.csv", parse_dates=["cirp_start"])
print(f"panel {len(panel):,} firm-years; governance {len(gov):,} firm-years, {gov.co_code.nunique():,} firms")
""")

code(r"""
Z_VARS = ["x1", "x2", "x3", "x4"]
G_VARS = ["pledge_pct", "pledge_any", "promoter_pct", "d_promoter", "aud_change_early", "big4"]
NAMES = {"x1": "Working capital / TA", "x2": "Retained earnings / TA", "x3": "EBIT / TA", "x4": "Book equity / liabilities",
         "pledge_pct": "Promoter shares pledged (%)", "pledge_any": "Any promoter pledge", "promoter_pct": "Promoter holding (%)",
         "d_promoter": "Change in promoter holding (pp)", "aud_change_early": "Early auditor change", "big4": "Big Four auditor"}

def winsor(df, cols, ref):
    df = df.copy()
    for c in cols:
        a, b = ref[c].quantile([.01, .99]); df[c] = df[c].clip(a, b)
    return df

def logit(df, y, X):
    return sm.Logit(df[y], sm.add_constant(df[X], has_constant="add")).fit(disp=0, cov_type="cluster",
                                                                         cov_kwds={"groups": df["co_code"]}, maxiter=200)

def delong(y, s1, s2):
    y = np.asarray(y); pos, neg = y == 1, y == 0
    def comps(s):
        s = np.asarray(s); X, Y = s[pos], s[neg]; oY, oX = np.sort(Y), np.sort(X)
        v10 = (np.searchsorted(oY, X, "left") + np.searchsorted(oY, X, "right")) / 2 / len(Y)
        v01 = 1 - (np.searchsorted(oX, Y, "left") + np.searchsorted(oX, Y, "right")) / 2 / len(X)
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(s1); a2, v10b, v01b = comps(s2)
    S = np.cov(np.vstack([v10a, v10b])) / pos.sum() + np.cov(np.vstack([v01a, v01b])) / neg.sum()
    z = (a1 - a2) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]); return a1, a2, z, 2 * stats.norm.sf(abs(z))

# Target as in Notebook 1: healthy at t, distressed in t+1 or t+2
g1, g2 = panel.groupby("co_code").shift(-1), panel.groupby("co_code").shift(-2)
ok = ((g1.fy - panel.fy) == 1) & ((g2.fy - panel.fy) == 2)
panel["distress_2y"] = np.where(ok, ((g1.distress == 1) | (g2.distress == 1)).astype(float), np.nan)
first_cirp = ibbi.sort_values("cirp_start").drop_duplicates("co_code")[["co_code", "cirp_start"]]
panel = panel.merge(first_cirp, on="co_code", how="left")
yend = pd.to_datetime(panel.fy.astype(str) + "-03-31")
panel["cirp_2y"] = ((panel.cirp_start > yend) & (panel.cirp_start <= yend + pd.DateOffset(years=2))).astype(int)
healthy = (panel.distress == 0) & ~(panel.icr < 1) & (panel.nw > 0)
d = panel[healthy & panel.fy.between(2009, 2023) & panel.distress_2y.notna()].dropna(subset=Z_VARS)
d = d.merge(gov, on=["co_code", "fy"], how="left")
d["y"] = d.distress_2y.astype(int)
cov = d[G_VARS].notna().mean().rename("share of firm-years with the signal")
print(f"{len(d):,} healthy firm-years FY2009–2023, {d.y.sum():,} distress events")
cov.round(3)
""")

md(r"""
## 1. Raw pattern: distress rates by signal

Distress within 2 years among healthy firms, by pledge level and auditor events.
""")

code(r"""
d["pledge_band"] = pd.cut(d.pledge_pct, [-0.1, 0, 25, 50, 100.1], labels=["none", "0–25%", "25–50%", "over 50%"])
rows = []
for lab, mask in [("All healthy firm-years", d.index == d.index)] + \
                 [(f"Pledge {b}", d.pledge_band == b) for b in ["none", "0–25%", "25–50%", "over 50%"]] + \
                 [("Promoter holding below 25%", d.promoter_pct < 25), ("Promoter holding 50% or more", d.promoter_pct >= 50),
                  ("Promoter holding fell by 5pp or more", d.d_promoter <= -5),
                  ("Early auditor change", d.aud_change_early == 1), ("No early auditor change", d.aud_change_early == 0),
                  ("Big Four auditor", d.big4 == 1), ("Other auditor", d.big4 == 0)]:
    g = d[mask]
    rows.append({"group": lab, "firm_years": len(g), "events": int(g.y.sum()), "distress rate (2 yrs)": g.y.mean()})
t5a = pd.DataFrame(rows).set_index("group")
t5a.round(4).to_csv(f"{OUT_DIR}/t5a_rq5_distress_by_signal.csv"); t5a.round(3)
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.8))
sel = ["Pledge none", "Pledge 0–25%", "Pledge 25–50%", "Pledge over 50%", "Early auditor change", "No early auditor change"]
vals = t5a.loc[sel, "distress rate (2 yrs)"]
ax.barh(range(len(sel))[::-1], vals, color=["#bbbbbb", "#f2b134", "#e8862a", "#d62728", "#1f77b4", "#bbbbbb"])
ax.set_yticks(range(len(sel))[::-1]); ax.set_yticklabels(sel)
ax.axvline(t5a.loc["All healthy firm-years", "distress rate (2 yrs)"], ls=":", c="grey")
for i, v in zip(range(len(sel))[::-1], vals): ax.text(v + .002, i, f"{v:.1%}", va="center", fontsize=9)
ax.set(title="Distress within 2 years among healthy firms, FY2009–2023", xlabel="distress rate")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/f5_rq5_distress_by_signal.png", dpi=160); plt.show()
""")

md(r"""
## 2. Out-of-sample test: train FY2009–2015, test FY2018–2023

Rows need the four ratios and the governance signals. Missing `d_promoter` (no March holding a year earlier) is filled with 0 and missing auditor fields with 0, each with a flag column, so no rows are lost; firms with no shareholding data at all are dropped (the same rows for every model).
""")

code(r"""
m = d.dropna(subset=["promoter_pct", "pledge_pct"]).copy()
for c in ["d_promoter", "aud_change_early", "big4"]:
    m[c + "_na"] = m[c].isna().astype(float); m[c] = m[c].fillna(0)
m["pledge_pct"] = m.pledge_pct / 100; m["promoter_pct"] = m.promoter_pct / 100; m["d_promoter"] = m.d_promoter / 100
tr0, te0 = m[m.fy <= 2015], m[m.fy >= 2018]
W = Z_VARS + ["pledge_pct", "promoter_pct", "d_promoter"]
tr, te = winsor(tr0, W, tr0), winsor(te0, W, tr0)
NA = ["d_promoter_na", "aud_change_early_na", "big4_na"]
SPECS = {
    "India Z'' (4 ratios)": Z_VARS,
    "+ pledge": Z_VARS + ["pledge_pct", "pledge_any"],
    "+ promoter holding": Z_VARS + ["promoter_pct", "d_promoter", "d_promoter_na"],
    "+ auditor": Z_VARS + ["aud_change_early", "big4", "aud_change_early_na", "big4_na"],
    "+ all governance": Z_VARS + ["pledge_pct", "pledge_any", "promoter_pct", "d_promoter", "aud_change_early", "big4"] + NA,
    "Governance only": ["pledge_pct", "pledge_any", "promoter_pct", "d_promoter", "aud_change_early", "big4"] + NA,
}
fits, P = {}, pd.DataFrame(index=te.index)
for name, X in SPECS.items():
    fits[name] = logit(tr, "y", X)
    P[name] = fits[name].predict(sm.add_constant(te[X], has_constant="add"))
rows = []
for name in P:
    a, b, z, p = delong(te.y, P[name], P["India Z'' (4 ratios)"])
    rows.append({"model": name, "test AUC": a, "AUC gain vs India Z''": a - b, "DeLong p": np.nan if name.startswith("India") else p})
t5b = pd.DataFrame(rows).set_index("model")
t5b.insert(0, "test events", int(te.y.sum())); t5b.insert(0, "test rows", len(te)); t5b.insert(0, "train rows", len(tr))
t5b.round(4).to_csv(f"{OUT_DIR}/t5b_rq5_out_of_sample.csv"); t5b.round(3)
""")

md(r"""
### 2b. The same test on real insolvency (IBBI CIRP within 2 years)
""")

code(r"""
rows = []
te_i = te.copy()
for name in P:
    if te_i.cirp_2y.sum() < 20: break
    a, b, z, p = delong(te_i.cirp_2y, P[name], P["India Z'' (4 ratios)"])
    rows.append({"model": name, "CIRP events": int(te_i.cirp_2y.sum()), "AUC on CIRP": a, "gain vs India Z''": a - b,
                 "DeLong p": np.nan if name.startswith("India") else p})
t5c = pd.DataFrame(rows).set_index("model")
t5c.round(4).to_csv(f"{OUT_DIR}/t5c_rq5_ibbi.csv"); t5c.round(3)
""")

md(r"""
## 3. Which signals matter? Coefficients on all years FY2009–2023

Logit of distress within 2 years on the four ratios plus all governance signals, with year dummies (to absorb the FY2018 rotation wave), firm-clustered errors. Effects per 1 s.d. for continuous signals; dummies show the change in log-odds.
""")

code(r"""
a = winsor(m, W, m)
yd = pd.get_dummies(a.fy, prefix="fy", dtype=float).iloc[:, 1:]
a = pd.concat([a, yd], axis=1)
X = SPECS["+ all governance"] + list(yd.columns)
fa = logit(a, "y", X)
sd = a[Z_VARS + G_VARS].std()
rows = []
for v in Z_VARS + G_VARS:
    dummy = v in ["pledge_any", "aud_change_early", "big4"]
    rows.append({"variable": NAMES[v], "coef": fa.params[v], "p-value": fa.pvalues[v],
                 "effect per 1 s.d. (or dummy)": fa.params[v] * (1 if dummy else sd[v]),
                 "odds ratio (per s.d. or dummy)": np.exp(fa.params[v] * (1 if dummy else sd[v]))})
t5d = pd.DataFrame(rows).set_index("variable")
t5d.round(4).to_csv(f"{OUT_DIR}/t5d_rq5_coefficients.csv"); t5d.round(3)
""")

md(r"""
## 4. Robustness
1. FY2013–2015 training only, where Prowess reports zero pledges explicitly (no missing-means-zero assumption).
2. Test years excluding FY2018 (the first mandatory-rotation year).
3. Top 500 firms by March market cap are not separated here because pledge data are thin before FY2013 for large firms; see the main notebook for size robustness.
""")

code(r"""
rows = []
for lab, trm, tem in [("Main: train FY2009–15, test FY2018–23", tr.index, te.index),
                      ("Train FY2013–15 only (explicit zero pledges)", tr[tr.fy >= 2013].index, te.index),
                      ("Test excludes FY2018 (rotation year)", tr.index, te[te.fy != 2018].index)]:
    trs, tes = tr.loc[trm], te.loc[tem]
    b = logit(trs, "y", SPECS["India Z'' (4 ratios)"]).predict(sm.add_constant(tes[Z_VARS], has_constant="add"))
    g = logit(trs, "y", SPECS["+ all governance"]).predict(sm.add_constant(tes[SPECS["+ all governance"]], has_constant="add"))
    a1, a0, z, p = delong(tes.y, g, b)
    rows.append({"check": lab, "test rows": len(tes), "India Z'' AUC": a0, "+ all governance AUC": a1, "gain": a1 - a0, "DeLong p": p})
t5e = pd.DataFrame(rows).set_index("check")
t5e.round(4).to_csv(f"{OUT_DIR}/t5e_rq5_robustness.csv"); t5e.round(3)
""")

md(r"""
## 5. Reading the result

See the tables above; the one-line answer is written in `docs/RESULTS_v2.md` (RQ5 section) once checked.
- A positive, significant AUC gain means governance adds warning power beyond the accounts.
- The coefficient table shows which signal carries it.
- Limits: pledge data start in FY2009 and are reported only when a pledge exists in most years; auditor resignations can't be told apart from removals; no audit-opinion field exists in Prowess.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NB_PATH = Path(__file__).resolve().parents[3] / "notebooks" / "03_rq5_governance.ipynb"
nbf.write(nb, str(NB_PATH))
print(f"wrote {NB_PATH}")
