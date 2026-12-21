"""Generator for notebooks/02_rq4_investor_backtest.ipynb (21 Dec 2026, after the critical review).
Run from the project root: python src/g13/notebook_builders/make_nb02.py, then run the notebook from notebooks/."""
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Group 13: RQ4. Is the red-flag screen useful to an investor? (version 2)

**Notebook 2 of 2.** Uses the panel (`panel_firm_year_v3.csv`), monthly returns built from the Prowess daily price files by `build_monthly.py` (`monthly_returns.csv`), the IBBI insolvency list and the RBI 91-day T-bill rate.

**What changed from version 1** (details in `CHANGELOG.md`)
1. Panel v3 (working capital fixed).
2. Lead time is now leak-free: an event counts as "flagged k years early" only if the firm looked healthy in that year. Lead time to IBBI insolvency is added.
3. Returns are risk-adjusted: CAPM and a four-factor model (market, size, value, momentum) built from the same Prowess data.
4. Long-short portfolios (clean minus flagged), transaction costs, and a Holm correction for testing many portfolios.
5. An accruals-only screen tests whether the Beneish result is the accrual anomaly.

**Design (no look-ahead)**
- **Formation:** end of September each year Y (2004–2025). Listed firms must publish audited annual results within 60 days of the March year-end (SEBI LODR Reg. 33) and hold the AGM by 30 September, so FY Y financials are public by then.
- **India model:** the Altman-ratio logit from Notebook 1, re-trained every year on data known at that date only (prediction years up to Y−2, whose 2-year outcome is known by FY Y).
- **Screens:** (a) the original Altman Z″ distress zone (Z″ < 1.10); (b) the India model flags the **same number** of firms as (a) each year, so the two are compared like for like; (c) Beneish M > −1.78; (d) top quartile of accruals (TATA).
- **Holding:** October Y to September Y+1, equal-weight (rebalanced monthly) and value-weight (previous month-end market cap).
- **Universe:** listed non-financial firms with a score, traded on at least 10 days in September, and market cap above the 20th percentile that year.
- **Returns:** Prowess daily returns, which include dividends (checked: on ex-dividend days the return exceeds the price change by the dividend yield) and adjust for splits and bonuses.
- **Delisted stocks:** base case, money sits in cash after the last trade; harsh case, −50% in the month a stock disappears.
""")

code(r"""
# Colab: put the files from data/processed and the T-bill file in one Drive folder and set
#   os.environ['G13_DATA'] and os.environ['G13_RF'] before running.
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); pd.set_option("display.width", 170)

DATA_DIR = os.environ.get("G13_DATA", "../data/processed")
RF_FILE = os.environ.get("G13_RF", "../data/external/risk_free/India_91day_Tbill_Monthly_2000-2025.xlsx")
OUT_DIR = os.environ.get("G13_OUT", "../reports/tables"); os.makedirs(OUT_DIR, exist_ok=True)
FIG_DIR = os.environ.get("G13_FIG", "../reports/figures"); os.makedirs(FIG_DIR, exist_ok=True)

panel = pd.read_csv(f"{DATA_DIR}/panel_firm_year_v3.csv", low_memory=False).sort_values(["co_code", "fy"])
mret = pd.read_csv(f"{DATA_DIR}/monthly_returns.csv")
ibbi = pd.read_csv(f"{DATA_DIR}/ibbi_matched_to_panel.csv", parse_dates=["cirp_start"])
rf = pd.read_excel(RF_FILE, sheet_name="Monthly")
rate_col = [c for c in rf.columns if "monthly rate" in c.lower()][0]   # simple monthly rate, %
rf["ym"] = pd.to_datetime(rf.Month).dt.year * 100 + pd.to_datetime(rf.Month).dt.month
rf = rf.set_index("ym")[rate_col] / 100
print(f"{len(mret):,} firm-months; T-bill months: {len(rf)}")
""")

md("## 1. Yearly out-of-sample risk scores")

code(r"""
Z = ["x1", "x2", "x3", "x4"]
g1, g2 = panel.groupby("co_code").shift(-1), panel.groupby("co_code").shift(-2)
ok = ((g1.fy - panel.fy) == 1) & ((g2.fy - panel.fy) == 2)
panel["distress_2y"] = np.where(ok, ((g1.distress == 1) | (g2.distress == 1)).astype(float), np.nan)
panel["healthy"] = (panel.distress == 0) & ~(panel.icr < 1) & (panel.nw > 0)

def clip_fit(train, cols):
    lims = {c: train[c].quantile([.01, .99]).values for c in cols}
    return lims, lambda df: df.assign(**{c: df[c].clip(*lims[c]) for c in cols})

scores = []
for Y in range(2004, 2026):
    tr = panel[panel.healthy & panel.fy.between(2000, Y - 2) & panel.distress_2y.notna()].dropna(subset=Z)
    lims, clip = clip_fit(tr, Z); tr = clip(tr)
    m = sm.Logit(tr.distress_2y, sm.add_constant(tr[Z])).fit(disp=0)
    now = panel[panel.fy == Y].dropna(subset=Z + ["z2"]).copy()
    now["p_india"] = m.predict(sm.add_constant(clip(now)[Z], has_constant="add"))
    now["form_year"] = Y
    scores.append(now[["co_code", "company", "fy", "form_year", "p_india", "z2", "m_score", "tata", "distress", "healthy", "ta", "nw"]])
scores = pd.concat(scores, ignore_index=True)
print(scores.groupby("form_year").size().describe().round(0))
""")

code(r"""
# Universe filter at formation (September of year Y) and flags
sep = mret[mret.ym % 100 == 9].assign(form_year=lambda d: d.ym // 100)[["co_code", "form_year", "mcap", "days"]]
uni = scores.merge(sep, on=["co_code", "form_year"], how="inner")
uni = uni[(uni.days >= 10) & (uni.mcap > 0)]
uni = uni[uni.mcap >= uni.groupby("form_year").mcap.transform(lambda s: s.quantile(.20))]
uni["flag_altman"] = uni.z2 < 1.10
n_alt = uni.groupby("form_year").flag_altman.transform("sum")
uni["flag_india"] = uni.groupby("form_year").p_india.rank(ascending=False, method="first") <= n_alt
uni["flag_beneish"] = uni.m_score > -1.78
uni["flag_tata"] = uni.tata > uni.groupby("form_year").tata.transform(lambda s: s.quantile(.75))
uni["top500"] = uni.groupby("form_year").mcap.rank(ascending=False) <= 500
t0 = uni.groupby("form_year").agg(firms=("co_code", "size"), india_flagged=("flag_india", "mean"),
                                   altman_flagged=("flag_altman", "mean"), beneish_flagged=("flag_beneish", "mean"),
                                   flagged_median_mcap=("mcap", lambda s: s[uni.loc[s.index, "flag_india"]].median()),
                                   all_median_mcap=("mcap", "median"))
t0.round(3).to_csv(f"{OUT_DIR}/rq4_t0_universe.csv"); t0.round(3).T
""")

md("## 2. Portfolio returns")

code(r"""
def hold_months(Y): return [(Y * 100 + m) for m in (10, 11, 12)] + [((Y + 1) * 100 + m) for m in range(1, 10)]
HOLD = pd.DataFrame([(Y, ym) for Y in range(2004, 2026) for ym in hold_months(Y) if ym <= 202512],
                    columns=["form_year", "ym"])
mr = mret.set_index(["co_code", "ym"])
LAG = mret.assign(ym=lambda d: np.where(d.ym % 100 == 12, d.ym + 89, d.ym + 1))[["co_code", "ym", "mcap"]].rename(columns={"mcap": "w_mcap"})

def holdings_returns(sel, delist_ret=0.0):
    # sel: rows of uni (co_code, form_year). Returns firm-month returns over each holding year.
    h = sel[["co_code", "form_year"]].merge(HOLD, on="form_year")
    h = h.join(mr[["ret"]], on=["co_code", "ym"]).sort_values(["co_code", "form_year", "ym"])
    h = h.merge(LAG, on=["co_code", "ym"], how="left")
    # stocks that stop trading: last valid month, then delisting return once, then cash (0)
    valid = h.ret.notna()
    last_valid = h.ym.where(valid).groupby([h.co_code, h.form_year]).transform("max")
    gone = h.ym > last_valid.fillna(0)
    first_gone = gone & ~gone.groupby([h.co_code, h.form_year]).shift(1, fill_value=False)
    h["r"] = h.ret.fillna(0.0)
    h.loc[first_gone & (h.ym < 202512), "r"] = delist_ret
    h["w_mcap"] = h.groupby(["co_code", "form_year"]).w_mcap.ffill().fillna(0)
    return h

def port(sel, vw=False, delist_ret=0.0):
    h = holdings_returns(sel, delist_ret)
    if vw:
        return h.groupby("ym").apply(lambda g: np.average(g.r, weights=g.w_mcap) if g.w_mcap.sum() > 0 else np.nan)
    return h.groupby("ym").r.mean()

def build(u, vw=False, delist_ret=0.0):
    R = pd.DataFrame({
        "All firms (benchmark)": port(u, vw, delist_ret),
        "Excl. India-model flags": port(u[~u.flag_india], vw, delist_ret),
        "Excl. Altman distress zone": port(u[~u.flag_altman], vw, delist_ret),
        "Excl. Beneish flags": port(u[~u.flag_beneish], vw, delist_ret),
        "Excl. high accruals (TATA)": port(u[~u.flag_tata], vw, delist_ret),
        "India-flagged only": port(u[u.flag_india], vw, delist_ret),
        "Altman-zone only": port(u[u.flag_altman], vw, delist_ret),
        "Beneish-flagged only": port(u[u.flag_beneish], vw, delist_ret),
        "High-accrual only": port(u[u.flag_tata], vw, delist_ret),
    })
    R["Long-short India (clean − flagged)"] = R["Excl. India-model flags"] - R["India-flagged only"]
    R["Long-short Altman (clean − zone)"] = R["Excl. Altman distress zone"] - R["Altman-zone only"]
    R["Long-short Beneish (clean − flagged)"] = R["Excl. Beneish flags"] - R["Beneish-flagged only"]
    R["Long-short accruals (low − high)"] = R["Excl. high accruals (TATA)"] - R["High-accrual only"]
    return R

base = build(uni)
base.to_csv(f"{OUT_DIR}/rq4_monthly_returns_ew.csv")
print(base.index.min(), "-", base.index.max(), len(base), "months")
""")

md(r"""
### 2a. Risk factors built from the same Prowess universe

Flagged firms are smaller and cheaper than average, so a raw return gap could just be size or value exposure. We build Indian factors the Fama-French (1993) and Carhart (1997) way from our own universe each September: **MKT** (value-weighted market minus T-bill), **SMB** (small minus big, median split on September market cap), **HML** (high minus low book-to-market, 30/70 split; book = FY Y net worth) and **WML** (winners minus losers on months t−12 to t−2, monthly). Portfolios inside each factor are value-weighted.

(The IIMA Indian Fama-French data of Agarwalla, Jacob and Varma could replace these if downloaded; the logic is the same.)
""")

code(r"""
# Annual size/value sorts in September
f = uni[["co_code", "form_year", "mcap", "nw"]].copy()
f = f[f.nw > 0]; f["bm"] = f.nw / f.mcap
f["S"] = np.where(f.mcap <= f.groupby("form_year").mcap.transform("median"), "S", "B")
q3, q7 = f.groupby("form_year").bm.transform(lambda s: s.quantile(.3)), f.groupby("form_year").bm.transform(lambda s: s.quantile(.7))
f["V"] = np.where(f.bm <= q3, "L", np.where(f.bm >= q7, "H", "M"))
fh = f[["co_code", "form_year", "S", "V"]].merge(HOLD, on="form_year")
fh = fh.join(mr[["ret"]], on=["co_code", "ym"]).merge(LAG, on=["co_code", "ym"], how="left").dropna(subset=["ret", "w_mcap"])
vw = lambda g: np.average(g.ret, weights=g.w_mcap) if g.w_mcap.sum() > 0 else np.nan
p6 = fh.groupby(["ym", "S", "V"]).apply(vw).unstack(["S", "V"])
SMB = p6["S"].mean(axis=1) - p6["B"].mean(axis=1)
HML = (p6[("S", "H")] + p6[("B", "H")]) / 2 - (p6[("S", "L")] + p6[("B", "L")]) / 2
mk = fh.groupby("ym").apply(vw)
MKT = mk - rf.reindex(mk.index).fillna(0)

# Monthly momentum: rank on cumulative return t-12..t-2 among this year's universe
m = mret[["co_code", "ym", "ret"]].copy()
m["d"] = pd.to_datetime(m.ym.astype(str), format="%Y%m")
m = m.sort_values(["co_code", "d"])
m["lr"] = np.log1p(m.ret)
m["mom"] = m.groupby("co_code").lr.transform(lambda s: s.shift(2).rolling(11, min_periods=8).sum())
m["form_year"] = np.where(m.ym % 100 >= 10, m.ym // 100, m.ym // 100 - 1)
m = m.merge(uni[["co_code", "form_year"]], on=["co_code", "form_year"]).merge(LAG, on=["co_code", "ym"], how="left").dropna(subset=["mom", "ret", "w_mcap"])
lo, hi = m.groupby("ym").mom.transform(lambda s: s.quantile(.3)), m.groupby("ym").mom.transform(lambda s: s.quantile(.7))
WML = m[m.mom >= hi].groupby("ym").apply(vw) - m[m.mom <= lo].groupby("ym").apply(vw)
FAC = pd.DataFrame({"MKT": MKT, "SMB": SMB, "HML": HML, "WML": WML}).dropna()
FAC.to_csv(f"{OUT_DIR}/rq4_factors.csv")
(FAC.mean() * 12).round(3).to_frame("mean per year").T
""")

code(r"""
def perf(R, bench="All firms (benchmark)"):
    out = {}
    for c in R:
        r = R[c].dropna(); ls = c.startswith("Long-short")
        ex = r - (0 if ls else rf.reindex(r.index).fillna(0))
        wealth = (1 + r).cumprod(); dd = wealth / wealth.cummax() - 1
        diff = r if ls else (r - R[bench].reindex(r.index))
        nw = sm.OLS(diff.values, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        F = FAC.reindex(diff.index).dropna(); y = diff.reindex(F.index)
        capm = sm.OLS(y, sm.add_constant(F[["MKT"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        ff4 = sm.OLS(y, sm.add_constant(F)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        out[c] = {"CAGR": wealth.iloc[-1] ** (12 / len(r)) - 1 if not ls else np.nan, "Vol (ann.)": r.std() * np.sqrt(12),
                  "Sharpe": ex.mean() / r.std() * np.sqrt(12), "Max drawdown": dd.min() if not ls else np.nan,
                  "Return gap (ann.)": diff.mean() * 12, "t (NW)": np.nan if c == bench else nw.tvalues[0],
                  "CAPM alpha (ann.)": np.nan if c == bench else capm.params["const"] * 12,
                  "t CAPM": np.nan if c == bench else capm.tvalues["const"],
                  "4-factor alpha (ann.)": np.nan if c == bench else ff4.params["const"] * 12,
                  "t 4-factor": np.nan if c == bench else ff4.tvalues["const"],
                  "SMB beta": np.nan if c == bench else ff4.params["SMB"], "HML beta": np.nan if c == bench else ff4.params["HML"]}
    return pd.DataFrame(out).T

print("Return gap = portfolio minus the all-firms benchmark (long-short rows: the long-short return itself).")
t1 = perf(base); t1.round(3).to_csv(f"{OUT_DIR}/rq4_t1_performance_ew.csv"); t1.round(3)
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 5))
show = ["All firms (benchmark)", "Excl. India-model flags", "Excl. Altman distress zone", "India-flagged only"]
styles = {"All firms (benchmark)": dict(c="black", lw=2), "Excl. India-model flags": dict(c="#1f77b4", lw=2.2),
          "Excl. Altman distress zone": dict(c="#ff7f0e", lw=1.8), "India-flagged only": dict(c="#d62728", lw=1.8, ls="--")}
idx = pd.to_datetime(base.index.astype(str), format="%Y%m")
for c in show:
    ax.plot(idx, (1 + base[c]).cumprod(), label=c, **styles[c])
ax.set_yscale("log"); ax.set_ylabel("Growth of Rs 1 (log scale)")
ax.set_title("Avoiding red-flag firms: equal-weight portfolios, Oct 2004 – Dec 2025")
ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/rq4_f1_wealth.png", dpi=160); plt.show()
""")

md(r"""
### 2b. Transaction costs

The screen changes holdings once a year. Extra cost = (extra one-way turnover from dropping and re-adding flagged firms) × cost per trade. We show 0.5% and 1% per one-way trade, generous for Indian small caps.
""")

code(r"""
def annual_turnover(sel):
    # equal-weight one-way turnover at each September rebalance (ignores drift within the year)
    out = {}
    yrs = sorted(sel.form_year.unique())
    for a, b in zip(yrs[:-1], yrs[1:]):
        A, B = set(sel[sel.form_year == a].co_code), set(sel[sel.form_year == b].co_code)
        wa = pd.Series(1 / len(A), index=list(A)); wb = pd.Series(1 / len(B), index=list(B))
        out[b] = 0.5 * wa.reindex(A | B, fill_value=0).sub(wb.reindex(A | B, fill_value=0)).abs().sum()
    return pd.Series(out).mean()

to_b = annual_turnover(uni)
rows = []
for name, sel in [("Excl. India-model flags", uni[~uni.flag_india]), ("Excl. Altman distress zone", uni[~uni.flag_altman]),
                  ("Excl. Beneish flags", uni[~uni.flag_beneish])]:
    extra = annual_turnover(sel) - to_b
    gap = t1.loc[name, "Return gap (ann.)"]
    rows.append({"portfolio": name, "turnover/yr": annual_turnover(sel), "benchmark turnover/yr": to_b,
                 "gross gap": gap, "net gap at 0.5%": gap - 2 * extra * 0.005, "net gap at 1%": gap - 2 * extra * 0.01})
t1c = pd.DataFrame(rows).set_index("portfolio")
t1c.round(4).to_csv(f"{OUT_DIR}/rq4_t1c_costs.csv"); t1c.round(4)
""")

md(r"""
## 3. Lead time: how early were failures flagged?

**Leak-free version.** A firm's first distress year is E. Under the label, a firm can be "distressed" in E because its interest cover was already below 1 in E−1, so a flag in E−1 is partly a confirmation. We therefore count a flag k years before E only if the firm looked **healthy** in E−k (not distressed, interest cover ≥ 1, net worth positive), the same rule as Notebook 1. The version-1 count (any firm) is shown for comparison.

Only a few dozen firms were still healthy one year before their first distress year (most first fail the interest-cover test the year before), so the 1-year leak-free figure rests on few events; the 2- and 3-year figures are the informative ones.

**Insolvency lead time.** For firms admitted to CIRP, was the firm flagged at the 1st, 2nd and 3rd September before the admission date?
""")

code(r"""
p = panel[["co_code", "fy", "distress"]].copy()
p["prev"] = p.groupby("co_code").distress.shift(1)
first = p[(p.distress == 1) & (p.prev == 0)].groupby("co_code").fy.min().rename("E").reset_index()
first = first[first.E.between(2007, 2025)]
f = uni.set_index(["co_code", "form_year"])

def lead_table(events, year_col, require_healthy):
    rows = []
    for _, r in events.iterrows():
        rec = {}
        for k in (1, 2, 3):
            key = (r.co_code, int(r[year_col]) - k + (0 if year_col == "E" else 1))
            inside = key in f.index
            ok_h = inside and (bool(f.healthy.get(key)) or not require_healthy)
            rec[f"in_{k}"] = ok_h
            rec[f"india_{k}"] = bool(f.flag_india.get(key)) if ok_h else np.nan
            rec[f"altman_{k}"] = bool(f.flag_altman.get(key)) if ok_h else np.nan
        rows.append(rec)
    lt = pd.DataFrame(rows)
    out = {}
    for name, pre in [("India model", "india"), ("Altman distress zone", "altman")]:
        out[name] = {**{f"events, {k} yr before": int(lt[f"in_{k}"].sum()) for k in (1, 2, 3)},
                     **{f"flagged {k} yr before": lt[f"{pre}_{k}"].dropna().astype(float).mean() for k in (1, 2, 3)}}
    return pd.DataFrame(out).T

ev_cirp = ibbi.sort_values("cirp_start").drop_duplicates("co_code")
ev_cirp = ev_cirp.assign(Y1=np.where(ev_cirp.cirp_start.dt.month >= 10, ev_cirp.cirp_start.dt.year, ev_cirp.cirp_start.dt.year - 1))
t2 = pd.concat({
    "Distress, healthy firms only (leak-free)": lead_table(first, "E", True),
    "Distress, any firm (version 1, leaks)": lead_table(first, "E", False),
    "IBBI insolvency, any firm": lead_table(ev_cirp, "Y1", False),
    "IBBI insolvency, healthy firms only": lead_table(ev_cirp, "Y1", True),
})
# For scale: how often each screen flags a random firm-year (all firms, and healthy firms only).
# A lead-time hit rate is only informative if it is well above these base rates.
base_all = {"India model": uni.flag_india.mean(), "Altman distress zone": uni.flag_altman.mean()}
base_h = {"India model": uni[uni.healthy].flag_india.mean(), "Altman distress zone": uni[uni.healthy].flag_altman.mean()}
t2["base flag rate, all firms"] = [base_all[m] for m in t2.index.get_level_values(1)]
t2["base flag rate, healthy firms"] = [base_h[m] for m in t2.index.get_level_values(1)]
t2.round(3).to_csv(f"{OUT_DIR}/rq4_t2_lead_time.csv"); t2.round(3)
""")

md(r"""
## 4. Robustness
1. Value-weighted portfolios (big firms dominate, closer to what a fund holds).
2. Only the 500 largest firms by market cap each September (a Nifty 500 look-alike).
3. Harsh delisting: −50% in the month a stock disappears.
4. Sub-periods: before and after IBC (Oct 2004 – Sep 2016 vs Oct 2016 – Dec 2025).

Because we test many portfolios, the p-values for "Excl. India-model flags" across these cuts are adjusted with Holm's method.
""")

code(r"""
from scipy import stats as st
rob = {"Equal-weighted (base)": t1}
rob["Value-weighted"] = perf(build(uni, vw=True))
rob["Top 500 by market cap (EW)"] = perf(build(uni[uni.top500]))
rob["Harsh delisting -50% (EW)"] = perf(build(uni, delist_ret=-0.5))
rob["Pre-IBC Oct 2004-Sep 2016 (EW)"] = perf(base.loc[:201609])
rob["Post-IBC Oct 2016-Dec 2025 (EW)"] = perf(base.loc[201610:])
keep = ["Excl. India-model flags", "Excl. Altman distress zone", "Long-short India (clean − flagged)", "Long-short Altman (clean − zone)"]
cols = ["Return gap (ann.)", "t (NW)", "CAPM alpha (ann.)", "t CAPM", "4-factor alpha (ann.)", "t 4-factor"]
t3 = pd.concat({k: v.loc[keep, cols] for k, v in rob.items()})
fam = t3.xs("Excl. India-model flags", level=1)
praw = 2 * st.norm.sf(fam["t 4-factor"].abs())
fam_adj = pd.DataFrame({"4-factor alpha (ann.)": fam["4-factor alpha (ann.)"], "p raw": praw,
                        "p Holm": multipletests(praw, method="holm")[1]}, index=fam.index)
bench = pd.concat({k: v.loc[["All firms (benchmark)"], ["CAGR", "Sharpe", "Max drawdown"]] for k, v in rob.items()})
t3.round(4).to_csv(f"{OUT_DIR}/rq4_t3_robustness.csv"); bench.round(3).to_csv(f"{OUT_DIR}/rq4_t3b_benchmarks.csv")
fam_adj.round(4).to_csv(f"{OUT_DIR}/rq4_t3c_holm.csv")
display(bench.round(3)); display(t3.round(3)); fam_adj.round(3)
""")

code(r"""
b, x, a, fl, ls = (t1.loc[k] for k in ["All firms (benchmark)", "Excl. India-model flags", "Excl. Altman distress zone",
                                       "India-flagged only", "Long-short India (clean − flagged)"])
print(f"Benchmark EW: CAGR {b.CAGR:.1%}, Sharpe {b.Sharpe:.2f}, max DD {b['Max drawdown']:.1%}")
print(f"Excl. India flags: gap {x['Return gap (ann.)']:.2%}/yr (t {x['t (NW)']:.2f}); CAPM alpha {x['CAPM alpha (ann.)']:.2%} (t {x['t CAPM']:.2f}); 4-factor alpha {x['4-factor alpha (ann.)']:.2%} (t {x['t 4-factor']:.2f})")
print(f"Excl. Altman zone: gap {a['Return gap (ann.)']:.2%}/yr (t {a['t (NW)']:.2f}); 4-factor alpha {a['4-factor alpha (ann.)']:.2%} (t {a['t 4-factor']:.2f})")
print(f"India-flagged only: gap {fl['Return gap (ann.)']:.2%}/yr (t {fl['t (NW)']:.2f}); 4-factor alpha {fl['4-factor alpha (ann.)']:.2%} (t {fl['t 4-factor']:.2f})")
print(f"Long-short India: {ls['Return gap (ann.)']:.2%}/yr (t {ls['t (NW)']:.2f}); 4-factor alpha {ls['4-factor alpha (ann.)']:.2%} (t {ls['t 4-factor']:.2f}); SMB beta {ls['SMB beta']:.2f}")
print("Lead time:"); print(t2.round(2).to_string())
""")

md(r"""
## 5. What the results say

The interpretation for the slides and report is in `RESULTS_v2.md`, written from the numbers above. *Check every number against the tables before it goes on a slide.*
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
from pathlib import Path
NB_PATH = Path(__file__).resolve().parents[3] / "notebooks" / "02_rq4_investor_backtest.ipynb"
nbf.write(nb, str(NB_PATH))
print(f"wrote {NB_PATH}")
