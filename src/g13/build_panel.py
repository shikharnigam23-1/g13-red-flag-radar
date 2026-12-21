"""Build the Group 13 (v3, 21 Dec 2026: v2 fixes marked FIX, v3 fixes marked FIX v3) firm-year panel from CMIE Prowess dx downloads.

Inputs (pipe-separated, units Rs. million):
  z70/...175202_dat.txt        annual standalone financials, set 1
  8bdf437c-.../...182002_dat.txt  annual standalone financials, set 2 (old-format fields)
  z5/...175202_dat.txt         company identity (industry, listing dates)
Usage (from the project root): python src/g13/build_panel.py
       reads data/raw/prowess/{A,B,C}_*.zip, writes data/processed/panel_firm_year_v3.csv
       (optional: python src/g13/build_panel.py <folder with the zips> <output.csv>)
Output:
  panel.csv   one row per listed non-financial company and fiscal year, with
              Altman Z'' (EM version), Beneish M (8 indices), distress label
"""
import glob
import numpy as np
import pandas as pd

import sys, zipfile, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/prowess"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/processed/panel_firm_year_v3.csv"

def read_zip(prefix, **kw):
    """Read the *_dat.txt file inside data/raw/prowess/<prefix>_*.zip (pipe-separated)."""
    z = next(RAW.glob(f"{prefix}_*.zip"))
    with zipfile.ZipFile(z) as zf:
        name = [n for n in zf.namelist() if n.endswith("_dat.txt")][0]
        with zf.open(name) as fh:
            return pd.read_csv(io.TextIOWrapper(fh), sep="|", na_values="NA", **kw)

f1 = read_zip("A", low_memory=False)
f2 = read_zip("B", low_memory=False)
keys = ["sa_finance1_cocode", "sa_finance1_year"]
f2 = f2.drop(columns=[c for c in f2.columns if c in f1.columns and c not in keys])
f2 = f2.loc[:, ~f2.columns.duplicated()]
fin = f1.merge(f2, on=keys, how="left")

idt = read_zip("C", dtype=str)
idt["co_code"] = idt.co_code.astype(int)
fin = fin.merge(idt, left_on="sa_finance1_cocode", right_on="co_code", how="left")

log = {"raw company-years": len(fin), "raw companies": fin.co_code.nunique()}

# 1. Listed (ever) non-financial companies only
ever_listed = fin[["nse_listing_date", "bse_listing_date"]].notna().any(axis=1)
# FIX 1 (21 Dec): three manipulation cases that Prowess codes as financial (type 2)
# are operating companies, so keep them: LEEL Electricals (129190), DB Realty /
# Valor Estate (377122), Shirpur Gold Refinery (7633).
FORCE_KEEP = [129190, 377122, 7633]
fin = fin[((fin.co_industry_type == "1") | fin.co_code.isin(FORCE_KEEP)) & ever_listed].copy()
log["after non-financial + ever-listed filter"] = len(fin)

# 2. One report per company per fiscal year; prefer 12-month reports
fin["fy"] = fin.sa_finance1_year // 10000
fin["is12"] = fin.sa_ann_rep_months == 12
fin = fin.sort_values(["co_code", "fy", "is12", "sa_finance1_year"])
fin = fin.drop_duplicates(["co_code", "fy"], keep="last")
fin = fin[(fin.fy >= 1999) & (fin.fy <= 2025)]
log["after one report per year, FY1999-2025"] = len(fin)

# 3. Variables (Rs. million)
v = pd.DataFrame({
    "co_code": fin.co_code, "company": fin.company_name, "fy": fin.fy,
    "months": fin.sa_ann_rep_months, "format": fin.sa_fs_format,
    "industry": fin.co_industry_name, "nic": fin.nic_name,
    "listed_now": fin.listed_on_bse_nse,
    "nse_delist": fin.nse_delist_date, "bse_delist": fin.bse_delist_date,
})
g = lambda c: fin[c].astype(float) if c in fin else np.nan
v["ta"] = g("sa_total_assets")
v["ca"] = g("sa_current_assets")
v["cl"] = g("sa_curr_liab_n_prov")
v["nw"] = g("sa_net_worth")
v["re"] = g("sa_cumulative_retained_profits")
v["ebit"] = g("sa_pbit")
v["pat"] = g("sa_pat")
v["cfo"] = g("sa_cf_net_frm_op_activity")
v["sales"] = g("sa_net_sales").fillna(g("sa_sales"))
v["cogs"] = g("sa_cost_of_goods_sold")
v["rec"] = g("sa_trade_bills_receivables")
v["dep"] = g("sa_depreciation")
v["nfa"] = g("sa_net_fixed_assets")
v["inv_lt"] = g("sa_non_curr_investments").fillna(0)
v["sga"] = g("sa_selling_distribution_exp").fillna(0) + g("sa_compensation_to_employees").fillna(0)
v["interest"] = g("sa_interest_exp").fillna(g("sa_total_interest_exp"))

v["borrowings"] = g("sa_borrowings")
# FIX v3 (21 Dec): Prowess's own net working capital field keeps one definition across the
# FY2011 switch to the Revised Schedule VI format. Our old WC (current assets from the
# old-format field minus current liabilities from the new-format field) jumped from a median
# of 0.13 to 0.04 of assets in FY2011 because current liabilities started to include
# short-term borrowings and current maturities of debt (median CL/TA 0.19 -> 0.32).
v["nwc"] = g("sa_net_working_capital")
v["tl"] = g("sa_total_liabilities")
v["debt"] = g("sa_debt")
v["liab"] = v.ta - v.nw                      # total liabilities excluding equity
# FIX 2 (21 Dec): interest was missing for 23% of company-years. Fill in order:
#  a) cash interest paid from the cash-flow statement (Prowess stores it negative);
#  b) no borrowings reported -> debt-free, interest = 0 (Prowess leaves zeros as NA);
#  c) borrowings > 0 -> borrowings x the company's own median interest rate, else
#     the median rate of its industry that year, else that year's median. Flagged.
v["interest_src"] = np.where(v.interest.notna(), "reported", None)
cash_int = g("sa_cf_int_paid").abs()
fill_a = v.interest.isna() & cash_int.notna()
v.loc[fill_a, "interest"] = cash_int[fill_a]
v.loc[fill_a, "interest_src"] = "cash_paid"
fill_b = v.interest.isna() & ~(v.borrowings > 0)
v.loc[fill_b, "interest"] = 0.0
v.loc[fill_b, "interest_src"] = "no_debt"

v = v[v.ta > 0].copy()
log["after total assets > 0"] = len(v)

rate = (v.interest / v.borrowings.where(v.borrowings > 0)).where(v.interest_src == "reported")
rate = rate.clip(upper=0.5)
r_firm = rate.groupby(v.co_code).transform("median")
r_ind = rate.groupby([v.industry, v.fy]).transform("median")
r_year = rate.groupby(v.fy).transform("median")
fill_c = v.interest.isna() & (v.borrowings > 0)
v.loc[fill_c, "interest"] = v.borrowings[fill_c] * r_firm[fill_c].fillna(r_ind[fill_c]).fillna(r_year[fill_c])
v.loc[fill_c, "interest_src"] = "imputed"
log["interest source counts"] = v.interest_src.value_counts(dropna=False).to_dict()

# 4. Altman Z'' (emerging-market version used in class)
v["x1_old"] = (v.ca - v.cl) / v.ta              # v2 definition, kept for comparison
v["x1"] = v.nwc / v.ta                            # FIX v3: consistent across FY2011
v["x2"] = v.re / v.ta
v["x3"] = v.ebit / v.ta
v["x4"] = v.nw / v.liab.where(v.liab > 0)
v["z2"] = 6.56 * v.x1 + 3.26 * v.x2 + 6.72 * v.x3 + 1.05 * v.x4
v["z_zone"] = pd.cut(v.z2, [-np.inf, 1.10, 2.60, np.inf], labels=["Distress", "Grey", "Safe"])

# 5. Beneish M (8 indices; year t against t-1 for the same company)
v = v.sort_values(["co_code", "fy"])
lag = v.groupby("co_code").shift(1)
consecutive = (v.fy - lag.fy) == 1
pos = lambda s: s.where(s > 0)
gm = (v.sales - v.cogs) / pos(v.sales)
gm_l = (lag.sales - lag.cogs) / pos(lag.sales)
aq = 1 - (v.ca + v.nfa + v.inv_lt) / v.ta
aq_l = 1 - (lag.ca + lag.nfa + lag.inv_lt) / lag.ta
dr = v.dep / pos(v.dep + v.nfa)
dr_l = lag.dep / pos(lag.dep + lag.nfa)
v["dsri"] = (v.rec / pos(v.sales)) / pos(lag.rec / pos(lag.sales))
v["gmi"] = gm_l / pos(gm)
v["aqi"] = aq / pos(aq_l)
v["sgi"] = v.sales / pos(lag.sales)
v["depi"] = dr_l / pos(dr)
v["sgai"] = (v.sga / pos(v.sales)) / pos(lag.sga / pos(lag.sales))
v["tata"] = (v.pat - v.cfo) / v.ta
v["lvgi"] = (v.liab / v.ta) / pos(lag.liab / lag.ta)
idx = ["dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi"]
v.loc[~consecutive, idx] = np.nan
v["m_score"] = (-4.84 + 0.920 * v.dsri + 0.528 * v.gmi + 0.404 * v.aqi + 0.892 * v.sgi
                + 0.115 * v.depi - 0.172 * v.sgai + 4.679 * v.tata - 0.327 * v.lvgi)
v["m_flag"] = (v.m_score > -1.78).astype("float").where(v.m_score.notna())

# 6. Distress label (brief): net worth wiped out by accumulated losses (SICA "sick" test,
#    i.e. net worth <= 0) OR interest cover below 1 for two years in a row
v["icr"] = v.ebit / v.interest.where(v.interest > 0)
icr_low = v.icr < 1
icr_low_l = icr_low.groupby(v.co_code).shift(1).fillna(False).astype(bool) & consecutive
v["sick"] = (v.nw <= 0) & (v.re < 0)
v["distress"] = (v.sick | (icr_low & icr_low_l)).astype(int)
nxt = v.groupby("co_code").shift(-1)
v["distress_next"] = nxt.distress.where((nxt.fy - v.fy) == 1)
v["new_distress_next"] = np.where(v.distress == 0, v.distress_next, np.nan)

# FIX 3 (21 Dec): FY1999 is only a lag year for Beneish, so it gets no regime.
v["regime"] = pd.cut(v.fy, [1999, 2007, 2015, 2019, 2025],
                     labels=["2000-07", "2008-15", "2016-19", "2020-25"])
v.to_csv(OUT, index=False)

log["final company-years"] = len(v)
log["final companies"] = v.co_code.nunique()
for k, val in log.items():
    print(f"{k}: {val:,}" if isinstance(val, int) else f"{k}: {val}")
