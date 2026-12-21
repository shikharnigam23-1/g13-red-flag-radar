"""Build the RQ5 governance firm-year panel from three Prowess downloads (21 Dec 2026).

Usage (from the project root):
    python src/g13/build_governance.py
Reads data/raw/prowess/governance/
    133942_1_15_*  shareholding pattern (quarterly): promoter holding and promoter pledging
    133942_1_35_*  auditor history: auditor name and audit-firm registration number by year
    133942_1_5_*   company identity (ownership group)
Writes data/processed/governance_firm_year.csv, one row per company and fiscal year (March year-end):
    promoter_pct     promoter holding at the end of March of FY t (%)
    d_promoter       change in promoter holding over the year to March t (percentage points)
    pledge_pct       share of promoter holding pledged at March t (%), FY2009 onward.
                     Prowess reports a value only when a pledge exists in most years
                     (FY2016+ has no zeros at all), so a missing value with a valid
                     promoter holding is read as 0. FY2013-15 report zeros explicitly.
    pledge_any       pledge_pct > 0
    aud_change       the statutory auditor in FY t shares no audit firm with FY t-1
    aud_change_early an auditor change after less than 5 years with the previous auditor
                     (mandatory rotation since FY2018 forces changes after 5 or 10 years)
    big4             the auditor belongs to a Big Four network (Deloitte / A F Ferguson,
                     KPMG's B S R firms, PwC's Price Waterhouse / Lovelock & Lewes / Dalal & Shah,
                     EY's S R Batliboi / S R B C firms)
    business_group   Prowess ownership group is a named business group (not standalone
                     private, foreign or government); a current snapshot, so a control only
No auditor-opinion field exists in Prowess, so audit qualifications are not covered.
"""
from pathlib import Path
import re
import glob
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/prowess/governance"
OUT = ROOT / "data/processed/governance_firm_year.csv"


def read(code):
    f = glob.glob(str(RAW / f"*_{code}_*" / "*_dat.txt"))[0]
    return pd.read_csv(f, sep="|", na_values="NA", low_memory=False)


# 1. Shareholding: March snapshot of each year
sh = read("1_15")
sh = sh[sh.shp_date % 10000 == 331].copy()
sh["fy"] = sh.shp_date // 10000
sh = sh.rename(columns={"shp_cocode": "co_code"}).drop_duplicates(["co_code", "fy"], keep="last")
g = sh[["co_code", "fy", "promoters_pct", "promoters_plg_pct"]].rename(
    columns={"promoters_pct": "promoter_pct", "promoters_plg_pct": "pledge_pct"})
pledge_era = g.fy >= 2009
g.loc[pledge_era & g.pledge_pct.isna() & g.promoter_pct.notna(), "pledge_pct"] = 0.0
g.loc[~pledge_era, "pledge_pct"] = np.nan
g["pledge_any"] = (g.pledge_pct > 0).astype(float).where(g.pledge_pct.notna())
g = g.sort_values(["co_code", "fy"])
prev = g.groupby("co_code").shift(1)
g["d_promoter"] = np.where(prev.fy == g.fy - 1, g.promoter_pct - prev.promoter_pct, np.nan)

# 2. Auditor history: March (or the latest) audit of each fiscal year
au = read("1_35").rename(columns={"audhist_cocode": "co_code"})
au["fy"] = np.where(au.audhist_date % 10000 <= 331, au.audhist_date // 10000, au.audhist_date // 10000 + 1)


def norm(name):
    s = re.sub(r"[^A-Z& ]", " ", str(name).upper())
    s = re.sub(r"\b(L L P|LLP|CHARTERED ACCOUNTANTS|AND|CO|COMPANY|ASSOCIATES)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


au["firm_id"] = au.audhist_firm_regn_no.fillna("").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
au.loc[au.firm_id == "", "firm_id"] = au.auditor_name.map(norm)
BIG4 = r"DELOITTE|A F FERGUSON|\bB S R\b|PRICE WATERHOUSE|LOVELOCK|DALAL & SHAH|S R BATLIBOI|\bS R B C\b"
au["big4"] = au.auditor_name.fillna("").str.upper().str.contains(BIG4, regex=True)
aud = au.groupby(["co_code", "fy"]).agg(firms=("firm_id", lambda s: frozenset(s)), big4=("big4", "max")).reset_index()
aud = aud.sort_values(["co_code", "fy"])
pf = aud.groupby("co_code").firms.shift(1)
pfy = aud.groupby("co_code").fy.shift(1)
aud["aud_change"] = [float(len(a & b) == 0) if (isinstance(b, frozenset) and y0 == y - 1) else np.nan
                     for a, b, y, y0 in zip(aud.firms, pf, aud.fy, pfy)]
# Tenure of the auditor in place (years in a row with an overlapping audit firm). Since FY2018
# (Companies Act 2013) listed firms must rotate auditors after one or two 5-year terms, so many
# changes are forced. A change after less than 5 years is an "early" change: a resignation or
# removal, which is the warning sign we want.
ten = []
for c, ch, y, y0 in zip(aud.co_code, aud.aud_change, aud.fy, pfy):
    if not ten or ten[-1][0] != c or ch == 1 or np.isnan(ch):
        ten.append((c, 1))
    else:
        ten.append((c, ten[-1][1] + 1))
aud["tenure"] = [t for _, t in ten]
prev_ten = aud.groupby("co_code").tenure.shift(1)
aud["aud_change_early"] = np.where(aud.aud_change.isna(), np.nan, ((aud.aud_change == 1) & (prev_ten < 5)).astype(float))
aud["big4"] = aud.big4.astype(float)
aud = aud.drop(columns="firms")

# 3. Ownership group (snapshot)
idt = read("1_5")
standalone = idt.owner_gp_name.fillna("").str.contains(r"^Private \(|Govt\.|^NRI|^Co-operative|^Joint", regex=True)
grp = pd.DataFrame({"co_code": idt.co_code.astype(int), "business_group": (~standalone & idt.owner_gp_name.notna()).astype(float)})

gov = g.merge(aud, on=["co_code", "fy"], how="outer").merge(grp, on="co_code", how="left")
gov = gov[gov.fy.between(1999, 2025)].sort_values(["co_code", "fy"])
gov.to_csv(OUT, index=False)
print(f"{len(gov):,} firm-years, {gov.co_code.nunique():,} firms -> {OUT}")
print(gov.groupby("fy")[["promoter_pct", "pledge_any", "aud_change", "aud_change_early", "big4"]].mean().round(3).tail(17))
