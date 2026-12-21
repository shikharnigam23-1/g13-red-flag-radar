"""Build monthly returns and month-end market cap from Prowess daily price files (D1-D5).
Usage (from the project root): python src/g13/build_monthly.py
       reads data/raw/prowess/D*_daily_prices_*.zip, writes data/processed/monthly_returns.csv
Daily return = NSE gross return, else BSE (Prowess 'Times', 1.02 = +2%).
Monthly return = product of daily gross returns - 1. Month-end market cap = last available
(NSE, else BSE), Rs. million. Days traded in month is kept to filter illiquid stocks."""
import sys, glob, zipfile, io
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data/raw/prowess")
out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data/processed/monthly_returns.csv")
parts = []
for z in sorted(glob.glob(f"{src}/D*_daily_prices_*.zip")):
    with zipfile.ZipFile(z) as zf:
        name = [n for n in zf.namelist() if n.endswith("_dat.txt")][0]
        with zf.open(name) as fh:
            for ch in pd.read_csv(io.TextIOWrapper(fh), sep="|", na_values="NA", chunksize=2_000_000,
                                  usecols=["co_code", "co_stkdate", "bse_returns", "bse_market_cap",
                                           "nse_returns", "nse_market_cap"]):
                ch["r"] = ch.nse_returns.fillna(ch.bse_returns)
                ch["mcap"] = ch.nse_market_cap.fillna(ch.bse_market_cap)
                ch["ym"] = ch.co_stkdate // 100
                ch["logr"] = np.log(ch.r.where(ch.r > 0))
                ch = ch.sort_values(["co_code", "co_stkdate"])
                g = ch.groupby(["co_code", "ym"])
                parts.append(pd.DataFrame({"logr": g.logr.sum(min_count=1), "days": g.r.count(),
                                           "mcap": g.mcap.last(), "last_date": g.co_stkdate.max()}).reset_index())
    print("done", z, flush=True)
m = pd.concat(parts)
# a month can straddle two chunks: combine
m = m.sort_values("last_date").groupby(["co_code", "ym"]).agg(
    logr=("logr", lambda s: s.sum(min_count=1)), days=("days", "sum"), mcap=("mcap", "last")).reset_index()
m["ret"] = np.exp(m.logr) - 1
m = m.drop(columns="logr")
m.to_csv(out, index=False)
print(len(m), "firm-months,", m.co_code.nunique(), "firms,", m.ym.min(), "-", m.ym.max())
