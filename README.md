# India Red-Flag Radar · Group 13

**Do Western red-flag models fit India?** Testing, re-estimating and tracking the stability of Altman Z″ and Beneish M across India's regulatory regimes, 2000–2025.
Financial Analytics, IIM Bodh Gaya (Prof. Amrit Panda), Group 13.

Data: CMIE Prowess, all listed non-financial firms, FY1999–2025 (7,323 firms, 126,248 firm-years), plus IBBI insolvency data and a hand-collected list of manipulation cases.

## Folder layout

```
data/
  raw/          Prowess zips (not in GitHub)
  external/     IBBI, manipulation list, T-bill rates
  processed/    firm-year panel and monthly returns (not in GitHub)
src/g13/
  build_panel.py        raw Prowess -> data/processed/panel_firm_year_v3.csv
  build_monthly.py      daily prices -> data/processed/monthly_returns.csv
  build_scores.py       panel -> app/data/scores.csv.gz (dashboard scores)
  build_governance.py   governance downloads -> data/processed/governance_firm_year.csv
  notebook_builders/    scripts that write the two notebooks
notebooks/
  01_rq1_rq3_model_fit_and_regimes.ipynb   RQ1 fit, RQ2 recalibrate, RQ3 stability
  02_rq4_investor_backtest.ipynb           RQ4 investor backtest
  03_rq5_governance.ipynb                  RQ5 governance signals (pledging, promoter holding, auditors)
reports/
  tables/   every number in the report and slides (CSV)
  figures/  charts (PNG)
app/
  app.py    Streamlit dashboard
  data/     derived scores only
docs/       CHANGELOG, results write-up, AI-use statement draft
```

## Run it in VS Code

1. Open the `G13_red_flag_radar` folder in VS Code (File → Open Folder).
2. Open a terminal (Terminal → New Terminal) and create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. In VS Code, pick the interpreter: Cmd/Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`.
4. Make sure `data/processed/` has the processed files (`python src/g13/build_governance.py` builds the governance one) (or rebuild them, see `data/README.md`).
5. Run the notebooks top to bottom: open `notebooks/01_...ipynb`, choose the `.venv` kernel, click "Run All"; then `02_...ipynb`. Tables go to `reports/tables/`, charts to `reports/figures/`.
   From the terminal instead:
   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace 01_rq1_rq3_model_fit_and_regimes.ipynb
   jupyter nbconvert --to notebook --execute --inplace 02_rq4_investor_backtest.ipynb
   jupyter nbconvert --to notebook --execute --inplace 03_rq5_governance.ipynb
   cd ..
   ```
6. Refresh the dashboard scores and start the dashboard:
   ```bash
   python src/g13/build_scores.py
   streamlit run app/app.py
   ```
   It opens at http://localhost:8501.

Each notebook takes under a minute on a laptop. To regenerate a notebook from its builder script: `python src/g13/notebook_builders/make_nb01.py` (or `make_nb02.py`).

**Google Colab:** upload the processed files to Drive and set `G13_DATA` (and `G13_RF` for the T-bill file in Notebook 2) as shown in each notebook's first code cell. `G13_OUT` and `G13_FIG` set where tables and charts are written.

## Dashboard tabs

Home · Firm lookup · Watchlist · Model fit (RQ1–2) · Regime shifts (RQ3) · Investor backtest (RQ4) · Governance (RQ5). Clean black frosted-glass theme (Inter font, blue accent), matching the Scam Link Radar prototype.
Firm scores use the India-weighted Z″ logit from RQ2 (trained FY2000–15). The 7,216 firms with data in FY2000–2025 are in the lookup (107 more firms appear only in FY1999, Beneish's lag year).

## Data licence

Prowess data belongs to CMIE and is licensed to the institute. Raw and processed Prowess files are excluded by `.gitignore`; only derived scores and result tables are in this repository.
