# Data

| Folder | What | In GitHub? |
|---|---|---|
| `raw/prowess/` | CMIE Prowess downloads (A/B annual financials, C company identity, D1–D5 daily prices; `governance/`: shareholding and pledging, auditor history, ownership) | **No** (CMIE licence) |
| `external/` | IBBI insolvency (CIRP) files, the 57-case manipulation list, 91-day T-bill rates | Yes |
| `processed/` | `panel_firm_year_v3.csv`, `governance_firm_year.csv`, `monthly_returns.csv`, `manipulation_firm_years_v2.csv`, `ibbi_matched_to_panel.csv` | **No** (built from Prowess) |

Rebuild `processed/` from the raw zips:

```bash
python src/g13/build_panel.py      # -> data/processed/panel_firm_year_v3.csv
python src/g13/build_monthly.py    # -> data/processed/monthly_returns.csv
```

`manipulation_firm_years_v2.csv` and `ibbi_matched_to_panel.csv` were matched to Prowess company codes by hand and are kept with the processed files.
The dashboard uses only `app/data/scores.csv.gz` (derived scores, built by `src/g13/build_scores.py`).
