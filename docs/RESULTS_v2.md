# Group 13 results, version 2 (21 Dec 2026)

Source: `G13_notebook1_RQ1-RQ3_v2.ipynb` and `G13_notebook2_RQ4_backtest_v2.ipynb`, tables in `outputs_v2/`. Every number below is copied from those tables (file names in brackets). Re-check them against the tables before they go on a slide.

## Data and labels
- 7,323 listed non-financial firms, 126,248 firm-years, FY1999–2025 (CMIE Prowess). Distress sample: 72,826 firm-years of firms healthy at t, 3,873 of which become distressed within 2 years (5.3%) [t0_sample].
- The distress label is broad: only 13.4% of firms labelled distressed in FY2015–22 ever entered insolvency (CIRP). But the label caught 68% of CIRP firm-years within 2 years, with a 20% false-alarm rate [t1b_ibbi_external]. We present it as "accounting distress": an early stage that sometimes ends in insolvency.
- Working capital now comes from Prowess's net working capital field. The old measure fell from 0.13 to 0.04 of assets in FY2011 only because of the Revised Schedule VI format [t0b_wc_fix, f0_wc_fix].

## RQ1 Fit
- **Original Altman Z″** is a weak early warning for firms that look healthy. AUC is 0.64 for distress within 2 years, the distress zone catches 33% of these firms, and it raises false alarms on 13% of the rest [t1].
- **On real insolvency it does better.** Z″ ranks firms that enter CIRP within 2 years with an AUC of 0.80, but only 0.63 among firms that look healthy [t1b]. So most of Z″'s skill comes from firms that already look sick.
- **Original Beneish M is close to a coin toss.** AUC is 0.56, and it flags 39% of manipulation years against 25% of clean years [t1]. Accruals alone (TATA) do as well (AUC 0.56).
- **Why Z″ does badly in India.** Book equity / liabilities is extremely spread out in Indian small firms (it runs up to 110 at the 99th percentile). With Altman's published weights it drives 86% of the score's variation. Re-estimated on Indian data, each of the four ratios gets a similar share (19–30%) [t2a].

## RQ2 Recalibrate (train FY2000–15, test FY2018–23)
- **India-weighted Z″** reaches an out-of-sample AUC of 0.71, against 0.63 for the original on the same 20,268 test rows (DeLong p < 0.001) [t2]. It also beats every accounting benchmark:

  | Model | Test AUC |
  |---|---|
  | India-weighted Z″ | 0.71 |
  | India Z″ plus size and industry | 0.70 |
  | EBIT/TA alone | 0.68 |
  | Zmijewski-type | 0.67 |
  | Ohlson-type | 0.65 |
  | Original Z″ | 0.63 |

  Re-weighting a familiar model is enough. Adding variables does not help.
- **Market variables add little.** On firms with share prices, a Shumway-type model (accounting plus market variables) scores 0.71 against 0.72 for India Z″ (p = 0.21). Adding market variables to India Z″ gives 0.73 (p = 0.05) [t2m].
- **Controls.** With size, 25 industry dummies and year dummies, all four ratios stay significant (p < 0.001), and their standardised weights move little (book equity / liabilities falls from −0.29 to −0.21 per s.d.) [t2c].
- **The honest caveat: the gain is on our own label.** On IBBI insolvency cases (FY2016–22), India Z″ (0.79) is no better than the original (0.80, p = 0.35). The simple Zmijewski-type model does best (0.82) [t2d]. Re-weighting improves the prediction of accounting distress, not of legal insolvency.
- **Beneish re-estimated does not help.** Out of sample (FY2016–25, 103 cases), the original scores 0.55. The re-estimated versions score 0.52 (8 indices), 0.51 (ridge) and 0.52 (3 indices); accruals alone score 0.54. On grade-A cases (final SEBI orders) every version is about 0.50. The ridge penalty shrinks every weight to almost zero, which itself says there is no signal [t2e, t2b].
  - 44 of the 207 manipulation years in the panel have no M-score, mostly because cost of goods sold is missing, so the gross-margin index can't be computed (35 cases) [t2e0].
  - Indian manipulation (fictitious cash, related-party diversion) doesn't show up in Beneish's accrual and sales indices.

## RQ3 Stability
- **Weights differ across the four regimes** (Wald p < 0.001) [t3b].
  - **2008 (GFC):** a real break (p = 0.0003). It survives without working capital (p = 0.0007), so it isn't the FY2011 reporting change. EBIT/TA's weight per s.d. rises from −0.28 to −0.43, and book equity / liabilities falls from −0.50 to −0.23 [t3a].
  - **2016:** significant once working capital is fixed (p = 0.009), but not without working capital (p = 0.27). The shift is in working capital's weight. Statements under Ind AS do not differ from Indian GAAP statements in the same years (p = 0.89) [t3d], so the 2016 change is not the accounting standard. It points to the IBC, demonetisation and GST period.
  - **2020 (COVID):** borderline (p = 0.06).
  - Over 25 years the weight on book equity / liabilities shrinks steadily (−0.50 to −0.08 per s.d.), while profitability (EBIT/TA) peaks in 2016–19, when the IBC let creditors push loss-making firms into insolvency [t3a, f2].
- **Does the drift matter for prediction? Hardly.** A model trained only on the previous regime predicts the next one about as well as a model trained on all earlier years. For 2016–19 the AUCs are 0.70 vs 0.71 (p = 0.02); for 2020–25, 0.70 vs 0.70 (p = 0.83). Both beat the original Z″ (0.63) [t3c].
  - *Takeaway: the weights drift and the GFC break is real, but a pooled India model is good enough for an investor. The big gain comes from using Indian weights at all, not from re-estimating them every regime.*
- **Beneish:** no change at 2016 (p = 0.38), but with about 160 cases the test has little power [t3g].

## Robustness (Notebook 1) [t4]

| Sample | Original AUC | India AUC | Break test |
|---|---|---|---|
| Excluding imputed interest | 0.63 | 0.71 | Breaks still significant |
| Top 500 by March market cap | 0.77 | 0.85 (p = 0.004) | 2008 break p = 0.02 |
| Version-1 working capital | 0.63 | 0.71 | — |

## RQ4 Use: investor backtest (Oct 2004 – Dec 2025, monthly, no look-ahead)

The India screen flags the same number of firms each year as Altman's distress zone, about 19% of the universe [rq4_t0].

**Raw returns** [rq4_t1]
- Dropping the India-flagged firms adds 0.6% a year over the all-firms benchmark (t = 1.1, not significant). Dropping Altman's zone adds 0.0%.

**Risk-adjusted returns: the result appears** [rq4_t1]
- Flagged firms are small, value-type stocks (SMB beta 0.23, HML beta 0.25), and these factors earned premiums in India. Our own factors earned MKT 10.5%, SMB 8.2%, HML 3.3% and WML 11% a year [rq4_factors].
- After a four-factor adjustment, dropping India flags earns an alpha of **+1.4% a year** (t = 2.8). The India-flagged firms have an alpha of **−4.3% a year** (t = −2.2). Long-short (clean minus flagged) earns +5.7% a year (t = 2.3).
- Altman's zone gives +0.7% a year (t = 1.9), so it is weaker.

**This fits the "distress risk puzzle."** Distressed firms earn *lower* returns than their risk exposures predict (Dichev 1998; Campbell, Hilscher & Szilagyi 2008), so avoiding them adds alpha.

**Where it holds** (Holm-adjusted p across six cuts) [rq4_t3, rq4_t3c]

| Cut | Alpha per year | Holm p | Holds? |
|---|---|---|---|
| Equal-weight | +1.4% | 0.02 | Yes |
| Top 500 | +0.8% | 0.02 | Yes |
| Harsh delisting | +1.6% | 0.01 | Yes |
| Pre-IBC (2004–16) | +2.0% | 0.02 | Yes |
| Value-weight | +0.4% | 0.11 | No |
| Post-IBC (2016–25) | +0.4% | 0.56 | No |

- After 2016 the benefit is gone. This is consistent with markets pricing distress faster once creditors can force insolvency.

**Costs** [rq4_t1c]
- The screen adds about 4 percentage points of turnover a year. At 1% per trade the raw gap falls only from 0.64% to 0.56% a year.

**Lead time, leak-free** [rq4_t2]
- Two years before a firm's first distress year, among firms that still looked healthy, the India screen had flagged 20% and Altman 22%. Their base rates among healthy firms are 8% and 10%, so the screens flag 2.4 and 2.2 times more often than by chance.
- The 1-year figure is based on only 38 events, because most firms already fail the interest-cover test the year before.
- The version-1 claim (61% vs 47% one year ahead) came from the leak and should not be used.

**Lead time to insolvency** [rq4_t2]
- For CIRP firms, the India screen had flagged 69% at the September before admission, 61% two years before and 52% three years before. Altman's zone is about the same (68%, 58%, 51%), against a base rate of 19%.
- Among firms that still looked healthy, both screens catch only 13–26%. Insolvency is mostly seen coming once a firm already looks sick.

**Beneish and accruals** [rq4_t1]
- Dropping Beneish-flagged firms adds +0.6% a year (t = 2.5). A plain accruals screen does at least as well: dropping the top accrual quartile adds +0.9% a year (t = 3.3), and long-short earns +3.5% a year (t = 3.3).
- So the Beneish result is the accrual anomaly (Sloan 1996), not fraud detection.

## One-line answers
1. **Fit:** The Western models work poorly on Indian firms that look healthy. Z″ ranks insolvency well only once firms already look sick, and M is close to a coin toss.
2. **Recalibrate:** Indian weights lift the Z″ AUC from 0.63 to 0.71 for accounting distress and beat standard benchmarks. They do not improve insolvency prediction, and Beneish cannot be fixed by re-weighting.
3. **Stability:** The weights shift, with a real break at the GFC and a post-2016 shift that is not caused by Ind AS. But the drift barely changes prediction accuracy.
4. **Use:** Avoiding India-flagged firms earns a risk-adjusted 1.4% a year, robust in large firms and with harsh delisting. It is weak value-weighted and gone after IBC. The screen gives real warning time before insolvency.

## RQ5 Governance signals (Notebook 3, added 21 Dec 2026)

Data: three Prowess downloads (shareholding pattern with promoter holding and pledging, auditor history, company identity), built into `governance_firm_year.csv` by `src/g13/build_governance.py`. Prowess has no audit-opinion, qualification or going-concern field, so audit qualifications are not covered. Pledge disclosure starts in FY2009; where Prowess reports no pledge value but does report promoter holding, the pledge is read as 0 (FY2016+ reports only positive pledges).

Sample: healthy firms at t, FY2009–2023, 51,150 firm-years with 2,661 distress events; 68% have shareholding data.

- **Raw pattern** [t5a]: distress within 2 years is 5.4% with no pledge, 6.6% (pledge 0–25%), 10.1% (25–50%) and 15.4% (over 50% of promoter shares pledged), nearly 3 times as often. Promoter holding below 25%: 10.4%. Early auditor change: 5.4% (no difference). Big Four auditor: 3.8%.
- **Out of sample** (train FY2009–15, test FY2018–23, 14,986 rows, 852 events) [t5b]: India Z″ 0.694; + pledging 0.704 (p = 0.004); + promoter holding 0.697 (p = 0.06); + auditor 0.695 (p = 0.75); + all governance 0.707 (p = 0.006); governance alone 0.621.
- **On insolvency** (66 CIRP cases in the test years) [t5c]: India Z″ 0.63; + pledging 0.68 (p = 0.006).
- **Coefficients** (all years, year dummies) [t5d]: share pledged, odds ratio 1.25 per s.d. (p < 0.001); promoter holding 0.92 (p = 0.002); Big Four auditor 0.62 (p < 0.001); early auditor change 1.15 (p = 0.12); change in holding, no effect.
- **Robustness** [t5e]: training on FY2013–15 only (explicit zero pledges) gives a gain of 0.008 (p = 0.10); excluding the FY2018 rotation year from the test, 0.010 (p = 0.05).

**One line:** promoter pledging is the only governance signal that adds warning power beyond the accounts, and the gain is small; auditor changes add nothing.
