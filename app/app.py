"""India Red-Flag Radar: Group 13 dashboard (FA, IIM Bodh Gaya).

Run from the project root:  streamlit run app/app.py
Reads only derived files: app/data/scores.csv.gz (built by src/g13/build_scores.py)
and the result tables in reports/tables/ (written by the two notebooks).
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app/data"
TAB = ROOT / "reports/tables"

# Team names shown on Home. Edit this list.
TEAM = ["Shikhar Nigam", "Abhinav Karela", "Brij Bhushan Singh", "Sahil Bhagwat", "Kumar Jay", "Avi Agarwal", "Aniket Rai", "Rushik Chavda"]

AMBER, CYAN, RED, GREEN, GREY, WHITE = "#ffb000", "#33d6ff", "#ff4040", "#33dd66", "#8a8a8a", "#e8e8e8"
BAND_COL = {"red": RED, "amber": AMBER, "green": GREEN, "": GREY}
MONO = "'JetBrains Mono','IBM Plex Mono',Menlo,Consolas,monospace"

st.set_page_config(page_title="India Red-Flag Radar", page_icon="◉", layout="wide")

# ---------------------------------------------------------------- style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, p, span, label, div, input, button, textarea {{
  font-family: {MONO} !important; }}
.stApp {{ background: #000; color: {WHITE}; }}
header[data-testid="stHeader"] {{ background: #000; }}
.block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1500px; }}
h1, h2, h3, h4 {{ color: {AMBER} !important; font-family: {MONO} !important; letter-spacing: .02em; }}
h1 {{ font-size: 1.5rem !important; }} h2 {{ font-size: 1.15rem !important; }} h3 {{ font-size: 1rem !important; }}
a {{ color: {CYAN} !important; }}
.topbar {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid {AMBER};
  padding:.2rem 0 .45rem 0; margin-bottom:.6rem; font-size:.8rem; color:{GREY}; flex-wrap:wrap; gap:.4rem; }}
.topbar .brand {{ color:{AMBER}; font-weight:800; font-size:1.05rem; letter-spacing:.08em; }}
.topbar .live {{ color:{GREEN}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; flex-wrap: wrap; border-bottom: 1px solid #333; }}
.stTabs [data-baseweb="tab"] {{ background:#111; border:1px solid #333; border-bottom:none; color:{CYAN};
  padding: 4px 12px; height: auto; border-radius: 0; font-size:.8rem; }}
.stTabs [aria-selected="true"] {{ background:{AMBER} !important; color:#000 !important; font-weight:800; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {AMBER}; }}
.panel {{ border:1px solid #333; background:#0a0a0a; padding:.6rem .8rem; margin-bottom:.6rem; }}
.panel-title {{ color:{AMBER}; font-size:.75rem; letter-spacing:.1em; border-bottom:1px solid #222;
  margin-bottom:.4rem; padding-bottom:.2rem; text-transform:uppercase; }}
.kpi {{ border:1px solid #333; border-left:3px solid {AMBER}; background:#0a0a0a; padding:.55rem .7rem; height:100%; }}
.kpi .lab {{ color:{GREY}; font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; }}
.kpi .val {{ color:{AMBER}; font-size:1.6rem; font-weight:800; line-height:1.2; }}
.kpi .sub {{ color:{CYAN}; font-size:.72rem; }}
.note {{ color:{GREY}; font-size:.75rem; }}
.cy {{ color:{CYAN}; }} .am {{ color:{AMBER}; }} .rd {{ color:{RED}; }} .gr {{ color:{GREEN}; }}
.chip {{ display:inline-block; padding:0 .4rem; border:1px solid; font-size:.72rem; margin-right:.3rem; }}
[data-testid="stDataFrame"] {{ border:1px solid #333; }}
.stSelectbox label, .stMultiSelect label, .stSlider label, .stCheckbox label, .stRadio label {{ color:{CYAN} !important; font-size:.75rem !important; }}
.stDownloadButton button, .stButton button {{ background:#111; color:{AMBER}; border:1px solid {AMBER}; border-radius:0; }}
.stDownloadButton button:hover, .stButton button:hover {{ background:{AMBER}; color:#000; }}
.stDownloadButton button:focus-visible, .stButton button:focus-visible, .stTabs [data-baseweb="tab"]:focus-visible
  {{ outline:2px solid {CYAN}; outline-offset:2px; }}
</style>
""", unsafe_allow_html=True)


def panel(title, body_html):
    st.markdown(f'<div class="panel"><div class="panel-title">{title}</div>{body_html}</div>', unsafe_allow_html=True)


def kpi(col, label, value, sub):
    col.markdown(f'<div class="kpi"><div class="lab">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def layout(fig, h=360, title=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0a0a0a", plot_bgcolor="#0a0a0a", height=h,
                      font=dict(family=MONO, size=11, color=WHITE), margin=dict(l=50, r=20, t=40 if title else 15, b=80),
                      title=dict(text=title, font=dict(color=AMBER, size=13)) if title else None,
                      legend=dict(orientation="h", y=-0.28, yanchor="top", font=dict(size=10)), hoverlabel=dict(font_family=MONO))
    fig.update_xaxes(gridcolor="#222", zerolinecolor="#333", linecolor="#444")
    fig.update_yaxes(gridcolor="#222", zerolinecolor="#333", linecolor="#444")
    return fig


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading scores…")
def load_scores():
    s = pd.read_csv(DATA / "scores.csv.gz")
    for c in ["z_band", "m_band", "india_band"]:
        s[c] = s[c].fillna("")
    return s


@st.cache_data
def load_meta():
    return json.loads((DATA / "scores_meta.json").read_text())


@st.cache_data
def table(name, **kw):
    p = TAB / name
    return pd.read_csv(p, **kw) if p.exists() else None


try:
    S = load_scores()
    META = load_meta()
except Exception as e:  # missing or broken score file
    st.error(f"Could not load app/data/scores.csv.gz ({e}). Run `python src/g13/build_scores.py` first.")
    st.stop()

LATEST_FY = int(S.fy.max())
latest = S.sort_values("fy").groupby("co_code").tail(1)
latest = latest[latest.fy >= LATEST_FY - 1].copy()
RED_CUT, AMBER_CUT = META["red_cut"], META["amber_cut"]

t1 = table("t1_rq1_original_fit.csv")
t1b = table("t1b_ibbi_external.csv")
t2 = table("t2_rq2_out_of_sample.csv")
t2a = table("t2a_altman_india_coefs.csv", index_col=0)
t2d = table("t2d_ibbi_out_of_sample.csv")
t2e = table("t2e_beneish_out_of_sample.csv")
t2m = table("t2m_rq2_market_models.csv")
t3a = table("t3a_altman_by_regime.csv", index_col=0)
t3b = table("t3b_altman_break_tests.csv")
t3c = table("t3c_regime_prediction_test.csv")
t3d = table("t3d_indas_test.csv")
t3e = table("t3e_rolling_weights.csv")
t3g = table("t3g_beneish_break_test.csv")
t4 = table("t4_robustness.csv")
r0 = table("rq4_t0_universe.csv")
r1 = table("rq4_t1_performance_ew.csv", index_col=0)
r1c = table("rq4_t1c_costs.csv")
r2 = table("rq4_t2_lead_time.csv", index_col=[0, 1])
r3 = table("rq4_t3_robustness.csv", index_col=[0, 1])
r3c = table("rq4_t3c_holm.csv", index_col=0)
rm = table("rq4_monthly_returns_ew.csv")
t0 = table("t0_sample.csv")

# ---------------------------------------------------------------- top bar
n_red_latest = int((latest.india_band == "red").sum())
st.markdown(f"""<div class="topbar"><span class="brand">◉ INDIA RED-FLAG RADAR</span>
<span>G13 · FINANCIAL ANALYTICS · IIM BODH GAYA</span>
<span>{S.co_code.nunique():,} FIRMS · FY2000–{LATEST_FY} · <span class="live">● {n_red_latest:,} RED FLAGS ON LATEST DATA</span></span></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["F1 HOME", "F2 FIRM LOOKUP", "F3 WATCHLIST", "F4 MODEL FIT · RQ1–2",
                "F5 REGIME SHIFTS · RQ3", "F6 INVESTOR BACKTEST · RQ4", "F7 GOVERNANCE · RQ5"])


# ---------------------------------------------------------------- radar
def radar_html(df, size=420):
    """Animated radar: one blip per red-flagged firm on the latest data.
    Angle = industry (stable hash), distance from centre = how far the India risk is above the red line
    (closer to the centre = riskier)."""
    df = df.dropna(subset=["p_india"]).copy()
    pmax = max(df.p_india.max(), RED_CUT * 1.01)
    r_out = size / 2 - 14
    blips = []
    for _, row in df.iterrows():
        h = int(hashlib.md5(str(row.industry).encode()).hexdigest()[:8], 16)
        jitter = (int(hashlib.md5(str(row.co_code).encode()).hexdigest()[:6], 16) % 1000) / 1000
        ang = ((h % 3600) / 10 + jitter * 18) * math.pi / 180
        frac = (math.log(row.p_india) - math.log(RED_CUT)) / max(math.log(pmax) - math.log(RED_CUT), 1e-9)
        rad = r_out * (0.95 - 0.85 * min(max(frac, 0), 1))
        x, y = size / 2 + rad * math.cos(ang), size / 2 + rad * math.sin(ang)
        delay = ((ang * 180 / math.pi) % 360) / 360 * 4
        name = str(row.company).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
        blips.append(f'<circle class="b" cx="{x:.1f}" cy="{y:.1f}" r="2.6" style="animation-delay:{delay:.2f}s">'
                     f'<title>{name} · risk {row.p_india:.1%}</title></circle>')
    rings = "".join(f'<circle cx="{size/2}" cy="{size/2}" r="{r_out*k:.1f}" class="ring"/>' for k in (0.25, 0.5, 0.75, 1))
    return f"""
<div style="display:flex;justify-content:center;background:#000">
<svg viewBox="0 0 {size} {size}" width="100%" style="max-width:{size}px" role="img"
     aria-label="Radar of {len(df)} red-flagged firms">
<style>
 .ring{{fill:none;stroke:#1f5f2f;stroke-width:1}} .ax{{stroke:#1f5f2f;stroke-width:1}}
 .b{{fill:{RED};opacity:.25;animation:ping 4s linear infinite}}
 @keyframes ping{{0%{{opacity:1;r:4}}12%{{opacity:.85;r:3}}100%{{opacity:.18;r:2.4}}}}
 .sweep{{transform-origin:{size/2}px {size/2}px;animation:spin 4s linear infinite}}
 @keyframes spin{{from{{transform:rotate(0deg)}}to{{transform:rotate(360deg)}}}}
 @media (prefers-reduced-motion: reduce){{.sweep,.b{{animation:none}} .b{{opacity:.9}}}}
 text{{font-family:{MONO};font-size:10px;fill:#4a9}}
</style>
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="#33dd66" stop-opacity="0"/><stop offset="1" stop-color="#33dd66" stop-opacity=".45"/></linearGradient></defs>
<circle cx="{size/2}" cy="{size/2}" r="{r_out}" fill="#001405"/>
{rings}
<line class="ax" x1="{size/2}" y1="14" x2="{size/2}" y2="{size-14}"/><line class="ax" x1="14" y1="{size/2}" x2="{size-14}" y2="{size/2}"/>
<g class="sweep"><path d="M{size/2},{size/2} L{size/2 + r_out},{size/2} A{r_out},{r_out} 0 0,0 {size/2 + r_out*math.cos(math.radians(-40)):.1f},{size/2 + r_out*math.sin(math.radians(-40)):.1f} Z" fill="url(#g)"/></g>
{''.join(blips)}
<text x="{size/2+4}" y="{size/2-4}">HIGHEST RISK</text>
</svg></div>"""


# ================================================================ F1 HOME
with tabs[0]:
    st.markdown("## Do Western red-flag models fit India?")
    st.markdown('<span class="note">Testing, re-estimating and tracking the stability of Altman Z″ and Beneish M '
                'across India\'s regulatory regimes, 2000–2025 · CMIE Prowess, listed non-financial firms</span>',
                unsafe_allow_html=True)
    c = st.columns(4)
    india = t2.set_index("model").loc["India Z'' (4 ratios)", "test AUC"] if t2 is not None else np.nan
    orig = t2.set_index("model").loc["Original Z''", "test AUC"] if t2 is not None else np.nan
    a4 = r1.loc["Excl. India-model flags", "4-factor alpha (ann.)"] if r1 is not None else np.nan
    ta4 = r1.loc["Excl. India-model flags", "t 4-factor"] if r1 is not None else np.nan
    kpi(c[0], "Firms covered", f"{S.co_code.nunique():,}", f"{len(S):,} firm-years, FY2000–{LATEST_FY}")
    kpi(c[1], "India Z″ out-of-sample AUC", num(india), f"vs {num(orig)} for original Z″ · FY2018–23")
    kpi(c[2], "Alpha from avoiding flags", f"+{a4*100:.1f}%/yr", f"four-factor, t = {ta4:.1f}; gone after 2016")
    kpi(c[3], f"Red flags, FY{LATEST_FY}", f"{n_red_latest:,}",
        f"of {latest.p_india.notna().sum():,} firms with latest data")

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("### Distress radar")
        st.iframe(radar_html(latest[latest.india_band == "red"]), height=440)
        st.markdown(f'<span class="note">Each blip is a firm in the India model\'s red zone on its latest accounts '
                    f'(FY{LATEST_FY - 1}–{LATEST_FY}). Closer to the centre = higher risk. Direction groups firms '
                    f'by industry. Hover a blip for the name.</span>', unsafe_allow_html=True)
    with right:
        st.markdown("### Answers in one line")
        panel("RQ1 · Fit", "Original Z″ is a weak early warning for firms that look healthy (AUC 0.64); "
                           "Beneish M is close to a coin toss (0.56).")
        panel("RQ2 · Recalibrate", "Indian weights lift Z″ from 0.63 to 0.71 out of sample and beat standard "
                                   "benchmarks. They do not improve insolvency prediction; Beneish can't be fixed by re-weighting.")
        panel("RQ3 · Stability", "Weights shift: a real break at the 2008 GFC and a post-2016 shift that is not Ind AS. "
                                 "But the drift barely changes prediction accuracy.")
        panel("RQ4 · Use", "Avoiding India-flagged firms earns a four-factor alpha of +1.4% a year (t 2.8, Holm p 0.02). "
                           "The raw gain is small (+0.6%, t 1.1), and the alpha is weak value-weighted and gone after IBC.")
        panel("RQ5 · Governance", "Promoter pledging adds a little warning power (AUC 0.694 to 0.704 out of sample, p 0.004); "
                                  "early auditor changes add nothing.")
        panel("Team · Group 13", " · ".join(TEAM))


# ================================================================ F2 FIRM LOOKUP
with tabs[1]:
    st.markdown("## Firm lookup")
    names = (S.sort_values("fy").groupby("co_code").agg(company=("company", "last"), industry=("industry", "last"),
                                                          first=("fy", "min"), last=("fy", "max")).reset_index())
    names["label"] = names.company + "  ·  " + names["first"].astype(str) + "–" + names["last"].astype(str)
    default = names.index[names.company.str.startswith("JET AIRWAYS")]
    pick = st.selectbox("Search a company (type to filter)", names.label.tolist(),
                        index=int(default[0]) if len(default) else 0)
    row = names[names.label == pick].iloc[0]
    f = S[S.co_code == row.co_code].sort_values("fy")
    last = f.iloc[-1]
    c = st.columns(4)
    kpi(c[0], "Industry", f'<span style="font-size:.95rem">{row.industry}</span>', f"FY{row['first']}–{row['last']}")
    kpi(c[1], f"India risk, FY{int(last.fy)}", pct(last.p_india),
        f'<span style="color:{BAND_COL[last.india_band]}">{last.india_band.upper() or "NO SCORE"}</span> · red line {RED_CUT:.1%}')
    kpi(c[2], f"Altman Z″, FY{int(last.fy)}", num(last.z2),
        f'<span style="color:{BAND_COL[last.z_band]}">{last.z_band.upper() or "NO SCORE"}</span> · distress < 1.10')
    kpi(c[3], f"Beneish M, FY{int(last.fy)}", num(last.m_score),
        f'<span style="color:{BAND_COL[last.m_band]}">{last.m_band.upper() or "NO SCORE"}</span> · flag > −1.78')

    st.markdown("### Early-warning timeline")
    fig = go.Figure()
    ymax = max(f.p_india.max() if f.p_india.notna().any() else 0, RED_CUT) * 1.25
    fig.add_hrect(y0=RED_CUT, y1=max(ymax, 1e-3), fillcolor=RED, opacity=.12, line_width=0)
    fig.add_hrect(y0=AMBER_CUT, y1=RED_CUT, fillcolor=AMBER, opacity=.08, line_width=0)
    fig.add_hline(y=RED_CUT, line=dict(color=RED, dash="dot", width=1),
                  annotation_text="red zone", annotation_font_color=RED, annotation_position="top left")
    fig.add_trace(go.Scatter(x=f.fy, y=f.p_india, mode="lines+markers", name="India risk (distress within 2 yrs)",
                             line=dict(color=CYAN, width=2), marker=dict(size=6, color=[BAND_COL[b] for b in f.india_band]),
                             hovertemplate="FY%{x}: %{y:.1%}<extra></extra>"))
    dy = f[f.distress == 1]
    if len(dy):
        fig.add_trace(go.Scatter(x=dy.fy, y=[ymax * 0.96] * len(dy), mode="markers", name="Distressed year",
                                 marker=dict(symbol="square", size=9, color=RED), hovertemplate="FY%{x}: distressed<extra></extra>"))
    my = f[f.manip_case == 1]
    if len(my):
        fig.add_trace(go.Scatter(x=my.fy, y=[ymax * 0.9] * len(my), mode="markers", name="Manipulation case year",
                                 marker=dict(symbol="diamond", size=9, color=AMBER), hovertemplate="FY%{x}: manipulation case<extra></extra>"))
    if pd.notna(last.cirp_year):
        fig.add_vline(x=last.cirp_year, line=dict(color=WHITE, dash="dash", width=1),
                      annotation_text="insolvency (CIRP) starts", annotation_font_color=WHITE)
    fig.update_yaxes(tickformat=".0%", range=[0, ymax], title="probability")
    fig.update_xaxes(title="fiscal year", dtick=2)
    st.plotly_chart(layout(fig, 340), width="stretch")
    st.markdown('<span class="note">India risk = the India-weighted Z″ logit from RQ2 (trained FY2000–15). '
                'It was built for firms that still look healthy, so in years a firm is already distressed (red squares) '
                'the score just confirms what the accounts show.</span>', unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        fz = go.Figure()
        fz.add_hrect(y0=-1e3, y1=1.10, fillcolor=RED, opacity=.10, line_width=0)
        fz.add_hrect(y0=1.10, y1=2.60, fillcolor=AMBER, opacity=.07, line_width=0)
        fz.add_trace(go.Bar(x=f.fy, y=f.z2, marker_color=[BAND_COL[x] for x in f.z_band], name="Z″",
                            hovertemplate="FY%{x}: Z″ %{y:.2f}<extra></extra>"))
        lo, hi = np.nanpercentile(f.z2, [2, 98]) if f.z2.notna().any() else (0, 3)
        fz.update_yaxes(range=[min(lo, 0) - .5, max(hi, 3) + .5])
        st.plotly_chart(layout(fz, 280, "Altman Z″ by year (red < 1.10, amber 1.10–2.60)"), width="stretch")
    with b:
        fm = go.Figure()
        fm.add_hrect(y0=-1.78, y1=1e3, fillcolor=RED, opacity=.10, line_width=0)
        fm.add_hrect(y0=-2.22, y1=-1.78, fillcolor=AMBER, opacity=.07, line_width=0)
        fm.add_trace(go.Bar(x=f.fy, y=f.m_score, base=-4, marker_color=[BAND_COL[x] for x in f.m_band], name="M",
                            hovertemplate="FY%{x}: M %{y:.2f}<extra></extra>"))
        fm.data[0].y = f.m_score + 4
        fm.data[0].customdata = f.m_score
        fm.data[0].hovertemplate = "FY%{x}: M %{customdata:.2f}<extra></extra>"
        fm.update_yaxes(range=[-4, max(0, np.nanmax(f.m_score) + .3) if f.m_score.notna().any() else 0])
        st.plotly_chart(layout(fm, 280, "Beneish M by year (red > −1.78, amber −2.22 to −1.78)"), width="stretch")

    f = f.assign(distress=np.where(f.distress == 1, "YES", "no"))
    show = f[["fy", "regime", "p_india", "india_band", "z2", "z_band", "m_score", "m_band", "distress"]].rename(columns={
        "fy": "FY", "regime": "Regime", "p_india": "India risk", "india_band": "India band", "z2": "Z″", "z_band": "Z″ band",
        "m_score": "M", "m_band": "M band", "distress": "Distressed"})
    st.dataframe(show.sort_values("FY", ascending=False), hide_index=True, width="stretch", height=260,
                 column_config={"India risk": st.column_config.NumberColumn(format="percent"),
                                "Z″": st.column_config.NumberColumn(format="%.2f"),
                                "M": st.column_config.NumberColumn(format="%.2f")})


# ================================================================ F3 WATCHLIST
with tabs[2]:
    st.markdown(f"## Watchlist · riskiest firms on latest data (FY{LATEST_FY - 1}–{LATEST_FY})")
    c = st.columns([2, 1.3, 1, 1])
    inds = sorted(latest.industry.dropna().unique())
    sel_ind = c[0].multiselect("Industry", inds, placeholder="All industries")
    bands = c[1].multiselect("India band", ["red", "amber", "green"], default=["red"])
    only_healthy = c[2].checkbox("Still look healthy", value=True,
                                 help="Show only firms the model was built for: not distressed, interest cover at least 1 and positive net worth. Untick to include firms already in distress.")
    listed = c[3].checkbox("Listed now", value=True)
    w = latest.copy()
    if sel_ind:
        w = w[w.industry.isin(sel_ind)]
    if bands:
        w = w[w.india_band.isin(bands)]
    if only_healthy:
        w = w[w.healthy == 1]
    if listed:
        w = w[w.listed_now == "Y"]
    w = w.sort_values("p_india", ascending=False)
    st.markdown(f'<span class="cy">{len(w):,} firms</span> <span class="note">· sorted by India risk · '
                f'red line {RED_CUT:.1%}, amber line {AMBER_CUT:.1%}</span>', unsafe_allow_html=True)
    w["distress"] = np.where(w.distress == 1, "YES", "no")
    out = w[["company", "industry", "fy", "p_india", "india_band", "z2", "z_band", "m_score", "m_band", "distress"]].rename(columns={
        "company": "Company", "industry": "Industry", "fy": "FY", "p_india": "India risk", "india_band": "India band",
        "z2": "Z″", "z_band": "Z″ band", "m_score": "M", "m_band": "M band", "distress": "Distressed now"})
    if len(out):
        st.dataframe(out, hide_index=True, width="stretch", height=520,
                     column_config={"India risk": st.column_config.ProgressColumn(format="percent", min_value=0,
                                                                                 max_value=float(max(out["India risk"].max(), 0.01))),
                                    "Z″": st.column_config.NumberColumn(format="%.2f"),
                                    "M": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("⇩ Download CSV", out.to_csv(index=False).encode(), "g13_watchlist.csv", "text/csv")
    else:
        st.info("No firms match these filters. Clear a filter to see more.")
    st.markdown('<span class="note">A red flag is a research signal, not advice. The screen flags about 1 in 5 firms '
                'and most flagged firms do not fail.</span>', unsafe_allow_html=True)


# ================================================================ F4 MODEL FIT
with tabs[3]:
    st.markdown("## Model fit · RQ1 (original models) and RQ2 (re-estimated on Indian data)")
    if t0 is not None:
        st.markdown('<span class="note">Distress target: a firm healthy in year t that becomes distressed in t+1 or t+2 '
                    '(net worth wiped out by losses, or interest cover below 1 two years running).</span>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        tt = t1[t1.regime != "All"]
        fig = go.Figure()
        for m, col in [("Altman Z''", AMBER), ("Beneish M", CYAN)]:
            d = tt[tt.model == m]
            fig.add_trace(go.Bar(x=d.regime, y=d.AUC, name=m.replace("''", "″"), marker_color=col,
                                 text=d.AUC.round(2), textposition="outside",
                                 customdata=d.events, hovertemplate="%{x}: AUC %{y:.3f}, %{customdata:.0f} events<extra></extra>"))
        fig.add_hline(y=.5, line=dict(color=GREY, dash="dot"), annotation_text="coin toss", annotation_font_color=GREY)
        fig.update_yaxes(range=[.4, .8], title="AUC"); fig.update_xaxes(type="category")
        st.plotly_chart(layout(fig, 320, "RQ1 · Original models, AUC by regime"), width="stretch")
        st.markdown('<span class="note">Beneish in 2000–07 rests on only 10 manipulation cases.</span>', unsafe_allow_html=True)
    with b:
        d = t2.sort_values("test AUC")
        fig = go.Figure(go.Bar(y=d.model.str.replace("''", "″"), x=d["test AUC"], orientation="h",
                               marker_color=[AMBER if "India Z'' (4" in m else (GREY if m == "Original Z''" else CYAN) for m in d.model],
                               text=d["test AUC"].round(3), textposition="outside", hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(range=[.55, .75], title="out-of-sample AUC, FY2018–23")
        st.plotly_chart(layout(fig, 320, f"RQ2 · Out of sample ({int(d['test rows'].iloc[0]):,} rows, {int(d['test events'].iloc[0])} events)"),
                        width="stretch")

    a, b = st.columns(2)
    with a:
        w = t2a[["India share of |s.d. effects|", "Published share"]]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=w.index, x=w["Published share"], name="Altman's published weights", orientation="h", marker_color=GREY))
        fig.add_trace(go.Bar(y=w.index, x=w["India share of |s.d. effects|"], name="India re-estimate", orientation="h", marker_color=AMBER))
        fig.update_xaxes(tickformat=".0%", title="share of the score's movement (per 1 s.d.)")
        st.plotly_chart(layout(fig, 300, "Why Z″ misfires: book equity / liabilities drives 86% of it"), width="stretch")
    with b:
        st.markdown("### External check: real insolvency (IBBI CIRP)")
        d = t2d.copy()
        d["model"] = d.model.str.replace("''", "″")
        st.dataframe(d[["sample", "model", "AUC", "original Z'' AUC", "DeLong p vs original"]].rename(
            columns={"original Z'' AUC": "Original Z″ AUC", "DeLong p vs original": "p vs original"}),
            hide_index=True, width="stretch", height=300,
            column_config={"AUC": st.column_config.NumberColumn(format="%.3f"),
                           "Original Z″ AUC": st.column_config.NumberColumn(format="%.3f"),
                           "p vs original": st.column_config.NumberColumn(format="%.3f")})
    panel("Honest caveat", "The India gain is on our accounting-distress label. On IBBI insolvency cases India Z″ (0.79) "
                           "is no better than the original (0.80, p 0.35); a simple Zmijewski-type model does best (0.82). "
                           "Only 13% of firms labelled distressed ever enter CIRP.")
    a, b = st.columns(2)
    with a:
        st.markdown("### Beneish M, out of sample (FY2016–25)")
        st.dataframe(t2e, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in t2e.columns if "AUC" in c or "p " in c})
    with b:
        st.markdown("### Market variables (firms with share prices)")
        st.dataframe(t2m.assign(model=t2m.model.str.replace("''", "″")), hide_index=True, width="stretch",
                     column_config={"test AUC": st.column_config.NumberColumn(format="%.3f"),
                                    "vs India Z'': p": st.column_config.NumberColumn("p vs India Z″", format="%.3f")})
    st.markdown("### Robustness")
    st.dataframe(t4, hide_index=True, width="stretch")


# ================================================================ F5 REGIMES
with tabs[4]:
    st.markdown("## Regime shifts · RQ3")
    st.markdown('<span class="note">Regimes: 2000–07 · 2008–15 (after the GFC) · 2016–19 (IBC, Ind AS, demonetisation, GST) · '
                '2020–25 (COVID). Weights shown per 1 standard deviation; more negative = stronger warning signal.</span>',
                unsafe_allow_html=True)
    a, b = st.columns([1.3, 1])
    with a:
        fig = go.Figure()
        cols = [AMBER, CYAN, GREEN, RED]
        for (ratio, d), col in zip(t3e.groupby("ratio", sort=False), cols):
            fig.add_trace(go.Scatter(x=d["mid"], y=d.coef, name=ratio, mode="lines+markers", line=dict(color=col, width=2),
                                     hovertemplate=ratio + " · %{x}: %{y:.2f}<extra></extra>"))
        for x, lab in [(2008, "GFC"), (2016, "IBC"), (2020, "COVID")]:
            fig.add_vline(x=x, line=dict(color=GREY, dash="dot"), annotation_text=lab, annotation_font_color=GREY)
        fig.update_xaxes(title="middle year of 5-year rolling window")
        fig.update_yaxes(title="logit weight per 1 s.d.")
        st.plotly_chart(layout(fig, 380, "Rolling 5-year weights"), width="stretch")
    with b:
        piv = t3a.pivot(index="ratio", columns="regime", values="coef_per_sd")
        fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale=[[0, RED], [0.5, "#331100"], [1, "#000"]],
                                   zmin=-0.55, zmax=0, text=np.round(piv.values, 2), texttemplate="%{text}",
                                   hovertemplate="%{y} · %{x}: %{z:.2f} per s.d.<extra></extra>", showscale=False))
        fig.update_xaxes(type="category"); fig.update_yaxes(type="category")
        st.plotly_chart(layout(fig, 380, "Weight per 1 s.d., by regime"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("### Break tests (Wald)")
        st.dataframe(t3b, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f") for c in t3b.columns if c != "test"})
        st.dataframe(pd.concat([t3d[["test", "p-value"]], t3g[["test", "p-value"]]]), hide_index=True, width="stretch")
    with b:
        st.markdown("### Does the drift matter for prediction?")
        st.dataframe(t3c.iloc[:, :5], hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in t3c.columns[1:5]})
        panel("Takeaway", "The weights drift and the GFC break is real, but a model trained on the previous regime predicts "
                          "the next about as well as a pooled one. The gain comes from using Indian weights at all.")


# ================================================================ F6 BACKTEST
with tabs[5]:
    st.markdown("## Investor backtest · RQ4 (Oct 2004 – Dec 2025, monthly, no look-ahead)")
    st.markdown('<span class="note">Each September, drop the firms the screen flags and hold the rest for 12 months. '
                'The India screen flags the same number of firms as Altman\'s distress zone (about 19%) and is re-trained every year.</span>',
                unsafe_allow_html=True)
    c = st.columns(4)
    kpi(c[0], "Raw gain, India screen", f"+{r1.loc['Excl. India-model flags', 'Return gap (ann.)']*100:.1f}%/yr",
        f"t = {r1.loc['Excl. India-model flags', 't (NW)']:.1f} · not significant")
    kpi(c[1], "Four-factor alpha", f"+{r1.loc['Excl. India-model flags', '4-factor alpha (ann.)']*100:.1f}%/yr",
        f"t = {r1.loc['Excl. India-model flags', 't 4-factor']:.1f} · Holm p {r3c.loc['Equal-weighted (base)', 'p Holm']:.2f}")
    kpi(c[2], "Flagged firms' alpha", f"{r1.loc['India-flagged only', '4-factor alpha (ann.)']*100:.1f}%/yr",
        f"t = {r1.loc['India-flagged only', 't 4-factor']:.1f}")
    kpi(c[3], "After IBC (2016–25)", f"+{r3c.loc['Post-IBC Oct 2016-Dec 2025 (EW)', '4-factor alpha (ann.)']*100:.1f}%/yr",
        f"Holm p {r3c.loc['Post-IBC Oct 2016-Dec 2025 (EW)', 'p Holm']:.2f} · gone")
    rm2 = rm.copy()
    rm2["date"] = pd.to_datetime(rm2.ym.astype(str), format="%Y%m")
    series = {"All firms (benchmark)": WHITE, "Excl. India-model flags": AMBER, "Excl. Altman distress zone": CYAN,
              "India-flagged only": RED}
    pick = st.radio("Scale", ["Log", "Linear"], horizontal=True, label_visibility="collapsed")
    fig = go.Figure()
    for k, col in series.items():
        fig.add_trace(go.Scatter(x=rm2.date, y=(1 + rm2[k]).cumprod(), name=k, line=dict(color=col, width=2 if "Excl. India" in k else 1.4),
                                 hovertemplate=k + " · %{x|%b %Y}: ₹%{y:.1f}<extra></extra>"))
    fig.add_vline(x=pd.Timestamp("2016-10-01").timestamp() * 1000, line=dict(color=GREY, dash="dot"),
                  annotation_text="IBC", annotation_font_color=GREY)
    fig.update_yaxes(type="log" if pick == "Log" else "linear", title="growth of ₹1 (equal weight)")
    st.plotly_chart(layout(fig, 380, "Avoiding red-flag firms"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.markdown("### Where the alpha holds (Holm-adjusted)")
        h = r3c.reset_index().rename(columns={"index": "cut", r3c.index.name or "index": "cut"})
        h.columns = ["Cut", "4-factor alpha", "p raw", "p Holm"]
        h["Holds?"] = np.where(h["p Holm"] < .05, "YES", "no")
        st.dataframe(h, hide_index=True, width="stretch",
                     column_config={"4-factor alpha": st.column_config.NumberColumn(format="percent")})
    with b:
        st.markdown("### Lead time (leak-free and insolvency)")
        lt = r2.reset_index()
        lt.columns = ["Target", "Screen"] + list(lt.columns[2:])
        lt = lt[~lt.Target.str.contains("leaks")]
        st.dataframe(lt[["Target", "Screen", "flagged 1 yr before", "flagged 2 yr before", "flagged 3 yr before", "base flag rate, healthy firms"]],
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="percent") for c in lt.columns[2:]})
    panel("Reading it honestly", "The raw gain is small and not significant. The result appears only after adjusting for "
                                 "size and value: flagged firms earn less than their risk predicts (the distress-risk puzzle). "
                                 "It fails value-weighted and after IBC. The Beneish gain is the accrual anomaly, not fraud detection.")
    with st.expander("Full performance table (equal weight)"):
        st.dataframe(r1, width="stretch")
    with st.expander("Trading costs"):
        st.dataframe(r1c, hide_index=True, width="stretch")


# ================================================================ F7 GOVERNANCE
with tabs[6]:
    st.markdown("## Governance signals · RQ5")
    st.markdown('<span class="note">Do Prowess governance signals add warning power on top of the India Z″ model? '
                'Promoter pledging, promoter holding and its change, early auditor change (new audit firm after less than '
                '5 years) and a Big Four auditor, all measured at March of year t. Train FY2009–15, test FY2018–23 '
                '(pledge disclosure starts in 2009). Prowess has no audit-opinion field, so qualifications are not covered.</span>',
                unsafe_allow_html=True)
    g5a, g5b, g5c, g5d, g5e = (table("t5a_rq5_distress_by_signal.csv", index_col=0), table("t5b_rq5_out_of_sample.csv", index_col=0),
                               table("t5c_rq5_ibbi.csv", index_col=0), table("t5d_rq5_coefficients.csv", index_col=0),
                               table("t5e_rq5_robustness.csv", index_col=0))
    if g5b is None:
        panel("Status", '<span class="am" style="font-size:1.3rem;font-weight:800">COMING SOON</span>')
    else:
        base, plg, allg = (g5b.loc["India Z'' (4 ratios)", "test AUC"], g5b.loc["+ pledge", "test AUC"],
                           g5b.loc["+ all governance", "test AUC"])
        c = st.columns(4)
        kpi(c[0], "India Z″ + pledging", num(plg, 3), f"vs {num(base, 3)} · DeLong p {g5b.loc['+ pledge', 'DeLong p']:.3f}")
        kpi(c[1], "+ all governance", num(allg, 3), f"gain {allg - base:+.3f} · p {g5b.loc['+ all governance', 'DeLong p']:.3f}")
        kpi(c[2], "On insolvency (CIRP)", f"{g5c.loc['India Z\'\' (4 ratios)', 'AUC on CIRP']:.2f} → {g5c.loc['+ pledge', 'AUC on CIRP']:.2f}",
            f"with pledging · {int(g5c['CIRP events'].iloc[0])} events · p {g5c.loc['+ pledge', 'DeLong p']:.3f}")
        kpi(c[3], "Auditor change", f"+{g5b.loc['+ auditor', 'AUC gain vs India Z\'\'']:.3f}", f"AUC gain · p {g5b.loc['+ auditor', 'DeLong p']:.2f} · adds nothing")
        a, b = st.columns([1.1, 1])
        with a:
            sel = ["Pledge none", "Pledge 0–25%", "Pledge 25–50%", "Pledge over 50%", "Promoter holding below 25%",
                   "Early auditor change", "Big Four auditor", "All healthy firm-years"]
            dd = g5a.loc[sel]
            fig = go.Figure(go.Bar(y=dd.index, x=dd["distress rate (2 yrs)"], orientation="h",
                                   marker_color=[GREY, AMBER, AMBER, RED, AMBER, CYAN, GREEN, WHITE],
                                   text=[f"{v:.1%}" for v in dd["distress rate (2 yrs)"]], textposition="outside",
                                   customdata=dd.firm_years, hovertemplate="%{y}: %{x:.1%} of %{customdata:,} firm-years<extra></extra>"))
            fig.update_yaxes(autorange="reversed"); fig.update_xaxes(tickformat=".0%", range=[0, .19])
            st.plotly_chart(layout(fig, 360, "Distress within 2 years among healthy firms, FY2009–23"), width="stretch")
        with b:
            st.markdown("### Out of sample (FY2018–23)")
            st.dataframe(g5b.reset_index()[["model", "test AUC", "AUC gain vs India Z''", "DeLong p"]].rename(
                columns={"AUC gain vs India Z''": "gain vs India Z″"}), hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["test AUC", "gain vs India Z″", "DeLong p"]})
            st.markdown("### Which signal carries it (all years, year dummies)")
            st.dataframe(g5d.reset_index()[["variable", "odds ratio (per s.d. or dummy)", "p-value"]].iloc[4:], hide_index=True,
                         width="stretch", column_config={"odds ratio (per s.d. or dummy)": st.column_config.NumberColumn("odds ratio", format="%.2f"),
                                                         "p-value": st.column_config.NumberColumn(format="%.3f")})
        panel("Reading it honestly", "Promoter pledging is the one governance signal that adds warning power: firms with over half "
                                     "of promoter shares pledged become distressed about three times as often, and adding pledging lifts "
                                     "the out-of-sample AUC by about 0.01 (and by 0.05 on the few insolvency cases). Early auditor changes "
                                     "add nothing. The gain is small and is not significant when trained only on FY2013–15.")
        with st.expander("Robustness"):
            st.dataframe(g5e, width="stretch")
