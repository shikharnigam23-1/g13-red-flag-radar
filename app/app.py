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

# Palette from the Scam Link Radar prototype (black frosted glass).
BG, INK, MUTE, FAINT = "#000000", "#eef2ff", "#8d97b5", "#5b6585"
BLUE, BLUE2, RED, GREEN, AMBER, PURPLE = "#0a84ff", "#2997ff", "#ff4d61", "#35e3a3", "#ffb547", "#bf5af2"
CYAN, GREY, WHITE = BLUE2, MUTE, INK          # older names still used by the charts below
EDGE, GLASS = "rgba(255,255,255,.11)", "rgba(255,255,255,.045)"
BAND_COL = {"red": RED, "amber": AMBER, "green": GREEN, "": GREY}
SANS = "Inter,-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif"
MONO = "'JetBrains Mono',Menlo,Consolas,monospace"

st.set_page_config(page_title="India Red-Flag Radar", page_icon="◉", layout="wide")

# ---------------------------------------------------------------- style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp, .stMarkdown, p, label, input, button, textarea, li {{
  font-family: {SANS} !important; -webkit-font-smoothing: antialiased; letter-spacing: -.011em; }}
.stApp {{ background: {BG}; color: {INK}; }}
.stApp:before {{ content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background: radial-gradient(900px 600px at 78% -10%, rgba(47,107,255,.30), transparent 65%),
              radial-gradient(700px 500px at 10% 105%, rgba(255,77,97,.14), transparent 65%),
              radial-gradient(600px 500px at 50% 60%, rgba(53,227,163,.08), transparent 70%); }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 3rem; padding-bottom: 3rem; max-width: 1440px; position: relative; z-index: 1; }}
h1, h2, h3, h4 {{ color: {INK} !important; font-family: {SANS} !important; letter-spacing: -.03em; font-weight: 700 !important; }}
h2 {{ font-size: 1.75rem !important; }} h3 {{ font-size: 1.05rem !important; font-weight: 600 !important; letter-spacing: -.02em; }}
a {{ color: {BLUE2} !important; }}
.mono {{ font-family: {MONO} !important; font-size: .8rem; }}

/* top bar */
.topbar {{ display:flex; justify-content:space-between; align-items:center; gap:.8rem; flex-wrap:wrap;
  padding: .9rem 1.1rem; margin-bottom: 1rem; border-radius: 20px; background: {GLASS}; border: 1px solid {EDGE};
  backdrop-filter: blur(24px) saturate(150%); box-shadow: 0 20px 60px rgba(0,0,0,.6); }}
.brand {{ display:flex; align-items:center; gap:.7rem; }}
.brand b {{ font-weight:700; font-size:1rem; letter-spacing:-.01em; }}
.brand small {{ display:block; color:{MUTE}; font-size:.72rem; font-weight:600; margin-top:2px; }}
.mini-radar {{ width:34px; height:34px; border-radius:50%; flex:none; position:relative; border:1px solid rgba(255,255,255,.22);
  background: repeating-radial-gradient(circle, transparent 0 6px, {EDGE} 6px 7px); overflow:hidden; }}
.mini-radar:after {{ content:""; position:absolute; inset:0; border-radius:50%;
  background: conic-gradient(from 0deg, rgba(89,163,255,.55), transparent 30%); animation: spin 3s linear infinite; }}
.status {{ display:flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px; background:rgba(255,255,255,.075);
  border:1px solid {EDGE}; font-size:.78rem; font-weight:700; color:{MUTE}; }}
.status:before {{ content:""; width:8px; height:8px; border-radius:50%; background:{GREEN}; animation: ping 2s infinite; }}
.status b {{ color:{INK}; }}
@keyframes spin {{ to {{ transform: rotate(360deg); }} }}
@keyframes ping {{ 0% {{ box-shadow:0 0 0 0 rgba(53,227,163,.7); }} 80%,100% {{ box-shadow:0 0 0 9px transparent; }} }}

/* tabs as pills */
.stTabs [role="tablist"] {{ gap:6px; flex-wrap:wrap; border:none; padding:5px; border-radius:999px;
  background:{GLASS}; border:1px solid {EDGE}; width:fit-content; max-width:100%; }}
.stTabs [role="tab"] {{ background:none; border:none; color:{MUTE}; padding:8px 16px; height:auto;
  border-radius:999px; font-size:.84rem; font-weight:700; transition: background .3s, color .3s; }}
.stTabs [role="tab"]:hover {{ color:{INK}; }}
.stTabs [role="tab"][aria-selected="true"] {{ background:{BLUE} !important; color:#fff !important; box-shadow:0 6px 18px rgba(47,107,255,.45); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none !important; }}
[data-testid="stAppDeployButton"] {{ display:none; }}
@media (max-width: 760px) {{
  .stTabs [role="tablist"] {{ flex-wrap:nowrap; overflow-x:auto; border-radius:18px; width:100%; scrollbar-width:none; }}
  .stTabs [role="tab"] {{ flex:none; padding:7px 13px; }}
  .status {{ border-radius:14px; }}
  .st-key-hero {{ padding: 1.1rem 1rem; }}
}}
.stTabs [role="tab"] p {{ font-size:.84rem !important; font-weight:700 !important; }}
.stTabs [role="tabpanel"] {{ padding-top: 1.2rem; }}

/* glass cards */
.card, .panel, .kpi {{ position:relative; border-radius:20px; background: linear-gradient(155deg, rgba(255,255,255,.07), rgba(255,255,255,.02) 55%);
  border:1px solid {EDGE}; backdrop-filter: blur(24px) saturate(150%); box-shadow: 0 20px 60px rgba(0,0,0,.55);
  animation: enter .9s cubic-bezier(.16,1,.3,1) both; }}
.panel {{ padding: .9rem 1.1rem; margin-bottom: .75rem; font-size:.9rem; line-height:1.55; }}
.panel-title {{ font-weight:700; font-size:.9rem; letter-spacing:-.01em; margin-bottom:.3rem; color:{INK}; }}
.panel-title .tag {{ display:inline-block; margin-right:.45rem; padding:2px 9px; border-radius:999px; font-size:.7rem; font-weight:800;
  background: rgba(10,132,255,.16); color:{BLUE2}; }}
.kpi {{ padding: 1rem 1.15rem; height:100%; transition: transform .5s cubic-bezier(.16,1,.3,1); }}
.kpi:hover {{ transform: translateY(-3px); }}
.kpi .lab {{ color:{MUTE}; font-size:.75rem; font-weight:600; margin-bottom:.25rem; }}
.kpi .val {{ color:{INK}; font-size:1.75rem; font-weight:700; line-height:1.15; letter-spacing:-.03em; font-variant-numeric:tabular-nums; }}
.kpi .sub {{ color:{FAINT}; font-size:.74rem; font-weight:600; margin-top:.2rem; }}
.kpi .ic {{ position:absolute; right:1rem; top:1rem; width:38px; height:38px; border-radius:12px; display:grid; place-items:center;
  color:#fff; font-size:16px; background:{BLUE}; box-shadow:0 8px 20px rgba(47,107,255,.35); }}
.kpi .ic.r {{ background:{RED}; box-shadow:0 8px 20px rgba(255,77,97,.35); }}
.kpi .ic.g {{ background:{GREEN}; box-shadow:0 8px 20px rgba(53,227,163,.3); }}
.kpi .ic.a {{ background:{AMBER}; box-shadow:0 8px 20px rgba(255,181,71,.3); }}
@keyframes enter {{ from {{ opacity:0; transform: translateY(22px) scale(.985); filter: blur(6px); }} to {{ opacity:1; transform:none; filter:none; }} }}

/* hero */
.st-key-hero {{ border-radius:22px; padding: 1.6rem 1.8rem 1.2rem; margin-bottom: .4rem;
  background: linear-gradient(155deg, rgba(255,255,255,.07), rgba(255,255,255,.02) 55%); border:1px solid {EDGE};
  backdrop-filter: blur(24px) saturate(150%); box-shadow: 0 20px 60px rgba(0,0,0,.55); animation: enter .9s cubic-bezier(.16,1,.3,1) both; }}
.hero {{ padding: .4rem .2rem; }}
.hero h1 a, .hero h1 span[data-testid="stHeaderActionElements"] {{ display:none !important; }}
.hero h1 {{ font-size: clamp(2rem, 4vw, 3.4rem) !important; line-height:1.04 !important; letter-spacing:-.045em; margin:0; padding:0; }}
.hero h1 .l2 {{ display:block; background: linear-gradient(90deg, {INK} 0%, {BLUE2} 40%, {PURPLE} 60%, {INK} 100%);
  background-size:250% 100%; -webkit-background-clip:text; background-clip:text; color:transparent; animation: sheen 9s linear infinite; }}
@keyframes sheen {{ from {{ background-position:100% 0; }} to {{ background-position:-150% 0; }} }}
.hero p {{ color:{MUTE}; font-size:1.02rem; max-width:56ch; margin:1.1rem 0 0 !important; line-height:1.6; }}
.chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:1rem; }}
.chip {{ display:inline-block; padding:5px 12px; border-radius:999px; border:1px solid {EDGE}; background:rgba(255,255,255,.075);
  font-size:.74rem; font-weight:700; color:{MUTE}; }}

/* team */
.members {{ display:grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; }}
.member {{ display:flex; align-items:center; gap:.7rem; padding:.75rem .85rem; border-radius:16px; background:{GLASS}; border:1px solid {EDGE}; }}
.av {{ width:38px; height:38px; border-radius:13px; flex:none; display:grid; place-items:center; font-weight:700; font-size:.85rem; color:#fff;
  background: linear-gradient(135deg, var(--c1), var(--c2)); box-shadow: 0 8px 22px -6px var(--c1); }}
.member .nm {{ font-weight:700; font-size:.86rem; }}
@media (max-width: 1000px) {{ .members {{ grid-template-columns: repeat(2, 1fr); }} }}

.note {{ color:{MUTE}; font-size:.8rem; line-height:1.55; }}
.cy {{ color:{BLUE2}; font-weight:700; }} .am {{ color:{AMBER}; }} .rd {{ color:{RED}; }} .gr {{ color:{GREEN}; }}
.pill {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.74rem; font-weight:800; }}

/* widgets */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] details {{ border-radius:16px; overflow:hidden; }}
[data-testid="stDataFrame"] {{ border:1px solid {EDGE}; }}
[data-testid="stPlotlyChart"] {{ background:{GLASS}; border:1px solid {EDGE}; padding:.4rem .5rem; }}
[data-testid="stExpander"] details {{ background:{GLASS}; border:1px solid {EDGE} !important; }}
.stSelectbox label, .stMultiSelect label, .stSlider label, .stCheckbox label, .stRadio label, .stTextInput label
  {{ color:{MUTE} !important; font-size:.78rem !important; font-weight:600 !important; }}
[data-baseweb="select"] > div, .stTextInput input {{ border-radius:14px !important; background:rgba(0,0,0,.55) !important; border-color: rgba(255,255,255,.22) !important; }}
[data-baseweb="tag"] {{ border-radius:999px !important; }}
.stDownloadButton button, .stButton button {{ background:{BLUE}; color:#fff; border:none; border-radius:999px; font-weight:800;
  padding:.45rem 1.3rem; box-shadow:0 10px 26px rgba(47,107,255,.4); }}
.stDownloadButton button:hover, .stButton button:hover {{ filter:brightness(1.08); color:#fff; }}
:focus-visible {{ outline:2px solid {BLUE2} !important; outline-offset:2px; }}
@media (prefers-reduced-motion: reduce) {{ *, *:before, *:after {{ animation:none !important; transition:none !important; }} }}
</style>
""", unsafe_allow_html=True)


def panel(title, body_html):
    tag, _, rest = title.partition(" · ")
    head = f'<span class="tag">{tag}</span>{rest}' if rest else title
    st.markdown(f'<div class="panel"><div class="panel-title">{head}</div>{body_html}</div>', unsafe_allow_html=True)


def kpi(col, label, value, sub, icon="", tone=""):
    ic = f'<div class="ic {tone}">{icon}</div>' if icon else ""
    col.markdown(f'<div class="kpi">{ic}<div class="lab">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def layout(fig, h=360, title=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      font=dict(family=SANS, size=12, color=INK), margin=dict(l=50, r=20, t=46 if title else 15, b=80),
                      title=dict(text=title, font=dict(color=INK, size=15, family=SANS), x=0.01) if title else None,
                      legend=dict(orientation="h", y=-0.28, yanchor="top", font=dict(size=11, color=MUTE)),
                      hoverlabel=dict(font_family=SANS, bgcolor="#11141c", bordercolor=EDGE))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor=EDGE, linecolor=EDGE, tickfont=dict(color=MUTE))
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zerolinecolor=EDGE, linecolor=EDGE, tickfont=dict(color=MUTE))
    return fig


def band_pill(b):
    col = BAND_COL.get(b, GREY)
    return (f'<span class="pill" style="color:{col};'
            f'background:color-mix(in srgb,{col} 16%,transparent)">{(b or "no score").capitalize()}</span>')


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
st.markdown(f"""<div class="topbar"><div class="brand"><div class="mini-radar"></div><div><b>India Red-Flag Radar</b>
<small>Group 13 · Financial Analytics · IIM Bodh Gaya</small></div></div>
<div class="status"><span>{S.co_code.nunique():,} firms · FY2000–{LATEST_FY} · <b>{n_red_latest:,} red flags</b> on latest data</span></div></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["◎ Home", "⌕ Firm lookup", "⚑ Watchlist", "▥ Model fit · RQ1–2",
                "↯ Regime shifts · RQ3", "₹ Investor backtest · RQ4", "⛨ Governance · RQ5"])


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
    rings = "".join(f'<circle cx="{size/2}" cy="{size/2}" r="{r_out*k:.1f}" class="ring"/>' for k in (0.25, 0.5, 0.75))
    return f"""
<html><body style="margin:0;background:transparent">
<div style="display:flex;justify-content:center">
<svg viewBox="0 0 {size} {size}" width="100%" style="max-width:{size}px" role="img"
     aria-label="Radar of {len(df)} red-flagged firms">
<style>
 .ring{{fill:none;stroke:rgba(255,255,255,.11);stroke-width:1}} .ax{{stroke:rgba(255,255,255,.09);stroke-width:1}}
 .edge{{fill:rgba(255,255,255,.025);stroke:rgba(255,255,255,.22);stroke-width:1}}
 .b{{fill:{RED};opacity:.3;animation:ping 4s linear infinite;filter:drop-shadow(0 0 3px rgba(255,77,97,.8))}}
 @keyframes ping{{0%{{opacity:1;r:4.2}}12%{{opacity:.9;r:3.2}}100%{{opacity:.22;r:2.4}}}}
 .sweep{{transform-origin:{size/2}px {size/2}px;animation:spin 4s linear infinite}}
 @keyframes spin{{from{{transform:rotate(0deg)}}to{{transform:rotate(360deg)}}}}
 @media (prefers-reduced-motion: reduce){{.sweep,.b{{animation:none}} .b{{opacity:.9}}}}
 text{{font-family:Inter,system-ui,sans-serif;font-size:10px;font-weight:700;fill:{MUTE}}}
</style>
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="#59a3ff" stop-opacity="0"/><stop offset="1" stop-color="#59a3ff" stop-opacity=".5"/></linearGradient></defs>
<circle cx="{size/2}" cy="{size/2}" r="{r_out}" class="edge"/>
{rings}
<line class="ax" x1="{size/2}" y1="14" x2="{size/2}" y2="{size-14}"/><line class="ax" x1="14" y1="{size/2}" x2="{size-14}" y2="{size/2}"/>
<g class="sweep"><path d="M{size/2},{size/2} L{size/2 + r_out},{size/2} A{r_out},{r_out} 0 0,0 {size/2 + r_out*math.cos(math.radians(-40)):.1f},{size/2 + r_out*math.sin(math.radians(-40)):.1f} Z" fill="url(#g)"/></g>
{''.join(blips)}
<text x="{size/2+5}" y="{size/2-5}">Highest risk</text>
</svg></div></body></html>"""


# ================================================================ F1 HOME
with tabs[0]:
    with st.container(key="hero"):
        hl, hr = st.columns([1.35, 1], vertical_alignment="center")
        with hl:
            st.markdown('<div class="hero"><h1>Do Western red-flag models<span class="l2">fit India?</span></h1>'
                        '<p>We test, re-estimate and track the stability of Altman Z″ and Beneish M across India\'s regulatory '
                        'regimes, 2000–2025, on every listed non-financial firm in CMIE Prowess.</p>'
                        '<div class="chips"><span class="chip">Financial Analytics</span><span class="chip">IIM Bodh Gaya</span>'
                        '<span class="chip">Prof. Amrit Panda</span><span class="chip">Five research questions</span></div></div>',
                        unsafe_allow_html=True)
        with hr:
            st.iframe(radar_html(latest[latest.india_band == "red"], size=380), height=395)
            st.markdown(f'<div class="note" style="text-align:center">Distress radar: each blip is a firm in the India model\'s '
                        f'red zone on its latest accounts (FY{LATEST_FY - 1}–{LATEST_FY}). Closer to the centre = higher risk; '
                        f'direction groups firms by industry. Hover a blip for the name.</div>', unsafe_allow_html=True)
    c = st.columns(4)
    india = t2.set_index("model").loc["India Z'' (4 ratios)", "test AUC"] if t2 is not None else np.nan
    orig = t2.set_index("model").loc["Original Z''", "test AUC"] if t2 is not None else np.nan
    a4 = r1.loc["Excl. India-model flags", "4-factor alpha (ann.)"] if r1 is not None else np.nan
    ta4 = r1.loc["Excl. India-model flags", "t 4-factor"] if r1 is not None else np.nan
    kpi(c[0], "Firms covered", f"{S.co_code.nunique():,}", f"{len(S):,} firm-years, FY2000–{LATEST_FY}", "▤")
    kpi(c[1], "India Z″ out-of-sample AUC", num(india), f"vs {num(orig)} for original Z″ · FY2018–23", "✓", "g")
    kpi(c[2], "Alpha from avoiding flags", f"+{a4*100:.1f}%/yr", f"four-factor, t = {ta4:.1f}; gone after 2016", "₹", "a")
    kpi(c[3], f"Red flags, FY{LATEST_FY}", f"{n_red_latest:,}",
        f"of {latest.p_india.notna().sum():,} firms with latest data", "!", "r")

    st.markdown("### Answers in one line")
    ans = [("RQ1 · Fit", "Original Z″ is a weak early warning for firms that look healthy (AUC 0.64); "
                         "Beneish M is close to a coin toss (0.56)."),
           ("RQ2 · Recalibrate", "Indian weights lift Z″ from 0.63 to 0.71 out of sample and beat standard "
                                 "benchmarks. They do not improve insolvency prediction; Beneish can't be fixed by re-weighting."),
           ("RQ3 · Stability", "Weights shift: a real break at the 2008 GFC and a post-2016 shift that is not Ind AS. "
                               "But the drift barely changes prediction accuracy."),
           ("RQ4 · Use", "Avoiding India-flagged firms earns a four-factor alpha of +1.4% a year (t 2.8, Holm p 0.02). "
                         "The raw gain is small (+0.6%, t 1.1), and the alpha is weak value-weighted and gone after IBC."),
           ("RQ5 · Governance", "Promoter pledging adds a little warning power (AUC 0.694 to 0.704 out of sample, p 0.004); "
                                "early auditor changes add nothing.")]
    cols = st.columns(2)
    for i, (t, body) in enumerate(ans):
        with cols[i % 2]:
            panel(t, body)
    st.markdown("### Team · Group 13")
    pal = [("#0a84ff","#5e5ce6"),("#ff4d61","#ff8a5c"),("#35e3a3","#0a84ff"),("#ffb547","#ff4d61"),("#bf5af2","#0a84ff"),("#2997ff","#35e3a3"),("#ff8a5c","#bf5af2"),("#5e5ce6","#35e3a3")]
    cards = "".join(f'<div class="member"><div class="av" style="--c1:{pal[i % 8][0]};--c2:{pal[i % 8][1]}">'
                    f'{"".join(w[0] for w in n.split()[:2]).upper()}</div><div class="nm">{n}</div></div>' for i, n in enumerate(TEAM))
    st.markdown(f'<div class="members">{cards}</div>', unsafe_allow_html=True)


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
        f'{band_pill(last.india_band)} · red line {RED_CUT:.1%}')
    kpi(c[2], f"Altman Z″, FY{int(last.fy)}", num(last.z2),
        f'{band_pill(last.z_band)} · distress < 1.10')
    kpi(c[3], f"Beneish M, FY{int(last.fy)}", num(last.m_score),
        f'{band_pill(last.m_band)} · flag > −1.78')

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
        fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale=[[0, RED], [0.5, "#4a1a2a"], [1, "#0b0d14"]],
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
        panel("Status", '<span class="am" style="font-size:1.3rem;font-weight:800">Coming soon</span>')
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
