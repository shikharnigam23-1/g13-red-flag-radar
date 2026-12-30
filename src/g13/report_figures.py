"""Figures and the descriptive table for the written project report.

Usage (from the project root, after running the three notebooks):
    python src/g13/report_figures.py [output_folder]     (default: reports/report_figures)

Charts read reports/tables/*.csv, so they always match the notebooks. Only the ROC curves and
the descriptive table (t0c) are recomputed from data/processed, with Notebook 1's rules.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import logging
import matplotlib
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet when a font is missing
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "reports/tables"
P = ROOT / "data/processed"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/report_figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTE, GRID, BLUE, RED, GREY, PALE = "#1b2430", "#5b6470", "#e3e6ea", "#1f5a96", "#c4302b", "#a3abb5", "#eef3f8"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8.5, "text.color": INK,
                     "axes.edgecolor": GREY, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 260, "figure.facecolor": "white"})
rd = lambda f, **k: pd.read_csv(T / f"{f}.csv", **k)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, head, body="", fc=PALE, ec=BLUE, tc=INK, fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.06", fc=fc, ec=ec, lw=.9))
    if body:
        n = body.count("\n") + 1
        ax.text(x + w / 2, y + h / 2 + .075 * n, head, ha="center", va="center", weight="bold", fontsize=fs, color=tc)
        ax.text(x + w / 2, y + h / 2 - .1, body, ha="center", va="center", fontsize=fs - .9, color=tc, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, head, ha="center", va="center", weight="bold", fontsize=fs, color=tc)


def arrow(ax, a, b, c=MUTE):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1, shrinkA=0, shrinkB=0, mutation_scale=9))


# ---------------------------------------------------------------- diagrams
def fig_design():
    fig, ax = canvas(6.5, 4.5)
    for i, (h, b) in enumerate([("CMIE Prowess", "accounts, prices,\npledging, auditors"), ("IBBI", "insolvency (CIRP)\nadmissions"),
                                ("SEBI orders, news", "57 manipulation\ncases, graded"), ("RBI", "91-day T-bill\nyields")]):
        box(ax, .05 + i * 1.63, 3.72, 1.5, .72, h, b, fc="white", ec=GREY)
        arrow(ax, (.8 + i * 1.63, 3.72), (.8 + i * 1.63, 3.4))
    box(ax, .05, 2.78, 6.39, .62, "Firm-year panel", "7,323 listed non-financial firms, 126,248 firm-years, FY1999–2025: Z″, M, distress label, regime", fc=BLUE, tc="white")
    q = [("RQ1 Fit", "Original Z″ and M\non Indian firms"), ("RQ2 Recalibrate", "Indian weights,\ntested on\nunseen years"),
         ("RQ3 Stability", "Four regimes,\nbreak tests,\nrolling weights"), ("RQ4 Use", "Investor backtest\nand lead time"),
         ("RQ5 Governance", "Pledging, holding,\nauditors")]
    for i, (h, b) in enumerate(q):
        x = .05 + i * 1.3
        arrow(ax, (x + .595, 2.78), (x + .595, 2.44)); box(ax, x, 1.5, 1.19, .94, h, b, fs=7.9)
        arrow(ax, (x + .595, 1.5), (x + .595, 1.18))
    box(ax, .05, .62, 6.39, .56, "Checks on every answer", "real insolvency cases · rival models · top-500 firms · transaction costs · multiple-testing correction", fc="white", ec=GREY)
    arrow(ax, (3.245, .62), (3.245, .4)); box(ax, 1.35, .04, 3.8, .36, "Investor red-flag screen and dashboard", fc=INK, ec=INK, tc="white")
    save(fig, "fig01_design")


def fig_timeline():
    fig, ax = canvas(6.5, 1.95); ax.set_ylim(.35, 2.3)
    X = lambda y: .25 + (y - 2000) * (6.0 / 26)
    reg = [(2000, 2008, "FY2000–07", "Credit boom;\nsick firms shielded\nunder SICA"), (2008, 2016, "FY2008–15", "Global crisis, over-borrowing,\nbad-loan build-up"),
           (2016, 2020, "FY2016–19", "Creditors\ntake control"), (2020, 2026, "FY2020–25", "Pandemic, then\ndebt reduction")]
    for i, (a, b, h, t) in enumerate(reg):
        ax.add_patch(plt.Rectangle((X(a) + .015, .98), X(b) - X(a) - .03, .3, fc=[BLUE, "#3f76ad", "#1f5a96", "#3f76ad"][i]))
        ax.text((X(a) + X(b)) / 2, 1.13, h, ha="center", va="center", color="white", weight="bold", fontsize=8)
        ax.text((X(a) + X(b)) / 2, .88, t, ha="center", va="top", fontsize=7.4, color=MUTE, linespacing=1.3)
    # positions are on the fiscal-year axis: FY2017 (year to March 2017) runs from 2017 to 2018
    ev = [(2009.45, "Global financial\ncrisis", 1.5, "center"), (2012.0, "Revised\nSchedule VI", 1.5, "left"), (2016.35, "RBI asset\nquality review", 1.85, "right"),
          (2017.67, "IBC in force, SICA repealed;\nfirst Ind AS year", 1.85, "left"), (2020.97, "COVID-19", 1.5, "left")]
    for x, t, y, ha in ev:
        ax.plot([X(x)] * 2, [1.28, y - .02], color=RED, lw=.9); ax.plot(X(x), 1.28, "o", ms=4, color=RED)
        ax.text(X(x) + {"left": -.04, "right": .04, "center": 0}[ha], y, t, ha=ha, va="bottom", fontsize=7.4, linespacing=1.2)
    save(fig, "fig02_regimes")


def fig_sample():
    fig, ax = canvas(6.5, 4.1)
    st = [("161,434 company-years", "9,037 companies in the Prowess download"), ("127,478 company-years", "listed at some time and non-financial"),
          ("126,728 company-years", "one annual report per year, FY1999–2025"), ("126,248 firm-years, 7,323 firms", "final panel (total assets above zero)")]
    out = ["33,956 dropped: banks, NBFCs,\nnever-listed companies", "750 dropped: duplicate reports\nor years outside the window", "480 dropped: no positive\ntotal assets"]
    for i, (h, b) in enumerate(st):
        y = 3.52 - i * .83
        box(ax, .1, y, 3.6, .54, h, b, fc=BLUE if i == 3 else PALE, tc="white" if i == 3 else INK)
        if i < 3:
            arrow(ax, (1.9, y), (1.9, y - .29)); arrow(ax, (1.9, y - .145), (4.1, y - .145), GREY)
            ax.text(4.18, y - .145, out[i], va="center", fontsize=7.6, color=MUTE, linespacing=1.25)
    for x, h, b in [(.05, "Distress sample", "72,826 healthy firm-years\n3,873 turn distressed (5.3%)"), (2.22, "Manipulation sample", "75,066 scored firm-years\n163 misstated years"), (4.39, "Governance sample", "51,150 healthy firm-years\nFY2009–23; 2,661 events")]:
        arrow(ax, (1.9, 1.03), (x + 1.03, .68)); box(ax, x, .03, 2.06, .65, h, b, fc="white", ec=BLUE, fs=8)
    save(fig, "fig03_sample")


def fig_backtest_design():
    fig, ax = canvas(6.5, 1.75)
    ax.plot([.2, 6.3], [.95, .95], color=GREY, lw=1.4)
    pts = [(.55, "31 March, year Y", "accounts close"), (1.95, "By end of May", "audited results\nfiled (60 days)"), (3.3, "30 September", "score firms, flag,\nform portfolios"), (3.75, "", ""), (6.0, "30 Sept, year Y+1", "re-form")]
    for x, h, b in pts:
        if not h: continue
        ax.plot(x, .95, "o", ms=7, color=RED if "30 September" == h else BLUE)
        ax.text(x, 1.12, h, ha="center", va="bottom", weight="bold", fontsize=8); ax.text(x, .8, b, ha="center", va="top", fontsize=7.5, color=MUTE, linespacing=1.25)
    ax.add_patch(plt.Rectangle((3.42, .9), 2.46, .1, fc=RED, alpha=.35)); ax.text(4.7, .8, "hold October to September", ha="center", va="top", fontsize=7.5, color=MUTE)
    box(ax, .1, .02, 6.3, .34, "Model used in year Y is trained only on firm-years up to Y−2, whose two-year outcome is already known", fc="white", ec=GREY, fs=7.8)
    save(fig, "fig09_backtest_design")


# ---------------------------------------------------------------- data charts
def fig_wc():
    d = rd("t0b_wc_fix"); fig, ax = plt.subplots(figsize=(6.3, 2.3))
    ax.plot(d.fy, d.x1_old, color=GREY, lw=2); ax.plot(d.fy, d.x1, color=BLUE, lw=2)
    ax.axvline(2010.5, color=MUTE, lw=.8, ls=(0, (3, 3))); ax.text(2010.7, .196, "Revised Schedule VI format", fontsize=7.6, color=MUTE, va="top")
    ax.text(2006, .143, "Mixed-format\nmeasure (dropped)", fontsize=7.8, va="bottom", ha="center"); ax.text(2016.2, .128, "Prowess net working\ncapital (used)", fontsize=7.8, va="bottom", ha="center")
    ax.set_ylim(0, .205); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_ylabel("Median WC / total assets"); ax.set_xlabel("Fiscal year")
    save(fig, "fig04_wc")


def load_samples():
    p = pd.read_csv(P / "panel_firm_year_v3.csv", low_memory=False).sort_values(["co_code", "fy"])
    g1, g2 = p.groupby("co_code").shift(-1), p.groupby("co_code").shift(-2)
    ok = ((g1.fy - p.fy) == 1) & ((g2.fy - p.fy) == 2)
    p["y"] = np.where(ok, ((g1.distress == 1) | (g2.distress == 1)).astype(float), np.nan)
    h = (p.distress == 0) & ~(p.icr < 1) & (p.nw > 0)
    z = p[h & p.fy.between(2000, 2023) & p.y.notna()].dropna(subset=["x1", "x2", "x3", "x4", "z2"])
    m = pd.read_csv(P / "manipulation_firm_years_v2.csv")[["co_code", "fy"]].assign(manip=1)
    b = p[p.fy.between(2000, 2025)].merge(m, on=["co_code", "fy"], how="left")
    b = b.assign(manip=b.manip.fillna(0)).dropna(subset=["dsri", "gmi", "aqi", "sgi", "depi", "sgai", "tata", "lvgi", "m_score"])
    return z, b


def fig_roc_and_table():
    from sklearn.metrics import roc_auc_score, roc_curve
    z, b = load_samples(); fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.95))
    for ax, t, y, s, cut in [(axs[0], "Altman Z″: distress within two years", z.y, -z.z2, -1.10), (axs[1], "Beneish M: misstated year", b.manip, b.m_score, -1.78)]:
        f, tp, _ = roc_curve(y, s); ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=(0, (3, 3))); ax.plot(f, tp, color=BLUE, lw=2)
        hx, hy = (s[y == 0] > cut).mean(), (s[y == 1] > cut).mean()
        ax.plot(hx, hy, "o", color=RED, ms=7, mec="white", mew=1.2)
        ax.annotate(f"Published cut-off:\ncatches {hy:.1%},\nfalse alarm {hx:.1%}", (hx, hy), xytext=(.37, .1), fontsize=7.6, va="bottom", arrowprops=dict(arrowstyle="-", color=MUTE, lw=.7))
        ax.set_title(f"{t}\nAUC {roc_auc_score(y, s):.2f}", fontsize=8.6, loc="left", weight="bold"); ax.set(xlabel="False-alarm rate", xlim=(0, 1), ylim=(0, 1.01))
        ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_aspect("equal")
    axs[0].set_ylabel("Hit rate"); fig.tight_layout(w_pad=2); save(fig, "fig05_roc")
    rows = []
    for c, n in [("x1", "Working capital / total assets"), ("x2", "Retained earnings / total assets"), ("x3", "EBIT / total assets"), ("x4", "Book equity / total liabilities")]:
        lo, hi = z[c].quantile([.01, .99]); w = z[c].clip(lo, hi); a = w[z.y == 0]; k = w[z.y == 1]
        rows.append([n, a.mean(), a.median(), k.mean(), k.median(), w.std(), lo, hi])
    pd.DataFrame(rows, columns=["ratio", "mean stayed healthy", "median stayed healthy", "mean became distressed", "median became distressed", "s.d.", "p1", "p99"]).round(3).to_csv(T / "t0c_descriptives.csv", index=False)


def hbar(ax, labels, vals, colors, fmt, xmax, pad=.01):
    y = np.arange(len(vals))[::-1]; ax.barh(y, vals, color=colors, height=.62); ax.set_yticks(y); ax.set_yticklabels(labels)
    for yy, v in zip(y, vals): ax.text(v + pad, yy, fmt(v), va="center", fontsize=8)
    ax.set_xlim(0, xmax); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)


def fig_shares():
    d = rd("t2a_altman_india_coefs", index_col=0); fig, axs = plt.subplots(1, 2, figsize=(6.3, 1.75), sharey=True)
    for ax, c, t, col in [(axs[0], "Published share", "Altman's published weights", GREY), (axs[1], "India share of |s.d. effects|", "Weights estimated on Indian firms", BLUE)]:
        cols = [RED if (v > .8) else col for v in d[c]]
        hbar(ax, [i.replace("TA", "total assets") for i in d.index], d[c], cols, lambda v: f"{v:.0%}", 1.05, .015); ax.set_title(t, fontsize=8.6, loc="left", weight="bold")
    fig.tight_layout(w_pad=1.5); save(fig, "fig06_shares")


def fig_auc():
    d = rd("t2_rq2_out_of_sample").sort_values("test AUC", ascending=False); fig, ax = plt.subplots(figsize=(6.3, 2.15))
    lab = {"India Z'' (4 ratios)": "India-weighted Z″", "India Z'' + size + industry": "India Z″ + size + industry", "EBIT/TA only": "EBIT / total assets alone", "Zmijewski-type": "Zmijewski-type", "Ohlson-type": "Ohlson-type", "Original Z''": "Original Z″"}
    y = np.arange(len(d))[::-1]; v = d["test AUC"].values; col = [BLUE] + [GREY] * 4 + [RED]
    ax.hlines(y, .5, v, color=col, lw=2); ax.scatter(v, y, s=52, color=col, zorder=3)
    for a, b in zip(v, y): ax.text(a + .006, b, f"{a:.3f}", va="center", fontsize=8.2)
    ax.set_yticks(y); ax.set_yticklabels([lab[m] for m in d.model]); ax.set_xlim(.5, .75); ax.set_ylim(-.6, 5.5); ax.set_xlabel("Out-of-sample AUC, FY2018–23 (0.50 = coin toss)"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    save(fig, "fig07_auc")


def fig_rolling():
    d = rd("t3e_rolling_weights"); fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.7), sharex=True, sharey=True)
    for ax, r in zip(axs.flat, ["Book equity / liabilities", "EBIT / TA", "Retained earnings / TA", "Working capital / TA"]):
        g = d[d.ratio == r]; ax.fill_between(g.mid, g.coef - 1.96 * g.se, g.coef + 1.96 * g.se, color=BLUE, alpha=.16, lw=0); ax.plot(g.mid, g.coef, color=BLUE, lw=2)
        ax.axhline(0, color=MUTE, lw=.7); ax.set_title(r.replace("TA", "total assets"), fontsize=8.6, loc="left", weight="bold"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
        for x in (2008, 2016, 2020): ax.axvline(x, color=GREY, lw=.8, ls=(0, (3, 3)))
    lo = axs[0, 0].get_ylim()[0]
    for x, t in [(2008, "2008"), (2016, "2016"), (2020, "2020")]:
        for ax in axs[0]: ax.text(x + .15, lo + .02, t, fontsize=7, color=MUTE, va="bottom")
    for ax in axs[:, 0]: ax.set_ylabel("Weight per 1 s.d.")
    for ax in axs[1]: ax.set_xlabel("Centre of 5-year window")
    fig.tight_layout(); save(fig, "fig08_rolling")


def fig_wealth():
    r = rd("rq4_monthly_returns_ew", index_col=0); idx = pd.to_datetime(r.index.astype(str), format="%Y%m"); fig, ax = plt.subplots(figsize=(6.3, 3))
    for c, col, lab, dy in [("Excl. India-model flags", BLUE, "Without flagged firms", 1.3), ("All firms (benchmark)", INK, "All firms", .86), ("India-flagged only", RED, "Flagged firms only", .92)]:
        w = (1 + r[c]).cumprod(); ax.plot(idx, w, color=col, lw=1.7); ax.text(idx[-1] + pd.Timedelta(days=90), w.iloc[-1] * dy, f"{lab}: ₹{w.iloc[-1]:.0f}", va="center", fontsize=7.9, linespacing=1.15)
    ax.set_yscale("log"); ax.set_ylim(.8, 110); ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"]); ax.minorticks_off(); ax.set_xlim(idx[0], idx[-1] + pd.Timedelta(days=2300)); ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2005, 2026, 4)])); ax.set_xticklabels(range(2005, 2026, 4))
    ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_ylabel("Growth of ₹1 (log scale)"); save(fig, "fig10_wealth")


def fig_alpha():
    d = rd("rq4_t3_robustness"); d = d[d.iloc[:, 1] == "Excl. India-model flags"]; h = rd("rq4_t3c_holm", index_col=0)
    lab = {"Equal-weighted (base)": "Equal-weighted (main result)", "Value-weighted": "Value-weighted", "Top 500 by market cap (EW)": "500 largest firms", "Harsh delisting -50% (EW)": "Delisted stocks lose 50%", "Pre-IBC Oct 2004-Sep 2016 (EW)": "Before the IBC (2004–16)", "Post-IBC Oct 2016-Dec 2025 (EW)": "After the IBC (2016–25)"}
    fig, ax = plt.subplots(figsize=(6.3, 2.35)); y = np.arange(len(d))[::-1]
    for yy, (_, r) in zip(y, d.iterrows()):
        k = r.iloc[0]; a = r["4-factor alpha (ann.)"] * 100; se = a / r["t 4-factor"]; p = h.loc[k, "p Holm"]; c = BLUE if p < .05 else GREY
        ax.hlines(yy, a - 1.96 * se, a + 1.96 * se, color=c, lw=2); ax.plot(a, yy, "o", ms=7, color=c); ax.text(3.75, yy, f"{a:.1f}%   (p = {p:.2f})", va="center", fontsize=8)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in d.iloc[:, 0]]); ax.set_xlim(-1.2, 5.1); ax.set_xticks(range(-1, 4)); ax.set_xlabel("Four-factor alpha, % a year, with 95% interval (p after Holm correction)"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    save(fig, "fig11_alpha")


def fig_lead():
    d = rd("rq4_t2_lead_time"); d.columns = ["ev", "model"] + list(d.columns[2:]); d = d[d.model == "India model"].set_index("ev")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.3), sharey=True)
    for ax, k, t, yrs, base in [(axs[0], "IBBI insolvency, any firm", "Before insolvency, all firms", (3, 2, 1), "base flag rate, all firms"), (axs[1], "Distress, healthy firms only (leak-free)", "Before distress, firms that still looked healthy", (3, 2), "base flag rate, healthy firms")]:
        v = [d.loc[k, f"flagged {n} yr before"] for n in yrs]; ax.bar(range(len(v)), v, color=BLUE, width=.55); b = d.loc[k, base]
        ax.axhline(b, color=RED, lw=1.3); ax.text(len(v) - .62, b + .015, f"usual rate {b:.0%}", fontsize=7.6, ha="left", va="bottom")
        for i, x in enumerate(v): ax.text(i, x + .015, f"{x:.0%}", ha="center", va="bottom", fontsize=8.4)
        ax.set_xticks(range(len(v))); ax.set_xticklabels([f"{n} year{'s' if n > 1 else ''}" for n in yrs]); ax.set_xlim(-.5, len(v) + .15); ax.set_title(t, fontsize=8.4, loc="left", weight="bold"); ax.set_ylim(0, .8); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=2); save(fig, "fig12_lead")


def fig_pledge():
    d = rd("t5a_rq5_distress_by_signal", index_col=0)["distress rate (2 yrs)"]
    ks = [("Pledge none", "No shares pledged", GREY), ("Pledge 0–25%", "Up to 25% pledged", "#e3a29f"), ("Pledge 25–50%", "25–50% pledged", "#d56b67"), ("Pledge over 50%", "Over 50% pledged", RED), ("No early auditor change", "No early auditor change", GREY), ("Early auditor change", "Early auditor change", BLUE), ("Other auditor", "Other auditor", GREY), ("Big Four auditor", "Big Four auditor", BLUE)]
    fig, ax = plt.subplots(figsize=(6.3, 2.7)); y = [9, 8, 7, 6, 4.4, 3.4, 1.8, .8]
    ax.barh(y, [d[k] for k, _, _ in ks], color=[c for *_, c in ks], height=.7); ax.set_yticks(y); ax.set_yticklabels([l for _, l, _ in ks])
    for yy, (k, *_) in zip(y, ks): ax.text(d[k] + .002, yy, f"{d[k]:.1%}", va="center", fontsize=8)
    ax.set_xlim(0, .175); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); save(fig, "fig13_governance")


if __name__ == "__main__":
    for f in [fig_design, fig_timeline, fig_sample, fig_backtest_design, fig_wc, fig_roc_and_table, fig_shares, fig_auc, fig_rolling, fig_wealth, fig_alpha, fig_lead, fig_pledge]:
        f()
    print("figures ->", OUT)
