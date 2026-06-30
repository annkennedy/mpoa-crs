"""08 — Discriminating *how* the vglut2 rate increased, in mean-field terms.

The Gast–Solla–Kennedy heterogeneous mean-field model says different parameter
changes that all raise the population rate r leave *different* fingerprints:

  • mean drive I↑ / threshold v̄θ↓ (feedforward excitability), in a multiplicative
        regime  -> rates SCALE: log-rate distribution SHIFTS, its WIDTH unchanged.
  • heterogeneity Δv↑ (wider threshold spread)
        -> rate distribution BROADENS: SD of log-rate INCREASES, heavier tail.
  • recurrent coupling J↑
        -> shared variability: pairwise corr ↑, dimensionality ↓ (tested in 04/07).
  • adaptation κ change
        -> serial ISI correlation / slow rate non-stationarity changes (tested here).

This script measures the across-cell rate-distribution shape (shift vs broaden)
and the lag-1 ISI serial correlation (adaptation proxy). Correlation/dimensionality
discriminators come from scripts 04 & 07.  [n=1 animal/group -> directional only.]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M


def lag1_isi_corr(t):
    iv = M.isis(t)
    if len(iv) < 3:
        return np.nan
    return np.corrcoef(iv[:-1], iv[1:])[0, 1]


def rate_trend(t):
    """Normalised linear slope of 1 s-binned rate over the session (adaptation/drift)."""
    c = M.binned_counts(t, bin_s=1.0)
    x = np.arange(len(c))
    if c.mean() == 0:
        return np.nan
    slope = np.polyfit(x, c, 1)[0]
    return slope / c.mean()          # fractional change per second


def sig_bracket(ax, x1, x2, p, ytop, h=0.012):
    """ctrl-vs-CRS significance bracket over bars x1..x2 at height ytop."""
    ax.plot([x1, x1, x2, x2], [ytop, ytop + h, ytop + h, ytop], color="k", lw=1.5)
    star = "n.s." if p >= 0.05 else "***" if p < 0.001 else "**" if p < 0.01 else "*"
    ax.text((x1 + x2) / 2, ytop + h, f"{star}  p={p:.3f}", ha="center", va="bottom", fontsize=16)


def dispersion_brackets(ax, shape, levene_p):
    """Levene ctrl-vs-CRS brackets on the across-cell dispersion bars."""
    for ct, (x1, x2) in [("vglut2", (0, 1)), ("vgat", (2, 3))]:
        ytop = max(shape[M.ORDER[x1]]["logsd"] + shape[M.ORDER[x1]]["logsd_se"],
                   shape[M.ORDER[x2]]["logsd"] + shape[M.ORDER[x2]]["logsd_se"]) + 0.03
        sig_bracket(ax, x1, x2, levene_p[ct], ytop)


def main() -> None:
    rows = []
    for ds in M.DATASETS:
        df = M.load(ds)
        for cid, g in df[df.tag == "tagged"].groupby("cell_id"):
            t = np.sort(g.time_s.to_numpy())
            rows.append(dict(group=ds.label, celltype=ds.celltype, condition=ds.condition,
                             cell_id=cid, rate=M.firing_rate(t),
                             lag1_isi=lag1_isi_corr(t), trend=rate_trend(t)))
    C = pd.DataFrame(rows)
    C["lograte"] = np.log10(C.rate)

    # ---- across-cell rate-distribution shape per group ----------------
    lines = ["Across-cell tagged firing-rate distribution (10 cells/group):",
             "  group        mean   SD    CV   logSD  skew"]
    shape = {}
    rng = np.random.RandomState(0)
    for lbl in M.ORDER:
        s = C[C.group == lbl].rate
        ls = C[C.group == lbl].lograte
        lv = ls.values
        boot = np.array([np.std(rng.choice(lv, len(lv), replace=True), ddof=1)
                         for _ in range(4000)])   # bootstrap SE of across-cell log-SD
        shape[lbl] = dict(mean=s.mean(), sd=s.std(ddof=1), cv=s.std(ddof=1)/s.mean(),
                          logsd=ls.std(ddof=1), logsd_se=boot.std(ddof=1), skew=stats.skew(s))
        d = shape[lbl]
        lines.append(f"  {lbl:12s} {d['mean']:5.2f} {d['sd']:5.2f} {d['cv']:5.2f} "
                     f"{d['logsd']:5.3f} {d['skew']:+5.2f}")

    # equality-of-dispersion test (ctrl vs CRS log-rate variance) per cell type
    levene_p = {}
    for ct in ["vglut2", "vgat"]:
        x = C[(C.celltype == ct) & (C.condition == "ctrl")].lograte
        y = C[(C.celltype == ct) & (C.condition == "CRS")].lograte
        levene_p[ct] = stats.levene(x, y, center="median")[1]

    # shift vs broaden test (vglut2 ctrl vs CRS): equality of log-rate variance
    a = C[(C.celltype == "vglut2") & (C.condition == "ctrl")].lograte
    b = C[(C.celltype == "vglut2") & (C.condition == "CRS")].lograte
    W, p_var = stats.levene(a, b, center="median")
    dlogsd = b.std(ddof=1) - a.std(ddof=1)
    lines.append(f"\nvglut2 ctrl vs CRS  log-rate SD: {a.std(ddof=1):.3f} -> {b.std(ddof=1):.3f} "
                 f"(Δ={dlogsd:+.3f}; Levene p={p_var:.3f})")
    lines.append(f"   mean log-rate shift: {a.mean():.3f} -> {b.mean():.3f} "
                 f"(Δ={b.mean()-a.mean():+.3f} dex = ×{10**(b.mean()-a.mean()):.2f})")
    if dlogsd > 0.03:
        verdict = ("relative dispersion BROADENED ⇒ consistent with heterogeneity Δv↑.")
    elif dlogsd < -0.03:
        verdict = ("relative dispersion NARROWED (CV & log-SD fell) ⇒ NOT Δv-broadening; "
                   "consistent with a feedforward DRIVE/EXCITABILITY increase (I↑ or v̄θ↓) "
                   "lifting the population up and off the rate floor (compressive gain).")
    else:
        verdict = ("relative dispersion ≈ unchanged ⇒ purely multiplicative gain.")
    lines.append("   interpretation: " + verdict)
    lines.append("   (recurrent-coupling J↑ and Δv↓ are both disfavoured: they predict ↑corr / "
                 "↓dimensionality / oscillations, none seen in scripts 04 & 07.)")

    # ---- adaptation proxies -------------------------------------------
    lines.append("\nAdaptation proxies (tagged medians; Poisson/no-adaptation ⇒ ≈0):")
    lines.append("  group        lag1_ISI_corr   rate_trend(/s)")
    for lbl in M.ORDER:
        s = C[C.group == lbl]
        lines.append(f"  {lbl:12s}  {s.lag1_isi.median():+.3f}        {s.trend.median():+.4f}")
    for ct in ["vglut2", "vgat"]:
        x = C[(C.celltype == ct) & (C.condition == "ctrl")].lag1_isi.dropna()
        y = C[(C.celltype == ct) & (C.condition == "CRS")].lag1_isi.dropna()
        U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        lines.append(f"  lag1 ISI {ct:7s} ctrl vs CRS: p={p:.3f}")
    txt = "\n".join(lines)
    print(txt)
    (M.RESDIR / "08_rate_mechanism.txt").write_text(txt + "\n")
    C.to_csv(M.RESDIR / "08_rate_mechanism_percell.csv", index=False)

    # ============ figure ==============================================
    fig, axes = plt.subplots(1, 3, figsize=(21.60, 6.48))

    # (1) vglut2 rate distributions: is CRS a scaled copy of ctrl?
    ax = axes[0]
    rng = np.random.RandomState(0)
    for i, cond in enumerate(["ctrl", "CRS"]):
        v = C[(C.celltype == "vglut2") & (C.condition == cond)].rate
        jit = (rng.rand(len(v)) - 0.5) * 0.15
        ax.scatter(np.full(len(v), i) + jit, v, s=55, marker=M.CELLTYPE_MARKER["vglut2"],
                   color=M.COND_COLOR[cond], edgecolors="k", linewidths=0.5, zorder=3)
        ax.hlines(v.median(), i - 0.18, i + 0.18, color="k", lw=2.2, zorder=4)
    # overlay ctrl scaled by the median fold-change (pure-gain prediction)
    vctrl = C[(C.celltype == "vglut2") & (C.condition == "ctrl")].rate
    fold = C[(C.celltype == "vglut2") & (C.condition == "CRS")].rate.median() / vctrl.median()
    ax.scatter(np.full(len(vctrl), 1) + 0.28, vctrl * fold, s=40, marker="x",
               color="0.4", zorder=3, label=f"ctrl × {fold:.1f} (pure-gain pred.)")
    ax.set_yscale("log"); ax.set_xlim(-0.5, 1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ctrl", "CRS"])
    ax.set_ylabel("tagged firing rate (Hz, log)")
    ax.set_title("vglut2: does CRS = scaled ctrl?\n(× matches ⇒ gain, not broadening)",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=16, loc="lower right")

    # (2) across-cell log-rate dispersion (Δv proxy) per group
    ax = axes[1]
    for i, lbl in enumerate(M.ORDER):
        ax.bar(i, shape[lbl]["logsd"], color=M.COND_COLOR[lbl.split()[1]],
               edgecolor="k", hatch=M.CELLTYPE_HATCH[lbl.split()[0]],
               yerr=shape[lbl]["logsd_se"], capsize=6, error_kw=dict(lw=1.8))
    dispersion_brackets(ax, shape, levene_p)
    ax.set_ylim(0, 0.52)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel("SD of log10(rate) across cells")
    ax.set_title("Rate-distribution width (Δv proxy)\n(↑ under CRS ⇒ heterogeneity broadening)",
                 fontweight="bold")

    # (3) lag-1 ISI serial correlation (adaptation proxy)
    ax = axes[2]
    rng2 = np.random.RandomState(2)
    for i, lbl in enumerate(M.ORDER):
        v = C[C.group == lbl].lag1_isi.dropna()
        jit = (rng2.rand(len(v)) - 0.5) * 0.2
        ax.scatter(np.full(len(v), i) + jit, v, s=45,
                   marker=M.CELLTYPE_MARKER[lbl.split()[0]],
                   color=M.COND_COLOR[lbl.split()[1]], edgecolors="k", linewidths=0.4)
        ax.hlines(v.median(), i - 0.2, i + 0.2, color="k", lw=2.2)
    ax.axhline(0, color="0.5", ls=":", lw=1.2)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel("lag-1 ISI serial correlation")
    ax.set_title("Adaptation proxy\n(≈0 ⇒ renewal, no SFA signature)", fontweight="bold")

    fig.suptitle("Which mean-field knob raised the vglut2 rate? (tagged cells)",
                 fontsize=26, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "08_rate_mechanism")
    plt.close(fig)

    # standalone: the centre panel (across-cell rate dispersion) as its own figure
    fig2, ax = plt.subplots(figsize=(7.5, 6))
    for i, lbl in enumerate(M.ORDER):
        ax.bar(i, shape[lbl]["logsd"], color=M.COND_COLOR[lbl.split()[1]],
               edgecolor="k", hatch=M.CELLTYPE_HATCH[lbl.split()[0]],
               yerr=shape[lbl]["logsd_se"], capsize=6, error_kw=dict(lw=1.8))
    dispersion_brackets(ax, shape, levene_p)
    ax.set_ylim(0, 0.52)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel("SD of log10(rate) across cells")
    fig2.tight_layout()
    M.savefig(fig2, "08_dispersion_by_group")
    plt.close(fig2)


if __name__ == "__main__":
    main()
