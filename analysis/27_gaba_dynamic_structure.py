"""27 — What a time-evolving, 2-D GABAergic input does to network structure (new §25).

§25 gave the network a CONSTANT −55 pA step and found correlations (~0) and dimensionality
(~0.65, near-max) invariant: a DC common input injects no shared temporal fluctuations, so
the temporal-covariance metrics don't move. Here we repeat §25 with the time-evolving input
of §26 (rank-1 and rank-2 fluctuating signals, DC as reference) and ask whether the
invariance breaks — and whether the amount it breaks fingerprints the CRS mechanism.

Prediction: a shared, time-varying input adds common variance, so pairwise correlations
should RISE during the pulse and dimensionality should FALL toward the injected rank —
and a recurrently-coupled state (E–E coupling↑) should amplify that shared input more than
a feed-forward (drive) state.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import mpoa as M
import ei_net as EI


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


G24 = _load("gaba24", "24_gaba_input_study.py")
G25 = _load("gaba25", "25_gaba_network_structure.py")
G26 = _load("gaba26", "26_gaba_dynamic_input.py")

NE = EI.NE
WINDOWS = {"pre": (300.0, 750.0), "during": (850.0, 1300.0), "post": (1500.0, 1950.0)}
METS = ("rate", "active_frac", "corr", "dim")
SEEDS = range(6)
DLABEL = {0: "DC", 1: "1-D", 2: "2-D"}
HATCH = {0: "", 1: "//", 2: "xx"}


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    R = t[t.condition == "CRS"].rate_hz.mean()
    ctrl = G24.ctrl_baseline()
    csv = M.RESDIR / "27_gaba_dynamic_structure.csv"
    colors = {"ctrl": "#4C72B0", "CRS: drive↑": "#DD8452",
              "CRS: E–E coupling↑": "#CCB974", "CRS: drive+Δ": "#55A868"}
    names = list(colors)

    if "--replot" in sys.argv and csv.exists():
        D = pd.read_csv(csv)
    else:
        states, _, _ = G24.build_crs_states(ctrl, R)
        rows = []
        for Dim in (0, 1, 2):
            for name in names:
                p = states[name]
                acc = {w: {m: [] for m in METS} for w in WINDOWS}
                for s in SEEDS:
                    G, _ = G26.gaba_matrix(Dim, seed=s)
                    rc = G26.simulate_dyn(p, G=G, seed=s)
                    for w, (t0, t1) in WINDOWS.items():
                        st = G25.window_structure(rc["binnedE"], rc["popE"], t0, t1, seed=1 + s)
                        for m in acc[w]:
                            acc[w][m].append(st[m])
                for w in WINDOWS:
                    r = {m: np.nanmean(acc[w][m]) for m in acc[w]}
                    se = {m: np.nanstd(acc[w][m], ddof=1) / np.sqrt(len(SEEDS)) for m in acc[w]}
                    rows.append(dict(D=Dim, state=name, window=w, **r,
                                     **{f"{m}_se": se[m] for m in METS}))
        D = pd.DataFrame(rows)
        D.to_csv(csv, index=False)
        (M.RESDIR / "27_gaba_dynamic_structure.txt").write_text(D.to_string(index=False) + "\n")

    show = D[["D", "state", "window", "rate", "active_frac", "corr", "dim"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # baselines (pre-pulse, DC): correlation ≈0, dimensionality near-max
    pre = D[D.window == "pre"]
    corr0, dim0 = pre["corr"].mean(), pre["dim"].mean()

    # ---- figure: DURING-pulse correlation & dimensionality, grouped by state × input ----
    dur = D[D.window == "during"]
    xs = np.arange(len(names)); w = 0.26
    fig, (axC, axD) = plt.subplots(1, 2, figsize=(20, 7.5))
    for j, Dim in enumerate((0, 1, 2)):
        sub = dur[dur.D == Dim].set_index("state").loc[names]
        axC.bar(xs + (j - 1) * w, sub["corr"], w, yerr=sub["corr_se"], capsize=3,
                color=[colors[n] for n in names], edgecolor="k", hatch=HATCH[Dim],
                label=DLABEL[Dim], error_kw=dict(lw=1.3))
        axD.bar(xs + (j - 1) * w, sub["dim"], w, yerr=sub["dim_se"], capsize=3,
                color=[colors[n] for n in names], edgecolor="k", hatch=HATCH[Dim],
                label=DLABEL[Dim], error_kw=dict(lw=1.3))
    axC.axhline(corr0, color="0.4", ls=":", lw=1.5)
    axC.set_xticks(xs); axC.set_xticklabels([n.replace("CRS: ", "") for n in names], fontsize=13)
    axC.set_ylabel("mean pairwise\ncorrelation\n(during pulse)", rotation=0, ha="right", va="center", labelpad=12)
    axC.legend(frameon=False, title="input", fontsize=13)
    axC.set_title("Correlations rise with a time-evolving input", fontweight="bold")

    axD.axhline(dim0, color="0.4", ls=":", lw=1.5)
    axD.set_xticks(xs); axD.set_xticklabels([n.replace("CRS: ", "") for n in names], fontsize=13)
    axD.set_ylabel("dimensionality\n(PR / N)\n(during pulse)", rotation=0, ha="right", va="center", labelpad=12)
    axD.legend(frameon=False, title="input", fontsize=13)
    axD.set_title("Dimensionality falls with a time-evolving input", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "27_gaba_dynamic_structure")
    plt.close(fig)

    # ---- Fig-25-style before/during/after trajectories, for the 2-D input ----
    D2 = D[D.D == 2]
    wlab = list(WINDOWS)                       # pre, during, post
    xw = np.arange(len(wlab))
    panels = [("rate", "E population\nrate (Hz)", None),
              ("active_frac", "active-cell\nfraction", (0, 1)),
              ("corr", "mean pairwise\ncorrelation", None),
              ("dim", "dimensionality\n(PR / N)", None)]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, (mkey, ylab, ylim) in zip(axes.ravel(), panels):
        if mkey == "corr":
            ax.axhline(0, color="0.6", lw=1, ls=":")
        for name in names:
            sub = D2[D2.state == name].set_index("window").loc[wlab]
            ax.errorbar(xw, sub[mkey].values, yerr=sub[f"{mkey}_se"].values, marker="o",
                        ms=11, lw=2.8, color=colors[name], label=name, capsize=4, elinewidth=1.5)
        ax.axvspan(0.5, 1.5, color="#d62728", alpha=0.08)     # 'during' the pulse
        ax.set_xticks(xw); ax.set_xticklabels(["before", "during", "after"])
        ax.set_ylabel(ylab, rotation=0, ha="right", va="center", labelpad=12)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0, 0].legend(frameon=False, fontsize=13, loc="upper right")
    fig.suptitle("Network structure under a rank-2 time-evolving GABAergic input\n"
                 "(shaded = during the pulse; mean ± SEM over 6 seeds)",
                 fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    M.savefig(fig, "27_gaba_dynamic_trajectories")
    plt.close(fig)


if __name__ == "__main__":
    main()
