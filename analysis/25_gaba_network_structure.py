"""25 — How does extrinsic GABAergic input reshape the E/Vglut2 population's COLLECTIVE
        structure (not just its rate), and does that reshaping fingerprint the CRS mechanism?

§24 showed the mean rate suppression differs by mechanism (drive↑ robust, coupling↑
collapses, disinhibition sensitive). Here we ask the same question of the network-level
statistics the data analysis cares about: mean pairwise correlation, variance of pairwise
correlations, and dimensionality (participation ratio). We measure each in three equal
windows — before / during / after the same GABA pulse — for each state, pooled over seeds.

Prediction from the dynamical regimes:
  - drive↑ (feed-forward): GABA scales everyone down roughly uniformly -> correlations and
    dimensionality barely move (rigid, feed-forward).
  - E–E coupling↑ (recurrent): as the self-excitation loop is pushed below threshold the
    surviving activity synchronises -> correlations spike UP, dimensionality collapses.
  - disinhibition: GABA substitutes for the missing inhibition -> structure returns toward
    ctrl.

Substrate + states are imported verbatim from analysis/24_gaba_input_study.py so the two
studies describe the identical networks. This script only adds a full-population binned
recorder and windowed correlation/dimensionality metrics.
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

# reuse the exact ctrl baseline + tuned CRS states from §24
spec = importlib.util.spec_from_file_location("gaba24", HERE / "24_gaba_input_study.py")
G24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G24)

NE, NI, DT = EI.NE, EI.NI, EI.DT
T_MS = G24.T_MS
T_ON, T_OFF = G24.T_ON, G24.T_OFF
GABA = -55.0
BINW = 10.0                                   # ms; 45 bins/window keeps the sampling floor low
SEEDS = range(6)
# three equal-length windows (skip the pulse onset/offset transients)
WINDOWS = {"pre": (300.0, 750.0), "during": (850.0, 1300.0), "post": (1500.0, 1950.0)}


def simulate_full(p, gaba=0.0, seed=0):
    """Coupled E-I Izhikevich sim; records a full NE×time binned E matrix + 1 ms E pop rate.
    GABAergic current step delivered to E during [T_ON, T_OFF]."""
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt, is_E_pre, tgt_is_E = EI.build_conn(seed)
    ew = EI.edge_weights(p, tgt_is_E, is_E_pre)
    vt = np.clip(p["vt0"] + p["Delta_vt"] * rng.standard_normal(N), p["vr"] + 5, p["vpeak"] - 8)
    v = p["vr"] + 5 * rng.random(N)
    u = np.zeros(N); sE = np.zeros(N); sI = np.zeros(N)
    C, k, vr, vpeak, cre, a, d = (p["C"], p["k"], p["vr"], p["vpeak"], p["creset"], p["a"], p["d"])
    Iext = p["Iext"].astype(float)
    gaba_vec = np.zeros(N); gaba_vec[:NE] = gaba
    decE, decI = np.exp(-DT / p["tauE"]), np.exp(-DT / p["tauI"])
    sig, sq = p.get("sigma_ext", 0.0), np.sqrt(DT)
    nsteps = int(T_MS / DT)
    nbins = int(T_MS / BINW)
    binnedE = np.zeros((NE, nbins))
    popE = np.zeros(int(T_MS))
    runaway = False
    for step in range(nsteps):
        on = T_ON <= step * DT < T_OFF
        Itot = Iext + gaba_vec if on else Iext
        v += DT / C * (k * (v - vr) * (v - vt) - u + (sE - sI) + Itot)
        if sig:
            v += sig * sq * rng.standard_normal(N)
        u += DT * a * (-u)
        v = np.minimum(v, vpeak + 5)
        sp = v >= vpeak
        if sp.any():
            v[sp] = cre[sp]; u[sp] += d[sp]
            idx = np.where(sp)[0]
            spe, spi = idx[idx < NE], idx[idx >= NE]
            if spe.size:
                np.add.at(sE, tgt[spe].ravel(), ew[spe].ravel())
                b = int(step * DT / BINW)
                if b < nbins:
                    np.add.at(binnedE[:, b], spe, 1)
                popE[min(int(step * DT), len(popE) - 1)] += spe.size
            if spi.size:
                np.add.at(sI, tgt[spi].ravel(), ew[spi].ravel())
            if step * DT > 1000 and spe.size > NE * 0.7:
                runaway = True
        sE *= decE; sI *= decI
    return dict(binnedE=binnedE, popE=popE, runaway=runaway)


def window_structure(binnedE, popE, t0, t1, n_sub=25, n_rep=200, seed=1):
    """Mean rate, active-cell fraction, mean/SD of pairwise corr, and PR-dimensionality
    (fraction) over the bins in [t0,t1). Subsampled like measure(); equal window lengths
    keep any finite-sample bias identical across pre/during/post, so the CHANGE is clean."""
    b0, b1 = int(t0 / BINW), int(t1 / BINW)
    B = binnedE[:, b0:b1]
    rate = popE[int(t0):int(t1)].sum() / NE / ((t1 - t0) / 1000.0)
    active = np.where(B.std(1) > 0)[0]
    out = dict(rate=rate, n_active=len(active), active_frac=len(active) / NE)
    if len(active) < 5:
        return {**out, "corr": np.nan, "corr_sd": np.nan, "dim": np.nan}
    rng = np.random.default_rng(seed)
    corr, corr_sd, dim = [], [], []
    for _ in range(n_rep):
        idx = rng.choice(active, size=min(n_sub, len(active)), replace=False)
        Cm = np.corrcoef(B[idx])
        tri = Cm[np.triu_indices_from(Cm, 1)]
        e = np.linalg.eigvalsh(Cm); e = e[e > 1e-10]
        corr.append(tri.mean()); corr_sd.append(tri.std())
        dim.append(e.sum() ** 2 / (e ** 2).sum() / len(idx))
    return {**out, "corr": float(np.mean(corr)), "corr_sd": float(np.mean(corr_sd)),
            "dim": float(np.mean(dim))}


def main():
    # rebuild the exact §24 states (ctrl + three CRS mechanisms tuned to the CRS rate)
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    R = t[t.condition == "CRS"].rate_hz.mean()
    ctrl = G24.ctrl_baseline()
    W0 = ctrl["W_EE"]
    ie_dr, _ = G24.tune_rate(lambda x: G24.set_E(ctrl, "Iext", x), np.linspace(30, 170, 9), R)
    we_sc, _ = G24.tune_rate(lambda s: G24.set_field(ctrl, "W_EE", W0 * s), np.linspace(1.2, 4.2, 12), R)
    wi_sc, _ = G24.tune_rate(lambda s: G24.set_field(G24.set_field(ctrl, "W_IE", ctrl["W_IE"] * s),
                                                     "W_II", ctrl["W_II"] * s), np.linspace(0.9, 0.05, 10), R)
    states = {
        "ctrl": ctrl,
        "CRS: drive↑": G24.set_E(ctrl, "Iext", ie_dr),
        "CRS: E–E coupling↑": G24.set_field(ctrl, "W_EE", W0 * we_sc),
        "CRS: disinhibition": G24.set_field(G24.set_field(ctrl, "W_IE", ctrl["W_IE"] * wi_sc),
                                            "W_II", ctrl["W_II"] * wi_sc),
    }
    colors = G24.__dict__.get("colors", None) or {
        "ctrl": "#4C72B0", "CRS: drive↑": "#DD8452",
        "CRS: E–E coupling↑": "#CCB974", "CRS: disinhibition": "#8172B3"}

    # per-seed windowed structure; average scalars across seeds (mean ± SEM)
    METS = ("rate", "n_active", "active_frac", "corr", "corr_sd", "dim")
    rows = []
    for name, p in states.items():
        per_seed = {w: {m: [] for m in METS} for w in WINDOWS}
        for s in SEEDS:
            rc = simulate_full(p, gaba=GABA, seed=s)
            for w, (t0, t1) in WINDOWS.items():
                st = window_structure(rc["binnedE"], rc["popE"], t0, t1, seed=1 + s)
                for m in per_seed[w]:
                    per_seed[w][m].append(st[m])
        for w in WINDOWS:
            r = {m: np.nanmean(per_seed[w][m]) for m in per_seed[w]}
            se = {m: np.nanstd(per_seed[w][m], ddof=1) / np.sqrt(len(SEEDS)) for m in per_seed[w]}
            rows.append(dict(state=name, window=w, **r,
                             **{f"{m}_se": se[m] for m in ("rate", "active_frac", "corr", "corr_sd", "dim")}))
    D = pd.DataFrame(rows)
    show = D[["state", "window", "rate", "active_frac", "corr", "corr_sd", "dim"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (M.RESDIR / "25_gaba_network_structure.txt").write_text(D.to_string(index=False) + "\n")

    # ---- figure: pre→during→post trajectories per metric, one line per state ----
    # fixed, meaningful y-limits so near-zero correlation and near-maximal dimensionality
    # read as flat (autoscale would exaggerate 3rd/4th-decimal sampling noise)
    metrics = [("rate", "E population\nrate (Hz)", None),
               ("active_frac", "active-cell\nfraction", (0, 1)),
               ("corr", "mean pairwise\ncorrelation", (-0.05, 0.10)),
               ("dim", "dimensionality\n(PR / N)", (0, 1))]
    wlab = list(WINDOWS)                       # pre, during, post
    xw = np.arange(len(wlab))
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, (mkey, ylab, ylim) in zip(axes.ravel(), metrics):
        if mkey == "corr":
            ax.axhline(0, color="0.6", lw=1, ls=":")
        for name in states:
            sub = D[D.state == name].set_index("window").loc[wlab]
            ye = sub[f"{mkey}_se"].values if f"{mkey}_se" in sub else None
            ax.errorbar(xw, sub[mkey].values, yerr=ye, marker="o", ms=11, lw=2.8,
                        color=colors[name], label=name, capsize=4, elinewidth=1.5)
        ax.axvspan(0.5, 1.5, color="#d62728", alpha=0.08)     # 'during' the pulse
        ax.set_xticks(xw); ax.set_xticklabels(["before", "during", "after"])
        ax.set_ylabel(ylab)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0, 0].legend(frameon=False, fontsize=13, loc="upper right")
    fig.suptitle("Extrinsic GABAergic input reshapes network structure differently by CRS "
                 "mechanism\n(shaded = during the −55 pA pulse to E; mean ± SEM over 6 seeds)",
                 fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    M.savefig(fig, "25_gaba_network_structure")
    plt.close(fig)


if __name__ == "__main__":
    main()
