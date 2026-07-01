"""26 — Time-evolving, 2-D GABAergic input (new version of §24).

§24 delivered a CONSTANT, spatially-uniform −55 pA step: a rank-1, DC (zero-frequency)
input. That is exactly why §25 found network structure invariant — a constant common
input shifts the mean but injects no shared temporal fluctuations. Here we make the input
time-evolving and low-dimensional:

    I_gaba,i(t) = DC + Σ_{k=1..D} u_k,i · s_k(t)              (i over E cells)

  DC        : uniform offset (−55 pA), keeps the mean inhibition comparable to §24
  s_k(t)    : independent zero-mean Ornstein–Uhlenbeck signals (τ=50 ms, σ=30 pA)
  u_k       : zero-mean, unit-std, orthogonalised spatial patterns over the E cells

D = 0 recovers the §24 DC step; D = 1 is a rank-1 fluctuating input; D = 2 is the rank-2
("2-D") input. Same input is given to every CRS state (ctrl, drive↑, E–E coupling↑,
drive+Δ). This script: rasters (with the driving signals shown) + how the mean
suppression and the input-tracking change from DC → 1-D → 2-D and across mechanisms.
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

spec = importlib.util.spec_from_file_location("gaba24", HERE / "24_gaba_input_study.py")
G24 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G24)

NE, NI, DT = EI.NE, EI.NI, EI.DT
T_MS, TRANS = G24.T_MS, 300.0
T_ON, T_OFF = G24.T_ON, G24.T_OFF
DC = -55.0            # uniform offset (pA), matches §24 mean inhibition
SIGMA_S = 30.0        # OU signal std (pA per input dimension)
TAU_S = 50.0          # OU correlation time (ms)
BINW = 10.0


def gaba_matrix(D, seed):
    """Full E-cell input current during the pulse: NE × n_pulse_steps. Also returns the
    D driving signals S (D × n_pulse_steps), or None when D=0 (pure DC step)."""
    ns = int((T_OFF - T_ON) / DT)
    G = np.full((NE, ns), DC)
    if D == 0:
        return G, None
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((D, NE))
    U -= U.mean(1, keepdims=True)
    for k in range(D):                       # Gram–Schmidt → orthogonal, then unit std
        for j in range(k):
            U[k] -= (U[k] @ U[j]) / (U[j] @ U[j]) * U[j]
        U[k] /= U[k].std()
    a = np.exp(-DT / TAU_S); nz = SIGMA_S * np.sqrt(1 - a * a)
    S = np.zeros((D, ns)); s = rng.standard_normal(D) * SIGMA_S
    for t in range(ns):
        s = a * s + nz * rng.standard_normal(D); S[:, t] = s
    G += U.T @ S
    return G, S


def simulate_dyn(p, G=None, seed=0, rec_E=90, rec_I=25):
    """Coupled E-I Izhikevich sim with a (possibly time-varying) E-cell input G during
    [T_ON,T_OFF]. Records subset spike times (rasters), a full NE×time binned E matrix
    (structure), and the 1 ms E population rate."""
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt, is_E_pre, tgt_is_E = EI.build_conn(seed)
    ew = EI.edge_weights(p, tgt_is_E, is_E_pre)
    vt = np.clip(p["vt0"] + p["Delta_vt"] * rng.standard_normal(N), p["vr"] + 5, p["vpeak"] - 8)
    v = p["vr"] + 5 * rng.random(N)
    u = np.zeros(N); sE = np.zeros(N); sI = np.zeros(N)
    C, k, vr, vpeak, cre, a, d = (p["C"], p["k"], p["vr"], p["vpeak"], p["creset"], p["a"], p["d"])
    Iext = p["Iext"].astype(float); IextE = Iext[:NE].copy()
    decE, decI = np.exp(-DT / p["tauE"]), np.exp(-DT / p["tauI"])
    sig, sq = p.get("sigma_ext", 0.0), np.sqrt(DT)
    nsteps = int(T_MS / DT); on0 = int(T_ON / DT)
    nbins = int(T_MS / BINW); binnedE = np.zeros((NE, nbins))
    popE = np.zeros(int(T_MS))
    rec = np.r_[np.arange(rec_E), NE + np.arange(rec_I)]
    recset = np.zeros(N, bool); recset[rec] = True
    cur = Iext.copy(); spikes = []; runaway = False
    for step in range(nsteps):
        on = T_ON <= step * DT < T_OFF
        if on and G is not None:
            cur[:NE] = IextE + G[:, step - on0]
        elif step == int(T_OFF / DT):
            cur[:NE] = IextE
        v += DT / C * (k * (v - vr) * (v - vt) - u + (sE - sI) + cur)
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
            tnow = step * DT
            for n in idx[recset[idx]]:
                spikes.append((int(n), tnow))
            if tnow > 1000 and spe.size > NE * 0.7:
                runaway = True
        sE *= decE; sI *= decI
    return dict(spikes=spikes, binnedE=binnedE, popE=popE, runaway=runaway)


def rate_win(popE, t0, t1):
    return popE[int(t0):int(t1)].sum() / NE / ((t1 - t0) / 1000.0)


def tracking_r2(popE, S):
    """Fraction of during-pulse population-rate variance explained by the input signals
    (same-bin linear regression of r(t) on [1, s_1(t), ... s_D(t)] at BINW resolution)."""
    if S is None:
        return np.nan
    ns = S.shape[1]
    edges = np.arange(0, ns, int(BINW / DT))
    Sb = np.column_stack([np.add.reduceat(S[k], edges) / np.diff(np.r_[edges, ns]) for k in range(S.shape[0])])
    r = popE[int(T_ON):int(T_OFF)]
    rb = np.add.reduceat(r, np.arange(0, len(r), int(BINW)))
    n = min(len(rb), len(Sb)); rb, Sb = rb[:n], Sb[:n]
    X = np.column_stack([np.ones(n), Sb - Sb.mean(0)])
    beta, *_ = np.linalg.lstsq(X, rb, rcond=None)
    ss_res = ((rb - X @ beta) ** 2).sum(); ss_tot = ((rb - rb.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    R = t[t.condition == "CRS"].rate_hz.mean()
    ctrl = G24.ctrl_baseline()
    states, colors, _ = G24.build_crs_states(ctrl, R)

    # (A) rasters under the 2-D time-evolving input (one representative seed)
    G2, S2 = gaba_matrix(D=2, seed=0)
    recs = {name: simulate_dyn(p, G=G2, seed=0) for name, p in states.items()}

    tsig = np.linspace(T_ON, T_OFF, S2.shape[1])
    REC_E = 90
    fig, axes = plt.subplots(5, 1, figsize=(16, 15), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.6, 1, 1, 1, 1]))
    axes[0].axvspan(T_ON, T_OFF, color="#d62728", alpha=0.10)
    axes[0].plot(tsig, S2[0], color="#d62728", lw=1.5, label="s$_1$(t)")
    axes[0].plot(tsig, S2[1], color="#7a1f1f", lw=1.5, label="s$_2$(t)")
    axes[0].set_ylabel("GABA input\nsignals (pA)", rotation=0, ha="right", va="center", labelpad=12)
    axes[0].legend(frameon=False, fontsize=13, ncol=2, loc="upper right")
    for ax, (name, rc) in zip(axes[1:], recs.items()):
        ax.axvspan(T_ON, T_OFF, color="#d62728", alpha=0.10)
        sp = np.array(rc["spikes"]) if rc["spikes"] else np.empty((0, 2))
        if len(sp):
            e = sp[sp[:, 0] < NE]; i = sp[sp[:, 0] >= NE]
            ax.plot(e[:, 1], e[:, 0], "|", color="k", ms=6, mew=0.9)
            ax.plot(i[:, 1], REC_E + (i[:, 0] - NE), "|", color="#888", ms=6, mew=0.9)
        ax.axhline(REC_E - 0.5, color="0.7", lw=0.8)
        ax.set_ylabel(name, color=colors[name], fontweight="bold",
                      rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim(-1, REC_E + 26)
    axes[-1].set_xlabel("time (ms)")
    axes[0].set_title("Rank-2 time-evolving GABAergic input (shaded) — the same 2-D signal is "
                      "given to every state\n(black = E/Vglut2, grey = I)",
                      fontsize=17, fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "26_gaba_dynamic_rasters")
    plt.close(fig)

    # (B) how mean suppression and input-tracking change from DC → 1-D → 2-D
    SEEDS = range(5)
    rows = []
    for D in (0, 1, 2):
        for name, p in states.items():
            supp, r2 = [], []
            for s in SEEDS:
                G, S = gaba_matrix(D, seed=s)
                rc = simulate_dyn(p, G=G, seed=s)
                pre = rate_win(rc["popE"], 500, T_ON)
                dur = rate_win(rc["popE"], T_ON + 100, T_OFF)
                supp.append(1 - dur / pre if pre else np.nan)
                r2.append(tracking_r2(rc["popE"], S))
            r2m = np.nan if D == 0 else np.nanmean(r2)               # DC input has no signal
            r2s = np.nan if D == 0 else np.nanstd(r2, ddof=1) / np.sqrt(len(SEEDS))
            rows.append(dict(D=D, state=name, suppression=np.nanmean(supp),
                             supp_se=np.nanstd(supp, ddof=1) / np.sqrt(len(SEEDS)),
                             r2=r2m, r2_se=r2s))
    Db = pd.DataFrame(rows)
    print(Db.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (M.RESDIR / "26_gaba_dynamic_input.txt").write_text(Db.to_string(index=False) + "\n")

    names = list(states); xs = np.arange(len(names)); w = 0.26
    fig, (axS, axR) = plt.subplots(1, 2, figsize=(20, 7))
    for j, (D, lab, hatch) in enumerate([(0, "DC", ""), (1, "1-D", "//"), (2, "2-D", "xx")]):
        sub = Db[Db.D == D].set_index("state").loc[names]
        axS.bar(xs + (j - 1) * w, sub.suppression, w, yerr=sub.supp_se, capsize=3,
                color=[colors[n] for n in names], edgecolor="k", hatch=hatch,
                label=lab, error_kw=dict(lw=1.3))
    axS.set_xticks(xs); axS.set_xticklabels([n.replace("CRS: ", "") for n in names], fontsize=13)
    axS.set_ylabel("mean\nsuppression", rotation=0, ha="right", va="center", labelpad=12)
    axS.legend(frameon=False, title="input", fontsize=13)
    axS.set_title("Mean suppression: DC vs time-evolving", fontweight="bold")

    for j, (D, lab, hatch) in enumerate([(1, "1-D", "//"), (2, "2-D", "xx")]):
        sub = Db[Db.D == D].set_index("state").loc[names]
        axR.bar(xs + (j - 0.5) * w, sub.r2, w, yerr=sub.r2_se, capsize=3,
                color=[colors[n] for n in names], edgecolor="k", hatch=hatch,
                label=lab, error_kw=dict(lw=1.3))
    axR.set_xticks(xs); axR.set_xticklabels([n.replace("CRS: ", "") for n in names], fontsize=13)
    axR.set_ylabel("input tracking\n(R² of pop. rate)", rotation=0, ha="right", va="center", labelpad=12)
    axR.legend(frameon=False, title="input", fontsize=13)
    axR.set_title("How strongly the output tracks the input", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "26_gaba_dynamic_response")
    plt.close(fig)


if __name__ == "__main__":
    main()
