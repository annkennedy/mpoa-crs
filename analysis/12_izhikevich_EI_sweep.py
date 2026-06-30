"""12 — Dynamical signatures of parameter tweaks in a sparse E-I Izhikevich network.

Substrate: sparse random network of Izhikevich neurons (the model used by
Gast–Solla–Kennedy), E (regular-spiking, adapting) + I (fast-spiking). Spike
thresholds v_t are Lorentzian-distributed (GSK heterogeneity). Current-based
exponential synapses. We set an asynchronous-irregular spontaneous baseline, then
apply single-parameter tweaks and measure six dynamical signatures.

Izhikevich neuron (v in mV, currents pA, C pF, time ms):
    C v' = k (v-vr)(v-vt) - u + I_syn + I_ext ;  u' = a (b (v-vr) - u)
    if v>=v_peak:  v<-c ;  u<-u+d ;  spike
Tweaks map directly onto parameters: threshold=v_t, threshold heterogeneity=Δ(v_t),
adaptation time constant=1/a, synaptic time constant=τ_syn, drive=I_ext, coupling=W.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

DT = 0.1          # ms
T = 3000.0        # ms
TRANS = 800.0     # ms discarded
NE, NI = 800, 200
KOUT = 100        # out-degree (p≈0.1)


def default_params():
    return dict(
        # E = regular spiking (adapting); I = fast spiking (no adaptation)
        C=np.r_[np.full(NE, 100.0), np.full(NI, 20.0)],
        k=np.r_[np.full(NE, 0.7), np.full(NI, 1.0)],
        vr=np.r_[np.full(NE, -60.0), np.full(NI, -55.0)],
        vt0=np.r_[np.full(NE, -40.0), np.full(NI, -40.0)],   # mean threshold
        vpeak=np.r_[np.full(NE, 35.0), np.full(NI, 25.0)],
        creset=np.r_[np.full(NE, -50.0), np.full(NI, -45.0)],
        a=np.r_[np.full(NE, 0.03), np.full(NI, 0.2)],         # adaptation rate (1/ms)
        b=np.r_[np.full(NE, 0.0), np.full(NI, 0.0)],
        d=np.r_[np.full(NE, 60.0), np.full(NI, 0.0)],         # spike-triggered adaptation jump
        Delta_vt=1.0,                                         # Lorentzian HWHM of v_t (mV)
        Iext=np.r_[np.full(NE, 110.0), np.full(NI, 42.0)],    # external drive (pA)
        tauE=5.0, tauI=8.0,                                   # synaptic decay (ms)
        # synaptic weights (pA jump per presyn spike): [presyn E/I] x [postsyn E/I]
        W_EE=24.0, W_EI=24.0, W_IE=24.0, W_II=28.0,
    )


def build_conn(seed=0):
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt = rng.integers(0, N, size=(N, KOUT))      # fixed out-degree
    is_E_pre = (np.arange(N) < NE)
    tgt_is_E = tgt < NE
    return tgt, is_E_pre, tgt_is_E


def edge_weights(p, tgt_is_E, is_E_pre):
    """Per-edge weight magnitude routed to exc/inh by presyn type."""
    w = np.where(tgt_is_E,
                 np.where(is_E_pre[:, None], p["W_EE"], p["W_IE"]),
                 np.where(is_E_pre[:, None], p["W_EI"], p["W_II"]))
    return w.astype(float)


def simulate(p, seed=0):
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt, is_E_pre, tgt_is_E = build_conn(seed)
    ew = edge_weights(p, tgt_is_E, is_E_pre)
    e_pre = np.where(is_E_pre)[0]
    i_pre = np.where(~is_E_pre)[0]

    # Lorentzian thresholds (clip tails to keep v_t between rest and peak)
    vt = p["vt0"] + p["Delta_vt"] * np.tan(np.pi * (rng.random(N) - 0.5))
    vt = np.clip(vt, p["vr"] + 5, p["vpeak"] - 5)

    v = p["vr"] + 5 * rng.random(N)
    u = np.zeros(N)
    sE = np.zeros(N); sI = np.zeros(N)            # exc / inh synaptic currents
    C, k, vr, vpeak, cre, a, b, d = (p["C"], p["k"], p["vr"], p["vpeak"],
                                     p["creset"], p["a"], p["b"], p["d"])
    Iext = p["Iext"]
    decE, decI = np.exp(-DT / p["tauE"]), np.exp(-DT / p["tauI"])

    nsteps = int(T / DT); t0 = int(TRANS / DT)
    binw = 25.0; nbins = int((T - TRANS) / binw)        # coarse bins: capture co-modulation
    binnedE = np.zeros((NE, nbins))
    popE = np.zeros(int((T - TRANS) / 1.0))       # 1 ms pop rate (E)
    # online ISI moments for E
    last = np.full(NE, -1.0); cnt = np.zeros(NE); s1 = np.zeros(NE); s2 = np.zeros(NE)
    spkE_tot = np.zeros(NE); spkI_tot = 0

    for step in range(nsteps):
        Isyn = sE - sI
        v += DT / C * (k * (v - vr) * (v - vt) - u + Isyn + Iext)
        u += DT * a * (b * (v - vr) - u)
        v = np.minimum(v, vpeak + 5)              # numerical guard
        spiked = v >= vpeak
        if spiked.any():
            v[spiked] = cre[spiked]
            u[spiked] += d[spiked]
            sp = np.where(spiked)[0]
            spE = sp[sp < NE]; spI = sp[sp >= NE]
            # deliver synapses (event-driven scatter-add)
            if spE.size:
                np.add.at(sE, tgt[spE].ravel(), ew[spE].ravel())
            if spI.size:
                np.add.at(sI, tgt[spI].ravel(), ew[spI].ravel())
            if step >= t0:
                tnow = step * DT
                bidx = int((step - t0) * DT / binw)
                if bidx < nbins:
                    binnedE[spE, bidx] += 1
                pidx = int((step - t0) * DT)
                if pidx < len(popE):
                    popE[pidx] += spE.size
                # ISI moments (E)
                if spE.size:
                    prev = last[spE]
                    has = prev >= 0
                    isi = tnow - prev[has]
                    ee = spE[has]
                    cnt[ee] += 1; s1[ee] += isi; s2[ee] += isi ** 2
                    last[spE] = tnow
                    spkE_tot[spE] += 1
                spkI_tot += spI.size
        sE *= decE; sI *= decI
    return dict(binnedE=binnedE, popE=popE, cnt=cnt, s1=s1, s2=s2,
                spkE=spkE_tot, spkI=spkI_tot, binw=binw)


def measure(rec):
    dur = (T - TRANS) / 1000.0
    rateE = rec["spkE"] / dur
    rate_mE = rateE.mean()
    rate_mI = rec["spkI"] / NI / dur
    # across-neuron rate dispersion (CV) over active E cells
    act = rateE > 0.5
    rate_cv = rateE[act].std() / rateE[act].mean() if act.sum() > 2 else np.nan
    # correlations & dimensionality (E), sampled active cells
    B = rec["binnedE"]
    activ = np.where(B.std(1) > 0)[0]
    rng = np.random.default_rng(1)
    cs, prs = [], []
    for _ in range(150):
        if len(activ) < 5:
            break
        idx = rng.choice(activ, size=min(40, len(activ)), replace=False)
        Cm = np.corrcoef(B[idx])
        e = np.linalg.eigvalsh(Cm); e = e[e > 1e-10]
        prs.append(e.sum() ** 2 / (e ** 2).sum() / len(idx))
        cs.append(Cm[np.triu_indices_from(Cm, 1)].mean())
    corrE = float(np.mean(cs)) if cs else np.nan
    dimE = float(np.mean(prs)) if prs else np.nan
    # burstiness: mean CV(ISI) across E cells with >=5 ISIs
    ok = rec["cnt"] >= 5
    mean = rec["s1"][ok] / rec["cnt"][ok]
    var = rec["s2"][ok] / rec["cnt"][ok] - mean ** 2
    cv_isi = np.nanmean(np.sqrt(np.clip(var, 0, None)) / mean)
    # oscillation: Welch PSD of E pop rate (1 ms)
    x = rec["popE"].astype(float); x = x - x.mean()
    f, Pxx = signal.welch(x, fs=1000.0, nperseg=min(1024, len(x)))
    band = (f >= 2) & (f <= 250)
    osc_idx = Pxx[band].max() / Pxx[band].mean() if band.any() else np.nan
    osc_f = f[band][np.argmax(Pxx[band])] if band.any() else np.nan
    return dict(rateE=rate_mE, rateI=rate_mI, rate_cv=rate_cv, corrE=corrE,
                dimE=dimE, burst=cv_isi, osc=osc_idx, oscf=osc_f)


def tweaks(base):
    def mod(**kw):
        p = {key: (val.copy() if isinstance(val, np.ndarray) else val)
             for key, val in base.items()}
        for key, val in kw.items():
            p[key] = val
        return p
    out = {"baseline": mod()}
    out["EE coupling ↑"] = mod(W_EE=base["W_EE"] * 1.35)
    out["inhibition ↑ (E/I→I)"] = mod(W_IE=base["W_IE"] * 1.4, W_II=base["W_II"] * 1.4)
    out["inhibition ↓ (E/I→I)"] = mod(W_IE=base["W_IE"] * 0.6, W_II=base["W_II"] * 0.6)
    out["threshold ↓"] = mod(vt0=base["vt0"] - 4.0)
    out["external drive ↑"] = mod(Iext=base["Iext"] + np.r_[np.full(NE, 35.0), np.full(NI, 20.0)])
    out["het Δ(v_t) ↑"] = mod(Delta_vt=base["Delta_vt"] * 3.0)
    out["het Δ(v_t) ↓"] = mod(Delta_vt=base["Delta_vt"] * 0.25)
    out["synaptic τ ↑"] = mod(tauE=base["tauE"] * 2.5, tauI=base["tauI"] * 2.5)
    out["synaptic τ ↓"] = mod(tauE=base["tauE"] * 0.4, tauI=base["tauI"] * 0.4)
    out["adaptation τ ↑ (a↓)"] = mod(a=base["a"] * np.r_[np.full(NE, 0.3), np.full(NI, 1.0)])
    out["adaptation τ ↓ (a↑)"] = mod(a=base["a"] * np.r_[np.full(NE, 4.0), np.full(NI, 1.0)])
    return out


# predicted signs (E pop) for [rateE, rate_cv, corrE, dimE, burst, osc]
PRED = {
    "EE coupling ↑":        [+1, +1, +1, -1, +1, +1],
    "inhibition ↑ (E/I→I)": [-1, +1, -1, +1, +1, +1],
    "inhibition ↓ (E/I→I)": [+1, -1, +1, -1, +1, +1],
    "threshold ↓":          [+1, -1, +1, 0, 0, +1],
    "external drive ↑":     [+1, -1, +1, 0, 0, +1],
    "het Δ(v_t) ↑":         [+1, +1, -1, +1, -1, -1],
    "het Δ(v_t) ↓":         [0, -1, +1, -1, +1, +1],
    "synaptic τ ↑":         [-1, 0, +1, -1, +1, +1],
    "synaptic τ ↓":         [+1, 0, -1, +1, -1, -1],
    "adaptation τ ↑ (a↓)":  [-1, 0, +1, -1, +1, +1],
    "adaptation τ ↓ (a↑)":  [+1, 0, -1, +1, -1, -1],
}
SIGS = ["rateE", "rate_cv", "corrE", "dimE", "burst", "osc"]


def main():
    base = default_params()
    conds = tweaks(base)
    res = {}
    for name, p in conds.items():
        res[name] = measure(simulate(p, seed=0))
        r = res[name]
        print(f"{name:24s} rE={r['rateE']:5.1f} rI={r['rateI']:5.1f} "
              f"cv={r['rate_cv']:.2f} corr={r['corrE']:+.3f} dim={r['dimE']:.2f} "
              f"burst={r['burst']:.2f} osc={r['osc']:5.1f}@{r['oscf']:.0f}Hz")

    # ---- table + log2 fold-change heatmap ----------------------------
    b = res["baseline"]
    names = [n for n in conds if n != "baseline"]
    disp = {"rateE": "mean rate (E)", "rate_cv": "rate dispersion",
            "corrE": "corr (E-E)", "dimE": "dimensionality", "burst": "burstiness",
            "osc": "oscillation"}
    FC = np.zeros((len(names), len(SIGS)))
    for i, n in enumerate(names):
        for j, s in enumerate(SIGS):
            v0, v1 = b[s], res[n][s]
            floor = {"corrE": 0.01, "osc": 2.0}.get(s, 1e-6)
            FC[i, j] = np.clip(np.log2((abs(v1) + floor) / (abs(v0) + floor)), -3, 3)
            if s == "corrE":   # signed: corr can flip sign
                FC[i, j] = np.clip((v1 - v0) / 0.05, -3, 3)

    fig, ax = plt.subplots(figsize=(12.15, 9.45))
    im = ax.imshow(FC, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(SIGS))); ax.set_xticklabels([disp[s] for s in SIGS], rotation=30, ha="right")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i, n in enumerate(names):
        for j, s in enumerate(SIGS):
            pred = PRED[n][j]
            mark = "·" if pred == 0 else ("▲" if pred > 0 else "▼")
            ax.text(j, i, mark, ha="center", va="center", fontsize=18, color="0.15")
    fig.colorbar(im, ax=ax, label="log2 fold-change vs baseline  (corr: signed Δ/0.05)")
    ax.set_title("Dynamical signatures of parameter tweaks (Izhikevich E–I net)\n"
                 "colour = observed change · marker = predicted sign (▲up ▼down ·~)",
                 fontweight="bold", fontsize=20)
    fig.tight_layout(); M.savefig(fig, "12_signature_heatmap"); plt.close(fig)

    # ---- agreement of predicted vs observed sign ---------------------
    lines = ["condition                 " + "  ".join(f"{s:>9}" for s in SIGS)]
    agree = tot = 0
    for n in names:
        row = []
        for j, s in enumerate(SIGS):
            obs = res[n][s] - b[s]
            osign = 0 if abs(obs) < {"corrE": 0.01, "osc": 1.0, "rate_cv": 0.03,
                                     "burst": 0.03, "dimE": 0.02}.get(s, 0.3) else np.sign(obs)
            pred = PRED[n][j]
            ok = (pred == 0 and osign == 0) or (pred != 0 and osign == pred)
            if pred != 0:
                tot += 1; agree += int(ok)
            row.append(("✓" if ok else "✗") + f"{res[n][s]:+.2f}".rjust(8))
        lines.append(f"{n:24s} " + " ".join(row))
    lines.append(f"\nPredicted-sign agreement (non-trivial cells): {agree}/{tot}")
    txt = "\n".join(lines)
    print("\n" + txt)
    (M.RESDIR / "12_izhikevich_sweep.txt").write_text(txt + "\n")

    # ---- example dynamics: pop-rate PSD for 4 regimes ----------------
    fig, axes = plt.subplots(1, 2, figsize=(17.55, 6.21))
    for n, col in [("baseline", "k"), ("het Δ(v_t) ↓", "#C44E52"),
                   ("EE coupling ↑", "#DD8452"), ("adaptation τ ↑ (a↓)", "#4C72B0")]:
        rec = simulate(conds[n], seed=0)
        x = rec["popE"].astype(float)
        axes[0].plot(np.arange(300), x[:300] / NE * 1000, color=col, lw=1, alpha=0.8, label=n)
        xx = x - x.mean()
        f, P = signal.welch(xx, fs=1000.0, nperseg=1024)
        axes[1].semilogy(f[(f > 1) & (f < 200)], P[(f > 1) & (f < 200)], color=col, lw=1.6, label=n)
    axes[0].set_xlabel("time (ms)"); axes[0].set_ylabel("E pop rate (Hz)")
    axes[0].set_title("Population activity (first 300 ms)", fontweight="bold")
    axes[1].set_xlabel("frequency (Hz)"); axes[1].set_ylabel("power")
    axes[1].set_title("E population-rate spectrum", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=16)
    fig.tight_layout(); M.savefig(fig, "12_example_dynamics"); plt.close(fig)


if __name__ == "__main__":
    main()
