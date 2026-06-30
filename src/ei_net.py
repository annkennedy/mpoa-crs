"""Sparse balanced E-I Izhikevich network engine (shared by analysis 12 & 14).

E = regular-spiking (adapting), I = fast-spiking. Lorentzian/Gaussian v_t
heterogeneity, current-based exponential synapses. Irregular firing arises from
balanced recurrent fluctuations (no explicit noise term) — so input fluctuations
scale with rate, which is the property the independent-neuron fit (§13) lacked.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

DT = 0.1            # ms
T = 2200.0          # ms
TRANS = 600.0       # ms discarded
NE, NI = 700, 175
KOUT = 90           # out-degree
F0 = 0.14           # relative inclusion floor for dispersion


def default_params():
    return dict(
        C=np.r_[np.full(NE, 100.0), np.full(NI, 20.0)],
        k=np.r_[np.full(NE, 0.7), np.full(NI, 1.0)],
        vr=np.r_[np.full(NE, -60.0), np.full(NI, -55.0)],
        vt0=np.r_[np.full(NE, -40.0), np.full(NI, -40.0)],
        Delta_vt=2.0,                                        # Gaussian HWHM-ish of v_t (mV)
        vpeak=np.r_[np.full(NE, 35.0), np.full(NI, 25.0)],
        creset=np.r_[np.full(NE, -50.0), np.full(NI, -45.0)],
        a=np.r_[np.full(NE, 0.03), np.full(NI, 0.2)],
        d=np.r_[np.full(NE, 15.0), np.full(NI, 0.0)],
        Iext=np.r_[np.full(NE, 78.0), np.full(NI, 40.0)],
        tauE=5.0, tauI=8.0,
        W_EE=20.0, W_EI=22.0, W_IE=26.0, W_II=28.0,
        sigma_ext=0.0,           # per-neuron external voltage noise (mV/sqrt(ms))
    )


def build_conn(seed=0):
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt = rng.integers(0, N, size=(N, KOUT))
    is_E_pre = np.arange(N) < NE
    return tgt, is_E_pre, tgt < NE


def edge_weights(p, tgt_is_E, is_E_pre):
    return np.where(tgt_is_E,
                    np.where(is_E_pre[:, None], p["W_EE"], p["W_IE"]),
                    np.where(is_E_pre[:, None], p["W_EI"], p["W_II"])).astype(float)


def simulate(p, seed=0):
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt, is_E_pre, tgt_is_E = build_conn(seed)
    ew = edge_weights(p, tgt_is_E, is_E_pre)
    vt = p["vt0"] + p["Delta_vt"] * rng.standard_normal(N)
    vt = np.clip(vt, p["vr"] + 5, p["vpeak"] - 8)
    v = p["vr"] + 5 * rng.random(N)
    u = np.zeros(N); sE = np.zeros(N); sI = np.zeros(N)
    C, k, vr, vpeak, cre, a, d = (p["C"], p["k"], p["vr"], p["vpeak"], p["creset"], p["a"], p["d"])
    Iext = p["Iext"]
    decE, decI = np.exp(-DT / p["tauE"]), np.exp(-DT / p["tauI"])
    sig = p.get("sigma_ext", 0.0); sq = np.sqrt(DT)
    nsteps, t0 = int(T / DT), int(TRANS / DT)
    binw = 25.0; nbins = int((T - TRANS) / binw)
    binnedE = np.zeros((NE, nbins))
    popE = np.zeros(int((T - TRANS) / 1.0))
    last = np.full(NE, -1.0); cnt = np.zeros(NE); s1 = np.zeros(NE); s2 = np.zeros(NE)
    spkE = np.zeros(NE); spkI = 0
    runaway = False
    for step in range(nsteps):
        v += DT / C * (k * (v - vr) * (v - vt) - u + (sE - sI) + Iext)
        if sig:
            v += sig * sq * rng.standard_normal(N)
        u += DT * a * (-u)
        v = np.minimum(v, vpeak + 5)
        spiked = v >= vpeak
        if spiked.any():
            v[spiked] = cre[spiked]; u[spiked] += d[spiked]
            sp = np.where(spiked)[0]; spe = sp[sp < NE]; spi = sp[sp >= NE]
            if spe.size:
                np.add.at(sE, tgt[spe].ravel(), ew[spe].ravel())
            if spi.size:
                np.add.at(sI, tgt[spi].ravel(), ew[spi].ravel())
            if step >= t0:
                tnow = step * DT
                b = int((step - t0) * DT / binw)
                if b < nbins:
                    binnedE[spe, b] += 1
                pidx = int((step - t0) * DT)
                if pidx < len(popE):
                    popE[pidx] += spe.size
                if spe.size:
                    prev = last[spe]; has = prev >= 0; ee = spe[has]
                    isi = tnow - prev[has]
                    cnt[ee] += 1; s1[ee] += isi; s2[ee] += isi ** 2
                    last[spe] = tnow; spkE[spe] += 1
                spkI += spi.size
        sE *= decE; sI *= decI
        if step == t0 + 2000 and spkE.sum() / NE > 200:   # early runaway guard
            runaway = True
    return dict(binnedE=binnedE, popE=popE, cnt=cnt, s1=s1, s2=s2,
                spkE=spkE, spkI=spkI, runaway=runaway)


def measure(rec):
    dur = (T - TRANS) / 1000.0
    rateE = rec["spkE"] / dur
    out = dict(rateE=rateE.mean(), rateI=rec["spkI"] / NI / dur)
    # across-cell dispersion as log-SD (matches the data analysis)
    pos = rateE[rateE > 0]
    inc = pos[pos > F0 * pos.mean()] if pos.size else pos
    out["logsd"] = np.log10(inc).std(ddof=1) if inc.size > 2 else np.nan
    # correlations & dimensionality (E), coarse bins
    B = rec["binnedE"]; activ = np.where(B.std(1) > 0)[0]
    rng = np.random.default_rng(1); cs, prs = [], []
    for _ in range(120):
        if len(activ) < 5:
            break
        idx = rng.choice(activ, size=min(40, len(activ)), replace=False)
        Cm = np.corrcoef(B[idx]); e = np.linalg.eigvalsh(Cm); e = e[e > 1e-10]
        prs.append(e.sum() ** 2 / (e ** 2).sum() / len(idx))
        cs.append(Cm[np.triu_indices_from(Cm, 1)].mean())
    out["corrE"] = float(np.mean(cs)) if cs else np.nan
    out["dimE"] = float(np.mean(prs)) if prs else np.nan
    # irregularity: mean CV_ISI across E cells
    ok = rec["cnt"] >= 5
    mean = rec["s1"][ok] / rec["cnt"][ok]; var = rec["s2"][ok] / rec["cnt"][ok] - mean ** 2
    out["cvisi"] = np.nanmean(np.sqrt(np.clip(var, 0, None)) / mean) if ok.any() else np.nan
    # oscillation index of E pop rate
    x = rec["popE"].astype(float); x = x - x.mean()
    f, P = signal.welch(x, fs=1000.0, nperseg=min(1024, len(x)))
    band = (f >= 2) & (f <= 150)
    out["osc"] = P[band].max() / P[band].mean() if band.any() else np.nan
    out["runaway"] = rec["runaway"]
    return out
