"""24 — How do ctrl vs CRS networks respond to extrinsic GABAergic input, and does the
        response depend on HOW the CRS rate increase was implemented?

The data can't separate CRS-via-drive from CRS-via-coupling from CRS-via-disinhibition
(all just raise the Vglut2 rate). But those live in different dynamical regimes, so an
extrinsic inhibitory (GABAergic) perturbation should probe them differently:
  - drive↑        : feed-forward, stable, far from any instability -> ~linear suppression
  - E-E coupling↑ : recurrent, near the synchronisation/runaway edge -> high-gain,
                    the recurrent loop fights back / can switch a bistable up-state
  - disinhibition : inhibition removed -> GABA directly replaces it -> very sensitive

Substrate: coupled E-I Izhikevich network (src/ei_net.py), weakly-coupled ctrl baseline
(the regime the data pin, §22). GABAergic input = a negative (hyperpolarising) current
step delivered to the E population during a window. We give the SAME input to every
state and compare the response (rasters, population PSTH, and a dose-response gain).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import ei_net as EI

NE, NI, DT = EI.NE, EI.NI, EI.DT
T_MS, TRANS = 2000.0, 300.0
G_BASE = 0.4          # weak-coupling ctrl baseline (§22/§23 regime)
T_ON, T_OFF = 800.0, 1400.0   # GABA pulse window (ms)


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def set_E(p, key, val):
    q = cp(p); q[key] = p[key].copy(); q[key][:NE] = val; return q


def set_field(p, key, val):
    q = cp(p); q[key] = val; return q


def ctrl_baseline():
    p = EI.default_params()
    for k in ("W_EE", "W_EI", "W_IE", "W_II"):
        p[k] = p[k] * G_BASE
    p["Iext"] = np.r_[np.full(NE, 30.0), np.full(NI, 40.0)]   # from §23 g=0.4 calibration
    p["Delta_vt"] = 7.65
    p["sigma_ext"] = 2.74
    return p


def simulate(p, gaba=0.0, seed=0, rec_E=90, rec_I=25):
    """Coupled E-I Izhikevich sim with a GABAergic current step to E during [T_ON,T_OFF].
    Returns spike (neuron,time) list for a recorded subset + E population rate (1 ms)."""
    rng = np.random.default_rng(seed)
    N = NE + NI
    tgt, is_E_pre, tgt_is_E = EI.build_conn(seed)
    ew = EI.edge_weights(p, tgt_is_E, is_E_pre)
    vt = np.clip(p["vt0"] + p["Delta_vt"] * rng.standard_normal(N), p["vr"] + 5, p["vpeak"] - 8)
    v = p["vr"] + 5 * rng.random(N)
    u = np.zeros(N); sE = np.zeros(N); sI = np.zeros(N)
    C, k, vr, vpeak, cre, a, d = (p["C"], p["k"], p["vr"], p["vpeak"], p["creset"], p["a"], p["d"])
    Iext = p["Iext"].astype(float)
    gaba_vec = np.zeros(N); gaba_vec[:NE] = gaba          # inhibitory (negative) to E
    decE, decI = np.exp(-DT / p["tauE"]), np.exp(-DT / p["tauI"])
    sig, sq = p.get("sigma_ext", 0.0), np.sqrt(DT)
    nsteps = int(T_MS / DT)
    popE = np.zeros(int(T_MS))
    rec = np.r_[np.arange(rec_E), NE + np.arange(rec_I)]
    recset = np.zeros(N, bool); recset[rec] = True
    spikes = []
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
            if spi.size:
                np.add.at(sI, tgt[spi].ravel(), ew[spi].ravel())
            tnow = step * DT
            popE[min(int(tnow), len(popE) - 1)] += spe.size
            for n in idx[recset[idx]]:
                spikes.append((int(n), tnow))
            if tnow > 1000 and spe.size > NE * 0.7:
                runaway = True
        sE *= decE; sI *= decI
    return dict(spikes=spikes, popE=popE, runaway=runaway)


def rateE_window(popE, t0, t1):
    return popE[int(t0):int(t1)].sum() / NE / ((t1 - t0) / 1000.0)


def tune_rate(build, grid, target):
    best = None
    for x in grid:
        r = simulate(build(x), gaba=0.0, seed=0)
        m = rateE_window(r["popE"], TRANS, T_ON) if not r["runaway"] else 1e3
        if m < 500 and (best is None or abs(m - target) < abs(best[1] - target)):
            best = (float(x), m)
    return best


def build_crs_states(ctrl, R, disp_target=0.2407):
    """The CRS hypotheses on the weak-coupling ctrl baseline, each raising the Vglut2 rate
    toward R by a different mechanism:
      - drive↑            : more feed-forward excitatory current to E
      - E–E coupling↑     : stronger recurrent E→E weight
      - drive + Δ (joint) : the data-consistent fit — matches BOTH the rate and the
                            dispersion narrowing (log-SD≈0.24, §19/§23), and touches only
                            E (drive + threshold heterogeneity), leaving inhibition intact.

    Disinhibition is intentionally NOT used: Vgat firing is unchanged in CRS, so a
    reduction of inhibitory weights is not supported by the data.
    """
    W0 = ctrl["W_EE"]
    ie_dr, _ = tune_rate(lambda x: set_E(ctrl, "Iext", x), np.linspace(30, 170, 9), R)
    we_sc, _ = tune_rate(lambda s: set_field(ctrl, "W_EE", W0 * s), np.linspace(1.2, 4.2, 12), R)
    # joint drive+heterogeneity: fit (I_ext→E, Δ_vt) to match rate R AND dispersion target,
    # using the full-network resting dispersion from ei_net.measure().
    Ie0, Dv0 = float(ctrl["Iext"][0]), ctrl["Delta_vt"]

    def res(x):
        m = EI.measure(EI.simulate(set_field(set_E(ctrl, "Iext", x[0]), "Delta_vt", x[1]), seed=0))
        return [9, 9] if m["runaway"] else [m["rateE"] / R - 1, (m["logsd"] - disp_target) / disp_target]
    fit = optimize.least_squares(res, x0=[ie_dr, Dv0], bounds=([Ie0, 0.2], [220, 40]),
                                 diff_step=0.1, max_nfev=20).x
    states = {
        "ctrl": ctrl,
        "CRS: drive↑": set_E(ctrl, "Iext", ie_dr),
        "CRS: E–E coupling↑": set_field(ctrl, "W_EE", W0 * we_sc),
        "CRS: drive+Δ": set_field(set_E(ctrl, "Iext", fit[0]), "Delta_vt", fit[1]),
    }
    colors = {"ctrl": "#4C72B0", "CRS: drive↑": "#DD8452",
              "CRS: E–E coupling↑": "#CCB974", "CRS: drive+Δ": "#55A868"}
    return states, colors, dict(ie_dr=ie_dr, we_sc=we_sc, fit=fit)


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    R = t[t.condition == "CRS"].rate_hz.mean()
    ctrl = ctrl_baseline()
    r0 = simulate(ctrl, gaba=0.0, seed=0)
    print(f"ctrl E rate {rateE_window(r0['popE'], TRANS, T_ON):.2f} Hz; CRS target {R:.1f} Hz")

    # ---- CRS variants (data-consistent set; no disinhibition) ----
    states, colors, info = build_crs_states(ctrl, R)
    print(f"variants: drive ×I_ext→{info['ie_dr']:.0f}pA, coupling ×{info['we_sc']:.2f} W_EE, "
          f"drive+Δ I_ext→{info['fit'][0]:.0f}pA Δ={info['fit'][1]:.2f} (ctrl Δ={ctrl['Delta_vt']:.2f})")

    GABA = -55.0   # pulse amplitude (pA) to E

    # ---- run each state with the GABA pulse; rasters + PSTH ----
    recs = {name: simulate(p, gaba=GABA, seed=0) for name, p in states.items()}

    # metrics: pre / during / post rates + fractional suppression
    rows = []
    for name, rc in recs.items():
        pre = rateE_window(rc["popE"], 500, T_ON)
        dur = rateE_window(rc["popE"], T_ON + 100, T_OFF)   # skip onset transient
        post = rateE_window(rc["popE"], T_OFF + 100, T_MS)
        rows.append(dict(state=name, pre=pre, during=dur, post=post,
                         suppression=1 - dur / pre if pre else np.nan,
                         rebound=post / pre if pre else np.nan))
    D = pd.DataFrame(rows)
    print("\n" + D.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- dose-response: E rate during pulse vs GABA amplitude ----
    doses = np.array([0, -20, -40, -60, -80, -110])
    dose_rows = []
    for name, p in states.items():
        for gaba in doses:
            rc = simulate(p, gaba=float(gaba), seed=0)
            dose_rows.append(dict(state=name, gaba=gaba,
                                  during=rateE_window(rc["popE"], T_ON + 100, T_OFF)))
    DR = pd.DataFrame(dose_rows)
    (M.RESDIR / "24_gaba_input_study.txt").write_text(
        D.to_string(index=False) + "\n\n" + DR.to_string(index=False) + "\n")

    # ================= figures =================
    # (1) rasters: 4 states, E (black) + I (grey), GABA window shaded.
    # Recorded neurons remapped to contiguous rows (E 0..89, I 90..114).
    REC_E = 90
    fig, axes = plt.subplots(4, 1, figsize=(16, 13), sharex=True)
    for ax, (name, rc) in zip(axes, recs.items()):
        ax.axvspan(T_ON, T_OFF, color="#d62728", alpha=0.12)
        sp = np.array(rc["spikes"]) if rc["spikes"] else np.empty((0, 2))
        if len(sp):
            e = sp[sp[:, 0] < NE]
            i = sp[sp[:, 0] >= NE]
            ax.plot(e[:, 1], e[:, 0], "|", color="k", ms=6, mew=0.9)
            ax.plot(i[:, 1], REC_E + (i[:, 0] - NE), "|", color="#888", ms=6, mew=0.9)
        ax.axhline(REC_E - 0.5, color="0.7", lw=0.8)
        ax.set_ylabel(name, color=colors[name], fontweight="bold",
                      rotation=0, ha="right", va="center", labelpad=12)
        ax.set_ylim(-1, REC_E + 26)
    axes[-1].set_xlabel("time (ms)")
    axes[0].set_title(f"Extrinsic GABAergic input ({GABA:.0f} pA to E, shaded) — ctrl vs CRS states\n"
                      "(black = E/Vglut2, grey = I; the SAME input is given to every state)",
                      fontsize=18, fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "24_gaba_rasters")
    plt.close(fig)

    # (2) PSTH + (3) dose-response
    fig, (axP, axD) = plt.subplots(1, 2, figsize=(20, 7))
    tb = np.arange(0, T_MS, 10)
    for name, rc in recs.items():
        r = np.add.reduceat(rc["popE"], tb.astype(int)) / NE / (10 / 1000.0)
        axP.plot(tb, r, color=colors[name], lw=2.5, label=name)
    axP.axvspan(T_ON, T_OFF, color="#d62728", alpha=0.10)
    axP.set_xlabel("time (ms)")
    axP.set_ylabel("E population\nrate (Hz)", rotation=0, ha="right", va="center", labelpad=12)
    axP.legend(frameon=False, fontsize=14, loc="upper right")
    axP.set_title("Population response to the GABA pulse", fontweight="bold")

    for name in states:
        sub = DR[DR.state == name]
        axD.plot(-sub.gaba, sub.during, "o-", color=colors[name], lw=2.5, ms=9, label=name)
    axD.set_xlabel("GABAergic input magnitude (−pA to E)")
    axD.set_ylabel("E rate during\npulse (Hz)", rotation=0, ha="right", va="center", labelpad=12)
    axD.legend(frameon=False, fontsize=14)
    axD.set_title("Dose–response (sensitivity to inhibition)", fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "24_gaba_response")
    plt.close(fig)


if __name__ == "__main__":
    main()
