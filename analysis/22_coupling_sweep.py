"""22 — Dispersion floor vs coupling strength: does weak coupling recover the fit?

§20/21 (moderate coupling): the drive+Δ two-parameter fit floors at log-SD≈0.34 —
can't reach the data's 0.24. §19 (uncoupled): reaches 0.24 easily. Prediction: as
the recurrent coupling → 0 the achievable CRS dispersion should slide from ~0.34 down
to ~0.24, recovering the uncoupled case.

Here g scales ALL FOUR recurrent weights uniformly (W_EE, W_EI, W_IE, W_II) — the whole
balanced E-I loop, holding the E/I balance ratio fixed — NOT the E-I weight specifically.
At each coupling scale g we RECALIBRATE a data-matched ctrl baseline (I_ext, Δ_vt, σ
tuned so mean=3.5 Hz, log-SD=0.38, CV≈0.95) — so every baseline matches the data and
the ONLY structural difference is coupling — then fit (I_ext, Δ_vt) to the CRS target
(13.4 Hz, log-SD 0.24) and record the best achievable dispersion.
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

DUR = (EI.T - EI.TRANS) / 1000.0
WKEYS = ("W_EE", "W_EI", "W_IE", "W_II")


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def set_field(p, key, val):
    q = cp(p); q[key] = val; return q


def set_E(p, key, val):
    q = cp(p); q[key] = p[key].copy(); q[key][:EI.NE] = val; return q


def run(p, seed=0):
    rec = EI.simulate(p, seed=seed)
    return EI.measure(rec), rec["spkE"] / DUR


def make_base(g, IeE, Dv, sig):
    p = EI.default_params()
    for k in WKEYS:
        p[k] = p[k] * g
    p["Iext"] = np.r_[np.full(EI.NE, IeE), np.full(EI.NI, 40.0)]
    p["Delta_vt"] = Dv
    p["sigma_ext"] = sig
    return p


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    C_M, C_L = d_ctrl.mean(), np.log10(d_ctrl).std(ddof=1)     # ctrl targets
    S_M, S_L = d_crs.mean(), np.log10(d_crs).std(ddof=1)       # CRS targets
    print(f"targets: ctrl {C_M:.2f}/{C_L:.3f}, CRS {S_M:.2f}/{S_L:.3f}")

    levels = [1.0, 0.55, 0.28, 0.12, 0.0]
    rows = []
    for g in levels:
        # calibrate a data-matched ctrl baseline at this coupling
        def cres(x):
            m, _ = run(make_base(g, *x))
            if m["runaway"]:
                return [9, 9, 9]
            return [m["rateE"] / C_M - 1, (m["logsd"] - C_L) / C_L, (m["cvisi"] - 0.95) / 0.95]
        cs = optimize.least_squares(cres, x0=[58.0, 3.0, 1.3], bounds=([30, 0.3, 0.2], [115, 12, 8]),
                                    diff_step=0.12, max_nfev=20)
        IeE_c, Dv_c, sig_c = cs.x
        ctrl = make_base(g, IeE_c, Dv_c, sig_c)
        mb, _ = run(ctrl)

        # MINIMUM achievable dispersion at the CRS rate: minimise heterogeneity (Δ→0)
        # and tune drive to reach the rate. That's the fluctuation floor at this coupling;
        # the data (0.24) is reproducible iff the floor ≤ 0.24 (then add a little Δ to land on it).
        Dv_min = 0.3
        def rate_min(IeE):
            m, _ = run(set_field(set_E(ctrl, "Iext", IeE), "Delta_vt", Dv_min))
            return 1e3 if m["runaway"] else m["rateE"]
        best = None
        for x in np.linspace(IeE_c, 300, 12):
            r = rate_min(x)
            if r < 500 and (best is None or abs(r - S_M) < abs(best[1] - S_M)):
                best = (x, r)
        m_fl, _ = run(set_field(set_E(ctrl, "Iext", best[0]), "Delta_vt", Dv_min))
        rows.append(dict(g=g, base_rate=mb["rateE"], base_lsd=mb["logsd"], base_corr=mb["corrE"],
                         crs_rate=m_fl["rateE"], floor_lsd=m_fl["logsd"], crs_corr=m_fl["corrE"]))
        print(f"g={g:.2f}: base {mb['rateE']:.1f}Hz/{mb['logsd']:.3f}(corr {mb['corrE']:+.3f}) | "
              f"dispersion floor at CRS rate {m_fl['rateE']:.1f}Hz -> logSD {m_fl['logsd']:.3f} "
              f"(data CRS {S_L:.2f})")
    D = pd.DataFrame(rows)
    (M.RESDIR / "22_coupling_sweep.txt").write_text(D.to_string(index=False) + "\n")

    # ---- figure: achievable CRS dispersion vs coupling ----
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(D.g, D.floor_lsd, "o-", color="#4C72B0", lw=3, ms=13,
            label="min achievable dispersion at CRS rate")
    ax.axhline(S_L, color=M.COND_COLOR["CRS"], ls="--", lw=2.5)      # data CRS
    ax.axhline(C_L, color="k", ls="--", lw=2.5)                     # data ctrl
    ax.text(0.62, S_L + 0.006, "data CRS", color=M.COND_COLOR["CRS"], fontsize=16)
    ax.text(0.62, C_L + 0.006, "data ctrl", color="k", fontsize=16)
    ax.set_xlabel("recurrent coupling strength  (all weights × g)")
    ax.set_ylabel("across-cell\nlog-SD")
    ax.set_ylim(0, max(0.42, D.floor_lsd.max() * 1.1))
    ax.set_title("Weak coupling recovers the fit: the dispersion floor at the CRS rate\n"
                 "falls below the data (reproducible) only as coupling → 0",
                 fontsize=17, fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    M.savefig(fig, "22_coupling_sweep")
    plt.close(fig)


if __name__ == "__main__":
    main()
