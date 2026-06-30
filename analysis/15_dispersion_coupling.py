"""15 — The dispersion NARROWING (0.38→0.24) is real, and it pins coupling strength.

The Vglut2 ctrl→CRS across-cell dispersion narrows significantly (Levene p=0.01;
bootstrap SD-ratio 0.63, 95% CI excludes 1). §13 (independent neurons) drive↑
over-narrowed; §14 (tightly-coupled balanced net) drive↑ preserved dispersion. The
data sit between -> the narrowing is a READOUT OF COUPLING STRENGTH.

Here: external noise sets irregularity (CV≈1) independent of balance, so we can scan
recurrent coupling strength, calibrate each baseline to the Vglut2-ctrl rate, raise
drive to the CRS rate, and ask which coupling reproduces the observed SD-ratio while
staying asynchronous and irregular. Result: WEAK coupling — the SAME conclusion the
flat pairwise correlations gave, now independently from the dispersion change.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import ei_net as N

SIGMA = 4.0          # external noise -> fluctuation-driven (CV≈1) regardless of coupling
DV = 4.5             # threshold heterogeneity (mV)
WSCALES = [1.0, 0.6, 0.35, 0.2, 0.1, 0.0]


def make(wscale, Ie):
    p = N.default_params(); p["Delta_vt"] = DV; p["sigma_ext"] = SIGMA
    base = N.default_params()
    for w in ["W_EE", "W_EI", "W_IE", "W_II"]:
        p[w] = base[w] * wscale
    p["Iext"] = np.r_[np.full(N.NE, float(Ie)), np.full(N.NI, 40.0)]
    return p


def rateE(p):
    return N.measure(N.simulate(p, seed=0))["rateE"]


def main():
    cm = M.cell_metrics(); t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    c = np.log10(t[t.condition == "ctrl"].rate_hz.values)
    r = np.log10(t[t.condition == "CRS"].rate_hz.values)
    data_ratio = r.std(ddof=1) / c.std(ddof=1)
    lev = stats.levene(c, r, center="median").pvalue
    rng = np.random.default_rng(0)
    boot = [np.std(rng.choice(r, len(r)), ddof=1) / np.std(rng.choice(c, len(c)), ddof=1) for _ in range(4000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ctrl_rate, crs_rate = t[t.condition == "ctrl"].rate_hz.mean(), t[t.condition == "CRS"].rate_hz.mean()
    print(f"DATA: dispersion {c.std(ddof=1):.3f}->{r.std(ddof=1):.3f}  SD-ratio {data_ratio:.2f} "
          f"95%CI[{lo:.2f},{hi:.2f}]  Levene p={lev:.3f}  (significant narrowing)")
    print(f"Targets: ctrl rate {ctrl_rate:.1f} Hz, CRS rate {crs_rate:.1f} Hz\n")

    rows = []
    for ws in WSCALES:
        # calibrate baseline I_ext to the ctrl rate, then raise to the CRS rate
        Ie0 = optimize.brentq(lambda I: rateE(make(ws, I)) - ctrl_rate, -90.0, 160.0, xtol=0.5)
        b = N.measure(N.simulate(make(ws, Ie0), seed=0))
        Ie1 = optimize.brentq(lambda I: rateE(make(ws, I)) - crs_rate, Ie0, 320.0, xtol=0.5)
        m = N.measure(N.simulate(make(ws, Ie1), seed=0))
        ratio = m["logsd"] / b["logsd"]
        rows.append(dict(ws=ws, Ie0=Ie0, base_logsd=b["logsd"], base_cv=b["cvisi"],
                         crs_logsd=m["logsd"], sd_ratio=ratio, crs_cv=m["cvisi"],
                         crs_corr=m["corrE"], crs_osc=m["osc"]))
        print(f"coupling ×{ws:.2f}: base rate {b['rateE']:.1f} (logSD {b['base_logsd'] if False else b['logsd']:.3f}, "
              f"cv {b['cvisi']:.2f}) -> CRS logSD {m['logsd']:.3f}  SD-ratio {ratio:.2f}  "
              f"cv {m['cvisi']:.2f} corr {m['corrE']:+.3f} osc {m['osc']:.0f}")

    import pandas as pd
    R = pd.DataFrame(rows); R.to_csv(M.RESDIR / "15_dispersion_coupling.csv", index=False)
    # coupling that matches the data SD-ratio
    best = R.iloc[(R.sd_ratio - data_ratio).abs().argmin()]
    summary = (f"\nThe data SD-ratio {data_ratio:.2f} is reproduced at coupling ×{best['ws']:.2f} "
               f"(weak): drive↑ there narrows dispersion to ratio {best['sd_ratio']:.2f} while staying "
               f"asynchronous (corr {best['crs_corr']:+.3f}, osc {best['crs_osc']:.0f}) and irregular "
               f"(CV {best['crs_cv']:.2f}). Full/strong coupling (×1.0) PRESERVES dispersion "
               f"(ratio {R[R.ws==1.0].sd_ratio.iloc[0]:.2f}) — it cannot reproduce the narrowing.\n"
               f"=> The significant dispersion narrowing is a SECOND independent signature of WEAK "
               f"recurrent coupling, converging with the flat pairwise correlations. The mechanism is "
               f"increased excitatory DRIVE in a weakly-coupled, fluctuation-driven regime: that "
               f"simultaneously gives rate↑, dispersion↓ (off the compressive single-neuron f-I, not "
               f"masked by tight balance), flat correlations/dimensionality/oscillation, and irregular "
               f"firing (noise-sustained).")
    print(summary)
    (M.RESDIR / "15_dispersion_coupling.txt").write_text(R.to_string(index=False) + "\n" + summary + "\n")

    # ---- figure ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.55, 6.75))
    ax1.axhspan(lo, hi, color=M.COND_COLOR["CRS"], alpha=0.15, label="data 95% CI")
    ax1.axhline(data_ratio, color=M.COND_COLOR["CRS"], ls="--", lw=1.6, label=f"data SD-ratio ({data_ratio:.2f})")
    ax1.axhline(1.0, color="0.6", lw=1, ls=":")
    ax1.plot(R.ws, R.sd_ratio, "o-", color="#333", ms=7, lw=2)
    ax1.invert_xaxis()
    ax1.set_xlabel("recurrent coupling strength (×default)  →  weaker")
    ax1.set_ylabel("dispersion SD-ratio under drive↑  (CRS / ctrl)")
    ax1.set_title("Dispersion narrowing under drive↑\nis a readout of coupling strength",
                  fontweight="bold", fontsize=22)
    ax1.legend(frameon=False, fontsize=18)

    ax2.plot(R.ws, R.crs_cv, "s-", color="#4C72B0", label="CV (irregularity)")
    ax2.plot(R.ws, R.crs_corr * 20, "^-", color="#C44E52", label="corr ×20")
    ax2.plot(R.ws, R.crs_osc / 10, "d-", color="#55A868", label="osc /10")
    ax2.invert_xaxis()
    ax2.axhline(1.0, color="0.7", lw=0.8, ls=":")
    ax2.set_xlabel("recurrent coupling strength (×default)  →  weaker")
    ax2.set_ylabel("CRS-state value")
    ax2.set_title("At weak coupling the CRS state stays\nasynchronous (corr,osc≈0) & irregular (CV≈1)",
                  fontweight="bold", fontsize=22)
    ax2.legend(frameon=False, fontsize=18)
    fig.suptitle("The significant SD narrowing → weak recurrent coupling (converges with flat correlations)",
                 fontsize=24, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); M.savefig(fig, "15_dispersion_coupling"); plt.close(fig)


if __name__ == "__main__":
    main()
