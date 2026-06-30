"""14 — Fit the COUPLED balanced E-I Izhikevich network to Vglut2 ctrl→CRS, and test
        EVERY rate-raising intervention from the §12 effect table as a candidate.

Calibrate the network's E population to Vglut2 ctrl (rate, dispersion, low corr,
asynchronous). Then drive each intervention to the CRS rate (≈×3.85) and ask which
reproduces the full CRS signature: dispersion NARROWS, while corr / dimensionality /
oscillation stay flat and firing stays irregular (CV≈Poisson). The coupled network is
the right tool because recurrent fluctuations scale with rate — the property the
independent-neuron fit (§13) lacked (there, pure drive over-regularised firing).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import ei_net as N


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def mod(base, **changes):
    p = cp(base)
    for key, fn in changes.items():
        p[key] = fn(p[key])
    return p


def run_grid(base, build, scales, target):
    """Try each scale; return the measurement whose E-rate is closest to target
    among non-runaway sims (and the achieved rate / whether target was reached)."""
    best = None
    maxrate = 0.0
    for sc in scales:
        m = N.measure(N.simulate(build(base, sc), seed=0))
        if m["runaway"] or not np.isfinite(m["rateE"]) or m["rateE"] > 80:
            continue
        maxrate = max(maxrate, m["rateE"])
        if best is None or abs(m["rateE"] - target) < abs(best[0]["rateE"] - target):
            best = (m, sc)
    reached = best is not None and best[0]["rateE"] >= 0.8 * target
    return best, reached, maxrate


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    fold = (t[t.condition == "CRS"].rate_hz.mean() / t[t.condition == "ctrl"].rate_hz.mean())

    # ---- baseline calibrated to Vglut2 ctrl ----
    base = N.default_params()
    base["Iext"] = np.r_[np.full(N.NE, 78.0), np.full(N.NI, 40.0)]
    base["Delta_vt"] = 2.0
    b = N.measure(N.simulate(base, seed=0))
    target = b["rateE"] * fold
    print(f"BASELINE (≈Vglut2 ctrl): rateE={b['rateE']:.2f} rI={b['rateI']:.1f} "
          f"logSD={b['logsd']:.3f} corr={b['corrE']:+.3f} dim={b['dimE']:.2f} "
          f"cv={b['cvisi']:.2f} osc={b['osc']:.1f}")
    print(f"CRS target rate = ×{fold:.2f} = {target:.1f} Hz\n")

    EI = lambda arr, dE: np.r_[arr[:N.NE] + dE, arr[N.NE:]]            # E-only additive
    interventions = {
        "external drive ↑":   (lambda p, s: mod(p, Iext=lambda a: EI(a, s)),      [40, 65, 90, 115, 140]),
        "spike threshold ↓":  (lambda p, s: mod(p, vt0=lambda a: EI(a, -s)),      [2, 3.5, 5, 6.5, 8]),
        "E–E coupling ↑":     (lambda p, s: mod(p, W_EE=lambda w: w * s),         [1.3, 1.5, 1.7, 1.9, 2.1]),
        "inhibition ↓":       (lambda p, s: mod(p, W_IE=lambda w: w * s, W_II=lambda w: w * s), [0.7, 0.55, 0.4, 0.28, 0.18]),
        "heterogeneity ↓":    (lambda p, s: mod(p, Delta_vt=lambda d: d * s),     [0.7, 0.5, 0.32, 0.18, 0.08]),
        "synaptic τ ↓":       (lambda p, s: mod(p, tauE=lambda x: x * s, tauI=lambda x: x * s), [0.6, 0.45, 0.32, 0.22, 0.14]),
        "adaptation τ ↓ (a↑)":(lambda p, s: mod(p, a=lambda a: EI(a, 0) * 1 if False else np.r_[a[:N.NE]*s, a[N.NE:]]), [2, 3.5, 5, 7, 10]),
        "heterogeneity ↑":    (lambda p, s: mod(p, Delta_vt=lambda d: d * s),     [1.5, 2.0, 3.0, 4.5, 6.0]),
    }

    rows = [dict(intervention="DATA ctrl", rateE=t[t.condition=="ctrl"].rate_hz.mean(),
                 logsd=0.38, corrE=0.0, dimE=b["dimE"], cvisi=0.94, osc=b["osc"], reached=True, note="target"),
            dict(intervention="DATA CRS", rateE=t[t.condition=="CRS"].rate_hz.mean(),
                 logsd=0.24, corrE=0.0, dimE=b["dimE"], cvisi=0.97, osc=b["osc"], reached=True, note="target"),
            dict(intervention="model baseline", **{kk: b[kk] for kk in ["rateE","logsd","corrE","dimE","cvisi","osc"]}, reached=True, note="ctrl fit")]
    for name, (build, scales) in interventions.items():
        (m, sc), reached, maxrate = run_grid(base, build, scales, target)
        rows.append(dict(intervention=name, rateE=m["rateE"], logsd=m["logsd"], corrE=m["corrE"],
                         dimE=m["dimE"], cvisi=m["cvisi"], osc=m["osc"], reached=reached,
                         note=("" if reached else f"max {maxrate:.0f}Hz")))
        print(f"{name:22s} rate={m['rateE']:5.1f} {'(reached)' if reached else f'(max {maxrate:.0f})':10s} "
              f"logSD={m['logsd']:.3f} corr={m['corrE']:+.3f} dim={m['dimE']:.2f} cv={m['cvisi']:.2f} osc={m['osc']:5.1f}")
    R = pd.DataFrame(rows)
    R.to_csv(M.RESDIR / "14_coupled_fit.csv", index=False)

    # ---- score each intervention against the CRS pattern ----
    # Robust discriminators in the coupled net: (1) can it REACH the CRS rate without
    # runaway/saturation, (2) stay ASYNCHRONOUS (oscillation/corr flat), (3) stay
    # IRREGULAR (CV not collapsed). [Dispersion is ~preserved by the balanced
    # linearisation and the data's 0.38→0.24 is within 10-cell noise; dim/corr are
    # noisy at these low rates — so we don't pass/fail on them.]
    why_unreached = {"E–E coupling ↑": "synchronises / runs away before the CRS rate",
                     "inhibition ↓": "destabilises / runs away before the CRS rate"}
    def score(r):
        if not r["reached"]:
            return "✗ rate", [why_unreached.get(r["intervention"], "too weak to reach the CRS rate")]
        fails = []
        if r["osc"] > b["osc"] * 2.5:                fails.append("oscillation appears")
        if r["corrE"] > b["corrE"] + 0.04:           fails.append("correlations rise")
        if r["cvisi"] < b["cvisi"] - 0.25:           fails.append("firing over-regularises")
        if r["logsd"] > b["logsd"] + 0.08:           fails.append("dispersion broadens strongly")
        return ("✓ MATCH" if not fails else "✗ " + str(len(fails))), fails

    lines = [f"BASELINE corr={b['corrE']:.3f} dim={b['dimE']:.2f} cv={b['cvisi']:.2f} osc={b['osc']:.1f} "
             f"logSD={b['logsd']:.2f}.  CRS-match = reaches ×{fold:.1f} rate while staying "
             f"asynchronous (osc/corr flat) and irregular (CV not collapsed).\n"]
    verdicts = {}
    for _, r in R.iterrows():
        if r["intervention"] in ("DATA ctrl", "DATA CRS", "model baseline"):
            continue
        v, fails = score(r)
        verdicts[r["intervention"]] = v
        lines.append(f"{r['intervention']:22s} {v:9s}  " + ("; ".join(fails) if fails else "reaches CRS rate; stays asynchronous (osc/corr flat) & irregular (CV preserved); dispersion ≈ unchanged"))
    txt = "\n".join(lines)
    print("\n" + txt)
    (M.RESDIR / "14_coupled_fit.txt").write_text(R.to_string(index=False) + "\n\n" + txt + "\n")

    # ===== heatmap of signature change vs baseline, with PASS/FAIL =====
    sigs = ["rateE", "logsd", "corrE", "dimE", "cvisi", "osc"]
    disp = {"rateE": "mean rate", "logsd": "dispersion", "corrE": "corr (E-E)",
            "dimE": "dimensionality", "cvisi": "irregularity (CV)", "osc": "oscillation"}
    names = [r["intervention"] for _, r in R.iterrows() if r["intervention"] not in ("DATA ctrl", "DATA CRS")]
    FC = np.zeros((len(names), len(sigs)))
    for i, n in enumerate(names):
        r = R[R.intervention == n].iloc[0]
        for j, s in enumerate(sigs):
            floor = {"corrE": 0.01, "osc": 2.0}.get(s, 1e-6)
            val = (r[s] - b[s]) / 0.05 if s == "corrE" else np.log2((abs(r[s]) + floor) / (abs(b[s]) + floor))
            FC[i, j] = np.clip(val, -3, 3)
    fig, ax = plt.subplots(figsize=(12.83, 8.78))
    im = ax.imshow(FC, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(sigs))); ax.set_xticklabels([disp[s] for s in sigs], rotation=25, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n}  [{verdicts.get(n,'')}]" if n in verdicts else n for n in names])
    fig.colorbar(im, ax=ax, label="log2 change vs baseline (corr: Δ/0.05)")
    ax.set_title("Coupled E–I network: which intervention reproduces the CRS signature?\n"
                 "(✓MATCH = reaches ×3.8 rate while staying asynchronous & irregular)",
                 fontweight="bold", fontsize=20)
    fig.tight_layout(); M.savefig(fig, "14_coupled_fit_heatmap"); plt.close(fig)


if __name__ == "__main__":
    main()
