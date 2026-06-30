"""17 — Bifurcation analysis of the Gast–Solla–Kennedy Izhikevich mean-field
        (`src/meanfield_izh.py`, the analytic sibling of the spiking net `ei_net.py`).

Where does each CRS modulation mode (drive, E–E coupling, I→E inhibition, heterogeneity)
push the population across a dynamical boundary? We trace fixed points and their
stability (eigenvalues of the 7-D Jacobian) to locate the saddle-node (bistable up-state)
bifurcation, then map the regimes in two-parameter planes. The baseline is the
data-inferred WEAK-coupling operating point (sparse network ⇒ effective coupling ≪
all-to-all), calibrated to the Vglut2-ctrl rate.

Key result: from this operating point the only nearby bifurcation is the E–E-coupling
saddle-node. CRS raises the rate via DRIVE, which moves the system orthogonally to that
boundary — so the population stays asynchronous and irregular at every rate, exactly as
the data show. Heterogeneity↓ widens, and disinhibition shifts, the bistable region;
drive and inhibition are otherwise pure rate knobs.

Outputs: 17a_bifurcation_1param, 17b_regime_maps, 17c_compass (pdf+png).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import meanfield_izh as MF

HZ = 1000.0  # r is per ms
REG = ["asynchronous", "bistable", "oscillatory", "runaway"]
RCOL = {"asynchronous": "#cfe8d7", "bistable": "#f6d9a8",
        "oscillatory": "#d6c2e8", "runaway": "#e9b0b0"}
RLINE = {"asynchronous": "#2E8B57", "bistable": "#C8902B",
         "oscillatory": "#7A4FA3", "runaway": "#B23B3B"}
CTRL, CRS = M.COND_COLOR["ctrl"], M.COND_COLOR["CRS"]


# ----------------------------------------------------------------------------- 1-param
def plot_1param(ax, p, key, vals, xlabel, baseline_x, crs_x=None, xscale=1.0):
    """rE vs a knob: regime-shaded background, stable/unstable branches, ctrl & CRS."""
    xs = vals * xscale
    # regime shading
    regs = [MF.classify(dict(p, **{key: v}))["regime"] for v in vals]
    for i in range(len(vals)):
        x0 = xs[i] - (xs[i] - xs[i - 1]) / 2 if i > 0 else xs[i]
        x1 = xs[i] + (xs[i + 1] - xs[i]) / 2 if i < len(vals) - 1 else xs[i]
        ax.axvspan(x0, x1, color=RCOL.get(regs[i], "#eee"), alpha=0.55, lw=0)
    # fixed-point branches
    sx, sy, ux, uy = [], [], [], []
    for v in vals:
        for d in MF.fp_info(dict(p, **{key: v})):
            (sx, sy) if d["stable"] else (ux, uy)
            (sx if d["stable"] else ux).append(v * xscale)
            (sy if d["stable"] else uy).append(d["rE"] * HZ)
    ax.scatter(sx, sy, s=11, color="#1b1b1b", zorder=3)
    ax.scatter(ux, uy, s=11, facecolors="none", edgecolors="#a33", linewidths=0.8, zorder=3)
    ax.axvline(baseline_x * xscale, color=CTRL, lw=1.8, zorder=4)
    ax.text(baseline_x * xscale, ax.get_ylim()[1], " ctrl", color=CTRL, va="top", fontsize=18)
    if crs_x is not None:
        ax.axvline(crs_x * xscale, color=CRS, lw=1.8, ls="--", zorder=4)
        ax.text(crs_x * xscale, ax.get_ylim()[1], " CRS", color=CRS, va="top", fontsize=18)
    ax.set_xlabel(xlabel); ax.set_ylabel("E firing rate (Hz)")
    ax.spines[["top", "right"]].set_visible(False)


# ----------------------------------------------------------------------------- maps
def regime_grid(p, kx, xs, ky, ys):
    G = np.zeros((len(ys), len(xs)), int)
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            G[j, i] = REG.index(MF.classify(dict(p, **{kx: xv, ky: yv}))["regime"])
    return G


def draw_map(ax, G, xs, ys, xlabel, ylabel, title):
    cmap = ListedColormap([RCOL[r] for r in REG])
    norm = BoundaryNorm(np.arange(-0.5, len(REG)), cmap.N)
    ax.pcolormesh(xs, ys, G, cmap=cmap, norm=norm, shading="auto")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=21, fontweight="bold")


def main():
    p = MF.baseline(0.4)
    base = MF.classify(p)
    rE0 = base["rE"]
    t = M.cell_metrics().pipe(lambda d: d[(d.tag == "tagged") & (d.celltype == "vglut2")])
    fold = t[t.condition == "CRS"].rate_hz.mean() / t[t.condition == "ctrl"].rate_hz.mean()
    eta_crs = MF.calibrate(p, "eta_E", rE0 * fold, p["eta_E"], p["eta_E"] + 400)
    gEE0, gEI0, D0 = p["g_EE"], p["g_EI"], p["Delta_E"]
    print(f"baseline regime={base['regime']} rE={rE0*HZ:.2f}Hz eta_E={p['eta_E']:.1f}; "
          f"CRS ×{fold:.2f}={rE0*fold*HZ:.1f}Hz at eta_E={eta_crs:.1f}")

    # ===== 17a: the two informative one-parameter bifurcation diagrams =====
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18.90, 7.56))
    plot_1param(a1, p, "eta_E", np.linspace(p["eta_E"] - 20, p["eta_E"] + 320, 150),
                "drive  η_E  (pA)", p["eta_E"], eta_crs)
    a1.set_title("DRIVE ↑  —  rate slides up smoothly, NO bifurcation\n"
                 "(the inferred CRS axis: ctrl→CRS stays asynchronous)",
                 fontsize=22, fontweight="bold", color=RLINE["asynchronous"])
    plot_1param(a2, p, "g_EE", np.linspace(gEE0, gEE0 * 6, 170),
                "E–E coupling  g_EE  (× ctrl)", gEE0, xscale=1 / gEE0)
    a2.set_title("E–E COUPLING ↑  —  saddle-node bifurcation\n"
                 "into a bistable up-state (open = unstable branch)",
                 fontsize=22, fontweight="bold", color=RLINE["bistable"])
    handles = [Line2D([], [], marker="o", ls="", color="#1b1b1b", label="stable fixed point"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="#a33", label="unstable fixed point"),
               *[plt.Rectangle((0, 0), 1, 1, fc=RCOL[r], alpha=0.6, label=r) for r in ("asynchronous", "bistable")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=19,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("One-parameter bifurcations of the GSK Izhikevich mean-field "
                 "(RS–E / FS–I, matched to the spiking network)",
                 fontsize=25, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94)); M.savefig(fig, "17a_bifurcation_1param"); plt.close(fig)

    # ===== 17b: two-parameter regime maps (coupling on x in all three) =====
    NX = 70
    gx = np.linspace(1.0, 6.0, NX)
    dy = np.linspace(-15, 320, NX)
    Dy = np.linspace(28, 4, NX)
    iy = np.linspace(1.5, 0.0, NX)
    cache = M.RESDIR / "17_grids.npz"
    if cache.exists() and "--recompute" not in sys.argv:
        z = np.load(cache); GA, GB, GC = z["GA"], z["GB"], z["GC"]
        print("loaded cached regime grids")
    else:
        GA = regime_grid(dict(p), "g_EE", gx * gEE0, "eta_E", p["eta_E"] + dy)
        GB = regime_grid(dict(p), "g_EE", gx * gEE0, "Delta_E", Dy)
        GC = regime_grid(dict(p), "g_EE", gx * gEE0, "g_EI", iy * gEI0)
        np.savez(cache, GA=GA, GB=GB, GC=GC)

    fig, axes = plt.subplots(1, 3, figsize=(22.95, 7.29))
    draw_map(axes[0], GA, gx, dy, "E–E coupling (× ctrl)", "drive  Δη_E  (pA)", "Coupling × Drive")
    axes[0].plot(1.0, 0, "o", color=CTRL, ms=12, mec="k", zorder=5)
    axes[0].annotate("", xy=(1.0, eta_crs - p["eta_E"]), xytext=(1.0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=CRS, lw=2.6))
    axes[0].plot(1.0, eta_crs - p["eta_E"], "o", color=CRS, ms=12, mec="k", zorder=5)
    axes[0].annotate("drive↑ (CRS)\northogonal to boundary\n→ stays async", (1.0, eta_crs - p["eta_E"]),
                     xytext=(1.45, eta_crs - p["eta_E"] + 5), fontsize=18, color=CRS, fontweight="bold")
    axes[0].annotate("", xy=(3.3, 0), xytext=(1.0, 0),
                     arrowprops=dict(arrowstyle="-|>", color=RLINE["bistable"], lw=2.6))
    axes[0].annotate("coupling↑ → bistable", (3.3, 0), xytext=(2.3, 40),
                     fontsize=18, color=RLINE["bistable"], fontweight="bold")

    draw_map(axes[1], GB, gx, Dy, "E–E coupling (× ctrl)", "heterogeneity  Δ_E  (pA)",
             "Coupling × Heterogeneity")
    axes[1].plot(1.0, D0, "o", color=CTRL, ms=12, mec="k", zorder=5)
    axes[1].annotate("Δ↓ widens\nthe bistable region\n(GSK: homogeneity\n→ synchrony)", (1.0, D0),
                     xytext=(2.7, 20), fontsize=17.6, color=RLINE["bistable"], fontweight="bold")

    draw_map(axes[2], GC, gx, iy, "E–E coupling (× ctrl)", "I→E inhibition (× ctrl)",
             "Coupling × Inhibition")
    axes[2].plot(1.0, 1.0, "o", color=CTRL, ms=12, mec="k", zorder=5)
    axes[2].annotate("disinhibition shifts\nthe fold earlier\n(weakly destabilising)", (1.0, 1.0),
                     xytext=(2.6, 0.85), fontsize=17.6, color=RLINE["bistable"], fontweight="bold")
    axes[2].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, fc=RCOL[r], label=r) for r in ("asynchronous", "bistable")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=20,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Two-parameter regime maps — recurrent E–E coupling sets the dynamical regime;\n"
                 "drive is orthogonal to it (● ctrl operating point; arrows = CRS modulation directions)",
                 fontsize=25, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.91)); M.savefig(fig, "17b_regime_maps"); plt.close(fig)

    # ===== 17c: synthesis compass =====
    fig, ax = plt.subplots(figsize=(13.23, 10.26))
    draw_map(ax, GA, gx, dy, "recurrent E–E coupling (× ctrl)  →  synchronising",
             "net excitatory drive  Δη_E  (pA)  →  rate", "")
    ax.set_ylim(-15, 150)
    ax.plot(1.0, 0, "o", color=CTRL, ms=14, mec="k", zorder=6)
    ax.annotate("ctrl operating point\n(weakly coupled)", (1.0, 0), xytext=(1.55, 18),
                color=CTRL, fontsize=19, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=CTRL, lw=1.5))
    ax.annotate("", xy=(1.0, eta_crs - p["eta_E"]), xytext=(1.0, 0),
                arrowprops=dict(arrowstyle="-|>", color=CRS, lw=3.2))
    ax.plot(1.0, eta_crs - p["eta_E"], "o", color=CRS, ms=12, mec="k", zorder=6)
    ax.annotate("DRIVE ↑ / threshold ↓  (CRS)\nrate ×3.8, STAYS asynchronous",
                (1.0, eta_crs - p["eta_E"]), xytext=(1.35, eta_crs - p["eta_E"] - 8),
                fontsize=20, color=CRS, fontweight="bold")
    ax.annotate("", xy=(3.3, 6), xytext=(1.0, 0),
                arrowprops=dict(arrowstyle="-|>", color=RLINE["bistable"], lw=3.2))
    ax.annotate("E–E COUPLING ↑\ncrosses saddle-node\n→ bistable up-state\n(data exclude: no\nbursting/oscillation)",
                (3.3, 6), xytext=(3.45, 70), fontsize=19, color=RLINE["bistable"], fontweight="bold")
    ax.set_title("Modulation compass — only increased DRIVE raises the rate without\n"
                 "crossing a bifurcation, matching the data's asynchronous, irregular CRS state",
                 fontsize=23, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=RCOL[r], label=r) for r in ("asynchronous", "bistable")]
    ax.legend(handles=handles, loc="upper right", framealpha=0.92, fontsize=19, title="regime")
    fig.tight_layout(); M.savefig(fig, "17c_compass"); plt.close(fig)
    print("wrote 17a_bifurcation_1param, 17b_regime_maps, 17c_compass")


if __name__ == "__main__":
    main()
