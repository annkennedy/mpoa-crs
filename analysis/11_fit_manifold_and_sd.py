"""11 — (A) Why the model can't reach the ctrl across-cell SD, and
        (B) the full family ('manifold') of drive+heterogeneity combinations that fit.

(A) For a power-law f-I  rate ∝ η^p  (QIF/theta is p=1/2), log-rate and log-η are
    linearly related:  log10(r) = p·log10(η) + const, so
        SD(log10 r) = p · SD(log10 η | included).
    The sqrt (p=1/2) HALVES the excitability dispersion, and a Lorentzian η pushed
    through sqrt gets a *light* 1/r^3 rate tail, so SD(log r) SATURATES (~0.33) no
    matter how large Δ is. The relative inclusion floor trims the low tail too.
    => the QIF ceiling sits below the data's (noisy, 10-cell) ctrl SD of 0.38.

(B) Only two scalars constrain the fit (mean rate, log-SD); corr/PR are flat. So
    fixing the mean rate leaves a 1-PARAMETER FAMILY of (drive, Δ) combinations.
    We trace it and read off log-SD and skew along it -- every point on the curve is
    an alternative 'combination that matches the rate'; the data's log-SD/skew select
    a segment.  [n=1 animal; 10-cell SD/skew are very noisy -> illustrative.]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

F0 = 0.14


def mft_rate(eta_bar, Delta, J=0.0):
    def g(r):
        return (Delta / (2 * np.pi * r)) ** 2 + eta_bar + J * r - (np.pi * r) ** 2
    hi = 50.0
    while g(hi) > 0:
        hi *= 2
    return optimize.brentq(g, 1e-9, hi, xtol=1e-12)


def eta_sample(eta_bar, Delta, N=8000, seed=1):
    rng = np.random.RandomState(seed)
    return eta_bar + Delta * np.tan(np.pi * (rng.rand(N) - 0.5))


def rate_from_eta(eta, p=0.5):
    return np.clip(eta, 0, None) ** p


def included(rates):
    pos = rates[rates > 0]
    return pos[pos > F0 * pos.mean()]


def logsd(rates):
    return np.log10(included(rates)).std(ddof=1)


def main() -> None:
    # data targets
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    sd_ctrl = np.log10(d_ctrl).std(ddof=1)
    sd_crs = np.log10(d_crs).std(ddof=1)
    skew_crs = stats.skew(d_crs)
    print(f"DATA vglut2: ctrl logSD {sd_ctrl:.3f}, CRS logSD {sd_crs:.3f}, CRS skew {skew_crs:+.2f}, "
          f"mean ctrl {d_ctrl.mean():.2f} Hz CRS {d_crs.mean():.2f} Hz")

    # ===== (A) the SD ceiling and the role of f-I steepness ============
    Dgrid = np.logspace(np.log10(0.1), np.log10(1e4), 60)
    pset = [0.5, 0.75, 1.0, 1.5]
    eta = eta_sample(1.0, 1.0)  # placeholder; we redraw per Delta below
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(17.55, 6.75))
    print("\n(A) max achievable model logSD by f-I exponent p (rate ∝ η^p):")
    for p in pset:
        ls = []
        for D in Dgrid:
            e = eta_sample(1.0, D)
            ls.append(logsd(rate_from_eta(e, p)))
        ls = np.array(ls)
        axA.plot(Dgrid, ls, lw=2, label=f"p={p}" + (" (QIF)" if p == 0.5 else ""))
        print(f"   p={p:<4}: ceiling logSD ≈ {np.nanmax(ls):.3f}")
    axA.axhline(sd_ctrl, color="0.3", ls="--", lw=1.3, label=f"data ctrl ({sd_ctrl:.2f})")
    axA.axhline(sd_crs, color=M.COND_COLOR["CRS"], ls=":", lw=1.3, label=f"data CRS ({sd_crs:.2f})")
    axA.set_xscale("log")
    axA.set_xlabel("heterogeneity Δ"); axA.set_ylabel("across-cell log-SD of rate")
    axA.set_title("(A) Why ctrl SD is hard to reach\nSD(log r)=p·SD(log η); QIF p=½ halves & saturates",
                  fontweight="bold", fontsize=20)
    axA.legend(frameon=False, fontsize=16)

    # verify the linear identity SD(log r) = p * SD(log eta) on one example
    e = eta_sample(1.0, 5.0)
    inc = (rate_from_eta(e, 0.5) > 0)
    r_inc = included(rate_from_eta(e, 0.5))
    # recompute eta restricted to same inclusion for the identity check
    print(f"   identity check (Δ=5, p=0.5): SD(log r)={np.log10(r_inc).std(ddof=1):.3f}  vs  "
          f"0.5·SD(log η_incl)={0.5*np.log10(np.clip(e,1e-9,None)[rate_from_eta(e,0.5)>F0*rate_from_eta(e,0.5)[rate_from_eta(e,0.5)>0].mean()]).std(ddof=1):.3f}")

    # ===== (B) iso-rate manifold of (drive, Δ) combinations ============
    # calibrate QIF ctrl & Hz scale (as in 09/10)
    ETA_C = float(optimize.minimize_scalar(
        lambda D: 0, bounds=(0.1, 6), method="bounded").x) if False else 1.0
    Delta_C = float(optimize.minimize_scalar(
        lambda D: (logsd(rate_from_eta(eta_sample(1.0, D), 0.5)) - sd_ctrl) ** 2,
        bounds=(0.1, 6.0), method="bounded").x)
    k = d_ctrl.mean() / included(rate_from_eta(eta_sample(1.0, Delta_C), 0.5)).mean()
    target_mean = d_crs.mean()

    def mean_hz(eta_bar, Delta):
        return included(rate_from_eta(eta_sample(eta_bar, Delta), 0.5)).mean() * k

    # walk Delta; for each solve eta_bar that hits target mean rate
    Dwalk = np.logspace(np.log10(Delta_C), np.log10(400), 40)
    man = []
    for D in Dwalk:
        try:
            e = optimize.brentq(lambda x: mean_hz(x, D) - target_mean, -5.0, 1000.0, xtol=1e-3)
        except ValueError:
            continue
        r = included(rate_from_eta(eta_sample(e, D), 0.5))
        man.append(dict(Delta=D, eta=e, logsd=np.log10(r).std(ddof=1),
                        skew=stats.skew(np.log10(r)), eta_over_ctrl=e / 1.0))
    man = np.array([(m["Delta"], m["eta"], m["logsd"], m["skew"]) for m in man])
    Dm, Em, LSm, SKm = man.T

    axB.plot(Dm, LSm, "-o", color="#2ca02c", ms=4, label="log-SD along iso-rate")
    axB.axhline(sd_crs, color=M.COND_COLOR["CRS"], ls=":", lw=1.4, label=f"data CRS log-SD ({sd_crs:.2f})")
    axB.set_xscale("log"); axB.set_xlabel("heterogeneity Δ  (drive η̄ falls as Δ rises →)")
    axB.set_ylabel("across-cell log-SD", color="#2ca02c")
    axB.tick_params(axis="y", labelcolor="#2ca02c")
    axB.set_title("(B) Family of combos matching the CRS rate\nrate fixed = 13.4 Hz; pick Δ, drive follows",
                  fontweight="bold", fontsize=20)
    ax2 = axB.twinx()
    ax2.plot(Dm, Em, "--", color="#9467bd", label="required drive η̄")
    ax2.set_yscale("log"); ax2.set_ylabel("required drive η̄", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    # mark endpoints and the log-SD match
    imatch = int(np.argmin(np.abs(LSm - sd_crs)))
    axB.scatter([Dm[imatch]], [LSm[imatch]], s=140, marker="*", color="k", zorder=6,
                label=f"matches data SD: Δ={Dm[imatch]:.0f}, η̄={Em[imatch]:.0f}")
    axB.legend(frameon=False, fontsize=14, loc="upper left")
    fig.tight_layout(); M.savefig(fig, "11_sd_ceiling_and_manifold"); plt.close(fig)

    # ---- report the family ----
    lines = ["Iso-rate (13.4 Hz) family of (drive η̄, heterogeneity Δ) combinations:",
             "  Δ        η̄(req)   logSD   skew(logr)   character"]
    picks = [0, len(Dm)//4, imatch, 3*len(Dm)//4, len(Dm)-1]
    for i in sorted(set(picks)):
        char = ("pure drive" if i == 0 else "hetero-heavy" if i == len(Dm)-1 else
                "MATCHES data SD" if i == imatch else "mixed")
        lines.append(f"  {Dm[i]:7.1f}  {Em[i]:7.1f}  {LSm[i]:.3f}   {SKm[i]:+.3f}      {char}")
    lines.append(f"\nData CRS targets: logSD {sd_crs:.3f} (10-cell est; noisy), skew {skew_crs:+.2f}.")
    lines.append("Every point on the curve matches the MEAN RATE. The data log-SD picks the starred "
                 f"combination (Δ≈{Dm[imatch]:.0f}, η̄≈{Em[imatch]:.0f}) — i.e. a LARGE effective-drive "
                 "increase plus a MODEST heterogeneity increase. Endpoints: pure drive (Δ=Δ_ctrl, "
                 "η̄ huge, SD too low) ↔ hetero-heavy (Δ huge, η̄ small/negative, SD too high).")
    lines.append("\nWHY ctrl SD (0.38) is unreachable: SD(log r)=p·SD(log η). QIF p=½ halves the "
                 "excitability spread, and sqrt turns the Lorentzian 1/η² tail into a light 1/r³ rate "
                 "tail, so SD(log r) saturates ≈0.33 < 0.38 for ANY Δ. Steeper f-I (p≳0.75 — closer to "
                 "the full Izhikevich model away from threshold) lifts the ceiling above 0.38. The data's "
                 "0.38 is also a noisy 10-cell estimate (±~0.07), so it may not truly exceed the ceiling.")
    txt = "\n".join(lines)
    print("\n" + txt)
    (M.RESDIR / "11_fit_manifold_and_sd.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
