# Lab notebook — MPOA spiking under chronic restraint stress (CRS)

**Project:** Comparing single-unit spiking in the medial preoptic area (MPOA) of
mice under control vs. chronic restraint stress, in genetically defined
excitatory (Vglut2) and inhibitory (Vgat) neurons.

**Started:** 2026-06-29 · Analyst: Claude + ann.kennedy

---

## 1. What data do we have?

Four recordings, one per cell of a **2 × 2 design**:

| file | cell type (line) | condition | animal | age (d) | spikes | units |
|------|------------------|-----------|--------|---------|--------|-------|
| `vglut2_ctrl_GZ047.csv`  | Vglut2-Cre::Ai27 (excitatory) | ctrl | GZ047 | 72 | 5,335 | 20 |
| `vglut2_CRS_GZ112.csv`   | Vglut2-Cre::Ai27 (excitatory) | CRS  | GZ112 | 68 | 13,195 | 20 |
| `vgat_ctrl_GZ083.csv`    | Vgat-Cre::Ai27 (inhibitory)   | ctrl | GZ083 | 65 | 6,062 | 20 |
| `vgat_CRS_GZ096.csv`     | Vgat-Cre::Ai27 (inhibitory)   | CRS  | GZ096 | 61 | 8,870 | 20 |

**Format** (each CSV): `cell_id, time_s, tag`
- one row per spike; `time_s` ∈ [0, ~60] s → **~60 s recording** per session.
- `cell_id` is `tagged_1..10` or `nontagged_1..10` → **20 units each (10 + 10)**.
- `tag` ∈ {`tagged`, `nontagged`}.

**`tagged` = optogenetically identified cell type.** Ai27 expresses ChR2 in
Cre+ neurons; a 3 ms LED pulse drives them, so "tagged" units are *bona fide*
Vglut2+ or Vgat+ cells. "nontagged" units are simultaneously recorded local
neighbours that do **not** express the driver — useful as a within-session
network reference. **The clean cell-type contrast lives in the tagged population.**

**Recording:** 16-ch optrode (NeuroNexus), MPOA, Open Ephys.
**CRS protocol:** 3 weeks daily body restraint, 2 h/day.

### ⚠️ Key statistical caveat
There is **one animal per group** (n = 1 mouse × 4 groups). The 10–20 cells per
session are **pseudoreplicates** — they share an animal, a recording, a
spike-sorting. So any cross-group test treats *cells* as the unit, which
**inflates significance** and cannot separate a "stress effect" from an
"animal effect." All inferential stats below are therefore **exploratory /
descriptive**; firm claims need more animals. We report effect sizes and full
distributions, not just p-values, and lean on within-session contrasts
(tagged vs nontagged) where possible.

---

## 2. Analysis plan

The reference code in `old/` just makes a 2-panel raster (`eventplot`) of
firing across conditions. We extend that into a structured comparison:

1. **Overview & rasters** (`01_overview.py`) — QC: spikes/unit, sanity on
   duration; 2×2 raster grid (tagged vs nontagged coloured), population rate
   strip under each.
2. **Firing rates** (`02_firing_rates.py`) — per-cell rate distributions across
   condition × cell type, focused on tagged cells; ctrl-vs-CRS contrasts and a
   2×2 interaction view; nontagged shown alongside as network context.
3. **Spike-train statistics** (`03_spike_train_stats.py`) — regularity &
   burstiness per cell: CV(ISI), Shinomoto LV, Fano factor, burst fraction,
   ISI distributions. Does stress change *how* cells fire, not just how much?
4. **Population dynamics** (`04_population.py`) — binned population rate, pairwise
   spike-count (noise) correlations, and population coupling. Does stress change
   synchrony / E-I coordination?
5. **Summary** (`05_summary.py`) — compact 2×2 interaction panels for the
   headline metrics + a stats table.

**Hypotheses worth probing:** chronic stress is expected to shift E/I balance in
MPOA. Candidate signatures: changed tagged firing rate (direction may differ for
Vglut2 vs Vgat), increased burstiness/irregularity, and altered population
synchrony. The cell-type × condition interaction is the scientifically
interesting term.

**Reproducibility:** `uv` manages deps (`pyproject.toml`/`uv.lock`). The venv
lives at `~/.venvs/zhang-mpoa-crs` (the `/media/storage` mount lacks symlink
support); use `./run.sh <script>` which sets `UV_PROJECT_ENVIRONMENT`. Figures
are written to `figures/` as **both .pdf and .png**; metric tables to `results/`.

---

## 3. Results

Run order: `./run.sh python analysis/01_overview.py` … `05_summary.py`.
Per-cell metrics in `results/cell_metrics.csv`; stats dumps in `results/*.txt`.

### 3.1 Overview / QC (`01`)
All four files: 20 units (10 tagged + 10 nontagged), spikes spanning 0–60 s, no
empties. Total spikes 5.3k–13.2k/session. Rasters (`01_rasters_2x2`) show
visibly denser tagged firing in **vglut2 CRS**. Population-rate strips
(`01_population_rate`) are roughly stationary over the 60 s — no obvious drift,
warm-up, or stimulus-locked structure, so static per-cell rates are meaningful.

### 3.2 Firing rate (`02`) — the headline
**Tagged cells, ctrl → CRS (median, Mann-Whitney):**

| cell type | ctrl | CRS | fold | p | rank-biserial |
|-----------|------|-----|------|------|------|
| **vglut2** (excit.) | 3.05 Hz | **12.87 Hz** | **4.2×** | **0.001** | +0.88 |
| **vgat** (inhib.)   | 6.50 Hz | 5.38 Hz | 0.83× | 0.34 | −0.26 |

There is a clear **cell-type × condition interaction** and an outright
**cross-over**: under control, inhibitory (Vgat) cells fire *faster* than
excitatory (Vglut2) (6.5 vs 3.1 Hz, p=0.014); under CRS the order **flips** —
excitatory cells fire much faster than inhibitory (12.9 vs 5.4 Hz, p=0.008).
This is the signature of a **stress-induced shift toward excitation** in MPOA.
See `02_rate_interaction`, `05_summary_interactions`.

### 3.3 Spike-train statistics (`03`)
- **Regularity is Poisson-like and barely moves.** CV(ISI), LV and Fano sit
  near 1 in every group; no significant ctrl-vs-CRS change (all p≥0.24).
- **Raw burst fraction rises in excitatory cells** — Burst fraction (ISI<10 ms)
  in vglut2 tagged: 0.032 → 0.129 (4.1×, p=0.001), vgat unchanged. The pooled
  ISI distribution (`03_isi_distributions`) shifts left for vglut2 CRS.
  **⚠️ But burst fraction is rate-dependent by construction, so this is *not*
  evidence of genuine bursting — see §3.7, which shows it is fully explained by
  the rate increase.** (Earlier draft called the rate increase "burst-driven";
  that was wrong and is retracted.)

### 3.4 Population dynamics (`04`) — negative result
Pairwise spike-count correlations (100 ms bins) are **≈0 in all groups**
(within-tagged medians −0.007…−0.005) and do **not** change with CRS
(p≥0.52). Population coupling (cell vs rest) is likewise ~0 everywhere. So the
recorded units behave close to **independent** trains; stress alters single-cell
rate/bursting but leaves pairwise synchrony and population coupling undetectable
at this timescale. (`04_correlation_matrices`, `04_pairwise_corr_dist`,
`04_population_coupling`.)

### 3.5 Summary (`05`)
CRS/ctrl fold-change, tagged cells:

| metric | vglut2 | vgat |
|--------|--------|------|
| firing rate | **4.22×** | 0.83× |
| burst fraction | **4.07×** | 1.11× |
| CV(ISI) | 1.04× | 1.01× |
| Fano | 1.10× | 1.00× |

The burst-fraction column rises 4× for vglut2, but §3.7 shows that is a
mechanical consequence of the rate change, not extra bursting — the honest
single-variable summary is **rate**.

**Take-home:** chronic restraint stress selectively **up-regulates excitatory
(Vglut2) MPOA firing rate** (~4×) while inhibitory (Vgat) firing is essentially
unchanged, flipping the E/I balance. The spike trains stay **Poisson-like**:
regularity, genuine bursting, and pairwise synchrony are all unchanged once rate
is accounted for.

### 3.7 Is the vglut2-CRS bursting real, or just higher rate? (`06`)
**It is just the rate.** `burst_fraction` (fraction of ISIs < 10 ms) rises
automatically with firing rate even for a non-bursty Poisson cell
(P(ISI<θ)=1−e^(−λθ)). Three rate-controls all say the extra short ISIs are
exactly what the higher rate predicts — no genuine temporal clustering:

| test | vglut2 ctrl | vglut2 CRS | p |
|------|-------------|------------|---|
| observed burst fraction | 0.032 | 0.129 | 0.001 |
| **excess over Poisson** (obs − 1+e^(−λθ)) | −0.002 | −0.005 | **0.57** |
| **rate-matched** burst frac (thinned → 0.77 Hz) | 0.007 | 0.008 | **0.31** |
| CV(ISI) | 0.94 | 0.97 | 0.24 |
| LV | 1.01 | 1.00 | 0.97 |

In `06_burst_vs_rate`, every cell lies on the Poisson identity line and the
excess-over-Poisson is ≈0 in all groups. `06_burst_rate_matched`: once thinned
to a common rate the group difference disappears. **Conclusion: the only robust
single-cell effect of CRS is a rate increase in Vglut2 cells; "burstiness" was a
rate artifact.**

### 3.8 500 ms correlations & population dimensionality (`07`)
- **Coarser (500 ms) bins don't change the synchrony story.** Within-tagged
  pairwise correlations stay ≈0 (vglut2 −0.010→−0.009 p=1.0; vgat −0.013→−0.025
  p=0.49). Same conclusion as 100 ms — no detectable CRS effect on synchrony.
- **The population is near-maximally high-dimensional in every group.**
  Participation-ratio dimensionality (PR of the z-scored correlation matrix)
  sits right at the cell-count ceiling: per-animal **PR/N ≈ 0.97–0.99 at 100 ms**
  (all 20 units PR≈19.4/20; tagged PR≈9.9/10) and ≈0.86–0.95 at 500 ms. No
  group separates from another — CRS and cell type leave dimensionality
  unchanged. The slight PR dip at 500 ms is expected finite-sample bias (only
  120 time bins) rather than real shared variance. (`07_dimensionality`,
  `07_correlation_matrices_500ms`.)
- **Interpretation:** these MPOA units act as ~independent channels; essentially
  all variance is private. There is no low-dimensional shared "stress mode" — the
  CRS effect is a per-cell rate change in Vglut2, not a population-geometry change.

### 3.9 Mean-field interpretation: which knob raised the vglut2 rate? (`08`)
Framing via the **Gast–Solla–Kennedy heterogeneous mean-field model** of
all-to-all Izhikevich neurons with a Lorentzian distribution of spike thresholds
(width Δv): macroscopic state = population rate *r*, mean potential *v*,
adaptation *u*, synaptic gating *s*; rate is set by mean drive *I*, mean
threshold *v̄θ*, heterogeneity *Δv*, recurrent coupling *J*, adaptation *κ*.
Their key result: **more heterogeneity Δv linearises the f–I curve, suppresses
synchrony/oscillations (Hopf) and bistability (cusp), and raises dimensionality**;
**low Δv / high J** → synchrony, oscillations, low-dimensional collective modes.
Refs: Gast, Solla & Kennedy, *Phys. Rev. E* 107:024306 (2023), arXiv:2209.03501;
*PNAS* 121(3):e2311885121 (2024).

Different parameter changes all raise *r* but leave **distinct fingerprints**, and
our measured population stats already adjudicate:

| mechanism (raises r) | predicted signature | seen here? |
|---|---|---|
| recurrent **J↑** (E–E) | ↑pairwise corr, ↓dimensionality, oscillations, ↑Fano | **No** (corr≈0 @100&500 ms; PR≈N; Fano≈1) → **disfavoured** |
| heterogeneity **Δv↑** | rate distribution **broadens** (↑CV/log-SD), even more async | **No** — dispersion *narrowed* → **disfavoured** |
| heterogeneity **Δv↓** | ↑synchrony/oscillations, ↓dimensionality | **No** → **disfavoured** |
| adaptation **κ** change | ↑ serial-ISI corr / slow non-stationarity | **No** (lag-1 ISI≈0, p≥0.43; flat rate trend) → **disfavoured** |
| **drive I↑ / threshold v̄θ↓** (feedforward excitability) | rate shifts up, async structure unchanged, relative dispersion compresses off the 0-floor | **Yes** ✓ |

Quantition (`08_rate_mechanism`): vglut2 tagged log-rate **shifts +0.66 dex
(×4.6)** while its **width narrows** (log-SD 0.38→0.24, CV 0.72→0.52,
Levene p=0.01). A pure-gain prediction (ctrl×4.6) overshoots the spread, i.e. the
gain is **compressive** — exactly the off-the-floor behaviour of pushing cells up
a saturating f–I curve. Adaptation proxies are ≈0 and unchanged.

**Mechanistic conclusion:** the data are most consistent with a **feedforward /
single-cell excitability increase specific to the Vglut2 population** — higher
mean drive *I* and/or a lowered effective threshold *v̄θ* — in a weakly-coupled,
high-Δv asynchronous regime. They **argue against** a recurrent-coupling change
(*J*), a heterogeneity change (*Δv* up or down), or an adaptation change (*κ*),
each of which would have perturbed the correlations / dimensionality / serial
structure that in fact stayed flat. Vgat being unchanged further localises the
change to the excitatory population rather than a shared input or E–I rebalancing.
**Caveat: n=1 animal/group; the across-cell distribution has only 10 cells, so
the shift-vs-broaden call is directional.**

### 3.10 Fitting the mean-field model (`09`)
Implemented the QIF/θ-neuron network underlying the Gast–Solla–Kennedy reduction
(Lorentzian heterogeneity η_i, recurrent coupling J, exact MPR fixed point),
**calibrated to the Vglut2 ctrl** distribution (η̄=1, Δ≈5.2; global Hz scale set so
ctrl mean = 3.5 Hz), then raised the mean rate ×3.85 by **each single knob** and
compared the secondary statistics to the CRS data.

| route to ×3.85 rate | across-cell log-SD | pairwise corr | PR/N | matches CRS? |
|---|---|---|---|---|
| data CRS (target) | 0.24 (narrows from 0.38) | ≈0 | ≈0.93 | — |
| **drive η̄↑** (I↑ / v̄θ↓) | narrows | ≈0 | ≈0.91 | **yes** |
| **coupling J↑** | narrows | ≈0 | ≈0.92 | **yes** |
| **heterogeneity Δ↑** | **broadens (0.31)** | ≈0 | ≈0.93 | **no** |

**Three results:**
1. **Heterogeneity Δ↑ is ruled out** — it *broadens* the across-cell rate
   dispersion, the opposite of the observed narrowing. Clean rejection.
2. **Drive and global coupling are nearly degenerate.** In the mean field J enters
   as `+J·r` — recurrent coupling is *self-generated drive* — so η̄↑ and J↑ produce
   the same rate↑ + dispersion-narrowing + preserved asynchrony. The pairwise-
   correlation/dimensionality statistics therefore **cannot by themselves separate
   feedforward drive from *global* recurrence** (important refinement of the earlier
   "flat corr rules out coupling" claim: it rules out *structured* recurrence, not
   the idealised global case).
3. They diverge in two ways the data adjudicate: (a) reaching the full ×3.85 gain
   by coupling alone requires J near a **synchronisation/saturation instability**
   (`09_coupling_sweep`: the sim collapses for J≳28) — the data sit far from any such
   instability; and (b) realistic **sparse/structured recurrence would generate
   pairwise correlations** (not simulated here), which the data lack.

**Conclusion:** the CRS data are reproduced by an **increase in effective excitatory
drive** to the Vglut2 population. A heterogeneity change is excluded by the
dispersion direction; the flat correlations/dimensionality and the instability
argument disfavour a *structured-recurrence* origin, leaving a **feedforward input /
intrinsic-excitability** increase as the most parsimonious account.

*Caveats:* the QIF √η f–I is over-compressive far from threshold, so the drive arm
over-narrows the rate distribution (artifact); ctrl log-SD ceilings ~0.30 < data's
noisy 10-cell 0.38; coupling correlations are suppressed by the global (all-to-all)
mean-field structure. A **sparse balanced E–I network** is the natural next model to
make the recurrence-vs-feedforward distinction concrete.
Files: `analysis/09_meanfield_fit.py`, figs `09_meanfield_fI`, `09_rate_distributions`,
`09_mechanism_scorecard`; tables `results/09_meanfield_fit.csv`, `09_coupling_sweep.csv`.

### 3.11 Combination fit: drive + heterogeneity (`10`)
Tested whether a 2-knob combination beats any single knob. The data CRS log-SD
(0.24) sits *between* pure-drive (over-narrowed 0.05) and pure-hetero
(over-broadened 0.31), so a combination should be able to land on it.

Joint least-squares fit of (η̄, Δ) to **both** the CRS mean rate and log-SD:
**η̄ 1→68 (effective drive↑) AND Δ 4.6→58 (heterogeneity↑)** → mean 13.5 Hz,
log-SD 0.23 — **hits both targets**, better than any single knob (`10_combination_fit`).
Correlations/dimensionality stay flat (corr≈0, PR/N≈0.91), as for every async route.

**But which combination?** It is the user's **combo (b)** — Δ↑ *with* effective
drive↑ (coupling↑ ≡ drive↑) — where drive supplies the ×3.85 rate and a modest Δ↑
restores the dispersion that pure drive over-narrows. The user's **combo (a)**,
Δ↑ with drive *reduced* (η̄=0.4), needs Δ≈67 and gives log-SD 0.31 — **too broad**;
cutting drive fights the rate rise and forces an over-broad distribution. So
"reduced drive" does **not** help; "increased drive + increased heterogeneity" does.

**Caveat (important):** corr and PR/N are ~flat across *all* asynchronous
manipulations, so only **2 scalars** (rate, log-SD) constrain the fit — 2 free
knobs match 2 scalars almost trivially. With n=1 animal, a noisy 10-cell log-SD
whose ctrl value (0.38) the QIF model can't even reach (ceiling ~0.30), the data
do **not require** a heterogeneity change; they require effective drive↑. The
combination is **allowed and fits marginally better, not demanded** — adding the
2nd knob is near-overfitting given how little independent structure the data carry.

### 3.12 Why the ctrl SD is unreachable + the family of fits (`11`)
**Why the model can't match ctrl log-SD (0.38).** For a power-law f–I, rate ∝ η^p,
log-rate is *linear* in log-excitability: `log r = p·log η + const`, so
**SD(log r) = p · SD(log η)** (verified exactly: 0.292 = 0.292 at Δ=5). Two
compounding effects cap it:
- **The √ f–I (QIF/θ has p=½) halves the dispersion.** The genetic/biophysical
  spread in excitability is compressed by 2× in log-rate space.
- **The √ also lightens the tail.** A Lorentzian η has a heavy 1/η² tail; pushed
  through √ the *rate* tail is 1/r³ — light enough that SD(log r) **saturates**
  (~0.31) as Δ→∞. Raising Δ cannot push past the ceiling.
- The relative inclusion floor trims the low-rate tail (the part that would most
  inflate SD), lowering the ceiling further.

Ceilings by exponent: p=½ → 0.31, p=¾ → 0.40, p=1 → 0.46, p=1.5 → 0.60. So a
**steeper f–I (p≳0.75 — i.e. the full Izhikevich model away from threshold, not the
near-threshold √ reduction)** would clear 0.38. And the data's 0.38 is a **noisy
10-cell estimate (±~0.07)** that may not truly exceed the QIF ceiling. *This is a
limitation of the QIF reduction, not of the heterogeneous-mean-field idea.*

**Other combinations that fit (the iso-rate manifold).** Because only 2 scalars
constrain the fit, fixing the mean rate leaves a **1-parameter family** of
(drive η̄, heterogeneity Δ) combinations — every point on the red iso-rate contour
from §3.11. Tracing it (`11_sd_ceiling_and_manifold` panel B):

| Δ | required η̄ | log-SD | skew | character |
|---|---|---|---|---|
| 5.9 | 156 | 0.054 | −0.33 | pure drive (SD too low) |
| 41 | 129 | 0.159 | +0.31 | mixed |
| 79 | 69 | **0.246** | +0.43 | **matches data SD** |

So the combinations that match *both* rate and dispersion all live near the
hetero-heavy end: **large effective-drive increase + moderate heterogeneity
increase** (η̄ ≈ 69, Δ ≈ 79). The pure-drive end has SD too low; you cannot get a
hetero-*dominated* fit because reducing drive below ctrl can't sustain the ×3.85
rate. Adding **skew** as a 3rd target is unforgiving: data CRS skew ≈ +0.77 exceeds
the manifold's max (+0.43) — again the QIF f–I is too compressive to make the rate
distribution skewed enough (another pointer to a steeper f–I / full Izhikevich).
*All of this rests on a 10-cell, n=1 distribution — directional only.*

### 3.13 Parameter-sweep of dynamical signatures in an E–I Izhikevich network (`12`)
Sparse E–I network of **Izhikevich** neurons (chosen over QIF: the tweaks map
directly onto v_t, Δ(v_t), 1/a, τ_syn, I_ext, W — and it avoids the QIF √ f–I
compression). E = regular-spiking adapting, I = fast-spiking; Lorentzian v_t
heterogeneity; current-based synapses. Baseline tuned to asynchronous-irregular
(E≈6.7 Hz, CV≈0.82, corr≈0.01, weak 10 Hz rhythm). Each single-parameter tweak →
6 signatures (`12_signature_heatmap`, `12_example_dynamics`).

**Predicted → observed (headline effects all confirmed):**
- **↑E–E coupling**: rate↑, corr 0.01→**0.25**, dim 0.62→**0.19**, osc 12→**127** —
  full synchronization / up-states (`12_example_dynamics`). ✓
- **↑inhibition (E/I→I)**: rate↓, **corr↓ (active decorrelation)**, dim↑. ✓
- **↑heterogeneity Δ(v_t)**: rate-dispersion↑, **osc 12→6 (desynchronises)** — the
  Gast–Solla–Kennedy result. ✓  **↓heterogeneity**: dispersion↓, **osc 12→21
  (synchronises)**. ✓
- **↑synaptic τ**: **burstiness 0.65→1.29**, osc↑ (slower rhythm). ✓
- **↓threshold ≈ ↑external drive**: both rate↑, dispersion↓, mild osc↑ — **near-
  degenerate**, confirming the mean-field `+J·r ≡ drive` logic from §3.10. ✓

**Refinements the simulation taught us (deviations from naïve prediction):**
1. **Raising the rate compresses the across-cell dispersion** (EE↑, drive↑,
   threshold↓ all show dispersion *down*) — the same off-the-floor compression as
   the real data (§3.8/3.11), now reproduced mechanistically.
2. **Pairwise corr & PR-dimensionality are insensitive except near synchrony** —
   they move sharply only for EE↑. For everything else the **population-rate
   oscillation index is the sensitive synchrony readout**; mean pairwise corr in a
   balanced AI net is tiny by construction. (Methodological lesson for the real
   data too: flat pairwise corr ≠ no network effect; check the population rhythm.)
3. **Adaptation here suppresses & regularises rather than bursts** (adaptation τ↑ →
   rate↓, burst↓, more regular). The textbook "adaptation → bursting / up–down"
   needs a more excitable/recurrent regime; it is regime-dependent, not automatic.

Net: the network confirms the synchrony logic (coupling & low heterogeneity →
oscillation/correlation/low-dim; high heterogeneity & inhibition → the opposite)
and the drive/threshold degeneracy, while flagging that correlation/dimensionality
are weak probes away from a synchronization instability. Full predicted-vs-observed
table in `results/12_izhikevich_sweep.txt`.

**Opposite-direction controls (inhibition↓, synaptic τ↓) — the rate-increasing
versions of the two rate-reducing tweaks.** Both *do* raise the E rate, but by
routes with **opposite network signatures**:
- **inhibition ↓**: rate 6.7→**10.1**, corr↑ (0.018), osc 12→**26** — toward
  synchrony (clean mirror of inhibition↑).
- **synaptic τ ↓**: rate 6.7→**8.9**, corr↓ (0.003), burst 0.65→**0.21**,
  osc 12→**3.8** — toward *more regular, less rhythmic* firing (clean mirror of τ↑).
So two ways to get the same rate increase land on opposite ends of the synchrony
axis — reinforcing the running theme that *a rate change alone does not pin a
mechanism*. (Both also compress rate-dispersion, the rate-up compression again.)

**Consolidated effect table** (observed direction vs the AI baseline; ↑↑/↓↓ = large,
~ = little change). Mean rate is for E; "disp" = across-cell rate dispersion (CV):

| manipulation | rate | disp | corr(E) | dim | burst | osc |
|---|---|---|---|---|---|---|
| ↑ E–E coupling | ↑↑ | ↓ | ↑↑ | ↓↓ | ↑ | ↑↑ |
| ↑ inhibition (→I) | ↓ | ↑ | ↓ | ~ | ~ | ~ |
| ↓ inhibition (→I) | ↑ | ↓ | ↑ | ~ | ↓ | ↑ |
| ↓ spike threshold | ↑ | ~ | ~ | ~ | ↑ | ↑ |
| ↑ external drive | ↑ | ~ | ~ | ~ | ↑ | ~ |
| ↑ threshold het Δ | ~ | ↑ | ~ | ~ | ~ | ↓ |
| ↓ threshold het Δ | ↑ | ↓ | ~ | ~ | ~ | ↑ |
| ↑ synaptic τ | ~ | ↑ | ↑ | ↓ | ↑↑ | ↑ |
| ↓ synaptic τ | ↑ | ↓ | ↓ | ~ | ↓↓ | ↓ |
| ↑ adaptation τ (a↓) | ↓ | ↓ | ~ | ~ | ↓ | ~ |
| ↓ adaptation τ (a↑) | ↑ | ↑ | ~ | ↓ | ↑ | ~ |

Synchrony axis (corr/osc/low-dim together) is driven UP by: ↑E–E coupling,
↓inhibition, ↓heterogeneity, ↑synaptic τ — and DOWN by their opposites. Rate is
raised by ↑coupling, ↓inhibition, ↓threshold, ↑drive, ↓het, ↓synaptic τ,
↓adaptation — i.e. by many routes with divergent secondary signatures.

### 3.14 Izhikevich fit to the data, informed by the effect table (`13`)
Synthesis of everything: fit the **Izhikevich** model to Vglut2 ctrl→CRS, using the
§12 effect table to decide which manipulations are even admissible. Because the data
are flat in pairwise corr and dimensionality (§07) — which §12 shows means *far from
any synchronisation instability* — the tagged population is modelled as **independent
noisy Izhikevich neurons** with **Gaussian** spike-threshold heterogeneity and light
adaptation (noise → fluctuation-driven, Poisson-like firing). corr/dim/oscillation
are then read from the §12 coupled network (only feedforward drive leaves them flat).

**Results:**
- **Izhikevich fixes the QIF dispersion ceiling (§11).** Calibrated ctrl reaches
  across-cell log-SD **0.36** (data 0.38); QIF capped at 0.31. The steeper f-I does
  the work. Skew is now realistic (+1.3) once heterogeneity is Gaussian not Lorentzian.
- **A single drive↑ reproduces the CRS rate AND dispersion narrowing**: I_ext 58→83 pA
  gives rate 3.5→**13.4** (×3.8) and log-SD 0.36→**0.19** (data 0.38→0.24) — direction
  and near-magnitude, where QIF over-narrowed to 0.05. **Threshold↓ is degenerate**
  with it (v_t −40→−43 gives the same). (`13_izhikevich_fit`)
- **Heterogeneity↑ raises rate only by BROADENING dispersion** (0.36→0.37) → out;
  **coupling↑ / heterogeneity↓** would raise rate but light up corr/dim/oscillation
  (§12) → out. Only **drive/threshold** passes all six signatures.

**Honest discrepancy the Izhikevich fit reveals:** a pure DC drive increase
**over-regularises** firing (CV_ISI 0.77→0.59) whereas the data CV stays ≈0.94→0.97
(Poisson-like and *unchanged* across the 4× rate rise). So the rate increase must
arrive **with preserved input fluctuations** — i.e. the drive is delivered in a way
that keeps cells fluctuation-driven (synaptic/network noise that scales with rate),
not a silent DC step. An independent-neuron fixed-σ model can't produce that; a
recurrent network (where higher rates → larger synaptic fluctuations) naturally would.
This is the one place the simplest "feedforward DC drive" picture is incomplete — the
data's constant irregularity across the rate change points to a **fluctuation-scaling
(balanced/recurrent) contribution** even though pairwise correlations stay ~0.

**Bottom line:** with a realistic single-neuron model, **increased effective excitatory
drive to the Vglut2 population** reproduces 5 of 6 CRS signatures cleanly (rate,
dispersion, Poisson timing, flat corr/dim/oscillation) and the 6th (preserved
irregularity) specifies *how* the drive arrives — as scaled fluctuations, not a DC
offset. Heterogeneity, coupling, and adaptation changes are each excluded by a
specific signature. Files: `analysis/13_izhikevich_fit.py`, `results/13_*`,
`figures/13_izhikevich_fit`.

### 3.15 Coupled E–I fit + the dispersion narrowing as a coupling readout (`14`,`15`)
Fit the **coupled balanced E–I Izhikevich network**, testing every rate-raising
intervention from the §12 table (`14_coupled_fit`). Calibrated baseline ≈ Vglut2 ctrl.

**Reachability result:** only **drive↑** and **threshold↓** can raise the E rate to
×3.85 in a controlled way. The synchrony routes (**E–E coupling↑, inhibition↓**)
hit runaway/synchrony *before* reaching the rate; the intrinsic routes
(**heterogeneity, synaptic τ, adaptation**) are too weak to quadruple it from a
low-rate baseline. And the coupled network keeps **CV≈0.8** under drive↑ (vs the
independent model's collapse to 0.59) — recurrent fluctuations scale with rate,
**resolving the §13 over-regularisation caveat**.

**The dispersion narrowing — taken seriously (`15`).** The Vglut2 ctrl→CRS narrowing
(log-SD 0.38→0.24) is **significant**: Levene p=0.010, bootstrap SD-ratio **0.63,
95% CI [0.33, 0.96]** (excludes 1). Earlier I wrongly called it marginal. It is a
hard constraint, and the *tightly-coupled* baseline network **fails** it (drive↑
preserves dispersion, ratio ≈0.84) — because tight balance linearises the f–I so the
operating point barely moves. Scanning coupling strength (with external noise holding
CV≈1 independent of balance; `15_dispersion_coupling`):

| coupling ×default | 1.0 | 0.6 | 0.35 | 0.2 | 0.1 | 0.0 |
|---|---|---|---|---|---|---|
| SD-ratio under drive↑ | 0.84 | 0.76 | 0.74 | 0.69 | 0.69 | 0.69 |

The narrowing **deepens as coupling weakens**, reaching the data's 0.63 only in the
**weak-coupling** regime — where drive↑ pushes cells up the *compressive single-neuron
f–I* (no longer masked by balance) while staying asynchronous (corr≈0, osc low) and
irregular (CV≈0.8). So the significant dispersion narrowing is a **second, independent
signature of weak recurrent coupling**, converging with the flat pairwise correlations.

**Refined mechanism (capstone):** CRS = an increase in **effective excitatory drive
to the Vglut2 population, in a weakly-coupled, fluctuation-driven regime.** That single
account simultaneously reproduces every measured feature: the ×3.85 rate, the
**significant dispersion narrowing** (off the compressive f–I, only visible at weak
coupling), flat correlations / dimensionality / oscillation, and preserved Poisson-like
irregularity. Strong recurrent coupling is excluded twice over (flat correlations *and*
the dispersion narrowing); heterogeneity/synaptic/adaptation changes are excluded by
rate-reachability and the §12 signatures. Files: `analysis/14_coupled_fit.py`,
`analysis/15_dispersion_coupling.py`, figs `14_coupled_fit_heatmap`,
`15_dispersion_coupling`.

**Summary figures (`16_model_summary.py`):** `16a_model_constraints` (the 5 data
signatures any model must reproduce), `16b_mechanism_screen` (the 3-gate ✓/✗ screen —
only drive↑/threshold↓ pass), and `16c_storyboard` (the whole arc in one panel:
data → mechanism screen → dispersion-pins-coupling → conclusion).

### 3.16 Bifurcation analysis — the GSK Izhikevich mean-field (`src/meanfield_izh.py`, `17`)
Built the **Gast–Solla–Kennedy Izhikevich mean-field** (Lorentzian-ansatz reduction of
all-to-all Izhikevich neurons; PRE 107:024306, PNAS 121:e2311885121) — the *analytic
sibling* of the spiking network, using the **same RS-E / FS-I parameters** as `ei_net.py`.
Chose it over the MPR/QIF mean-field (first built in `meanfield.py`) because (i) it is the
reduction of the Izhikevich neuron we actually simulate, (ii) it keeps the compressive
single-neuron f–I our dispersion story rests on, and (iii) it keeps the slow adaptation
variable u — QIF has neither, and the QIF E–I model was inertly asynchronous everywhere.
Equations (per pop, MPR-consistent, verified against PyRates' GSK implementation):
`C ṙ = kΔ/(πC) + k r(2v−v_r−v_t)`, `C v̇ = k(v−v_r)(v−v_t) − π²r²C²/k − u + η̄ + I_syn`,
`u̇ = −a u + d r`. Synaptic gains set to `g_XY = W_XY × in-degree` from `ei_net`.

Located fixed points + Jacobian eigenvalues to trace bifurcations. **Baseline = the
data-inferred WEAK-coupling operating point** (sparse net ⇒ effective coupling ≪
all-to-all; consistent with §15). Findings:
- **Drive ↑** (η_E): rate slides up smoothly with **no bifurcation** — ctrl→CRS (×3.84)
  stays asynchronous. This is the inferred CRS axis.
- **E–E coupling ↑**: crosses a **saddle-node** into a **bistable up-state** (clean
  hysteresis: low stable branch, unstable middle, high branch) at ≈2.3× ctrl coupling.
  This is the *only* nearby bifurcation.
- **Heterogeneity ↓** (Δ_E): **widens** the bistable region (GSK's homogeneity→synchrony
  result — the bistable tongue's left edge is set by coupling, its width grows as Δ falls).
- **Inhibition ↓**: shifts the coupling fold slightly earlier (weakly destabilising);
  otherwise a rate knob like drive.
- No Hopf/oscillatory regime is reachable from the weak baseline (would need much
  stronger coupling).

**Interpretation:** recurrent **E–E coupling sets the dynamical regime**; **drive is
orthogonal to that boundary**. CRS raises the rate ×3.8 by moving *along* the drive axis,
parallel to and away from the saddle-node — which is exactly why the data show a 4× rate
rise with **no** change in synchrony, dimensionality, oscillation, or regularity. The
synchronising knobs (coupling↑, homogeneity↑, disinhibition) would push the population
*across* the bifurcation into a bistable/bursting state the data exclude. This is the
§14/§16 screen re-derived as actual bifurcation geometry. Figures:
`17a_bifurcation_1param`, `17b_regime_maps`, `17c_compass`.

### 3.17 The fig-10 experiment in Izhikevich: single vs multi-parameter, coupled vs uncoupled (`19`–`22`)
Re-ran the §10 "which knob(s) match both the rate shift and the dispersion drop"
experiment in the Izhikevich model, first uncoupled then coupled, ending in a
coupling sweep. This is the cleanest statement of the whole conclusion.

- **Uncoupled Izhikevich (`19`).** Independent noisy RS neurons (fluctuation-driven).
  Single knobs → CRS rate: **drive/threshold over-narrow** (log-SD 0.16–0.17),
  **heterogeneity over-broadens** (0.34), **adaptation can't reach** (6 Hz). The
  two-parameter **drive+Δ↑** fit matches **both** exactly (13.4 Hz, log-SD **0.241**).
- **Coupled E–I network (`20`).** Same experiment with `ei_net`, E–E coupling a real
  knob, baseline calibrated to ctrl (rate, dispersion, low corr). Now **drive
  *preserves* dispersion** (0.38→0.38 — recurrent fluctuations scale with rate, the
  opposite of uncoupled). **E–E coupling is distinct**: it can't reach the rate (runs
  away ~9.5 Hz) and is the only knob that **raises pairwise correlation and
  oscillation**. Heterogeneity/adaptation can't reach the rate (inhibition-stabilised).
  The drive+Δ fit had to *reduce* Δ (opposite sign to §19) and floored at **0.34** —
  can't reach the data's 0.24.
- **Two-parameter search (`21`).** Tried five pairs — drive+Δ, drive+coupling↓,
  drive+inhibition↑, drive+noise↑, coupling↑+inhibition↑ — each fit to (13.4 Hz, 0.24).
  **None reaches 0.24** (all floor at 0.30–0.37). Notably drive+coupling↓ *refuses* to
  cut coupling because that lowers the rate it's raising. So the coupled network has a
  **dispersion floor** above the data set by the recurrent + noise fluctuations.
- **Coupling sweep (`22`).** At each recurrent-coupling scale g — g multiplies **all
  four** weights uniformly (E→E, E→I, I→E, I→I; the whole balanced loop, E/I ratio
  fixed), not the E→I weight specifically — recalibrate a data-matched
  ctrl baseline (only coupling differs) and measure the **minimum achievable dispersion
  at the CRS rate**. It rises monotonically **0.07 (g=0) → 0.35 (g=1)** and **crosses
  the data's 0.24 at g≈0.5**. Below ~half the default coupling the narrowing is
  reproducible; above it, impossible. g→0 recovers the uncoupled §19 fit.

**What this adds.** The across-cell **dispersion narrowing is a second, independent
signature of weak recurrent coupling**, converging with the flat pairwise correlations
(§4/§7): only a network coupled below ~½ the default reproduces both. The mechanism is
unchanged — increased effective excitatory drive to Vglut2 in a weakly-coupled,
fluctuation-driven regime. Figures: `19_izhikevich_combination`,
`20_coupled_izhikevich_combination`, `21_coupled_twoparam_search`, `22_coupling_sweep`
(plus standalone dispersion versions).

### 3.18 Extrinsic GABAergic input distinguishes the CRS mechanisms (`24`)
The resting data can't separate the different ways CRS could raise the Vglut2 rate —
they all just raise it. But they sit in different dynamical regimes, so an inhibitory
perturbation probes them differently. In the coupled E-I Izhikevich net (weak-coupling
ctrl baseline) I built ctrl + three CRS states — **drive↑** (more feed-forward current),
**E–E coupling↑** (stronger recurrent W_EE), and **drive+Δ** (the data-consistent joint
fit: raises the rate *and* narrows dispersion to log-SD≈0.24 by lowering threshold
heterogeneity Δ, 7.65→1.93, §19/§23) — then delivered the **same** GABAergic current
step (−55 pA to E, 800–1400 ms) to each (`24_gaba_rasters`, `24_gaba_response`).

*Disinhibition is deliberately excluded as a CRS model:* it would require weakening
inhibitory weights, but Vgat firing is **unchanged** in CRS (§2), so the data don't
support it. drive+Δ, by contrast, touches only the E cells (drive + heterogeneity) and
leaves inhibition intact — and it's the one mechanism that fits both the mean shift and
the dispersion narrowing.

**Result — fractional suppression during the pulse (same input):**

| state | pre-rate | during pulse | suppression |
|---|---|---|---|
| ctrl | 3.5 Hz | 0.5 | 86% |
| **CRS: drive↑** | 12.8 | 3.2 | **75% (least — robust)** |
| **CRS: E–E coupling↑** | 8.3 | 0.5 | **94% (most — collapses)** |
| **CRS: drive+Δ** (data-consistent) | 13.7 | 2.3 | **83% (robust)** |

The dose–response (rate vs GABA amplitude) separates them cleanly: the two **drive-based
states (drive↑, drive+Δ) resist inhibition** (shallow curves, keep firing even at
−110 pA), while **E–E coupling↑ collapses** steeply to ~0 (tracking ctrl).

**Interpretation.**
- **Drive-based states are robust**: the elevated rate is held by a strong feed-forward
  current; GABA offsets part of it but the drive persists — a stable, high-set-point
  regime. This includes the data-consistent drive+Δ model.
- **Coupling↑ is hypersensitive / regenerative**: the rate is self-sustained by
  recurrent excitation, so once GABA pushes E below the loop's self-sustaining
  threshold the loop unravels and firing collapses far more than the input alone
  predicts — the signature of a recurrently-sustained (near-critical) state.

**Testable prediction.** Deliver GABAergic input to MPOA (opto-activate GABAergic
afferents, or a GABA-A agonist) and measure the Vglut2 suppression: *graded, resistant*
suppression ⇒ feed-forward drive (incl. the data-consistent drive+Δ); *near-complete,
disproportionate collapse* ⇒ recurrent coupling. So a perturbation that the resting data
can't distinguish becomes diagnostic of the mechanism — and, given the data favour
drive+Δ, the prediction is that MPOA Vglut2 should **resist** exogenous inhibition.

*Caveats:* coupling↑ only reached ~8 Hz before instability (§20) so its pre-rate is
lower — the comparison is fractional; GABA is modelled as a hyperpolarising current
step (a conductance/shunting model would add divisive effects but the regime
distinctions should hold); one network seed.

### 3.19 What the GABA pulse does to network *structure* (`25`)

Same four states as §24, but instead of the rate we ask what the pulse does to the
E/Vglut2 population's collective statistics — mean pairwise correlation, variance of
pairwise correlations, and dimensionality (participation ratio) — measured in three
equal windows (before / during / after), pooled over 6 seeds. Metrics computed on a full
NE×time binned matrix (10 ms bins, 25-cell subsamples, as in the resting-state analysis).

**Result: the second-order structure is essentially invariant.** Mean pairwise
correlation sits at **≈0 in every state and every window** (the only whisper is
coupling↑ at rest, ~0.004, from the extra E→E recurrence — and it vanishes under the
pulse); the pairwise-correlation SD stays at its finite-sample floor; and
**dimensionality stays flat and near-maximal (PR/N ≈ 0.65)** throughout. The GABA input
does **not** synchronise the network or collapse its dimensionality, even when it drives
the rate to near-silence.

**Where the mechanism signal actually lives: rate and active-cell fraction.** During the
pulse the active fraction tracks §24's rate suppression — the data-consistent **drive+Δ**
keeps the most cells firing (**~57%**, from a near-saturated 97% at rest, since the low
heterogeneity homogenises the population), **drive↑ ~40%**, and **E–E coupling↑ collapses
to ~12%**. So the pulse *thins the active population* by a mechanism-dependent amount
without restructuring who-correlates-with-whom.

**Why this matters.** It's a control on the whole coupling story: in the weakly-coupled
regime that fits the data (flat correlations, near-max dimensionality, §4/§7/§22),
inhibition can't manufacture synchrony — there's no strong recurrent loop for it to
engage — so it rules out a "recurrent collapse → synchronised burst" reading and
confirms the discriminator is **first-order** (rate / fraction active), not correlation
structure. Figure: `25_gaba_network_structure`.

*Caveats:* correlation SD and PR are noise-limited over the short (450 ms) windows even at
10 ms bins — the robust readouts are the (unbiased) mean correlation and the active
fraction; a moderate-coupling network would be expected to break this invariance.

### 3.20 Time-evolving, 2-D GABAergic input (`26`, `27`)

§24/§25 used a constant, spatially-uniform −55 pA step — a **rank-1, DC** input. That is
*why* §25's structure was invariant: a constant common input shifts the mean but injects
no shared temporal fluctuations, and correlation/PR measure temporal covariance. Here the
input is made time-evolving and low-dimensional:
`I_gaba,i(t) = DC + Σ_{k≤D} u_k,i·s_k(t)`, with `s_k` independent OU signals (τ=50 ms,
σ=30 pA) and `u_k` orthogonalised zero-mean spatial patterns over E. D=0 is the §24 DC
step; D=1 is rank-1 fluctuating; D=2 is the rank-2 ("2-D") input. Same input to every state.

**Result 1 — yes, things change; the §25 invariance was an artifact of the DC input.**
During a time-evolving pulse, pairwise correlations rise from ~0 to **0.02–0.06** and
dimensionality falls from ~0.65 to **0.48–0.62** (`27_gaba_dynamic_structure`); both
recover after the pulse. `27_gaba_dynamic_trajectories` is the Fig-25 before/during/after
view for the rank-2 input — the correlation and dimensionality panels, *flat* under the DC
input (§25), now show a clear during-pulse peak/dip. A shared *fluctuating* input adds
common variance, which is exactly what these metrics see.

**Result 2 — 2-D vs 1-D: the population inherits the input's dimensionality.** The rank-2
input gives **higher dimensionality and lower peak correlation** than rank-1 (e.g. ctrl
corr 0.048→0.032, dim 0.49→0.53; coupling↑ corr 0.058→0.042, dim 0.48→0.51): a rank-2
input spreads the shared variance across two modes, so pairwise correlation is diluted and
PR sits higher than under a single common mode. So the *number* of input dimensions is
read out in the network's correlation/dimensionality, not just its presence.

**Result 3 — the mechanism fingerprint now shows up in structure too.** The change is
mechanism-graded: **E–E coupling↑ amplifies the shared input the most** (largest
correlation rise, largest dimensionality drop) — recurrent excitation regeneratively
amplifies common input — while the data-consistent **drive+Δ is the most rigid** (corr
barely leaves 0, dim stays ~0.62), with drive↑/ctrl in between. Under a DC input the
mechanisms separated only in rate/active-fraction (§25); under a *structured* input they
also separate in second-order structure. Consistently, input-tracking (R² of the
population rate on the signals, `26_gaba_dynamic_response`) is highest for the
feed-forward drive states and lower for coupling↑ and the saturated drive+Δ; and the mean
suppression drops from DC→1-D→2-D as the fluctuating input intermittently releases
inhibition (`26_gaba_dynamic_rasters` shows the populations modulating with the signal).

**Takeaway / prediction.** With naturalistic (time-varying) inhibitory input, the CRS
mechanisms become distinguishable by *correlation and dimensionality*, not only by mean
rate — and specifically, a recurrent-coupling CRS would show a much larger input-driven
rise in Vglut2 correlations than a feed-forward (drive/drive+Δ) CRS.

*Caveats:* input-tracking uses a same-bin regression (ignores response lag, so R² is a
lower bound); OU input with one spatial-pattern draw per seed; PR still noise-limited but
the DC→dynamic contrast is large and consistent across 6 seeds.

### 3.6 Caveats & next steps
- **n = 1 animal/group**: every p-value above is cell-level and
  pseudoreplicated; treat as effect-size estimates / hypotheses, not population
  inference. Highest priority is **more animals** so a proper mixed-effects
  model (random effect of animal) can be fit.
- Nontagged neighbours moved less consistently (vgat ctrl nontagged were notably
  quiet, 2.8 Hz) — a within-session E/I-balance index per animal would help once
  more animals exist.
- Possible follow-ups: finer-timescale cross-correlograms (±50 ms) for
  monosynaptic E→I coupling; burst-structure metrics (intra-burst rate, spikes
  per burst); rate-matched burst comparison to confirm bursting isn't a trivial
  consequence of higher rate.
