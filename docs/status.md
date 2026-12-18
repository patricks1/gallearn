# Project status: overview

Living summary of where this project stands. See [sSFR experiments](status_sfr.md) for the full sSFR regression experiment log, [fgas and fdm experiments](status_fgas_fdm.md) for the fgas and fdm log, and [mtot_rhalfstar experiments](status_mtot_rhalfstar.md) for the enclosed-mass log. This file is the entry point: current results, the key cross-target finding, and links forward.

## Current flagship models

Best val R² and intuitive-space MAE at best checkpoint, two seeds, from the most recent clean experiment per target. MAE units differ by target (dex for avg_sfr and mtot_rhalfstar, raw fraction for fgas/fdm), so MAE does not compare across targets. The galfiltered and unfiltered rows are different val populations and do not compare either; note that the galfiltered models reach lower R² yet smaller MAE, the variance artifact described in the [fgas and fdm log](status_fgas_fdm.md).

**Galfiltered.** R² is intuitive-space (in.sp) for every row, which is the one metric comparable across targets. For fgas and mtot_rhalfstar it equals scaled-space R² because those scalings are linear. For avg_sfr the two differ only slightly, since asinh scaling is not exactly logarithmic. fdm sits well below its scaled logit R² of about 0.46, not because that number is wrong but because the logit training space weights the packed near-1 tail heavily while intuitive fraction space does not.

| target | architecture | head | head params | backbone params | in.sp R² (s42) | in.sp R² (s7) | in.sp R² (mean) | MAE (s42) | MAE (s7) | MAE (mean) | source |
|--------|--------------|------|-------------|-----------------|----------|---------|-----------|-----------|----------|------------|--------|
| avg_sfr | ResNet | small (128..8) | 28,145 | 310,960 | 0.368 | 0.394 | 0.381 | 0.192 dex | 0.189 dex | 0.190 dex | [galfiltered avg_sfr][galfiltered-avgsfr] |
| fgas | ResNet | tiny (32/16/8/4) | 4,985 | 310,960 | 0.520 | 0.509 | 0.515 | 0.0175 | 0.0173 | 0.0174 | [galfiltered fgas/fdm][galfiltered-runs] |
| fdm | ResNet | small (128..8), logit | 28,145 | 310,960 | 0.233 | 0.240 | 0.236 | 0.0355 | 0.0357 | 0.0356 | [galfiltered fgas/fdm][galfiltered-runs] |
| mtot_rhalfstar | ResNet | tiny (32/16/8/4) | 4,985 | 310,960 | 0.8218 | 0.8096 | 0.8157 | 0.3131 dex | 0.3107 dex | 0.3119 dex | [galfiltered mtot_rhalfstar][galfiltered-mtot] |

**Unfiltered.** R² is intuitive-space (in.sp) for every row. For fgas and fdm it equals scaled-space R² because both ran under plain standardization, which is linear. For avg_sfr the asinh scaling makes intuitive-space R² run a little below scaled-space.

| target | architecture | head | head params | backbone params | in.sp R² (s42) | in.sp R² (s7) | in.sp R² (mean) | MAE (s42) | MAE (s7) | MAE (mean) | source |
|--------|--------------|------|-------------|-----------------|----------|---------|-----------|-----------|----------|------------|--------|
| avg_sfr | ResNet | minimal (64/32) | 10,625 | 310,960 | 0.280 | 0.267 | 0.273 | 0.235 dex | 0.240 dex | 0.238 dex | [capacity sweep][head-sweep-sfr] |
| fgas | ResNet | minimal (64/32) | 10,625 | 310,960 | 0.6228 | 0.6154 | 0.619 | 0.0367 | 0.0359 | 0.0363 | [head-size sweep][head-sweep-new] |
| fdm | ResNet | minimal (64/32) | 10,625 | 310,960 | 0.7631 | 0.7694 | 0.766 | 0.0641 | 0.0658 | 0.0650 | [head-size sweep][head-sweep-new] (pre-logit) |

## Project status: the vmap carries the signal (2026-09-08)

The first real experiments on the new targets landed a result that outranks everything else measured on them. Gas fraction and dark-matter fraction both look easy compared to sSFR, at val scaled-space R² ~0.62 and ~0.77 against an sSFR ceiling of ~0.31 (all pre-logit plain_std models). Both numbers come entirely from one input channel. Zero the velocity map and performance on both targets falls to zero, reproducibly, on both seeds (scaled-space R²):

| target | seed | with vmap | vmap zeroed | change |
|---|---|---|---|---|
| fgas | 42 | 0.6150 | -0.0000 | -0.6151 |
| fgas | 7 | 0.6110 | 0.0062 | -0.6049 |
| fdm | 42 | 0.7585 | 0.0008 | -0.7577 |
| fdm | 7 | 0.7728 | 0.0048 | -0.7680 |

Not degraded, gone. The three ugr bands contribute nothing this pipeline can measure on either target. The ablated models still train (their train loss falls), so nothing crashes; they simply learn nothing that transfers to val galaxies. For fdm the ablated network lands below the mass-and-size scalar baseline of 0.354, even though it receives Re directly and could in principle read stellar mass off the ugr brightness.

What the vmap actually contains explains why this matters. `UCITools`' `vel_map.calc_vmap` builds a gas column-density map, keeps only bins above `min_cden`, and writes NaN elsewhere:

    mask = cden_map >= min_cden
    vmap = np.where(mask, v_y_colormap, np.nan)

`LazyGalaxyDataset` then turns those NaNs into zeros. So the channel bundles two different things. Its non-zero footprint is a map of where this galaxy holds gas above a threshold, and the values inside that footprint are gas kinematics tracing the gravitational potential.

Those two components carry very different weight for the two targets. Predicting gas fraction from the extent of a gas map approaches circularity, since the input derives from the same physical quantity as the target. Predicting dark-matter fraction from a velocity field is instead what rotation curves have done for decades, so it may be real kinematic mass modeling rather than leakage. The current ablation cannot separate these, because zeroing the channel destroys the footprint and the kinematics together.

Either way, one claim is already ruled out. These are not results about what galaxy images show. Photometry contributes nothing here. Any framing of this work should say that gas velocity maps predict these quantities, not that images do.

The mask-only experiment below resolves this. It replaces the velocity
values with a binary gas-presence mask, keeping the footprint but
destroying kinematics. The result is unambiguous: for fgas and fdm the mask alone beats the full
vmap, and for mtot_rhalfstar it nearly matches it.
Only avg_sfr shows a real gap, confirming that kinematics carry additional
signal for star formation rate but not for the other three targets.


### Mask-only ablation: the signal is in the gas footprint (2026-11-30)

The mask-only experiment ran on all four galfiltered targets at two seeds
each. It replaces channel 3 with a binary gas-presence mask (1.0 where
gas, 0.0 elsewhere), keeping the spatial footprint of gas above the
column-density threshold but stripping all velocity information. Each
target used minimal except mtot_rhalfstar (tiny), so every baseline
comparison is head-matched. See the
per-target logs for details and run names.

Val scaled-space R² at best checkpoint (fdm in logit space):

| target | head | base s42 | base s7 | mask-only s42 | mask-only s7 | Δ mean |
|--------|------|----------|---------|---------------|--------------|--------|
| fgas | minimal | 0.5203 | 0.5092 | 0.5293 | 0.5304 | +0.015 |
| fdm (logit) | minimal | 0.4611 | 0.4483 | 0.4742 | 0.4833 | +0.025 |
| mtot_rhalfstar | tiny | 0.8573 | 0.8608 | 0.8539 | 0.8359 | -0.014 |
| avg_sfr | minimal | 0.338 | 0.367 | 0.2831 | 0.2930 | -0.065 |

(avg_sfr baselines are from the head-size sweep; the small-head seed7 run
reached 0.392 and seed42 does not exist in models_dir.)

**Findings.** For fgas and fdm, mask-only matches or exceeds the
baseline. The binary gas-presence footprint carries at least as much
predictive power as the full velocity map. Kinematics add nothing, and
the kinematic information may even introduce noise that hurts slightly.
For mtot_rhalfstar, mask-only reaches mean 0.845 versus baseline 0.859, a
gap of 0.014 that is small and consistent with the footprint accounting
for most or all of the signal. For avg_sfr, mask-only is clearly below
baseline (mean gap about 0.065), indicating that velocity information
contributes real signal for predicting star formation rate.

The result sharpens the vmap finding. The vmap channel encodes two
things: where gas column density exceeds a threshold (the footprint), and
the velocity values inside that footprint. For fgas, fdm, and likely
mtot_rhalfstar, the footprint alone explains essentially all predictive
power. For avg_sfr, kinematics contribute on top of the footprint. The
photometric bands still contribute nothing across all targets.

Three directions remain open:

1. Remove the minimum column-density threshold from the vmap construction
   to test whether kinematics from lower-density gas carry additional
   signal the current threshold discards.
2. The mask-only result is itself a positive finding: a binary map of
   where gas column density exceeds a threshold predicts gas fraction,
   dark-matter fraction, and enclosed stellar mass almost as well as the
   full velocity map, using a quantity observers can access with resolved
   gas surveys without kinematic spectroscopy.
3. Check whether the simulation allows isolating specific gas phases
   (e.g. atomic HI, molecular) to produce a column-density map that
   corresponds more directly to what a real survey measures, which would
   strengthen the observational accessibility claim.

<!-- Section links -->


[backbone-dropout]: status_sfr.md#dropout-placement-dropout-in-the-backbone-2026-07-20
[head-sweep-new]: status_fgas_fdm.md#head-size-sweep-on-the-new-targets-2026-09-08
[head-sweep-sfr]: status_sfr.md#capacity-sweep-head-width-2026-07-19
[galfiltered-avgsfr]: status_sfr.md#galfiltered-training-avg_sfr-2026-10
[galfiltered-runs]: status_fgas_fdm.md#galfiltered-training-first-runs-2026-10
[galfiltered-mtot]: status_mtot_rhalfstar.md#head-size-sweep-galfiltered-2026-11-23
