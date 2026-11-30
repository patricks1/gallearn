# GalLearn

Predict star formation in FIREbox galaxies from mock images with a
hurdle model: a CNN classifier separates quenched galaxies (a
structural zero in specific star formation rate) from star-forming
ones, then a second CNN regresses specific star formation rate
(sSFR) on the star-forming subset alone. The hurdle model is the
whole point of GalLearn's design, not an implementation detail, see
"Hurdle model" below.

GalLearn turns simulated galaxy images (plus stellar velocity maps and
Sersic radii) into an HDF5 training set and trains the classifier and
the regressor on it.

## Project status: reopened (2026-08-25)

The sSFR hurdle model below is complete, and its investigation is
closed. The classifier works well (val F1 ≈ 0.97) and stays as
documented below. The regressor reaches a real, reproducible signal
well above a trivial mass/size baseline (val R² ≈ 0.28-0.31), but a
long, controlled investigation (architecture capacity in both
directions, regularization, learning rate, pretraining, projection
count, target-window choice, color/photometry) found no lever that
pushes it meaningfully higher. The most defensible explanation is
that this is close to the images' real information limit for a 1 Gyr
sSFR target: real star formation is bursty on sub-Gyr timescales in a
way a single snapshot image cannot resolve, established directly (not
just inferred by elimination) via a multi-window sSFR comparison. See
`docs/status.md`'s "Project status: concluded" section for the full
evidence and reasoning behind each closed lever.

The project itself isn't done, though. It is pivoting to other galaxy
properties instead of continuing to press on sSFR. The candidates are
gas fraction (the current starting point), dark-matter fraction,
dark-matter distribution (e.g. density slope within 1-2 Rvir),
dynamical mass, perturbation index, color gradient, and unsupervised
classification. See `docs/status.md`'s "Project status: reopened"
section for the current list and status. Everything else in this
README describes the sSFR pipeline as built. It remains accurate
reference documentation, and much of the dataset-build, splitting,
and training infrastructure below carries over to the new targets.

## Hurdle model

A meaningful fraction of galaxies have essentially no recent star
formation: their sSFR isn't a small positive number, it's a
structural zero. Mixed in with the rest, whose sSFR spans a wide,
roughly continuous range, that's the textbook setup for a hurdle
model: a classifier decides whether a galaxy sits in the zero regime
at all, and a separate regressor only has to predict a continuous
value for the galaxies that pass that gate.

GalLearn's two-task split (classify quenched vs. star-forming, then
regress sSFR only on the star-forming subset) is exactly this. It
isn't two unrelated tasks sharing a repo. A single regressor trained
on the whole population would have to compromise between correctly
predicting a hard zero for quenched galaxies and getting the
continuous shape right for the rest, especially since sSFR targets
go through an asinh transform that handles zero poorly. Splitting
the problem this way lets each stage do one job.

The classifier's "quenched" boundary is fixed at a 1 Gyr sSFR window
(`avg_sfrs_1.0Gyr_no_bound_filter.csv`) and stays there regardless of
what timescale the regressor targets. Collapsing both stages onto a
shorter window would blur two physically different populations
together under one "quenched" label: galaxies with no real recent
star formation, and galaxies that are actively star-forming but
happened to be between bursts during a short window. `docs/status.md`
documents a since-concluded investigation into whether the regressor
specifically benefits from a shorter-window target on the
star-forming subset the 1 Gyr classifier already selects, a nested
question about regressor-target noise, not the classifier's boundary.
It didn't: a direct 0.3 Gyr target made generalization worse, not
better, evidence that regressor's ceiling reflects genuine
sub-Gyr burstiness in star formation rather than the 1 Gyr window
hiding information a shorter one would expose.

The repo spans two languages:

- **Julia** builds the training dataset (`src/`, `scripts/*.jl`).
- **Python** defines and trains the network (`gallearn/`).

## Pipeline

1. **Generate inputs** (on Greenplanet).
   - Mock band images per galaxy and projection.
   - Sersic fits giving the effective radius `Re` per projection
     (`scripts/gen_octant_shapes.py`; host/satellite shape CSVs).
   - Average star formation rates (`scripts/gen_sfrs.jl`).
2. **Build the dataset** (Julia). `scripts/build_dataset.jl <target>`
   reads the images, velocity maps, and shape/target tables and writes
   one HDF5 file: the image tensor `X` (image bands plus a velocity-map
   channel), the targets as `ys_sorted`, and `Re`. One dataset holds one
   target (see "Targets" below).
3. **Split the dataset** (Python). Lock the dataset by content hash,
   create or top up the locked test set, and write a train/val split
   (see "Splitting the dataset" below).
4. **Train** (Python). Load the HDF5 dataset and the train/val split,
   and train the CNN.

## Configuration

Runtime paths (image directories, vmap directory, shape CSVs, dataset
name, ...) live in an INI file in your home directory, outside the repo.
Julia and Python locate it differently.

**Julia** (`src/GalLearnConfig.jl`) walks up from the active project and
uses the `name` field of the nearest ancestor `Project.toml`, reading
`~/config_<name>.ini`. The root project is `name = "GalLearn"`, and
sub-projects like `scripts/` deliberately omit `name`, so they inherit
it: `~/config_GalLearn.ini`. There is no environment-variable override.

**Python** (`gallearn/config.py`) checks the `GALLEARN_CONFIG`
environment variable first; if set, it reads that path (CI uses this, via
`conftest.py`, which points it at `.github/config_ci.ini`). Otherwise it
reads `~/config_<conda-env>.ini` (just `~/config.ini` in the base env),
creating it with Greenplanet defaults if it does not exist.

These two schemes produce different filenames, so you have to reconcile
them by hand. In the `gallearn` conda env, Python looks for
`~/config_gallearn.ini` while Julia looks for `~/config_GalLearn.ini`.
Create the config under one name and symlink the other to it yourself so
both read the same file:

    # create and edit ~/config_gallearn.ini, then:
    ln -s ~/config_gallearn.ini ~/config_GalLearn.ini

If you also use UCITools, do the same for it:

    ln -s ~/config_uci_tools.ini ~/config_UCITools.ini

The INI supports `${section:key}` interpolation, e.g.
`dataset = ${paths:dataset}`.

Note: because Python keys the filename off the active conda environment,
keep that environment name consistent across runs, or you will end up
reading (or auto-creating) a different config file.

`project_data_dir` and `models_dir` are the two keys for bulk storage.
Datasets (HDF5) live under `project_data_dir`. Checkpoints live under
`models_dir`, which `train.py` writes as
`<models_dir>/<run_name>/checkpoint_epoch*.pt`. They are separate keys,
so the two can sit on different disks, for example a local SSD for
datasets and an external volume for checkpoints. When the loaded config
omits `models_dir`, `config.py` fills it with the same default it uses
for `project_data_dir` (`~/data` under the base env).

## Targets

One dataset holds one target. `scripts/build_dataset.jl` takes which
target to build as its argument, and records it in the finished HDF5's
root attributes (`tgt_type`, plus a `tgt_source` naming the file the
values came from), so a dataset says for itself what it holds:

    julia --project=scripts scripts/build_dataset.jl fgas

The trainable targets are:

| target | source | population |
|---|---|---|
| `avg_sfr`, `sfr` | `avg_sfrs_*.csv` | star-forming subset |
| `fgas` | `firebox_summary_stats.csv` | all galaxies |

`gallearn/target_specs.py` holds one spec per target, covering
everything that varies between them: which rows to train on, how to
scale the values and undo that scaling, whether the hurdle classifier
applies, and how to label a plot axis. Adding a target means adding a
spec and a `REGISTRY` entry there, plus a branch in `src/Dataset.jl`
that reads its source column. The rest of the pipeline does not
branch on the target.

`--task classifier` only applies to a target with a structural zero,
i.e. sSFR, whose quenched galaxies are the hurdle's whole point. Gas
fraction is continuous (about 1.5% of galaxies sit at exactly zero,
fully gas-stripped, which is too few to hurdle on), so it trains a
regressor over every galaxy and rejects `--task classifier`.

Training reads the target from the dataset's own attributes. A dataset
built before those attributes existed has none, so training against
one requires naming its target with `--target`; passing `--target` for
a dataset that does declare its own is an error rather than a
redundant agreement check.

## Building the dataset

The build runs as a Slurm job. `scripts/build_dataset.jl` spawns
Distributed workers to read the HDF5 image files in parallel, assembles
the image tensor, attaches each galaxy's velocity map and Sersic radius,
and writes the training HDF5.

### System image (fast worker startup)

Loading the heavy Julia stack (Plots, PyCall, DataFrames, HDF5, ...) in
every worker is slow. `scripts/build_base_sysimage.jl` bakes those
dependencies into a portable base system image but leaves GalLearn,
UCITools, and Revise out, so editing those packages never invalidates the
image. Build it on a compute node under the juliaup Julia:

    julia --project=scripts scripts/build_base_sysimage.jl

Then run `build_dataset.jl` with that image loaded (`-J`), and have the
run pass the image to every worker via `--sysimage`, so no worker
recompiles the baked dependencies.

### Submitting

Slurm submission scripts are cluster-specific and are kept out of the repo
(as are the machine-specific sbatch wrappers that build the system
image). A submission script for `build_dataset.jl` should:

- pin `~/.juliaup/bin/julia` (the system image must load under the Julia
  that built it),
- rebuild the image if `Manifest.toml` or `build_base_sysimage.jl` is
  newer than it,
- cap the worker count with an `NWORKERS` variable, and
- run `build_dataset.jl` with `-J <sysimage>`.

Memory note: each worker is a full Julia process (~2 GB), so `NWORKERS`
times that footprint must fit node RAM. Too many workers swap-thrash the
node; lower `NWORKERS` on memory-light nodes rather than raising `--mem`
past what the node has.

## Splitting the dataset

Training never sees a plain random split. A locked, stratified test set
holds out a fixed set of galaxies permanently, and every training run
consumes a separate, explicit train/val split file, so a run's exact
train/val galaxies are always traceable to one JSON file rather than a
seed.

Splitting keys galaxies by id, not by HDF5 row index, since
`src/Dataset.jl`'s `load_images` assembles its file list from unsorted
directory listings, so a given row index can point at a different
galaxy after a rebuild under the same filename. To catch that, lock
every dataset by content hash first:

    python scripts/lock_dataset.py --dataset <dataset filename>

This records the dataset file's sha256 under `dataset_hashes/` in the
repo. `gallearn.splitting` and `gallearn.train` refuse to run against a
dataset that has no lock yet, or whose current content no longer
matches its lock (`gallearn/dataset_lock.py`).

With the dataset locked, create or top up the locked test set:

    python scripts/split.py test-lock --dataset <dataset filename>

This draws galaxies into the test set with stratified sampling on
stellar mass and sSFR, so the locked set tracks the population's
mass/SFR distribution rather than a plain random draw. Locking is
append-only: rerunning it later, after the dataset has grown, only
ever adds newly eligible galaxies on top of the existing lock, never
reassigning or dropping one already locked. Each run writes a new,
immutable `splits/test_lock_v<N>.json` rather than editing the
previous version. The test lock excludes every projection of a locked
galaxy from training, not just the specific rows present when the
galaxy first entered the lock.

`test-lock` only finds something new to add when:

- the dataset contains galaxy ids it didn't contain before, or
- you raise `--test-fraction` above what's currently locked.

Rebuilding the dataset with only new projections of galaxies already
present, locked or not, gives `test-lock` nothing new to select:
`test-lock` skips a galaxy already in the lock, and for a galaxy not
yet locked, a previous run already counted it toward its stratum's
target, so the same `--test-fraction` won't pull it in either.

If you need more test rows, you need to expand image generation to
accept more viewing directions, Sersic-fitting
those new images (`scripts/gen_octant_shapes.py`), and rebuilding and
re-locking the dataset (`scripts/build_dataset.jl`). Any such new
rows would land in test automatically, without a `test-lock` rerun,
since `scripts/split.py split` only pulls rows for the galaxies a
split's `train_galaxies`/`val_galaxies` lists actually name.

Then write a train/val split over whatever galaxies the test lock
excludes:

    python scripts/split.py split --dataset <dataset filename>

This writes `splits/split_<name>.json`. `--split-name` sets `<name>`
explicitly; omit it and `<name>` defaults to `<dataset filename's
stem>_v<N>`, N one more than the highest existing split version for
that dataset in `splits/`. A split is not stratified, and unlike the
test lock's single growing lineage, several splits are meant to be
simultaneously current: each is an independent random train/val
partition of the same non-locked galaxies, one per experiment, and
none supersedes another (rerun, or pass a different `--split-name`,
to get another one). Once written, a split file is immutable, since a
checkpoint or a resumed run may already reference it;
`scripts/split.py split` refuses to overwrite a split file that
already exists at the target name.

## Training the network

The network takes the image tensor (bands plus velocity map) and the
Sersic radius `Re` as a late-stage auxiliary input.

`scripts/train.py` is the unified training entry point. It parses the
command line and calls `gallearn.train.main()`, which selects the task
and architecture and covers all four combinations:

- `--task classifier` — star-forming vs quenched (BCE loss, F1 metric).
  Only applies to sSFR; see "Targets" above.
- `--task regressor` — the dataset's target over whichever galaxies
  that target's spec considers valid (MSE loss, scaled targets).
- `--model standard` — torchvision ResNet-18 backbone (`StandardNet`).
- `--model resnet` — the custom ResNet from `cnn.py`.

`--split <path>` names a train/val split JSON from `scripts/split.py
split` (see "Splitting the dataset" above) and is required on a fresh
run. The split file's own recorded `dataset_path` determines which
dataset the run trains against by default.

`--dataset <filename>` overrides that. A split file records only which
galaxies go in train and which in val, so the same partition works
against any dataset containing those galaxies, whatever target it
holds. Pointing an existing split at a new target's dataset therefore
trains on exactly the same galaxies as the runs it should be compared
against, without a redrawn split, and leaves the split file itself an
unedited record of the dataset it was built from. The overriding
dataset needs its own lock (`scripts/lock_dataset.py`).

`--resume <checkpoint>` reuses everything about the original run
instead of taking it again on the command line: dataset, split,
train/val row indices, task, model architecture, run name, wandb run
(if any), batch size, lr, seed (plus the exact saved RNG state of
`train_loader`'s shuffling, so a resumed run draws the same next
shuffle an uninterrupted run would have, rather than perturbing a
converged model with a differently-ordered epoch), whether a
scheduler is used, and `--pretrained`. `--resume` rejects every one
of `--split`, `--dataset`, `--target`, `--task`, `--model`,
`--run-name`, `--wandb`, `--batch-size`, `--lr`, `--seed`,
`--no-scheduler`, and `--pretrained` if any is also given, so a
resumed run can never silently continue under different settings than
the run it's continuing. `--epochs` is
the one exception: it's how many further epochs to run from wherever
the checkpoint left off, so it's expected to vary freely on each
resume.

`--pretrained` only affects `--model standard`: it starts the
ResNet-18 backbone from ImageNet weights instead of a random init.
`cnn.ResNet` has no pretrained option, since it isn't a standard
torchvision architecture with published weights.

Other options include `--epochs`, `--batch-size`, `--lr`, `--seed`,
`--wandb {n,y}`, `--run-name`, `--resume <checkpoint>`, and
`--no-scheduler`. It handles checkpoint save/resume, a
ReduceLROnPlateau scheduler, and optional Weights & Biases logging.

Run it as:

    python scripts/train.py --task classifier --model standard \
        --split splits/split_<name>.json

`gallearn/train.py` exposes the training logic as a plain, importable
`main()` with no argparse, so it can also be driven from a notebook or
REPL via `gallearn.train.main(...)`. `cnn.py` holds the model
definitions (`StandardNet`, `ResNet`, `BasicResBlock`) that `train.py`
imports.

## Tests

`pytest` runs the Python test suite. `conftest.py` sets `GALLEARN_CONFIG`
to `.github/config_ci.ini`, so tests use the CI fixtures automatically
without any manual environment setup.
