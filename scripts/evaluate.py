"""
Generate a PDF report visualizing a trained checkpoint's performance
on a split's val set.

Slides
------
1. Classifier: confusion matrix. Regressor: ground-truth-vs-
   prediction scatter, color-coded by stellar mass.
2. Regressor only: residuals histogram (training space and
   intuitive space).
3+. Sample val images (RGB composites) with true/predicted labels.

The report goes in its own directory, named after the pdf's base
name and nested inside the run's model directory. Alongside the pdf,
the regressor writes standalone PNGs of each individual panel (the
scatter plot, and each residuals histogram), not the whole figure,
so single panels can be dropped into slides or papers.

Read-only: no optimizer, no training loop, no wandb.
"""
import argparse
import json
import os
import pathlib
import re
import sys

import h5py
import matplotlib.backends.backend_pdf
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
import numpy as np
import torch
import torch.nn as nn

import gallearn


def build_report_basename(run_name, seed, note=None):
    """
    Build the eval report's base name from the run name and an
    optional note.

    The base name is the run name prefixed with 'eval_', for example
    'eval_fdm_head-minimal_seed7'. A note, when the caller supplies
    one, goes just before the run name's seed token, so run name
    'fdm_head-minimal_seed7' with seed 7 and note 'galfiltered-split'
    yields 'eval_fdm_head-minimal_galfiltered-split_seed7'. The seed
    comes from the checkpoint rather than a pattern match on the name,
    so a literal '_seed<seed>' locates the split point exactly. When
    the run name lacks that token (or seed is None, on an older
    checkpoint that never recorded one), the note goes on the end
    instead. This base name serves as both the report directory's name
    and the pdf's stem.
    """
    core = run_name
    if note:
        token = '_seed{0}'.format(seed) if seed is not None else None
        idx = run_name.rfind(token) if token else -1
        if idx != -1:
            core = run_name[:idx] + '_' + note + run_name[idx:]
        else:
            core = run_name + '_' + note
    return 'eval_' + core


def save_axes_png(fig, axes, path):
    """
    Save a PNG cropped to just `axes` (a list of Axes), with their
    labels, ticks, and titles, rather than the whole multi-panel
    figure. Pass a panel's colorbar axes alongside it to keep the
    colorbar in the crop.
    """
    fig.canvas.draw()
    bbox = matplotlib.transforms.Bbox.union(
        [ax.get_tightbbox() for ax in axes]
    )
    extent = bbox.transformed(fig.dpi_scale_trans.inverted())
    # Pad the crop by 0.1 inch on all sides. get_tightbbox is exactly
    # tight, so without this margin the y-axis label sits flush against
    # the left edge and anti-aliasing can shave it off.
    fig.savefig(path, bbox_inches=extent.padded(0.1), dpi=150)


def infer_head_widths(model_state_dict):
    """
    Infer model.head's per-layer widths directly from a checkpoint's
    own weights, rather than trusting create_model's hardcoded
    defaults.

    Some experiments (e.g. the heteroscedastic regression head in
    docs/status.md) built their model by monkeypatching create_model
    to shrink the head width or change N_out_channels; train_config
    never recorded those ad hoc changes, so create_model alone can't
    reconstruct them.

    Parameters
    ----------
    model_state_dict : dict

    Returns
    -------
    widths : list of int
        Output width of each Linear layer in model.head, in order.
        The last entry is N_out_channels.
    """
    indices = sorted(
        int(m.group(1))
        for k, v in model_state_dict.items()
        for m in [re.match(r'^head\.(\d+)\.weight$', k)]
        if m is not None and v.dim() == 2
    )
    return [
        model_state_dict['head.{0}.weight'.format(i)].shape[0]
        for i in indices
    ]


def build_head(widths):
    """
    Build a head matching cnn.ResNet/StandardNet's own pattern
    (LazyLinear -> BatchNorm1d -> ReLU, repeated, ending in a plain
    Linear), sized to the given per-layer widths.
    """
    layers = [
        nn.LazyLinear(widths[0]),
        nn.BatchNorm1d(widths[0]),
        nn.ReLU(),
    ]
    for prev_width, width in zip(widths[:-1], widths[1:-1]):
        layers += [
            nn.Linear(prev_width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        ]
    layers.append(nn.Linear(widths[-2], widths[-1]))
    return nn.Sequential(*layers)


def load_val_dataset(checkpoint, split_file_path):
    """
    Rebuild the checkpoint's model and the split's val dataset.

    Parameters
    ----------
    checkpoint : dict
        As returned by gallearn.train.load_checkpoint.
    split_file_path : str
        Path to a train/val split JSON.

    Returns
    -------
    model : nn.Module
        Reconstructed model, weights loaded, in eval mode.
    val_dataset : gallearn.preprocessing.LazyGalaxyDataset
    task : str
        'classifier' or 'regressor'.
    galaxy_ids : np.ndarray of str
        d['obs_sorted'] entries for val_idxs, in the same row order
        as val_dataset (i.e. run_inference's outputs/targets).
    target_values : torch.Tensor
        d['ys_sorted'] entries for val_idxs (raw, unscaled target
        values), same row order as galaxy_ids.
    tgt_type : str
        Which target this checkpoint predicts. See
        gallearn.target_specs.REGISTRY.
    """
    train_config = checkpoint['train_config']
    task = train_config['task']
    model_type = train_config['model_type']
    dataset = train_config['dataset']
    pretrained = train_config.get('pretrained', False)
    run_name = train_config['run_name']

    # create_model requires both of these for model_type='resnet' and
    # rejects them for 'standard'. Checkpoints written before either
    # became a parameter ran the shapes cnn.ResNet then hardcoded, so
    # they backfill the same way gallearn.train.main does. The head
    # this rebuilds gets replaced below by one sized from the
    # checkpoint's own weights, so head_size only has to satisfy
    # create_model here, while head_dropout never affects an eval
    # forward pass at all, since model.eval() disables dropout.
    if model_type == 'resnet':
        head_size = train_config.get('head_size', 'large')
        head_dropout = train_config.get('head_dropout', 0.5)
    else:
        head_size = None
        head_dropout = None

    with open(split_file_path) as f:
        split_dict = json.load(f)

    checkpoint_split_fname = train_config.get('split_fname')
    this_split_fname = os.path.basename(split_file_path)
    if checkpoint_split_fname != this_split_fname:
        print(
            'Warning: evaluating checkpoint trained against split'
            ' {0!r} using a different split {1!r}. Val sets may'
            ' not match.'.format(
                checkpoint_split_fname,
                this_split_fname,
            )
        )

    gallearn.dataset_lock.verify_dataset(dataset)

    print('Loading metadata...')
    d, N, hdf5_path = gallearn.preprocessing.load_metadata(dataset)

    # The checkpoint records the target it trained on. Fall back to
    # the dataset's own declaration for checkpoints written before
    # that was recorded.
    tgt_type = train_config.get('tgt_type') or d['tgt_type']
    if tgt_type is None:
        raise ValueError(
            'Neither this checkpoint nor dataset {0!r} records which'
            ' target it holds, so predictions cannot be mapped back'
            ' to raw units. Both predate that being'
            ' recorded.'.format(dataset)
        )

    valid_indices = gallearn.train.compute_valid_indices(
        task, d, N, tgt_type
    )
    galaxy_index = gallearn.splitting.build_galaxy_index(d['obs_sorted'][:N])
    _, split_val_idxs = gallearn.splitting.resolve_split_indices(
        split_dict,
        galaxy_index,
    )
    valid_mask = torch.zeros(N, dtype=torch.bool)
    valid_mask[valid_indices] = True
    val_idxs = split_val_idxs[valid_mask[split_val_idxs]]

    targets, _, _ = gallearn.train.prepare_targets(
        task,
        d,
        N,
        checkpoint['train_idxs'],
        tgt_type,
        target_stats=checkpoint.get('target_stats'),
    )
    rs = d['Re'][:N]

    print('Validating on {0} images'.format(len(val_idxs)))

    galaxy_ids = d['obs_sorted'][:N][val_idxs.numpy()]
    target_values = d['ys_sorted'][:N][val_idxs]

    val_dataset = gallearn.preprocessing.LazyGalaxyDataset(
        hdf5_path,
        val_idxs,
        checkpoint['scaling_means'],
        checkpoint['scaling_stds'],
        # Checkpoints saved before this key existed all used 1e-5.
        checkpoint.get('scaling_stretch', 1.e-5),
        targets[val_idxs],
        rs[val_idxs],
        noise_channels=train_config.get('noise_channels'),
        vmap_mode=train_config.get('vmap_mode'),
    )

    device = gallearn.train.get_device()
    model = gallearn.train.create_model(
        model_type,
        train_config['lr'],
        dataset,
        run_name,
        pretrained=pretrained,
        head_size=head_size,
        head_dropout=head_dropout,
    )
    head_widths = infer_head_widths(checkpoint['model_state_dict'])
    model.head = build_head(head_widths)
    model = model.to(device)
    with torch.no_grad():
        x0, r0, _ = val_dataset[0]
        x1, r1, _ = val_dataset[1]
        sample_X = torch.stack([x0, x1]).to(device)
        sample_rs = torch.stack([r0, r1]).to(device)
        model(sample_X, sample_rs)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, val_dataset, task, galaxy_ids, target_values, tgt_type


@torch.no_grad()
def run_inference(model, val_dataset, device):
    """Run inference over val_dataset, returning (outputs, targets)."""
    loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
    )
    all_outputs = []
    all_targets = []
    for images, rs, targets in loader:
        images = images.to(device)
        rs = rs.to(device)
        outputs = model(images, rs)
        all_outputs.append(outputs.cpu())
        all_targets.append(targets)
    return torch.cat(all_outputs), torch.cat(all_targets)


def plot_confusion_matrix(outputs, targets, run_name, pdf):
    """Add a 2x2 confusion matrix page (quenched vs. star-forming)."""
    metrics = gallearn.train.compute_classification_metrics(outputs, targets)
    probs = torch.sigmoid(outputs)
    preds = (probs > 0.5).int().flatten()
    labels = targets.int().flatten()

    cm = np.zeros((2, 2), dtype=int)
    for true_label, pred_label in zip(labels.tolist(), preds.tolist()):
        cm[true_label, pred_label] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    class_names = ['Quenched', 'Star-forming']
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                '{0}\n({1:.1%})'.format(cm[i, j], cm_pct[i, j]),
                ha='center',
                va='center',
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(
        '{0}\nN={1}, F1={2:.3f}, accuracy={3:.3f}'.format(
            run_name,
            len(labels),
            metrics['f1'],
            metrics['accuracy'],
        )
    )
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    print('Metrics: {0}'.format(metrics))


def invert_target_scaling(scaled, target_stats, tgt_type):
    """
    Map scaled targets/predictions back to raw target units.

    The target's spec owns both directions of its scaling, so this
    defers to it rather than reimplementing an inverse here. That
    keeps target_stats opaque: how a given target scales, and what
    it needs to remember to undo that, stays in target_specs.py.

    Parameters
    ----------
    scaled : torch.Tensor
    target_stats : dict
        The spec's scaling statistics, as saved in a checkpoint's
        'target_stats' (see gallearn.train.prepare_targets). Treat
        the contents as opaque.
    tgt_type : str
        Which target these values belong to: 'sfr', 'avg_sfr',
        'fgas', or 'fdm'. See gallearn.target_specs.REGISTRY.

    Returns
    -------
    torch.Tensor, same shape as scaled, in raw target units.
    """
    spec = gallearn.target_specs.get(tgt_type)
    return spec.unscale(scaled, target_stats)


def plot_regression_scatter(
        outputs,
        targets,
        target_stats,
        masses,
        run_name,
        tgt_type,
        pdf,
        png_dir=None):
    """Add a ground-truth-vs-prediction scatter plot page, in raw
    target units, color-coded by stellar mass. The title shows two
    metric lines: one in the scaled space that runs through the model
    in train.py, and one in the target's intuitive space (unscaled,
    or dex for sSFR).

    Parameters
    ----------
    masses : np.ndarray
        Stellar mass (Msun) per row, aligned with outputs/targets.
        NaN for galaxies missing from the avg_sfrs mass CSV.
    tgt_type : str
        Which target these values belong to. See
        gallearn.target_specs.REGISTRY.
    png_dir : str or pathlib.Path, optional
        Directory to also write a standalone scatter.png of just this
        panel (with its colorbar). None skips the PNG.
    """
    spec = gallearn.target_specs.get(tgt_type)
    train_method = target_stats.get('method', 'scaled')
    metrics = gallearn.train.compute_regression_metrics(outputs, targets)
    y_true = invert_target_scaling(
        targets, target_stats, tgt_type
    ).flatten().numpy()
    y_pred = invert_target_scaling(
        outputs, target_stats, tgt_type
    ).flatten().numpy()
    n_total = len(y_true)

    # A log axis can't show a non-positive value and a logit axis
    # can't show a value at or outside [0, 1]. Track ground-truth
    # zeros and out-of-range predictions separately so the title can
    # report both: true zeros are real data (e.g. gas-free galaxies),
    # while out-of-range predictions are model failures.
    if spec.plot_scale == 'log':
        grnd_truth_out = ~(y_true > 0)
        false_out = (y_true > 0) & ~(y_pred > 0)
        in_range = (y_true > 0) & (y_pred > 0)
    elif spec.plot_scale == 'logit':
        grnd_truth_out = ~((y_true > 0) & (y_true < 1))
        false_out = (
            (y_true > 0) & (y_true < 1)
            & ~((y_pred > 0) & (y_pred < 1))
        )
        in_range = (
            (y_true > 0) & (y_true < 1)
            & (y_pred > 0) & (y_pred < 1)
        )
    else:
        grnd_truth_out = np.zeros(len(y_true), dtype=bool)
        false_out = np.zeros(len(y_true), dtype=bool)
        in_range = None

    n_grnd_truth_out = int(grnd_truth_out.sum())
    n_false_out = int(false_out.sum())
    if n_grnd_truth_out > 0:
        print(
            'Note: dropping {0} ground-truth {1} values outside'
            ' the {2} axis range'.format(
                n_grnd_truth_out,
                spec.axis_label,
                spec.plot_scale,
            )
        )
    if n_false_out > 0:
        print(
            'Note: dropping {0} points where ground-truth {1} is'
            ' within {2} range but prediction is outside'
            ' (incorrect prediction)'.format(
                n_false_out,
                spec.axis_label,
                spec.plot_scale,
            )
        )
    # The intuitive-space metric covers every val point, never the
    # plot's axis range. to_intuitive is the identity for fgas and
    # fdm and log10 of an always-positive mass for mtot, so every
    # point is finite and none is dropped. A target's to_intuitive
    # can be undefined for some inputs, though (for a log scale, a
    # non-positive value has no log10), which leaves a point with no
    # finite intuitive value and so unable to enter the metric at
    # all. R2 has no honest way to score a point it cannot place in
    # that space, and flooring or silently dropping it would
    # fabricate a number, so this halts loudly instead. It does not
    # happen in practice.
    int_label = spec.intuitive_label or 'unscaled'
    y_int_true = spec.to_intuitive(y_true)
    y_int_pred = spec.to_intuitive(y_pred)
    int_finite = np.isfinite(y_int_true) & np.isfinite(y_int_pred)
    n_int_nonrep = int((~int_finite).sum())
    if n_int_nonrep > 0:
        print(
            '\033[1;91m\n'
            '================  METRIC ERROR  ================\n'
            '{0} of {1} points have no finite {2}-space value\n'
            '(the intuitive transform is undefined there), so\n'
            'the {2} R2 cannot be computed over the full\n'
            'population. R2 was not built for this, and\n'
            'flooring or dropping these points would fabricate\n'
            'a number. Halting instead.\n'
            '==============================================='
            '\033[0m'.format(n_int_nonrep, n_total, int_label),
            file=sys.stderr,
        )
        raise ValueError(
            '{0} point(s) non-representable in {1} space (the'
            ' intuitive transform returns a non-finite value);'
            ' refusing to report a {1} R2 over a truncated'
            ' population.'.format(n_int_nonrep, int_label)
        )
    int_metrics = gallearn.train.compute_regression_metrics(
        torch.tensor(y_int_pred, dtype=torch.float32),
        torch.tensor(y_int_true, dtype=torch.float32),
    )

    # The scatter plot alone drops the in_range points, since a log
    # axis cannot place a non-positive value and a logit axis cannot
    # place one outside (0, 1). The metric above keeps every point.
    if in_range is not None:
        y_true_plot = y_true[in_range]
        y_pred_plot = y_pred[in_range]
        masses_plot = masses[in_range]
    else:
        y_true_plot = y_true
        y_pred_plot = y_pred
        masses_plot = masses

    # A galaxy absent from the mass CSV (see
    # gallearn.splitting.load_avg_sfr_csv) has a NaN mass; those
    # points still get plotted (point accuracy doesn't depend on
    # knowing the mass), just without a color, and are counted so
    # missing coverage isn't silently invisible.
    has_mass = ~np.isnan(masses_plot)
    n_no_mass = len(masses_plot) - has_mass.sum()
    if n_no_mass > 0:
        print(
            'Note: {0} points have no stellar mass in the avg_sfrs'
            ' CSV; plotting them uncolored'.format(n_no_mass)
        )

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(
        y_true_plot[~has_mass],
        y_pred_plot[~has_mass],
        s=8,
        alpha=0.4,
        color='lightgray',
        label='no mass' if n_no_mass > 0 else None,
    )
    sc = ax.scatter(
        y_true_plot[has_mass],
        y_pred_plot[has_mass],
        s=8,
        alpha=0.6,
        c=np.log10(masses_plot[has_mass]),
        cmap='viridis',
    )
    cbar = fig.colorbar(
        sc,
        ax=ax,
        label=r'log$_{10}$($M_\star$ / M$_\odot$)',
    )
    if n_no_mass > 0:
        ax.legend(loc='upper left', fontsize='small')
    lo = min(y_true_plot.min(), y_pred_plot.min())
    hi = max(y_true_plot.max(), y_pred_plot.max())
    ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1)
    if spec.plot_scale != 'linear':
        ax.set_xscale(spec.plot_scale)
        ax.set_yscale(spec.plot_scale)
    if spec.plot_scale == 'logit':
        # matplotlib's default logit tick labels read "1 - 10^-3"
        # and "1/2", which are exact but not something a reader
        # parses at a glance. Plain decimals at the same positions
        # say the same thing more directly, restricted to what the
        # plotted range actually spans.
        candidates = [
            .001, .01, .05, .1, .3, .5, .7, .9, .95, .99, .999,
        ]
        ticks = [t for t in candidates if lo <= t <= hi]
        labels = ['{0:g}'.format(t) for t in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    unit_suffix = ' ({0})'.format(spec.unit) if spec.unit else ''
    scale_suffix = (
        '' if spec.plot_scale == 'linear'
        else ' ({0} axis)'.format(spec.plot_scale)
    )
    ax.set_xlabel(
        'Ground truth {0}{1}{2}'.format(
            spec.axis_label, unit_suffix, scale_suffix
        )
    )
    ax.set_ylabel(
        'Predicted {0}{1}{2}'.format(
            spec.axis_label, unit_suffix, scale_suffix
        )
    )
    drop_parts = []
    if n_grnd_truth_out > 0:
        drop_parts.append(
            '{0} grnd-truth outside {1} range'.format(
                n_grnd_truth_out,
                spec.plot_scale,
            )
        )
    if n_false_out > 0:
        drop_parts.append(
            '{0} (incorrect) pred outside {1} range'.format(
                n_false_out,
                spec.plot_scale,
            )
        )
    drop_note = (
        '  [{0}; not plotted]'.format(', '.join(drop_parts))
        if drop_parts else ''
    )
    ax.set_title(
        '{0}\n'
        'N={1}{2}\n'
        'R2={3:.3f}, RMSE={4:.3f}, MAE={5:.3f}'
        ' [training space ({6})]\n'
        'R2={7:.3f}, RMSE={8:.3f}, MAE={9:.3f} [{10}]'.format(
            run_name,
            n_total,
            drop_note,
            metrics['r2'],
            metrics['rmse'],
            metrics['mae'],
            train_method,
            int_metrics['r2'],
            int_metrics['rmse'],
            int_metrics['mae'],
            int_label,
        )
    )
    fig.tight_layout()
    pdf.savefig(fig)
    if png_dir is not None:
        save_axes_png(
            fig,
            [ax, cbar.ax],
            os.path.join(png_dir, 'scatter.png'),
        )
    plt.close(fig)
    print('Metrics ({0}): {1}'.format(train_method, metrics))
    print('Metrics ({0}): {1}'.format(int_label, int_metrics))


def plot_residuals_hist(
        outputs,
        targets,
        target_stats,
        run_name,
        tgt_type,
        pdf,
        png_dir=None):
    """Add a two-panel residuals histogram page.

    Left panel: residuals in the training space (pred minus true,
    standardized units). All N val points appear; scaled residuals
    are always finite regardless of plot_scale. Right panel:
    residuals in the target's intuitive space (raw units for
    fgas/fdm, dex for sSFR). Only points where to_intuitive
    produces a finite value are shown: for sSFR (log10) that
    excludes any predicted value at or below zero; for fgas and fdm
    (identity) every point is finite, so ground-truth zeros for fgas
    appear naturally.

    Each panel's x-limits come from the target's spec
    (resid_scaled_xlim, resid_intuitive_xlim) when it sets them, so
    every run on that target shares one axis and their histograms
    line up across runs. A spec that leaves them None keeps the old
    per-run auto-range.

    Parameters
    ----------
    tgt_type : str
        Which target these values belong to. See
        gallearn.target_specs.REGISTRY.
    png_dir : str or pathlib.Path, optional
        Directory to also write standalone residuals_scaled.png and
        residuals_intuitive.png of the two panels separately. None
        skips the PNGs.
    """
    spec = gallearn.target_specs.get(tgt_type)
    train_method = target_stats.get('method', 'scaled')
    int_label = spec.intuitive_label or 'unscaled'
    unit_suffix = ' ({0})'.format(spec.unit) if spec.unit else ''

    scaled_resid = (outputs - targets).flatten().numpy()

    y_true = invert_target_scaling(
        targets, target_stats, tgt_type
    ).flatten().numpy()
    y_pred = invert_target_scaling(
        outputs, target_stats, tgt_type
    ).flatten().numpy()
    y_int_true = spec.to_intuitive(y_true)
    y_int_pred = spec.to_intuitive(y_pred)
    int_finite = np.isfinite(y_int_true) & np.isfinite(y_int_pred)
    int_resid = (y_int_pred - y_int_true)[int_finite]
    n_int_dropped = int((~int_finite).sum())
    if n_int_dropped > 0:
        print(
            'Note: dropping {0} points from intuitive residuals'
            ' where to_intuitive is undefined (e.g. log of a'
            ' non-positive prediction)'.format(n_int_dropped)
        )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4))

    ax_left.hist(
        scaled_resid,
        bins=50,
        range=spec.resid_scaled_xlim,
        color='steelblue',
        alpha=0.8,
    )
    if spec.resid_scaled_xlim is not None:
        ax_left.set_xlim(spec.resid_scaled_xlim)
    ax_left.axvline(0, color='k', linestyle='--', linewidth=1)
    ax_left.set_xlabel(
        'Residual {0} ({1} space)'.format(
            spec.axis_label,
            train_method,
        )
    )
    ax_left.set_ylabel('Count')
    ax_left.set_title(
        '{0} space  N={1}\nmean={2:.3f}  std={3:.3f}'.format(
            train_method,
            len(scaled_resid),
            scaled_resid.mean(),
            scaled_resid.std(),
        )
    )

    int_drop_note = (
        '  [{0} dropped]'.format(n_int_dropped)
        if n_int_dropped > 0 else ''
    )
    ax_right.hist(
        int_resid,
        bins=50,
        range=spec.resid_intuitive_xlim,
        color='steelblue',
        alpha=0.8,
    )
    if spec.resid_intuitive_xlim is not None:
        ax_right.set_xlim(spec.resid_intuitive_xlim)
    ax_right.axvline(0, color='k', linestyle='--', linewidth=1)
    ax_right.set_xlabel(
        'Residual {0}{1} ({2})'.format(
            spec.axis_label,
            unit_suffix,
            int_label,
        )
    )
    ax_right.set_ylabel('Count')
    ax_right.set_title(
        '{0}  N={1}{2}\nmean={3:.3f}  std={4:.3f}'.format(
            int_label,
            len(int_resid),
            int_drop_note,
            int_resid.mean(),
            int_resid.std(),
        )
    )

    fig.suptitle('{0}  --  residuals'.format(run_name))
    fig.tight_layout()
    pdf.savefig(fig)
    if png_dir is not None:
        save_axes_png(
            fig,
            [ax_left],
            os.path.join(png_dir, 'residuals_scaled.png'),
        )
        save_axes_png(
            fig,
            [ax_right],
            os.path.join(png_dir, 'residuals_intuitive.png'),
        )
    plt.close(fig)


def add_sample_slides(
        pdf,
        hdf5_path,
        val_idxs,
        target_values,
        task,
        outputs,
        target_stats,
        n_samples,
        tgt_type,
        seed=42):
    """
    Add pages of sample val images (RGB composites) with true and
    predicted labels, 5 images per page.

    Classifier: samples split evenly between predicted-quenched and
    predicted-star-forming, so both classes show up regardless of
    class imbalance. Regressor: a uniform random sample.

    Parameters
    ----------
    val_idxs : torch.Tensor
        Row indices into the HDF5, aligned with
        target_values/outputs.
    target_values : torch.Tensor
        Raw (unscaled) target values, aligned with val_idxs.
    outputs : torch.Tensor
        Model outputs, already reduced to a single point-prediction
        column for the regressor (heteroscedastic mean/log-variance
        columns handled by the caller, not here).
    target_stats : dict or None
        Needed to invert a regressor's scaled prediction back to raw
        target units; unused for the classifier.
    tgt_type : str
        Which target this run predicts. See
        gallearn.target_specs.REGISTRY.
    """
    spec = gallearn.target_specs.get(tgt_type)
    rng = np.random.default_rng(seed)

    if task == 'classifier':
        probs = torch.sigmoid(outputs).flatten().numpy()
        preds = (probs > 0.5).astype(int)
        n_each = n_samples // 2
        quenched = np.where(preds == 0)[0]
        star_forming = np.where(preds == 1)[0]
        sample_idxs = np.concatenate([
            rng.choice(
                quenched,
                size=min(n_each, len(quenched)),
                replace=False,
            ),
            rng.choice(
                star_forming,
                size=min(n_samples - n_each, len(star_forming)),
                replace=False,
            ),
        ])
    else:
        sample_idxs = rng.choice(
            len(val_idxs),
            size=min(n_samples, len(val_idxs)),
            replace=False,
        )
    rng.shuffle(sample_idxs)

    with h5py.File(hdf5_path, 'r', locking=False) as f:
        for slide_start in range(0, len(sample_idxs), 5):
            slide_idxs = sample_idxs[slide_start:slide_start + 5]
            fig, axes = plt.subplots(
                1, len(slide_idxs), figsize=(14, 4.),
            )
            if len(slide_idxs) == 1:
                axes = [axes]

            for ax, si in zip(axes, slide_idxs):
                hdf5_idx = val_idxs[si].item()
                obj_name = f['obs_sorted'][hdf5_idx].decode('utf-8')
                # X shape: (N, C, H, W); C order: r, g, b, vmap
                img = f['X'][hdf5_idx]
                r_band = img[0]
                g_band = img[1]
                u_band = img[2]

                # Compose RGB from r, g, u bands using asinh
                # stretch for visualization.
                rgb = np.stack([r_band, g_band, u_band], axis=-1)
                rgb = np.arcsinh(rgb * 1e-5)
                for c in range(3):
                    ch = rgb[:, :, c]
                    lo, hi = np.percentile(ch, [1, 99])
                    if hi > lo:
                        rgb[:, :, c] = np.clip(
                            (ch - lo) / (hi - lo), 0, 1,
                        )
                    else:
                        rgb[:, :, c] = 0.

                ax.imshow(rgb)
                ax.axis('off')

                galaxy_true = target_values[si].item()
                if task == 'classifier':
                    pred_label = (
                        'star-forming' if preds[si] == 1
                        else 'quenched'
                    )
                    title = (
                        '{5}\n'
                        '{0}: {1:.2e} {2}\n'
                        'pred: {3} ({4:.2f})'.format(
                            spec.axis_label,
                            galaxy_true,
                            spec.unit,
                            pred_label,
                            probs[si],
                            obj_name,
                        )
                    )
                else:
                    pred_val = invert_target_scaling(
                        outputs[si:si + 1], target_stats, tgt_type,
                    ).item()
                    # Absolute error rather than percent: fgas and
                    # fdm both have galaxies with a true value near
                    # zero (fgas's bulk, fdm's low tail), where
                    # percent error blows up to thousands of percent
                    # for an unremarkable absolute miss.
                    err = pred_val - galaxy_true
                    # sSFR's values run from just above zero to of
                    # order unity and read better in scientific
                    # notation; gas and dark-matter fraction stay in
                    # [0, 1] and read better fixed-point, regardless
                    # of whether the distribution plot for either
                    # target happens to use a log axis.
                    num_fmt = (
                        '{0:.2e}' if spec.sci_notation else '{0:.3f}'
                    )
                    title = (
                        '{4}\n'
                        'true: {0}\n'
                        'pred: {1} {2}\n'
                        'error: {3}'.format(
                            num_fmt.format(galaxy_true),
                            num_fmt.format(pred_val),
                            spec.unit,
                            num_fmt.format(err),
                            obj_name,
                        )
                    )
                ax.set_title(title, fontsize=8)

            fig.suptitle('Sample Val Images', fontsize=12)
            # tight_layout doesn't reserve space for the suptitle,
            # which otherwise overlaps a regressor slide's 3-line
            # per-image title (true/pred/error).
            fig.tight_layout(rect=[0, 0, 1, 0.88])
            pdf.savefig(fig)
            plt.close(fig)


def main(
        model_path,
        split_file_path,
        output_path=None,
        n_samples=10,
        note=None):
    checkpoint = gallearn.train.load_checkpoint(model_path)
    run_name = checkpoint['train_config']['run_name']

    (
        model, val_dataset, task, galaxy_ids, target_values, tgt_type
    ) = load_val_dataset(
        checkpoint,
        split_file_path,
    )
    device = gallearn.train.get_device()
    outputs, targets = run_inference(model, val_dataset, device)

    # The report lives in its own directory, named after the pdf's
    # base name, nested inside the run's model directory. An explicit
    # output_path overrides that (and ignores note); its parent then
    # holds the panel PNGs.
    if output_path is None:
        basename = build_report_basename(
            run_name,
            checkpoint['train_config'].get('seed'),
            note,
        )
        report_dir = (
            pathlib.Path(
                gallearn.config.config['gallearn_paths']['models_dir']
            )
            / run_name
            / basename
        )
        output_path = report_dir / '{0}.pdf'.format(basename)
    else:
        output_path = pathlib.Path(output_path)
        report_dir = output_path.parent
    report_dir.mkdir(parents=True, exist_ok=True)

    if task == 'regressor' and outputs.shape[1] > 1:
        # A heteroscedastic head (see docs/status.md) outputs
        # (mean, log-variance) columns; only the mean is a point
        # prediction, so that's what the scatter plot and sample
        # slides compare against ground truth. The variance column
        # is dropped here rather than plotted, since calibration is
        # a different question than point accuracy.
        print(
            'Note: model.head outputs {0} columns; using column 0'
            ' as the point prediction (heteroscedastic head --'
            ' ignoring the variance column)'.format(outputs.shape[1])
        )
        outputs = outputs[:, 0:1]

    with matplotlib.backends.backend_pdf.PdfPages(
            str(output_path)) as pdf:
        if task == 'classifier':
            plot_confusion_matrix(outputs, targets, run_name, pdf)
        elif task == 'regressor':
            masses_by_galaxy = gallearn.splitting.load_avg_sfr_csv()
            masses = np.array([
                masses_by_galaxy.get(gid, np.nan) for gid in galaxy_ids
            ])
            plot_regression_scatter(
                outputs,
                targets,
                checkpoint['target_stats'],
                masses,
                run_name,
                tgt_type,
                pdf,
                png_dir=report_dir,
            )
            plot_residuals_hist(
                outputs,
                targets,
                checkpoint['target_stats'],
                run_name,
                tgt_type,
                pdf,
                png_dir=report_dir,
            )
        else:
            raise ValueError('Unknown task {0!r}'.format(task))

        add_sample_slides(
            pdf,
            val_dataset.hdf5_path,
            val_dataset.indices,
            target_values,
            task,
            outputs,
            checkpoint.get('target_stats'),
            n_samples,
            tgt_type,
        )

    print('Saved report to {0}'.format(output_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Visualize a checkpoint\'s performance on a split\'s'
            ' val set'
        )
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to a checkpoint written by save_checkpoint',
    )
    parser.add_argument(
        '--split',
        type=str,
        required=True,
        help='Path to a train/val split JSON, from scripts/split.py',
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help=(
            'Path to save the report PDF. Overrides the default'
            ' naming (and --note), and writes the panel PNGs beside'
            ' it. Defaults to'
            ' <models_dir>/<run_name>/<basename>/<basename>.pdf,'
            ' where <basename> is the run name with --note applied.'
        ),
    )
    parser.add_argument(
        '--note',
        type=str,
        default=None,
        help=(
            'Optional tag inserted into the report base name, just'
            ' before the run name\'s _seed<N> token (e.g.'
            ' "galfiltered-split"). Appended when the run name has'
            ' no such token. Ignored when --output is given.'
        ),
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=10,
        help='Number of sample val images to show. Default: 10.',
    )
    args = parser.parse_args()

    main(
        args.model,
        args.split,
        args.output,
        args.n_samples,
        note=args.note,
    )
