"""
Training script for galaxy models.

Supports two tasks:
- classifier: binary classification (quenched vs star-forming)
- regressor: regression on a dataset-specified target (fgas, fdm,
  avg_sfr, or other targets defined in target_specs.py)

And two model architectures:
- standard: StandardNet, a torchvision ResNet-18 backbone
- resnet: custom ResNet from cnn.py
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision

from . import cnn
from . import config
from . import dataset_lock
from . import preprocessing
from . import splitting
from . import target_specs


# Named cnn.ResNet head shapes from docs/status.md's head-width
# sweep (sSFR project). 'large' is the sweep's original baseline,
# kept only for reproducing/comparing against that history, not as
# anyone's default going forward: the sweep found it wasn't a robust
# improvement over the smaller options, and its own head alone held
# ~90% of the whole model's parameters. 'minimal' is a new,
# untested-by-that-sweep point close to a standard ResNet head shape
# (no wide expansion after global average pooling).
# Note on naming: large through small follow a consistent pattern
# (halving the widest layer, dropping one layer at each step); 'tiny'
# continues that pattern to [32,16,8,4]. 'minimal' was added
# separately as a two-layer alternative [64,32]. Despite the name,
# minimal holds more parameters than tiny (10,625 vs 4,985).
HEAD_PRESETS = {
    'large': [2048, 1024, 256, 128, 64],
    'medium': [512, 256, 128, 64, 32],
    'small': [128, 64, 32, 16, 8],
    'tiny': [32, 16, 8, 4],
    'minimal': [64, 32],
}


def get_device():
    """Select the best available device (MPS, CUDA, or CPU)."""
    try:
        if torch.backends.mps.is_available():
            return torch.device('mps')
    except AttributeError:
        pass
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def compute_classification_metrics(outputs, targets):
    """
    Compute classification metrics.

    Parameters
    ----------
    outputs : torch.Tensor
        Raw model outputs (logits).
    targets : torch.Tensor
        Ground truth binary labels.

    Returns
    -------
    dict with accuracy, precision, recall, f1, specificity
    """
    with torch.no_grad():
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()

        tp = ((preds == 1) & (targets == 1)).sum().float()
        fp = ((preds == 1) & (targets == 0)).sum().float()
        fn = ((preds == 0) & (targets == 1)).sum().float()
        tn = ((preds == 0) & (targets == 0)).sum().float()

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = (
            2 * precision * recall / (precision + recall + 1e-8)
        )
        specificity = tn / (tn + fp + 1e-8)

        # F1 for the quenched (negative) class
        precision_q = tn / (tn + fn + 1e-8)
        recall_q = tn / (tn + fp + 1e-8)
        f1_q = (
            2 * precision_q * recall_q
            / (precision_q + recall_q + 1e-8)
        )
        macro_f1 = (f1 + f1_q) / 2

    return {
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'specificity': specificity.item(),
        'f1': f1.item(),
        'f1_quenched': f1_q.item(),
        'macro_f1': macro_f1.item(),
    }


def compute_regression_metrics(outputs, targets):
    """
    Compute regression metrics.

    Parameters
    ----------
    outputs : torch.Tensor
        Model predictions.
    targets : torch.Tensor
        Ground truth values.

    Returns
    -------
    dict with rmse, mae, r2
    """
    with torch.no_grad():
        residuals = outputs - targets
        mse = (residuals ** 2).mean()
        rmse = torch.sqrt(mse)
        mae = residuals.abs().mean()
        ss_res = (residuals ** 2).sum()
        ss_tot = ((targets - targets.mean()) ** 2).sum()
        r2 = 1.0 - ss_res / (ss_tot + 1e-8)

    return {
        'rmse': rmse.item(),
        'mae': mae.item(),
        'r2': r2.item(),
    }


def compute_valid_indices(task, d, N, tgt_type):
    """
    Determine which HDF5 rows this task trains/evaluates on.

    Deliberately cheap and leak-free: it only looks at the target
    values themselves, not at any train/val split, so it's safe to
    call before train_idxs/val_idxs are resolved (resolving them
    requires narrowing the split's rows down to valid ones first, see
    main()). Which rows count as valid comes from the target's spec
    in target_specs.py.

    Parameters
    ----------
    task : str
        'classifier' or 'regressor'.
    d : dict
        Metadata dictionary from load_metadata.
    N : int
        Number of samples in dataset.
    tgt_type : str
        Which target the dataset holds: 'sfr', 'avg_sfr', 'fgas',
        or 'fdm'. See target_specs.REGISTRY.

    Returns
    -------
    valid_indices : torch.Tensor
        HDF5 indices to use for training/testing. For classifier
        this is all N indices; for regressor it is whichever subset
        the target's spec considers valid (for sSFR, the
        star-forming rows; for gas fraction, all of them).
    """
    if task == 'classifier':
        return torch.arange(N)
    elif task == 'regressor':
        spec = target_specs.get(tgt_type)
        return spec.select_valid(d['ys_sorted'][:N])
    else:
        raise ValueError(
            "task must be 'classifier' or 'regressor', "
            "got '{0}'".format(task)
        )


def prepare_targets(
        task,
        d,
        N,
        train_idxs,
        tgt_type,
        target_stats=None):
    """
    Prepare targets for one task and target.

    Everything target-specific comes from the target's spec in
    target_specs.py, so this function stays free of per-target
    branches.

    For the regressor, target-scaling statistics are fit on
    train_idxs only, never on val or locked-test rows, so no
    held-out information leaks into the scaling.

    Parameters
    ----------
    task : str
        'classifier' or 'regressor'.
    d : dict
        Metadata dictionary from load_metadata.
    N : int
        Number of samples in dataset.
    train_idxs : torch.Tensor
        Row indices to fit target-scaling statistics on (regressor
        only; ignored for the classifier, which has none). This
        should already be resolved against compute_valid_indices'
        output, i.e. it may contain only the target's valid rows.
    tgt_type : str
        Which target the dataset holds: 'sfr', 'avg_sfr', 'fgas',
        or 'fdm'. See target_specs.REGISTRY.
    target_stats : dict, optional
        A resumed run's cached scaling statistics, reused directly
        instead of refitting from train_idxs, so a resume rescales
        targets identically to the original run bit-for-bit rather
        than refitting against whatever train_idxs the checkpoint
        happens to carry. Treat this as opaque: only the target's
        spec interprets its contents.

    Returns
    -------
    targets : torch.Tensor
        Target values, length N. For the regressor, only entries
        at valid_indices contain meaningful values.
    valid_indices : torch.Tensor
        HDF5 indices to use for training/testing. For classifier
        this is all N indices; for regressor it is whichever subset
        the target's spec considers valid.
    target_stats : dict or None
        For regressor, the spec's scaling statistics, needed to
        invert predictions. None for classifier.
    """
    spec = target_specs.get(tgt_type)
    vals = d['ys_sorted'][:N]
    print(spec.population_summary(vals))

    if task == 'classifier':
        if not spec.supports_classifier:
            raise ValueError(
                "Target '{0}' does not support the classifier"
                ' task. The quenched/star-forming hurdle only'
                ' applies to a target with a structural'
                ' zero.'.format(tgt_type)
            )
        targets = spec.classifier_targets(vals)
        valid_indices = torch.arange(N)
        target_stats = None
    elif task == 'regressor':
        valid_indices = spec.select_valid(vals)
        if target_stats is None:
            target_stats = spec.fit(vals[train_idxs])
        scaled = spec.scale(vals[valid_indices], target_stats)
        targets = torch.zeros_like(vals)
        targets[valid_indices] = scaled
        print(
            'Regressor: {0:.0f} galaxy images in dataset'.format(
                len(valid_indices)
            )
        )
    else:
        raise ValueError(
            "task must be 'classifier' or 'regressor', "
            "got '{0}'".format(task)
        )

    return targets, valid_indices, target_stats


def create_model(
        model_type,
        lr,
        dataset,
        run_name,
        pretrained=False,
        head_size=None,
        head_dropout=None):
    """
    Create a model based on model_type.

    Parameters
    ----------
    model_type : str
        'standard' or 'resnet'.
    lr : float
        Learning rate.
    dataset : str
        Dataset filename.
    run_name : str
        Name for this training run.
    pretrained : bool
        Only affects model_type='standard'. If True, its ResNet-18
        backbone starts from ImageNet weights instead of a random
        init, with the pretrained conv1 filters preserved for the
        channels they already cover (see
        cnn._replace_first_conv_in_channels). cnn.ResNet has no
        pretrained option, since it isn't a standard torchvision
        architecture with published weights.
    head_size : str, optional
        Only affects model_type='resnet'. One of HEAD_PRESETS'
        keys, naming cnn.ResNet's fully-connected head shape.
        Required for model_type='resnet' (create_model raises if
        omitted or invalid, rather than assuming a shape); must stay
        None for model_type='standard', whose head shape is fixed
        and unrelated to HEAD_PRESETS.
    head_dropout : float, optional
        Only affects model_type='resnet'. Dropout probability
        cnn.ResNet.forward applies to the pooled feature vector
        before the head. Required for model_type='resnet'; must stay
        None for model_type='standard', whose forward pass has no
        such step.

    Returns
    -------
    nn.Module
    """
    # --model and --task are independent axes on purpose. Every model
    # here emits a single scalar, and the task (in main) picks the loss,
    # so any model can pair with any task. Current practice is standard
    # for the classifier and resnet for the regressor, but keeping them
    # decoupled leaves other pairings available to experiment with.
    # cnn.py also defines Net and BottleNeck, not wired in here yet.
    if model_type == 'standard':
        if head_size is not None:
            raise ValueError(
                "head_size has no effect on model_type='standard',"
                " whose head is a fixed shape unrelated to"
                " HEAD_PRESETS. Omit --head-size for a standard"
                " model."
            )
        if head_dropout is not None:
            raise ValueError(
                "head_dropout has no effect on"
                " model_type='standard', whose forward pass has no"
                " pre-head dropout step. Omit --head-dropout for a"
                " standard model."
            )
        if pretrained:
            backbone = torchvision.models.resnet18(
                weights=torchvision.models.ResNet18_Weights.DEFAULT,
            )
        else:
            backbone = torchvision.models.resnet18()
        model = cnn.StandardNet(
            lr=lr,
            backbone=backbone,
            dataset=dataset,
            in_channels=4,
            pretrained=pretrained,
        )
    elif model_type == 'resnet':
        if pretrained:
            raise ValueError(
                "pretrained has no effect on model_type='resnet',"
                " since it isn't a standard architecture with"
                " published weights. Use model_type='standard' for"
                " a pretrained run."
            )
        if head_size not in HEAD_PRESETS:
            raise ValueError(
                'head_size must be one of {0}, got {1!r}'.format(
                    sorted(HEAD_PRESETS), head_size
                )
            )
        model = cnn.ResNet(
            run_name,
            N_out_channels=1,
            lr=lr,
            resblock=cnn.BasicResBlock,
            n_blocks_list=[1, 1, 1, 1],
            dataset=dataset,
            out_channels_list=[16, 32, 64, 128],
            N_img_channels=4,
            head_widths=HEAD_PRESETS[head_size],
            head_dropout=head_dropout,
        )
    else:
        raise ValueError(
            "model_type must be 'standard' or 'resnet', "
            "got '{0}'".format(model_type)
        )
    return model


def train_epoch(
        model,
        train_loader,
        loss_fn,
        device,
        metrics_fn):
    """
    Train for one epoch.

    Parameters
    ----------
    model : nn.Module
        The model to train.
    train_loader : DataLoader
        Training data loader.
    loss_fn : callable
        Loss function.
    device : torch.device
        Device to use.
    metrics_fn : callable
        Function to compute metrics from (outputs, targets).

    Returns
    -------
    dict with loss and metrics
    """
    model.train()
    total_loss = 0.0
    all_outputs = []
    all_targets = []

    for images, rs, targets in train_loader:
        images = images.to(device)
        rs = rs.to(device)
        targets = targets.to(device)

        model.optimizer.zero_grad()
        outputs = model(images, rs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        model.optimizer.step()

        total_loss += loss.item()
        all_outputs.append(outputs.detach())
        all_targets.append(targets.detach())

    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    metrics = metrics_fn(all_outputs, all_targets)
    metrics['loss'] = total_loss / len(train_loader)

    return metrics


@torch.no_grad()
def evaluate(
        model,
        val_loader,
        loss_fn,
        device,
        metrics_fn,
        task):
    """
    Evaluate the model on validation data.

    Parameters
    ----------
    model : nn.Module
        The model to evaluate.
    val_loader : DataLoader
        Validation data loader.
    loss_fn : callable
        Loss function.
    device : torch.device
        Device to use.
    metrics_fn : callable
        Function to compute metrics from (outputs, targets).
    task : str
        'classifier' or 'regressor'.

    Returns
    -------
    dict with loss and metrics
    """
    model.eval()
    total_loss = 0.0
    all_outputs = []
    all_targets = []

    for images, rs, targets in val_loader:
        images = images.to(device)
        rs = rs.to(device)
        targets = targets.to(device)

        outputs = model(images, rs)
        loss = loss_fn(outputs, targets)

        total_loss += loss.item()
        all_outputs.append(outputs)
        all_targets.append(targets)

    all_outputs = torch.cat(all_outputs)
    all_targets = torch.cat(all_targets)
    metrics = metrics_fn(all_outputs, all_targets)
    metrics['loss'] = total_loss / len(val_loader)

    if task == 'classifier':
        preds = (torch.sigmoid(all_outputs) > 0.5).int()
        metrics['preds'] = preds.cpu().flatten().tolist()
        metrics['labels'] = (
            all_targets.cpu().flatten().int().tolist()
        )

    return metrics


def save_checkpoint(
        model,
        epoch,
        train_metrics,
        val_metrics,
        run_dir,
        train_idxs,
        val_idxs,
        train_config,
        train_generator_state,
        scaling_means,
        scaling_stds,
        scaling_stretch,
        target_stats=None):
    """
    Save a training checkpoint.

    Parameters
    ----------
    model : nn.Module
        The model to save.
    epoch : int
        Current epoch number.
    train_metrics : dict
        Training metrics for this epoch.
    val_metrics : dict
        Validation metrics for this epoch.
    run_dir : str
        Directory to save checkpoint.
    train_idxs : torch.Tensor
        Training set indices, resolved from the split file this run
        used (train_config['split_fname']). A resumed run reuses
        these directly rather than re-resolving the split, so
        this checkpoint field is what actually determines a later
        resumed run's training rows, not just a record of them.
    val_idxs : torch.Tensor
        Validation set indices, resolved from the same split file.
        Same as train_idxs: a resumed run reuses this directly.
    train_config : dict
        Training configuration.
    train_generator_state : torch.ByteTensor
        train_loader's shuffling generator's RNG state
        (train_generator.get_state()), captured after this epoch's
        batches were drawn. A resumed run restores this via
        set_state() before training, so it continues the exact
        shuffle sequence an uninterrupted run would have drawn next.
    scaling_means : torch.Tensor
        Per-channel image scaling means, fit on train_idxs alone.
        A resumed run reuses these directly rather than refitting,
        so it rescales images identically to the original run.
    scaling_stds : torch.Tensor
        Per-channel image scaling stds, fit on train_idxs alone.
        Same as scaling_means: a resumed run reuses this directly.
    scaling_stretch : float
        The asinh stretch applied to image channels 0-2 before fitting
        scaling_means and scaling_stds. Resumed runs and evaluation
        reuse it, so they apply the transform these stats were fit on.
    target_stats : dict, optional
        Target scaling stats for regressor, fit on train_idxs
        alone. The target's spec decides the keys (sSFR stores
        means, stds and stretch; fgas and fdm store means and
        stds), so treat it as opaque. None for classifier.

    Returns
    -------
    str : path to saved checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': model.optimizer.state_dict(),
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'train_idxs': train_idxs.cpu(),
        'val_idxs': val_idxs.cpu(),
        'train_config': train_config,
        'train_generator_state': train_generator_state,
        'scaling_means': scaling_means,
        'scaling_stds': scaling_stds,
        'scaling_stretch': scaling_stretch,
    }
    if target_stats is not None:
        checkpoint['target_stats'] = target_stats
    path = os.path.join(
        run_dir, 'checkpoint_epoch{0:03d}.pt'.format(epoch)
    )
    torch.save(checkpoint, path)
    return path


def update_best_symlink(run_dir, checkpoint_path):
    """
    Point run_dir/best.pt at checkpoint_path.

    Callers update this after every new-best save, so best.pt
    always names the current best checkpoint without any
    caller needing to know its epoch number. Uses a temporary
    link plus os.replace so a reader never sees a missing or
    half-written symlink.

    Parameters
    ----------
    run_dir : str
        Directory holding both the checkpoint and the symlink.
    checkpoint_path : str
        Path to the checkpoint best.pt should point at.
    """
    link_path = os.path.join(run_dir, 'best.pt')
    tmp_path = os.path.join(run_dir, '.best.pt.tmp')
    os.symlink(os.path.basename(checkpoint_path), tmp_path)
    os.replace(tmp_path, link_path)


def load_checkpoint(checkpoint_path):
    """
    Load a training checkpoint.

    Parameters
    ----------
    checkpoint_path : str
        Path to checkpoint file.

    Returns
    -------
    dict with checkpoint contents
    """
    checkpoint = torch.load(
        checkpoint_path, weights_only=False
    )
    return checkpoint


def weights_init(module):
    """Kaiming He initialization for linear layers."""
    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight)
        if module.bias is not None:
            module.bias.data.fill_(0.0)


def build_run_name(tgt_type, model_type, head_size, seed, note=None):
    """
    Compose a fresh run's name from its defining pieces, as
    <tgt>_<head>[_<note>]_seed<N>. The head token is head-<head_size>
    for a resnet preset, or the model type for a headless standard
    model. An optional note, such as 'galfiltered-split', goes just
    before the seed, matching how scripts/evaluate.py names its
    reports. An explicit --run-name bypasses this.
    """
    head_token = (
        'head-{0}'.format(head_size) if head_size is not None
        else model_type
    )
    parts = [tgt_type, head_token]
    if note:
        parts.append(note)
    parts.append('seed{0}'.format(seed))
    return '_'.join(parts)


def _versioned_run_name(run_name, models_dir):
    """
    Return run_name, or its first free <run_name>_v<N> (N counting
    from 2) when models_dir already holds a directory by that name.
    A rerun of the same composed name then lands beside the earlier
    run instead of overwriting its checkpoints.
    """
    if not os.path.exists(os.path.join(models_dir, run_name)):
        return run_name
    version = 2
    while os.path.exists(
            os.path.join(
                models_dir,
                '{0}_v{1}'.format(run_name, version),
            )):
        version += 1
    return '{0}_v{1}'.format(run_name, version)


def main(
        task=None,
        model_type=None,
        split_file_path=None,
        run_name=None,
        note=None,
        n_epochs=100,
        batch_size=None,
        lr=None,
        seed=None,
        wandb_mode=None,
        resume_from=None,
        use_scheduler=None,
        pretrained=None,
        head_size=None,
        head_dropout=None,
        train_orientations=None,
        zero_channels=None,
        noise_channels=None,
        vmap_mode=None,
        tgt_type=None,
        dataset=None,
        scheduler_patience=None,
        es_patience=20):
    """
    Main training function.

    Parameters
    ----------
    task : str, optional
        'classifier' or 'regressor'. Required for a fresh run; must
        be omitted when resume_from is given, since a resumed run
        reuses the checkpoint's own recorded task.
    model_type : str, optional
        'standard' or 'resnet'. Required for a fresh run; must be
        omitted when resume_from is given, since a resumed run
        reuses the checkpoint's own recorded model_type.
    split_file_path : str, optional
        Path to a train/val split JSON. gallearn.splitting.write_split
        writes this file. A fresh run requires split_file_path
        (main() raises if split_file_path is still None after
        checking resume_from), so every fresh run says explicitly
        which split it uses. Omit split_file_path when passing
        resume_from. The split file's own 'metadata.dataset_path'
        entry determines which dataset this run trains against, so
        there is no separate dataset argument that could disagree
        with it. main() resolves the split's galaxy lists against
        the loaded dataset itself, so the true test set
        (gallearn.splitting.SPLITS_DIR's locked test_lock_v<N>.json
        files) never enters this function. The dataset named in
        split_file_path must already be locked via
        gallearn.dataset_lock.lock_dataset (e.g. via
        scripts/lock_dataset.py); main() raises otherwise.
    run_name : str, optional
        Name for this run. If None on a fresh run, build_run_name
        composes one from the target, head, note, and seed. Must be
        omitted when resume_from is given, since a resumed run
        reuses the checkpoint's own recorded run_name (needed to
        find its run directory and, if wandb_mode='r', to resume the
        same wandb run rather than starting a new one).
    note : str, optional
        A tag for the composed run name (see build_run_name), such as
        'galfiltered-split'. Only used when run_name is None on a
        fresh run; must be omitted when resume_from or an explicit
        run_name is given.
    n_epochs : int
        Number of epochs to train, counting from start_epoch (1 on a
        fresh run, checkpoint['epoch'] + 1 on a resumed run). Unlike
        every other parameter here, this is deliberately not
        restored from or checked against the checkpoint on resume:
        resuming specifically to run a different number of further
        epochs than originally requested is an expected, ordinary
        use case, not a mismatch to guard against.
    batch_size : int, optional
        Batch size. Defaults to 32 on a fresh run. Must be omitted
        when resume_from is given, since a resumed run reuses the
        checkpoint's own recorded batch_size: it directly determines
        how many optimizer steps happen per epoch, so training with
        a different batch_size than the checkpoint's is a real
        training-dynamics change, not a cosmetic one.
    lr : float, optional
        Learning rate. Defaults to 1e-3 on a fresh run. Must be
        omitted when resume_from is given. A resumed run's optimizer
        state (loaded from the checkpoint) already carries whatever
        lr the scheduler had decayed to, which silently overrides
        any lr passed here anyway; guarding against passing it
        avoids the false impression that --lr does something on a
        resumed run.
    seed : int, optional
        Random seed, controlling model weight initialization (via
        torch.manual_seed) and train_loader's shuffling order (via
        its generator). Defaults to 42 on a fresh run. Must be
        omitted when resume_from is given, since a resumed run
        restores the checkpoint's own recorded seed along with the
        shuffling generator's exact saved RNG state (see
        train_generator_state in save_checkpoint), rather than
        re-seeding from scratch.
    wandb_mode : str, optional
        'n' for no wandb, 'y' for a new run. Defaults to 'n' on a
        fresh run. Must be omitted when resume_from is given: a
        resumed run automatically continues its checkpoint's own
        wandb run if it had one (i.e. wandb_run_id is set in its
        train_config), or continues without wandb otherwise. There
        is no way to force wandb on or off for a resumed run
        independent of whether its checkpoint used it, since
        wandb_mode='r' as a distinct caller-chosen mode was a
        footgun: forgetting it silently dropped a stretch of metrics
        with no way to recover them.
    resume_from : str, optional
        Path to checkpoint to resume from. A resumed run always
        reuses the checkpoint's own recorded dataset and
        split_file_path, plus its already-resolved train/val row
        indices, instead of resolving them again, so main() raises
        if the caller also passes split_file_path rather than
        silently ignoring it.
    dataset : str, optional
        HDF5 dataset filename (resolved against project_data_dir
        in config). Overrides the dataset recorded in the split
        file, so one split's galaxy partition can train against a
        dataset holding a different target while the split file
        stays an unedited record of its own origin. Must be omitted
        when resume_from is given.
    use_scheduler : bool, optional
        Whether to use a ReduceLROnPlateau scheduler. Defaults to
        True on a fresh run. Must be omitted when resume_from is
        given, since a resumed run reuses the checkpoint's own
        recorded use_scheduler: switching it off partway through
        would silently freeze whatever lr the scheduler had already
        decayed to, and switching it on for a checkpoint trained
        without one would start decaying from an lr no scheduler
        has ever evaluated a plateau against.
    scheduler_patience : int, optional
        Number of epochs with no val-loss improvement before
        ReduceLROnPlateau halves the learning rate. Defaults to 5
        on a fresh run. Must be omitted when resume_from is given,
        since the checkpoint's own recorded patience governs the
        continuation; changing it mid-run would alter the decay
        schedule the optimizer was trained under.
    pretrained : bool, optional
        Only affects model_type='standard'. See create_model's
        pretrained parameter. Defaults to False on a fresh run. Must
        be omitted when resume_from is given. Functionally inert on
        resume either way, since model.load_state_dict() overwrites
        whatever initial weights create_model produced regardless of
        this flag; restored and guarded anyway so train_config's
        record of it can't disagree with what the checkpoint's
        weights actually are.
    head_size : str, optional
        Only affects model_type='resnet'. See create_model's
        head_size parameter for the named presets. Defaults to
        'small' on a fresh run. Must be omitted when resume_from is
        given, since a resumed run always reuses the checkpoint's
        own recorded head_size: building a different head shape than
        the checkpoint's weights would fail to load.
    head_dropout : float, optional
        Only affects model_type='resnet'. Dropout probability applied
        to the pooled feature vector before the head. Defaults to 0.5
        on a fresh run, the rate hardcoded there before this was a
        choice. Must be omitted when resume_from is given, since a
        resumed run reuses the checkpoint's own recorded
        head_dropout: changing the rate partway would alter the
        regularization the restored weights were trained under.
    train_orientations : list of str, optional
        If given, restricts the training set to rows whose
        orientation is in this list (e.g. ['projection_xy',
        'projection_yz', 'projection_zx']), leaving the val set's
        composition untouched. For ablating how much projection
        diversity affects generalization, holding everything else
        (dataset, split, scaling stats, val set) fixed; not meant
        for routine use, so there is no --train-orientations CLI
        flag, only this argument.
    zero_channels : list of int, optional
        Image channels to zero after scaling, in both the train and
        val datasets, for input ablations (e.g. [3] to remove the
        velocity map). Recorded in train_config so a run's wandb
        config says which channels it actually trained on. Like
        train_orientations, this is an experiment argument with no
        CLI flag.
    noise_channels : list of int, optional
        Image channels to replace with fresh standard-normal noise
        after scaling, in both datasets, redrawn on every read so a
        frozen per-galaxy field can't turn into a memorizable
        fingerprint. Same purpose as zero_channels, but it leaves
        every conv1 input channel live with no dead kernel slice, so
        it separates "this channel carried the signal" from anything
        else zeroing a channel changes. Also an experiment argument
        with no CLI flag, and also recorded in train_config.
    scheduler_patience : int, optional
        Number of epochs ReduceLROnPlateau waits for val loss to
        improve before halving the lr. Defaults to 5 on a fresh run.
        Checkpoints record what patience was used, so a resumed run
        always reuses it; must be omitted when resume_from is given.
    es_patience : int
        Number of consecutive epochs with no improvement in the
        tracked val metric (loss for regressor, F1 for classifier)
        before training halts early. Defaults to 20.
    """
    device = get_device()
    print('Using device: {0}'.format(device))

    # Load checkpoint if resuming
    checkpoint = None
    split_dict = None
    if resume_from is not None:
        if split_file_path is not None:
            raise ValueError(
                'split_file_path has no effect when resume_from is'
                ' given. A resumed run always reuses the'
                ' checkpoint\'s own recorded dataset, split, and'
                ' cached train/val indices. Omit --split when'
                ' passing --resume.'
            )
        if train_orientations is not None:
            raise ValueError(
                'train_orientations has no effect when resume_from'
                ' is given, since a resumed run reuses the'
                ' checkpoint\'s already-filtered cached train_idxs'
                ' rather than rebuilding them.'
            )
        if zero_channels is not None:
            raise ValueError(
                'zero_channels has no effect when resume_from is'
                ' given. A resumed run always reuses the'
                ' checkpoint\'s own recorded zero_channels, since'
                ' training on different input channels than the'
                ' restored weights saw is a different experiment,'
                ' not a continuation.'
            )
        if noise_channels is not None:
            raise ValueError(
                'noise_channels has no effect when resume_from is'
                ' given, for the same reason as zero_channels. A'
                ' resumed run reuses the checkpoint\'s own recorded'
                ' noise_channels.'
            )
        if vmap_mode is not None:
            raise ValueError(
                'vmap_mode has no effect when resume_from is given.'
                ' A resumed run reuses the checkpoint\'s own recorded'
                ' vmap_mode.'
            )
        if dataset is not None:
            raise ValueError(
                'dataset has no effect when resume_from is given. A'
                ' resumed run always reuses the checkpoint\'s own'
                ' recorded dataset, since its cached train_idxs are'
                ' raw row indices resolved against that dataset and'
                ' would point at different galaxies in another one.'
                ' Omit --dataset when passing --resume.'
            )
        if tgt_type is not None:
            raise ValueError(
                'tgt_type has no effect when resume_from is given.'
                ' A resumed run always reuses the checkpoint\'s own'
                ' recorded tgt_type, along with the target scaling'
                ' statistics fit under it, so it cannot continue'
                ' against a different target than it was trained'
                ' on. Omit --target when passing --resume.'
            )
        if task is not None or model_type is not None:
            raise ValueError(
                'task and model_type have no effect when resume_from'
                ' is given. A resumed run always reuses the'
                ' checkpoint\'s own recorded task and model_type,'
                ' since building a different architecture than the'
                ' checkpoint\'s weights would either fail to load or'
                ' silently produce a mismatched model. Omit --task'
                ' and --model when passing --resume.'
            )
        if run_name is not None:
            raise ValueError(
                'run_name has no effect when resume_from is given.'
                ' A resumed run always reuses the checkpoint\'s own'
                ' recorded run_name, both to find its run directory'
                ' and, if it had one, to resume the same wandb run.'
                ' Omit --run-name when passing --resume.'
            )
        if note is not None:
            raise ValueError(
                'note has no effect when resume_from is given, since'
                ' it only shapes a fresh run\'s composed run_name and'
                ' a resumed run reuses the checkpoint\'s own. Omit'
                ' --name-note when passing --resume.'
            )
        if wandb_mode is not None:
            raise ValueError(
                'wandb_mode has no effect when resume_from is given.'
                ' A resumed run automatically continues its'
                ' checkpoint\'s own wandb run if it had one, or'
                ' continues without wandb otherwise, so there\'s no'
                ' way to forget to reattach it. Omit --wandb when'
                ' passing --resume.'
            )
        if batch_size is not None:
            raise ValueError(
                'batch_size has no effect when resume_from is given.'
                ' A resumed run always reuses the checkpoint\'s own'
                ' recorded batch_size, since it directly determines'
                ' how many optimizer steps happen per epoch, and a'
                ' mismatch here is a real training-dynamics change,'
                ' not a cosmetic one. Omit --batch-size when passing'
                ' --resume.'
            )
        if lr is not None:
            raise ValueError(
                'lr has no effect when resume_from is given. A'
                ' resumed run\'s optimizer state already carries'
                ' whatever lr the scheduler had decayed to, which'
                ' silently overrides any lr passed here anyway.'
                ' Omit --lr when passing --resume.'
            )
        if seed is not None:
            raise ValueError(
                'seed has no effect when resume_from is given. A'
                ' resumed run restores the checkpoint\'s own'
                ' recorded seed along with the shuffling generator\'s'
                ' exact saved RNG state, rather than re-seeding from'
                ' scratch. Omit --seed when passing --resume.'
            )
        if use_scheduler is not None:
            raise ValueError(
                'use_scheduler has no effect when resume_from is'
                ' given. A resumed run always reuses the'
                ' checkpoint\'s own recorded use_scheduler: switching'
                ' it off partway through would silently freeze'
                ' whatever lr the scheduler had already decayed to,'
                ' and switching it on for a checkpoint trained'
                ' without one would start decaying from an lr no'
                ' scheduler has evaluated a plateau against. Omit'
                ' --no-scheduler when passing --resume.'
            )
        if pretrained is not None:
            raise ValueError(
                'pretrained has no effect when resume_from is given,'
                ' since model.load_state_dict() overwrites whatever'
                ' initial weights create_model produced regardless'
                ' of this flag. A resumed run always reuses the'
                ' checkpoint\'s own recorded pretrained, so'
                ' train_config\'s record of it can\'t disagree with'
                ' what the checkpoint\'s weights actually are. Omit'
                ' --pretrained when passing --resume.'
            )
        if head_size is not None:
            raise ValueError(
                'head_size has no effect when resume_from is given.'
                ' A resumed run always reuses the checkpoint\'s own'
                ' recorded head_size, since building a different'
                ' head shape than the checkpoint\'s weights would'
                ' fail to load. Omit --head-size when passing'
                ' --resume.'
            )
        if head_dropout is not None:
            raise ValueError(
                'head_dropout has no effect when resume_from is'
                ' given. A resumed run always reuses the'
                ' checkpoint\'s own recorded head_dropout, since'
                ' changing the rate partway would alter the'
                ' regularization its restored weights were trained'
                ' under. Omit --head-dropout when passing --resume.'
            )
        if scheduler_patience is not None:
            raise ValueError(
                'scheduler_patience has no effect when resume_from'
                ' is given. A resumed run always reuses the'
                ' checkpoint\'s own recorded scheduler_patience,'
                ' since changing it mid-run would alter the'
                ' plateau-detection logic for a scheduler that has'
                ' already decayed to some lr. Omit'
                ' --scheduler-patience when passing --resume.'
            )
        checkpoint = load_checkpoint(resume_from)
        saved_config = checkpoint.get('train_config', {})
        dataset = saved_config.get('dataset')
        split_fname = saved_config.get('split_fname')
        task = saved_config.get('task')
        model_type = saved_config.get('model_type')
        run_name = saved_config.get('run_name')
        wandb_run_id = saved_config.get('wandb_run_id')
        wandb_mode = 'r' if wandb_run_id is not None else 'n'
        batch_size = saved_config.get('batch_size')
        lr = saved_config.get('lr')
        seed = saved_config.get('seed')
        use_scheduler = saved_config.get('use_scheduler')
        pretrained = saved_config.get('pretrained')
        # Checkpoints written before head_size existed, for
        # model_type='resnet', all used the hardcoded shape
        # HEAD_PRESETS['large'] now names, so that's the correct
        # backward-compatible default here, not None. For
        # model_type='standard', head_size stays None either way,
        # since create_model rejects any non-None value for it.
        head_size = saved_config.get(
            'head_size', 'large' if model_type == 'resnet' else None
        )
        # Checkpoints predating head_dropout all ran the rate that
        # was hardcoded in cnn.ResNet.forward at the time, 0.5.
        head_dropout = saved_config.get(
            'head_dropout', 0.5 if model_type == 'resnet' else None
        )
        # Checkpoints written before tgt_type was recorded have none,
        # which leaves it to be resolved from the dataset's own
        # attributes below, exactly as a fresh run would.
        tgt_type = saved_config.get('tgt_type')
        zero_channels = saved_config.get('zero_channels')
        noise_channels = saved_config.get('noise_channels')
        vmap_mode = saved_config.get('vmap_mode')
        # Checkpoints predating scheduler_patience all ran the value
        # that was hardcoded at the time, 5.
        scheduler_patience = saved_config.get('scheduler_patience', 5)
    else:
        if task is None or model_type is None:
            raise ValueError(
                'task and model_type are required unless resuming'
                ' from a checkpoint that already recorded them.'
            )
        if split_file_path is None:
            raise ValueError(
                'split_file_path is required unless resuming from a'
                ' checkpoint that already recorded one. Create one'
                ' with scripts/split.py split, then pass it with'
                ' --split.'
            )
        wandb_run_id = None
        if wandb_mode is None:
            wandb_mode = 'n'
        if batch_size is None:
            batch_size = 32
        if lr is None:
            lr = 1e-3
        if seed is None:
            seed = 42
        if use_scheduler is None:
            use_scheduler = True
        if pretrained is None:
            pretrained = False
        if head_size is None and model_type == 'resnet':
            # 'small' is the one shrink that held up across both
            # seeds in the sSFR project's head-width sweep, a real
            # if weak result. 'minimal' cuts much further into
            # untested territory, closer to 'tiny', which
            # underperformed 'large' in that same sweep, so it isn't
            # a safe assumption for a default. head_size stays None
            # for model_type='standard', which create_model rejects
            # any non-None value for anyway.
            head_size = 'small'
        if head_dropout is None and model_type == 'resnet':
            # The rate cnn.ResNet.forward hardcoded before this was a
            # parameter. Kept as the default so runs stay comparable
            # to every result already in hand, not because anything
            # has shown 0.5 to be right here.
            head_dropout = 0.5
        if scheduler_patience is None:
            scheduler_patience = 5
        with open(split_file_path) as f:
            split_dict = json.load(f)
        # The split file records the dataset it was built against.
        # An explicit `dataset` overrides that, so one split's galaxy
        # partition can train against a different dataset (a
        # different target over the same galaxies, say) while the
        # split file stays an unedited record of its own origin.
        if dataset is None:
            dataset = split_dict['metadata']['dataset_path']
        # A resumed run never reopens the split file (see below), so
        # nothing downstream needs the literal path split_file_path
        # was passed in as, which is often absolute and specific to
        # whatever machine started the run. Recording just the
        # filename keeps train_config, checkpoints, and wandb config
        # portable across machines. dataset_fname below follows the
        # same rule for the dataset filename.
        split_fname = os.path.basename(split_file_path)
        # If the split filename marks a galfiltered population and
        # "galfiltered" is not already in the note, inject it so the
        # run name records the filtered origin without the caller
        # having to remember --name-note every time.
        if 'galfiltered' in split_fname and (
                note is None or 'galfiltered' not in note):
            note = 'galfiltered' if note is None else (
                'galfiltered_' + note
            )

    dataset_fname = os.path.basename(dataset)

    # Raises if dataset has no recorded hash lock yet, or if its
    # content has drifted since locking, so a checkpoint's cached
    # train_idxs/val_idxs (raw row indices) can't silently end up
    # pointing at different rows than the ones they were resolved
    # against originally.
    dataset_lock.verify_dataset(dataset_fname)

    train_config = {
        'task': task,
        'model_type': model_type,
        'split_fname': split_fname,
        'dataset': dataset_fname,
        'batch_size': batch_size,
        'lr': lr,
        'seed': seed,
        'use_scheduler': use_scheduler,
        'pretrained': pretrained,
        'head_size': head_size,
        'head_dropout': head_dropout,
        'train_orientations': train_orientations,
        'zero_channels': zero_channels,
        'noise_channels': noise_channels,
        'vmap_mode': vmap_mode,
        'run_name': run_name,
        'wandb_run_id': wandb_run_id,
        'scheduler_patience': scheduler_patience,
        'es_patience': es_patience,
    }

    # Load metadata (not the full image tensor) and resolve tgt_type
    # here, before wandb init below, so a fresh run's wandb project
    # can be named after the target it actually trains. A resumed
    # run already has tgt_type from the checkpoint by this point.
    print('Loading metadata...')
    d, N, hdf5_path = preprocessing.load_metadata(dataset)
    print('{0} galaxy images in data'.format(N))

    # A dataset built by a current src/Dataset.jl declares its own
    # target, and that declaration wins: it travels with the file, so
    # it cannot disagree with it. Passing tgt_type as well is an
    # error rather than a silent agreement check, since the only way
    # a caller can be right is by repeating what the file already
    # says. Older datasets predate the attribute and have no way to
    # answer, so those require tgt_type instead of defaulting to
    # sSFR and quietly mis-scaling some other target.
    if checkpoint is not None and tgt_type is not None:
        # Restored from the checkpoint, which is authoritative for a
        # resumed run: its target scaling statistics were fit under
        # this target. The resume guard above already rejected a
        # caller-supplied tgt_type, so this cannot be one.
        pass
    elif d['tgt_type'] is not None:
        if tgt_type is not None:
            raise ValueError(
                "Dataset '{0}' already declares its target as"
                " '{1}', so tgt_type would be redundant at best"
                ' and contradictory at worst. Omit --target here;'
                ' it exists only for datasets built before'
                ' src/Dataset.jl recorded this attribute, which'
                ' this one is not.'.format(dataset, d['tgt_type'])
            )
        tgt_type = d['tgt_type']
    elif tgt_type is None:
        raise ValueError(
            "Dataset '{0}' does not record which target it holds,"
            ' since it predates that attribute. Say which it is'
            ' with --target ({1}), or rebuild it with a current'
            ' scripts/build_dataset.jl.'.format(
                dataset, ', '.join(sorted(target_specs.REGISTRY))
            )
        )
    print('Target: {0}'.format(tgt_type))
    train_config['tgt_type'] = tgt_type

    # Compose a fresh run's name now that the target is known, so a
    # resumed run keeps its recorded name while a fresh one gets a
    # descriptive <tgt>_<head>[_<note>]_seed<N> rather than a bare
    # timestamp. An explicit run_name (set above, or restored from a
    # checkpoint on resume) passes through untouched.
    if run_name is None:
        run_name = build_run_name(
            tgt_type,
            model_type,
            head_size,
            seed,
            note=note,
        )
    # A fresh run whose composed (or explicit) name already has a
    # directory lands in a _v<N> sibling instead of overwriting the
    # earlier run's checkpoints. A resumed run keeps its name and
    # reuses its own directory, so it skips this.
    if checkpoint is None:
        models_dir = config.config['gallearn_paths']['models_dir']
        versioned = _versioned_run_name(run_name, models_dir)
        if versioned != run_name:
            print(
                'WARNING: a run directory named {0!r} already exists.'
                ' Saving this run as {1!r} to avoid overwriting it.'
                ' Pass --run-name or --name-note for a different'
                ' name, or --resume to continue the existing'
                ' run.'.format(run_name, versioned)
            )
            run_name = versioned
    train_config['run_name'] = run_name

    # Task-specific settings
    if task == 'classifier':
        loss_fn = nn.BCEWithLogitsLoss()
        metrics_fn = compute_classification_metrics
        best_metric_key = 'f1'
        higher_is_better = True
    elif task == 'regressor':
        loss_fn = nn.MSELoss()
        metrics_fn = compute_regression_metrics
        best_metric_key = 'loss'
        higher_is_better = False
    else:
        raise ValueError(
            "task must be 'classifier' or 'regressor', "
            "got '{0}'".format(task)
        )

    # Initialize wandb if requested. run_name is already composed
    # above, so wandb adopts it rather than generating its own. One
    # project per target keeps gas-fraction, dark-matter-fraction, and
    # future targets' runs from mixing into sSFR's history; sfr/avg_sfr
    # keep the original project name rather than move into the new
    # per-target scheme, so past sSFR runs stay where they already are.
    if wandb_mode in ('y', 'r'):
        import wandb
        if task == 'classifier':
            project = 'gallearn_quenched_classifier'
        elif tgt_type in ('sfr', 'avg_sfr'):
            project = 'sfr_gallearn'
        else:
            project = 'gallearn_{0}'.format(tgt_type)
        if wandb_mode == 'r':
            # wandb resumes by id, not by name; without the
            # original run's id, resume='must' fails even if name
            # matches an existing run, since a name isn't guaranteed
            # unique. wandb_mode is only ever set to 'r' above when
            # the checkpoint recorded a wandb_run_id, so it's always
            # available here.
            wandb.init(
                project=project,
                id=wandb_run_id,
                resume='must',
            )
        else:
            wandb.init(
                project=project,
                name=run_name,
                config=train_config,
            )
            train_config['wandb_run_id'] = wandb.run.id

    run_dir = os.path.join(
        config.config['gallearn_paths']['models_dir'],
        run_name,
    )
    os.makedirs(run_dir, exist_ok=True)
    print('Run directory: {0}'.format(run_dir))

    # Cheap, leak-free: which rows this task trains/evaluates on,
    # before any split resolution or scaling-statistic fitting.
    valid_indices = compute_valid_indices(task, d, N, tgt_type)
    rs = d['Re'][:N]

    # A resumed run reuses the checkpoint's cached train_idxs/
    # val_idxs rather than re-resolving split_dict, even though
    # dataset_lock.verify_dataset already guarantees the dataset's
    # content: split files, unlike test locks, are not immutable, so
    # a resumed run could otherwise pick up content someone rewrote
    # at split_file_path after the original run (e.g. a rerun of
    # scripts/split.py split with a different seed at the same
    # --output), switching a resumed run's train/val rows
    # mid-experiment with no warning. The checkpoint's cached indices
    # can't drift that way, since a resumed run never loads split_dict
    # at all.
    if checkpoint is not None:
        train_idxs = checkpoint['train_idxs']
        val_idxs = checkpoint['val_idxs']
    else:
        # Resolve the split file's galaxy-level train/val assignment
        # against this dataset's rows, then narrow to valid_indices,
        # so e.g. the regressor still drops a train/val galaxy's
        # quenched rows even though the split itself only knows
        # about galaxies.
        galaxy_index = splitting.build_galaxy_index(
            d['obs_sorted'][:N]
        )
        split_train_idxs, split_val_idxs = (
            splitting.resolve_split_indices(split_dict, galaxy_index)
        )
        valid_mask = torch.zeros(N, dtype=torch.bool)
        valid_mask[valid_indices] = True
        train_idxs = split_train_idxs[valid_mask[split_train_idxs]]
        val_idxs = split_val_idxs[valid_mask[split_val_idxs]]

    # Fit target-scaling stats (regressor only) on train_idxs alone,
    # or reuse a resumed run's cached stats verbatim so a resume
    # rescales targets identically to the original run rather than
    # refitting. Same for per-channel image scaling stats, computed
    # via a chunked pass over HDF5 that never loads the full image
    # tensor.
    print('Computing scaling stats...')
    if checkpoint is not None:
        targets, valid_indices, target_stats = prepare_targets(
            task,
            d,
            N,
            train_idxs,
            tgt_type,
            target_stats=checkpoint.get('target_stats'),
        )
        scaling_means = checkpoint['scaling_means']
        scaling_stds = checkpoint['scaling_stds']
        # Literal, not IMAGE_STRETCH: every checkpoint saved before this
        # key existed used 1e-5, whatever the constant says now.
        stretch = checkpoint.get('scaling_stretch', 1.e-5)
    else:
        targets, valid_indices, target_stats = prepare_targets(
            task,
            d,
            N,
            train_idxs,
            tgt_type,
        )
        stretch = preprocessing.IMAGE_STRETCH
        scaling_means, scaling_stds = (
            preprocessing.compute_scaling_stats(
                hdf5_path,
                train_idxs,
                stretch=stretch,
            )
        )

    if train_orientations is not None:
        orientations = d['orientations'][:N]
        keep_mask = torch.from_numpy(
            np.isin(orientations[train_idxs.numpy()], train_orientations)
        )
        train_idxs = train_idxs[keep_mask]

    print(
        'Drawing {0} according to the split file.'.format(
            len(train_idxs) + len(val_idxs)
        )
    )
    print(
        'Train: {0}, Val: {1}'.format(
            len(train_idxs), len(val_idxs)
        )
    )

    # Create lazy datasets that read from HDF5 on demand
    train_dataset = preprocessing.LazyGalaxyDataset(
        hdf5_path,
        train_idxs,
        scaling_means,
        scaling_stds,
        stretch,
        targets[train_idxs],
        rs[train_idxs],
        zero_channels=zero_channels,
        noise_channels=noise_channels,
        vmap_mode=vmap_mode,
    )
    val_dataset = preprocessing.LazyGalaxyDataset(
        hdf5_path,
        val_idxs,
        scaling_means,
        scaling_stds,
        stretch,
        targets[val_idxs],
        rs[val_idxs],
        zero_channels=zero_channels,
        noise_channels=noise_channels,
        vmap_mode=vmap_mode,
    )

    # train_loader's shuffling order is controlled entirely by this
    # generator (num_workers doesn't add any further randomness: the
    # batch composition is decided by the sampler in the main
    # process before dispatching to workers). A resumed run restores
    # its checkpoint's exact saved state, so it draws the same next
    # shuffle an uninterrupted run would have, rather than a
    # perturbation from replaying an earlier point in the sequence.
    train_generator = torch.Generator(device='cpu')
    if checkpoint is not None and 'train_generator_state' in checkpoint:
        train_generator.set_state(checkpoint['train_generator_state'])
    else:
        train_generator.manual_seed(seed)

    N_workers = 4
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=N_workers,
        persistent_workers=N_workers > 0,
        generator=train_generator,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=N_workers,
        persistent_workers=N_workers > 0,
        generator=torch.Generator(device='cpu'),
    )

    # Seeds model weight initialization: create_model's backbone
    # (torchvision's own init when pretrained=False) and, below,
    # weights_init's Kaiming init both draw from the global RNG.
    # Harmless on a resumed run, since load_state_dict overwrites
    # whatever initial weights result regardless.
    torch.manual_seed(seed)

    # Create model
    model = create_model(
        model_type,
        lr,
        dataset_fname,
        run_name,
        pretrained=pretrained,
        head_size=head_size,
        head_dropout=head_dropout,
    )
    model = model.to(device)

    # Initialize lazy layers with a forward pass
    with torch.no_grad():
        x0, r0, _ = train_dataset[0]
        x1, r1, _ = train_dataset[1]
        sample_X = torch.stack([x0, x1]).to(device)
        sample_rs = torch.stack([r0, r1]).to(device)
        model(sample_X, sample_rs)

    model.init_optimizer()

    # Resume from checkpoint or initialize weights
    start_epoch = 1
    if checkpoint is not None:
        model.load_state_dict(
            checkpoint['model_state_dict']
        )
        model.optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )
        start_epoch = checkpoint['epoch'] + 1
        print(
            'Resumed from epoch {0}'.format(
                checkpoint['epoch']
            )
        )
    else:
        model.apply(weights_init)

    print('\nModel architecture:\n{0}\n'.format(model))

    # For the classifier, recompute loss_fn with pos_weight now that
    # train_idxs is known. pos_weight = n_negative / n_positive makes each
    # positive (star-forming) sample contribute n_neg/n_pos times as much
    # to the loss as a negative (quenched) sample, so the model can't
    # minimize loss by always predicting star-forming.
    if task == 'classifier':
        train_targets = targets[train_idxs]
        n_pos = float((train_targets == 1).sum())
        n_neg = float((train_targets == 0).sum())
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(n_neg / n_pos, device=device)
        )

    # Learning rate scheduler
    if use_scheduler:
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                model.optimizer,
                mode='min',
                factor=0.5,
                patience=scheduler_patience,
            )
        )
    else:
        scheduler = None

    # Training loop
    print('Starting training...\n')
    # higher_is_better is set per-task above: True for classifier (F1),
    # False for regressor (loss). It controls which direction counts as
    # an improvement when deciding whether to save a checkpoint. On a
    # resume, seed best_metric from best.pt so the resumed run only
    # overwrites best.pt if it genuinely beats the run's all-time best
    # (not just the final checkpoint, which may be worse than best.pt).
    best_symlink = os.path.join(run_dir, 'best.pt')
    if checkpoint is not None and os.path.exists(best_symlink):
        best_ckpt = load_checkpoint(best_symlink)
        best_metric = best_ckpt['val_metrics'][best_metric_key]
    elif higher_is_better:
        best_metric = 0.0
    else:
        best_metric = float('inf')

    no_improve_count = 0

    for epoch in range(
            start_epoch, start_epoch + n_epochs):
        train_metrics = train_epoch(
            model, train_loader, loss_fn, device,
            metrics_fn,
        )
        val_metrics = evaluate(
            model, val_loader, loss_fn, device,
            metrics_fn, task,
        )

        if scheduler is not None:
            lr_before = scheduler.get_last_lr()[0]
            scheduler.step(val_metrics['loss'])
            lr_after = scheduler.get_last_lr()[0]
            if lr_after != lr_before:
                print(
                    'Epoch {0:3d} | Reducing learning rate to'
                    ' {1:.3e}.'.format(epoch, lr_after)
                )

        # Logging
        if task == 'classifier':
            # macro_f1 averages F1 across both classes equally, so a
            # model that ignores the minority class (quenched) is
            # penalized even if its star-forming F1 is high.
            print(
                'Epoch {0:3d} | '
                'Train Loss: {1:.4f}, '
                'Acc: {2:.3f} | '
                'Val Loss: {3:.4f}, '
                'Acc: {4:.3f}, '
                'Macro F1: {5:.3f}'.format(
                    epoch,
                    train_metrics['loss'],
                    train_metrics['accuracy'],
                    val_metrics['loss'],
                    val_metrics['accuracy'],
                    val_metrics['macro_f1'],
                )
            )
        else:
            print(
                'Epoch {0:3d} | '
                'Train Loss: {1:.4f}, '
                'RMSE: {2:.4f} | '
                'Val Loss: {3:.4f}, '
                'RMSE: {4:.4f}, '
                'MAE: {5:.4f}'.format(
                    epoch,
                    train_metrics['loss'],
                    train_metrics['rmse'],
                    val_metrics['loss'],
                    val_metrics['rmse'],
                    val_metrics['mae'],
                )
            )

        if wandb_mode in ('y', 'r'):
            import matplotlib.pyplot as plt
            import wandb
            log_dict = {
                'epoch': epoch,
                'train/loss': train_metrics['loss'],
                'val/loss': val_metrics['loss'],
                'learning rate': (
                    model.optimizer.param_groups[0]['lr']
                ),
            }
            if task == 'classifier':
                from sklearn.metrics import ConfusionMatrixDisplay
                fig, ax = plt.subplots()
                ConfusionMatrixDisplay.from_predictions(
                    val_metrics['labels'],
                    val_metrics['preds'],
                    display_labels=['quenched', 'star-forming'],
                    normalize='true',
                    ax=ax,
                )
                ax.set_title('Epoch {0}'.format(epoch))
                log_dict.update({
                    'train/accuracy': (
                        train_metrics['accuracy']
                    ),
                    'train/f1': train_metrics['f1'],
                    'val/accuracy': (
                        val_metrics['accuracy']
                    ),
                    'val/precision': (
                        val_metrics['precision']
                    ),
                    'val/recall': (
                        val_metrics['recall']
                    ),
                    'val/specificity': (
                        val_metrics['specificity']
                    ),
                    'val/f1': val_metrics['f1'],
                    'val/f1_quenched': (
                        val_metrics['f1_quenched']
                    ),
                    'val/macro_f1': val_metrics['macro_f1'],
                    'val/confusion_matrix': wandb.Image(fig),
                })
                plt.close(fig)
            else:
                log_dict.update({
                    'train/rmse': train_metrics['rmse'],
                    'train/mae': train_metrics['mae'],
                    'val/rmse': val_metrics['rmse'],
                    'val/mae': val_metrics['mae'],
                    'val/r2': val_metrics['r2'],
                })
            wandb.log(log_dict)

        # Save checkpoint if best metric
        val_value = val_metrics[best_metric_key]
        is_best = (
            (higher_is_better and val_value > best_metric)
            or (
                not higher_is_better
                and val_value < best_metric
            )
        )
        if is_best:
            best_metric = val_value
            no_improve_count = 0
            path = save_checkpoint(
                model,
                epoch,
                train_metrics,
                val_metrics,
                run_dir,
                train_idxs,
                val_idxs,
                train_config,
                train_generator.get_state(),
                scaling_means,
                scaling_stds,
                stretch,
                target_stats=target_stats,
            )
            update_best_symlink(run_dir, path)
            print(
                '  -> New best {0}! '
                'Saved checkpoint to {1}'.format(
                    best_metric_key, path
                )
            )
        else:
            no_improve_count += 1
            if no_improve_count >= es_patience:
                print(
                    'Epoch {0:3d} | Early stopping: no improvement'
                    ' in {1} for {2} epochs.'.format(
                        epoch,
                        best_metric_key,
                        es_patience,
                    )
                )
                break

    # Save final checkpoint
    save_checkpoint(
        model,
        epoch,
        train_metrics,
        val_metrics,
        run_dir,
        train_idxs,
        val_idxs,
        train_config,
        train_generator.get_state(),
        scaling_means,
        scaling_stds,
        stretch,
        target_stats=target_stats,
    )
    print(
        '\nTraining complete. Best validation {0}: {1:.4f}'.format(
            best_metric_key, best_metric
        )
    )

    if wandb_mode in ('y', 'r'):
        import wandb
        wandb.finish()

    return model
