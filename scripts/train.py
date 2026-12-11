if __name__ == '__main__':
    import argparse
    import os

    import gallearn

    parser = argparse.ArgumentParser(
        description='Train galaxy models'
    )
    parser.add_argument(
        '--task',
        type=str,
        choices=['classifier', 'regressor'],
        default=None,
        help=(
            'Task type: classifier (quenched vs'
            ' star-forming) or regressor (sSFR prediction'
            ' on star-forming galaxies). Required unless'
            ' --resume names a checkpoint that already'
            ' recorded one; must be omitted when --resume'
            ' is given'
        ),
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['standard', 'resnet'],
        default=None,
        help=(
            'Model architecture: standard (torchvision'
            ' ResNet-18 backbone) or resnet (custom'
            ' ResNet). Required unless --resume names a'
            ' checkpoint that already recorded one; must be'
            ' omitted when --resume is given'
        ),
    )
    parser.add_argument(
        '--split',
        type=str,
        default=None,
        help=(
            'Path to a train/val split JSON, from'
            ' scripts/split.py split. Its recorded dataset_path'
            ' determines the dataset this run trains against.'
            ' Required unless --resume names a checkpoint that'
            ' already recorded one; must be omitted when --resume'
            ' is given.'
        ),
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help=(
            'HDF5 dataset filename (resolved against'
            ' project_data_dir in config). Trains against this'
            ' dataset instead of the one --split records. Use'
            ' it to run an existing split\'s galaxy partition'
            ' against a dataset holding a different target,'
            ' which keeps results comparable across targets and'
            ' leaves the split file an unedited record of its'
            ' own origin. Must be omitted when --resume is'
            ' given.'
        ),
    )
    parser.add_argument(
        '--target',
        type=str,
        choices=['sfr', 'avg_sfr', 'fgas', 'fdm', 'mtot_rhalfstar'],
        default=None,
        help=(
            'Which target the dataset holds. Only for datasets'
            ' built before the pipeline recorded this in the HDF5'
            ' itself; those datasets require it. Passing it for a'
            ' dataset that does declare its own target is an'
            ' error. Must be omitted when --resume is given.'
        ),
    )
    parser.add_argument(
        '--run-name',
        type=str,
        default=None,
        help=(
            'Name for this training run. Default: a composed'
            ' <tgt>_<head>[_<name-note>]_seed<N>. Must be omitted'
            ' when --resume is given, since a resumed run reuses the'
            ' checkpoint\'s own recorded run_name'
        ),
    )
    parser.add_argument(
        '--name-note',
        type=str,
        default=None,
        help=(
            'A tag to drop into the composed run name, just before'
            ' the seed (e.g. "galfiltered-split" ->'
            ' <tgt>_<head>_galfiltered-split_seed<N>). Affects only'
            ' the run name. Ignored when --run-name sets the name'
            ' outright, and must be omitted when --resume is given.'
        ),
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of epochs (default: %(default)s)',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help=(
            'Batch size (default: 32). Must be omitted when'
            ' --resume is given, since a resumed run reuses the'
            ' checkpoint\'s own recorded batch_size'
        ),
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help=(
            'Learning rate (default: 1e-3). Must be omitted when'
            ' --resume is given: a resumed run\'s optimizer state'
            ' already carries whatever lr the scheduler had'
            ' decayed to'
        ),
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help=(
            'Random seed (default: 42). Must be omitted when'
            ' --resume is given, since a resumed run reuses the'
            ' checkpoint\'s own recorded seed and shuffling state'
        ),
    )
    parser.add_argument(
        '-w', '--wandb',
        type=str,
        choices=['n', 'y'],
        default=None,
        help=(
            'Wandb mode: n=none, y=new run (default: n). Must be'
            ' omitted when --resume is given: a resumed run'
            ' automatically continues its checkpoint\'s own wandb'
            ' run if it had one, or continues without wandb'
            ' otherwise'
        ),
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from',
    )
    parser.add_argument(
        '--no-scheduler',
        action='store_true',
        default=None,
        help=(
            'Disable the learning rate scheduler. Must be omitted'
            ' when --resume is given, since a resumed run reuses'
            ' the checkpoint\'s own recorded use_scheduler'
        ),
    )
    parser.add_argument(
        '--pretrained',
        action='store_true',
        default=None,
        help=(
            'Only affects --model standard. Start its ResNet-18'
            ' backbone from ImageNet weights instead of a random'
            ' init. Must be omitted when --resume is given, since'
            ' a resumed run reuses the checkpoint\'s own recorded'
            ' pretrained'
        ),
    )
    parser.add_argument(
        '--head-size',
        type=str,
        choices=['tiny', 'minimal', 'small', 'medium', 'large'],
        default=None,
        help=(
            'Only affects --model resnet: names cnn.ResNet\'s'
            ' fully-connected head shape (default: small), listed'
            ' smallest to largest. tiny=[32,16,8,4],'
            ' minimal=[64,32], small=[128,64,32,16,8],'
            ' medium=[512,256,128,64,32],'
            ' large=[2048,1024,256,128,64]. Must be omitted when'
            ' --resume is given, since a resumed run reuses the'
            ' checkpoint\'s own recorded head_size'
        ),
    )

    parser.add_argument(
        '--head-dropout',
        type=float,
        default=None,
        help=(
            'Only affects --model resnet: dropout probability applied'
            ' to the pooled feature vector before the head, where it'
            ' drops whole pooled channels (default: 0.5). Pass 0.0 to'
            ' disable. Must be omitted when --resume is given, since'
            ' a resumed run reuses the checkpoint\'s own recorded'
            ' head_dropout'
        ),
    )

    parser.add_argument(
        '--scheduler-patience',
        type=int,
        default=None,
        help=(
            'Number of epochs ReduceLROnPlateau waits for val loss to'
            ' improve before halving the lr (default: 5). Must be'
            ' omitted when --resume is given, since a resumed run'
            ' reuses the checkpoint\'s own recorded scheduler_patience'
        ),
    )
    parser.add_argument(
        '--early-stopping',
        type=int,
        default=20,
        dest='es_patience',
        help=(
            'Stop training after this many consecutive epochs with no'
            ' improvement in the tracked val metric (default:'
            ' %(default)s).'
        ),
    )
    parser.add_argument(
        '--vmap-mode',
        type=str,
        choices=['normal', 'mask-only'],
        default=None,
        help=(
            'How to present velocity map (channel 3) to the network.'
            ' normal: standard NaN-to-zero then standardize (the'
            ' default when omitted). mask-only: replace vmap with a'
            ' binary gas-presence mask (1.0 where gas, 0.0'
            ' elsewhere), keeping the footprint but destroying all'
            ' kinematic information. Must be omitted when --resume is'
            ' given, since a resumed run reuses the checkpoint\'s own'
            ' recorded vmap_mode.'
        ),
    )
    parser.add_argument(
        '--noise-channels',
        type=int,
        nargs='+',
        default=None,
        dest='noise_channels',
        help=(
            'Image channel indices to replace with fresh'
            ' standard-normal noise after scaling, for input'
            ' ablations (e.g. --noise-channels 0 1 2 to remove the'
            ' ugr photometry bands). Redrawn on every read so the'
            ' network cannot memorize a per-galaxy fingerprint. Must'
            ' be omitted when --resume is given.'
        ),
    )

    args = parser.parse_args()

    if args.dataset is not None and os.sep in args.dataset:
        parser.error(
            '--dataset must be a bare filename, not a path.'
            ' Pass just the filename; the script resolves it'
            ' against project_data_dir in config.'
        )

    use_scheduler = (
        None if args.no_scheduler is None else not args.no_scheduler
    )

    vmap_mode = (
        None if args.vmap_mode == 'normal' else args.vmap_mode
    )

    gallearn.train.main(
        task=args.task,
        model_type=args.model,
        split_file_path=args.split,
        run_name=args.run_name,
        note=args.name_note,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        wandb_mode=args.wandb,
        resume_from=args.resume,
        use_scheduler=use_scheduler,
        pretrained=args.pretrained,
        head_size=args.head_size,
        head_dropout=args.head_dropout,
        tgt_type=args.target,
        dataset=args.dataset,
        scheduler_patience=args.scheduler_patience,
        vmap_mode=vmap_mode,
        noise_channels=args.noise_channels,
        es_patience=args.es_patience,
    )
