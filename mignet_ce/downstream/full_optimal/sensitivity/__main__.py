"""Run the Full Optimal determinism check or epoch sensitivity experiment."""

from pathlib import Path

from ..config import build_parser, positive_int
from ..run_pipeline import run


def main(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.add_argument("--experiment", choices=("determinism", "epochs"), required=True)
    parser.add_argument("--data-base", type=Path, help="Resolve batch paths under this directory")
    parser.add_argument("--dataset", nargs="+", help="Select these dataset IDs from the batch")
    parser.add_argument("--epoch-candidates", nargs="+", type=positive_int)
    parser.add_argument("--repeats", type=positive_int)
    parser.set_defaults(epochs=None)
    args = parser.parse_args(argv)
    if args.data_base is not None:
        if args.batch_config is None and args.stage != "collect":
            parser.error("--data-base requires --batch-config")
        args.data_base = args.data_base.resolve()
    if args.experiment == "epochs":
        if args.repeats is not None:
            parser.error("--repeats is for --experiment determinism")
        if args.epochs is not None and args.epoch_candidates is not None:
            parser.error("Choose either --epochs or --epoch-candidates")
        args.repeats = 1
        args.devices = args.devices or ["auto"]
        if args.epochs is None and args.epoch_candidates is None:
            args.epoch_candidates = [1500, 2000, 3000, 4000, 5000]
    else:
        if args.epoch_candidates is not None or not args.deterministic:
            parser.error("The determinism check uses --epochs and requires deterministic algorithms")
        args.repeats = args.repeats or 3
        args.devices = args.devices or ["cuda:0"]
        if len(args.devices) != 1 or args.devices == ["auto"] or args.repeats < 2:
            parser.error("Use one explicit device and at least two repeats for the determinism check")
    args.epochs = args.epochs or 1500
    if min(args.epoch_candidates or [args.epochs]) < 2:
        parser.error("Two-stage experiments require at least two epochs")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
