"""Run Prototype count sensitivity with Full Optimal and independent stage stopping."""

from dataclasses import asdict
from pathlib import Path

from wyt_deltaei_coarse_grain.prototype_policy import PrototypePolicy

from ..full_optimal.config import build_parser, positive_int
from ..full_optimal.contracts import read_json
from ..full_optimal.run_pipeline import run
from ..full_optimal.task_planner import REPO


def main(argv=None):
    parser = build_parser()
    parser.description = __doc__
    parser.set_defaults(epochs=None, stage1_ratio=None, experiment="prototype")
    parser.add_argument("--profile", type=Path, default=REPO / "configs/full_optimal/prototype.json")
    parser.add_argument("--data-base", type=Path, help="Resolve batch paths under this directory")
    parser.add_argument("--dataset", nargs="+", help="Select these dataset IDs from the batch")
    parser.add_argument("--compare-hks", action="store_true",
                        help="Repeat the new preparation and audit it against legacy on the supported pairs")
    parser.add_argument("--recover-keff", action="store_true",
                        help="Revalidate completed training rejected by the old Keff export during collect")
    controls = ("stage1_min", "stage1_patience", "stage2_min", "stage2_patience", "check_every", "stability_window")
    for field in controls:
        parser.add_argument("--" + field.replace("_", "-"), type=positive_int)
    args = parser.parse_args(argv)
    if args.recover_keff and args.stage != "collect":
        parser.error("--recover-keff requires --stage collect.")
    if args.stage == "collect":
        return run(args)
    try:
        profile = read_json(args.profile)
        args.epochs = args.epochs if args.epochs is not None else profile["epochs"]
        args.stage1_ratio = args.stage1_ratio if args.stage1_ratio is not None else profile["stage1_ratio"]
        args.prototype_k = args.prototype_k or profile["prototype_k"]
        args.hks_solver = profile["hks_solver"]
        if args.hks_solver != "shift_invert":
            raise ValueError("Prototype experiments require one shift-invert HKS policy.")
        args.legacy_hks_exclude = profile["legacy_hks_exclude"]
        overrides = {field: getattr(args, field) for field in controls if getattr(args, field) is not None}
        policy = PrototypePolicy(**{**profile["prototype_policy"], **overrides})
        args.prototype_policy = asdict(policy)
        if args.epochs < 2 or not 0 < args.stage1_ratio < 1 or not args.prototype_k:
            raise ValueError("Prototype requires two nonempty stages and at least one initial K.")
        stage1 = min(args.epochs - 1, max(1, round(args.epochs * args.stage1_ratio)))
        policy.validate(min(args.prototype_k), stage1, args.epochs - stage1)
        if args.input_scale not in (None, "spot"):
            raise ValueError("Prototype experiments use Spot inputs.")
        args.input_scale = "spot"
        args.devices = args.devices or ["auto"]
        if args.batch_config is None and args.h5ad_t is None:
            args.batch_config = REPO / "configs/full_optimal/sensitivity.json"
        if args.data_base is not None:
            if args.batch_config is None:
                raise ValueError("--data-base requires a batch configuration.")
            args.data_base = args.data_base.resolve()
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
