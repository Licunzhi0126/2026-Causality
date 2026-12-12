"""Resolve the Full Optimal CLI and batch experiment descriptions."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import math
import re


UNIFIED_PROFILE = Path(__file__).resolve().parents[3] / "configs/full_optimal/prototype_unified.json"


@dataclass(frozen=True)
class Sample:
    time: str
    h5ad: Path
    cci: tuple[Path, Path] | None = None
    grn: tuple[Path, Path, Path] | None = None
    maturity: Path | None = None
    counts_source: str | None = None
    spot_h5ad: Path | None = None
    spot_domain_map: Path | None = None


@dataclass(frozen=True)
class Experiment:
    dataset_id: str
    species: str
    input_scale: str
    organ: str
    samples: dict[str, Sample]
    pairs: tuple[tuple[str, str], ...]
    prototype_k: tuple[int, ...]
    seeds: tuple[int, ...]
    cci_root: Path | None
    grn_root: Path | None
    reference_root: Path | None
    lr_table: Path | None
    tf_list: Path | None
    commot_reference: Path | None
    cci_distance_threshold: float
    grn_regulator_mode: str
    network_discovery: bool


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def time_label(value) -> str:
    value = str(value)
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        raise ValueError(f"Expected a numerical time point, got {value!r}")
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"Expected a numerical time point, got {value!r}") from error
    if not number.is_finite() or not math.isfinite(float(number)):
        raise ValueError(f"Expected a finite time point, got {value!r}")
    return value


def label(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{field} must contain letters, digits, underscores, dots or hyphens.")
    return value


def path_from(base, value):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"Expected a nonempty file path, got {value!r}")
    return (base / value).resolve()


def numbers(value, *, minimum, field):
    values = [value] if type(value) is int else value
    if not isinstance(values, (list, tuple)) or not values or any(
        type(item) is not int or item < minimum for item in values
    ):
        raise ValueError(f"{field} requires integers >= {minimum}.")
    return tuple(dict.fromkeys(values))


def nonnegative_int(value):
    return numbers(int(value), minimum=0, field="value")[0]


def positive_int(value):
    return numbers(int(value), minimum=1, field="value")[0]


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite number.")
    return value


def stage_ratio(value):
    value = positive_float(value)
    if value >= 1:
        raise ValueError("Stage 1 ratio must be between 0 and 1.")
    return value


def parse_sample(time, entry, base):
    if isinstance(entry, str):
        entry = {"h5ad": entry}
    if not isinstance(entry, dict) or "h5ad" not in entry or entry["h5ad"] is None:
        raise ValueError(f"Sample {time} must provide its H5AD.")
    unexpected = set(entry) - {"h5ad", "cci", "grn", "maturity", "counts_source",
                               "spot_h5ad", "spot_domain_map"}
    if unexpected:
        raise ValueError(f"Unknown sample fields for {time}: {sorted(unexpected)}")

    def bundle(name, fields):
        if name not in entry:
            return None
        value = entry[name]
        if not isinstance(value, dict) or value.keys() != set(fields) or any(
            value[field] is None for field in fields
        ):
            raise ValueError(f"{time} {name} requires {', '.join(fields)}.")
        return tuple(path_from(base, value[field]) for field in fields)

    source = entry.get("counts_source")
    if source not in (None, "count", "counts", "raw.X", "X", "processed"):
        raise ValueError(f"Unsupported counts_source for {time}: {source!r}")
    return Sample(
        time=time,
        h5ad=path_from(base, entry["h5ad"]),
        cci=bundle("cci", ("matrix", "index")),
        grn=bundle("grn", ("edges", "vim", "summary")),
        maturity=path_from(base, entry.get("maturity")),
        counts_source=source,
        spot_h5ad=path_from(base, entry.get("spot_h5ad")),
        spot_domain_map=path_from(base, entry.get("spot_domain_map")),
    )


EXPERIMENT_OPTIONS = {
    "input_scale", "prototype_k", "seeds", "cci_root", "grn_root", "reference_root", "lr_table",
    "tf_list", "commot_reference", "cci_distance_threshold", "grn_regulator_mode", "network_discovery",
}
PATH_OPTIONS = {"cci_root", "grn_root", "reference_root", "lr_table", "tf_list", "commot_reference"}


def parse_experiment(raw, defaults, base, args):
    if not isinstance(raw, dict):
        raise ValueError("Each batch experiment must be an object.")
    unexpected = set(raw) - EXPERIMENT_OPTIONS - {"dataset_id", "species", "organ", "samples", "pairs"}
    if unexpected:
        raise ValueError(f"Unknown experiment fields: {sorted(unexpected)}")
    options = {**defaults, **raw}
    for key in EXPERIMENT_OPTIONS:
        override = getattr(args, key)
        if override is not None:
            options[key] = path_from(Path.cwd(), override) if key in PATH_OPTIONS else override
    dataset = label(raw.get("dataset_id"), "dataset_id")
    species = label(raw.get("species"), "species").lower()
    organ = label(raw.get("organ", dataset), "organ")
    if not isinstance(raw.get("samples"), dict) or len(raw["samples"]) < 2:
        raise ValueError(f"{dataset} must specify at least two samples.")
    time_points = [time_label(time) for time in raw["samples"]]
    if len({Decimal(time) for time in time_points}) != len(time_points):
        raise ValueError(f"{dataset} has duplicate numerical times.")
    samples = {time: parse_sample(time, raw["samples"][time], base) for time in time_points}
    raw_pairs = raw.get("pairs")
    if not isinstance(raw_pairs, list) or not raw_pairs:
        raise ValueError(f"{dataset} must specify a nonempty list of time-point pairs.")
    pairs = []
    for pair in raw_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid time-point pair for {dataset}: {pair!r}")
        source, target = map(time_label, pair)
        if source == target or source not in samples or target not in samples:
            raise ValueError(f"Invalid time-point pair for {dataset}: {pair!r}")
        pairs.append((source, target))
    mode = options.get("grn_regulator_mode", "auto")
    if mode not in ("auto", "all_genes", "tf_only"):
        raise ValueError(f"Unsupported GRN regulator mode: {mode!r}")
    discover = options.get("network_discovery", True)
    if type(discover) is not bool:
        raise ValueError("network_discovery must be a JSON boolean.")
    return Experiment(
        dataset_id=dataset, species=species, organ=organ,
        input_scale=label(options.get("input_scale", "spot"), "input_scale"),
        samples=samples, pairs=tuple(dict.fromkeys(pairs)),
        prototype_k=numbers(options.get("prototype_k", getattr(args, "default_prototype_k", 40)),
                            minimum=2, field="prototype_k"),
        seeds=numbers(options.get("seeds", 42), minimum=0, field="seeds"),
        cci_distance_threshold=positive_float(options.get("cci_distance_threshold", 200)),
        grn_regulator_mode=mode, network_discovery=discover,
        **{key: path_from(base, options.get(key)) for key in PATH_OPTIONS},
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument("--batch-config", type=Path)
    input_mode.add_argument("--h5ad-t", type=Path)
    parser.add_argument("--h5ad-tp", type=Path)
    parser.add_argument("--times", nargs=2)
    parser.add_argument("--species")
    parser.add_argument("--dataset-id")
    parser.add_argument("--organ")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("full", "prepare", "train", "collect"), default="full")
    parser.add_argument("--prototype-k", "--k", nargs="+", type=positive_int)
    parser.add_argument("--seed", "--seeds", dest="seeds", nargs="+", type=nonnegative_int)
    parser.add_argument("--feature-seed", type=nonnegative_int, default=42)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input-scale")
    parser.add_argument("--devices", nargs="+")
    parser.add_argument("--cpu-workers", type=positive_int, default=64)
    parser.add_argument("--gpu-memory-threshold", type=positive_float, default=18.0)
    parser.add_argument("--gpu-wait-timeout", type=positive_float, default=600.0)
    parser.add_argument("--epochs", type=positive_int, default=1500)
    parser.add_argument("--stage1-ratio", type=stage_ratio, default=0.45)
    parser.add_argument("--knn-k", type=positive_int, default=30)
    parser.add_argument("--local-dims", type=positive_int, default=2)
    parser.add_argument("--local-graph-mode", choices=("all_features", "coords", "legacy_features"),
                        default="all_features")
    parser.add_argument("--alpha-cci", type=float, choices=(0.2,), default=0.2)
    parser.add_argument("--visualization", choices=("none", "default"), default="none")
    parser.add_argument("--grn-regulator-mode", choices=("auto", "all_genes", "tf_only"))
    parser.add_argument("--cci-distance-threshold", type=positive_float)
    parser.add_argument("--network-discovery", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    for key in sorted(PATH_OPTIONS):
        parser.add_argument("--" + key.replace("_", "-"), type=Path)
    return parser


def build_main_parser():
    parser = build_parser()
    parser.set_defaults(epochs=None, stage1_ratio=None)
    parser.add_argument("--training-profile", choices=("unified", "legacy"), default="unified",
                        help="Use the unified early-stopping defaults or the historical Full Optimal protocol")
    return parser


def resolve_training_profile(args):
    if args.training_profile == "legacy":
        args.epochs = args.epochs if args.epochs is not None else 1500
        args.stage1_ratio = args.stage1_ratio if args.stage1_ratio is not None else 0.45
        return args

    from wyt_deltaei_coarse_grain.prototype_policy import PrototypePolicy

    with UNIFIED_PROFILE.open(encoding="utf-8") as stream:
        profile = json.load(stream)
    args.default_prototype_k = profile["prototype_k"]
    args.epochs = args.epochs if args.epochs is not None else profile["epochs"]
    args.stage1_ratio = args.stage1_ratio if args.stage1_ratio is not None else profile["stage1_ratio"]
    args.hks_solver = profile["hks_solver"]
    args.legacy_hks_exclude = profile["legacy_hks_exclude"]
    args.compare_hks = False
    policy = PrototypePolicy(**profile["prototype_policy"])
    stage1 = min(args.epochs - 1, max(1, round(args.epochs * args.stage1_ratio)))
    policy.validate(min(args.default_prototype_k), stage1, args.epochs - stage1)
    args.prototype_policy = asdict(policy)
    return args


def load_experiments(args):
    if args.batch_config:
        if any((args.h5ad_tp, args.times, args.species, args.dataset_id, args.organ)):
            raise ValueError("Batch mode cannot be combined with single-pair options.")
        file = args.batch_config.resolve()
        with file.open(encoding="utf-8-sig") as stream:
            raw = json.load(stream, object_pairs_hook=unique_object)
        if not isinstance(raw, dict) or set(raw) - {"defaults", "experiments"}:
            raise ValueError("Batch JSON requires experiments and supports optional defaults.")
        base = getattr(args, "data_base", None) or file.parent
        experiments = raw.get("experiments")
        defaults = raw.get("defaults", {})
        if not isinstance(defaults, dict) or defaults.keys() - EXPERIMENT_OPTIONS:
            raise ValueError("Invalid batch defaults.")
        if not isinstance(experiments, list) or not experiments:
            raise ValueError("Batch JSON requires at least one experiment.")
    else:
        if args.h5ad_t is None or args.h5ad_tp is None or not args.times or not args.species:
            raise ValueError("Single-pair mode requires --h5ad-t, --h5ad-tp, --times and --species.")
        time, next_time = args.times
        if time == next_time:
            raise ValueError("The two time points must be distinct.")
        experiments = [{
            "dataset_id": args.dataset_id or args.species,
            "species": args.species,
            "organ": args.organ or args.dataset_id or args.species,
            "samples": {time: {"h5ad": str(args.h5ad_t)}, next_time: {"h5ad": str(args.h5ad_tp)}},
            "pairs": [[time, next_time]],
        }]
        base, defaults = Path.cwd(), {}
    selected = set(getattr(args, "dataset", None) or ())
    if selected:
        experiments = [item for item in experiments if item.get("dataset_id") in selected]
        missing = selected - {item["dataset_id"] for item in experiments}
        if missing:
            raise ValueError(f"Unknown dataset IDs: {', '.join(sorted(missing))}")
    return [parse_experiment(item, defaults, base, args) for item in experiments]
