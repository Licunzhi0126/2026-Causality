"""Build a content-addressed task graph without creating outputs."""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from decimal import Decimal
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
import sys

from .contracts import existing_bundle, file_hash, identity, source_stamp


REPO = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Task:
    kind: str
    key: str
    dependencies: tuple[str, ...]
    payload: dict
    directory: Path


@lru_cache(maxsize=1)
def code_version():
    sources = {}
    for directory in ("mignet_ce", "wyt_deltaei_coarse_grain", "data_factory/lib"):
        for path in (REPO / directory).rglob("*.py"):
            if "tests" not in path.relative_to(REPO).parts:
                sources[path.relative_to(REPO).as_posix()] = file_hash(path)
    runner = REPO / "scripts" / "run_wyt_deltaei_coarse_grain.py"
    sources[runner.relative_to(REPO).as_posix()] = file_hash(runner)
    packages = {}
    for name in ("torch", "numpy", "scipy", "pandas", "h5py", "anndata", "scanpy",
                 "scikit-learn", "commot", "POT", "joblib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    torch_spec = find_spec("torch")
    if torch_spec is not None and torch_spec.origin:
        torch_version = Path(torch_spec.origin).with_name("version.py")
        packages["torch_active_installation"] = source_stamp(torch_version)
    return identity((sources, packages, sys.version))


def sample_roots(sample):
    roots = []
    for parent in sample.h5ad.parents:
        if parent.name in ("spot", "seurat_k40", "seurat_k150"):
            roots.append(parent.parent)
            break
    return roots


def locate_network(kind, experiment, sample):
    explicit = getattr(sample, kind)
    root = getattr(experiment, f"{kind}_root")
    if explicit is not None:
        return existing_bundle(kind.upper(), [explicit])
    if root is not None and not root.is_dir():
        raise ValueError(f"{kind.upper()} root is not a directory: {root}")
    if root is None and not experiment.network_discovery:
        return None
    if kind == "cci":
        roots = [root] if root else [
            parent / dirname for parent in sample_roots(sample) for dirname in ("cci_clean", "cci")
        ]
        names = (f"{sample.h5ad.stem}_CCI_total.npz", f"{sample.h5ad.stem}_index.tsv")
        candidates = [
            tuple(directory / name for name in names) for root in roots
            for directory in (root, root / experiment.input_scale,
                              root / experiment.input_scale / experiment.organ)
        ]
    else:
        roots = [root] if root else [parent / "grn" for parent in sample_roots(sample)]
        candidates = [
            tuple(directory / name for name in ("grn_edges.csv", "grn_vim.npy", "grn_summary.tsv"))
            for root in roots
            for directory in (root / sample.h5ad.stem, root / experiment.input_scale / sample.h5ad.stem,
                              root / experiment.input_scale / experiment.organ / sample.h5ad.stem)
        ]
    present = {tuple(path.resolve() for path in bundle) for bundle in candidates
               if any(path.exists() for path in bundle)}
    return existing_bundle(kind.upper(), sorted(present))


def reference_file(experiment, kind, sample):
    explicit = experiment.lr_table if kind == "cci" else experiment.tf_list
    if explicit:
        return explicit
    filename = "lr_pairs.tsv" if kind == "cci" else "tf_list.txt"
    if experiment.reference_root:
        root = experiment.reference_root
        candidates = [root / experiment.species / filename, root / filename]
    else:
        candidates = [
            root / "references" / filename
            for root in sample_roots(sample)
        ] + [REPO / "reference" / experiment.species / filename]
    return next((path for path in candidates if path.is_file()), None)


def _stamp_sample(sample, names):
    record = {"time": sample.time, "counts_source": sample.counts_source}
    record.update({name: source_stamp(getattr(sample, name)) for name in names})
    return record


def _domain_sample(experiment, sample):
    if not experiment.input_scale.startswith("seurat_k") or (sample.spot_h5ad and sample.spot_domain_map):
        return sample
    from mignet_ce.io.loaders import LayerDataResolver

    root = next(iter(sample_roots(sample)), None)
    local_map = sample.h5ad.with_name(f"{sample.h5ad.stem}_spot_domain_map.csv")
    spot, mapping = None, local_map if local_map.is_file() else None
    if root:
        resolver = LayerDataResolver(root)
        spot = resolver.paths("spot", experiment.organ, sample.time).h5ad
        if mapping is None:
            mapping = resolver.paths(experiment.input_scale, experiment.organ, sample.time).spot_domain_map
    return replace(sample, spot_h5ad=sample.spot_h5ad or spot,
                   spot_domain_map=sample.spot_domain_map or mapping)


def build_tasks(experiments, args, output):
    tasks: dict[str, Task] = {}
    code = code_version()
    epochs = getattr(args, "epoch_candidates", None) or (args.epochs,)
    repeats = getattr(args, "repeats", 1)
    training_repeats = getattr(args, "training_repeats", {})
    prototype_policy = getattr(args, "prototype_policy", None)

    def add(kind, payload, dependencies=(), path=()):
        keys = tuple(dict.fromkeys(task.key for task in dependencies))
        key = identity((code, kind, keys, payload))
        if key not in tasks:
            parent = "optimal_runs" if kind == "train" else "prepared"
            tasks[key] = Task(kind, key, keys, payload, output.joinpath(parent, *path, key[:20]))
        return tasks[key]

    for exp in experiments:
        ordered = sorted(exp.samples.values(), key=lambda sample: Decimal(sample.time))
        scope = {"dataset_id": exp.dataset_id, "organ": exp.organ, "input_scale": exp.input_scale,
                 "species": exp.species}
        place = (exp.dataset_id, exp.input_scale)
        used_times = {time for pair in exp.pairs for time in pair}
        sample_checks = {
            sample.time: add("validate", _stamp_sample(sample, ("h5ad",)), path=(*place, "validate"))
            for sample in ordered
        }
        used = [sample for sample in ordered if sample.time in used_times]
        use_external = all(sample.maturity is not None for sample in used)
        mixed_external = any(sample.maturity is not None for sample in ordered) and not use_external
        maturity_samples = used if use_external else [_domain_sample(exp, sample) for sample in ordered]
        maturity = add("maturity", {
            "feature_seed": args.feature_seed,
            **scope, "samples": [_stamp_sample(sample, ("h5ad", "maturity", "spot_h5ad", "spot_domain_map"))
                                 for sample in maturity_samples],
            "external": use_external, "mixed_external": mixed_external,
        }, [sample_checks[sample.time] for sample in maturity_samples], (*place, "maturity"))
        networks = {}
        for sample in used:
            for kind in ("cci", "grn"):
                problem = None
                try:
                    bundle = locate_network(kind, exp, sample)
                except ValueError as error:
                    bundle, problem = None, str(error)
                reference = reference_file(exp, kind, sample) if bundle is None else None
                commot = exp.commot_reference or REPO / "reference" / "COMMOT"
                mouse_database = (
                    commot / "commot/preprocessing/_data/LRdatabase/CellPhoneDB_v4.0/CellPhoneDBv4.0.mouse.csv"
                    if kind == "cci" and bundle is None and reference is None and exp.species == "mouse"
                    else None
                )
                networks[sample.time, kind] = add(kind, {
                    **scope, **_stamp_sample(sample, ("h5ad",)), "problem": problem,
                    "bundle": [source_stamp(path) for path in bundle] if bundle else None,
                    "reference": source_stamp(reference), "mouse_database": source_stamp(mouse_database),
                    "commot_reference": str(commot), "distance_threshold": exp.cci_distance_threshold,
                    "regulator_mode": exp.grn_regulator_mode,
                }, [sample_checks[sample.time]], (*place, kind))
        for source, target in exp.pairs:
            pair = {
                **scope, "source_time": source, "target_time": target,
                "source": str(exp.samples[source].h5ad), "target": str(exp.samples[target].h5ad),
            }
            pair_directory = (*place, f"{source}_to_{target}")
            dependencies = [maturity, *(networks[time, kind] for time in (source, target)
                                        for kind in ("cci", "grn"))]
            for repeat in range(1, repeats + 1):
                trial = {"repeat": repeat} if repeats > 1 else {}
                solver = {}
                if prototype_policy is not None:
                    solver = {"hks_solver": args.hks_solver, "verify_hks_repeat": args.compare_hks,
                              "compare_hks": args.compare_hks and exp.dataset_id not in args.legacy_hks_exclude}
                prepared = add("pair", {**pair, "feature_seed": args.feature_seed, **trial, **solver},
                               dependencies, (*pair_directory, "pair"))
                for seed in exp.seeds:
                    for replicate in range(1, training_repeats.get(seed, 1) + 1):
                        training_trial = {"repeat": replicate} if training_repeats else trial
                        for k in exp.prototype_k:
                            for budget in dict.fromkeys(epochs):
                                add("train", {
                                    **pair, **training_trial, "seed": seed, "feature_seed": args.feature_seed,
                                    "k": k, "epochs": budget, "stage1_ratio": args.stage1_ratio,
                                    "deterministic": args.deterministic,
                                    "local_graph_mode": args.local_graph_mode, "knn_k": args.knn_k,
                                    "local_dims": args.local_dims,
                                    **({"prototype_policy": prototype_policy, "hks_solver": args.hks_solver}
                                       if prototype_policy is not None else {}),
                                }, [prepared], (*pair_directory, f"k{k}", f"seed{seed}"))
    return tasks


def describe_plan(tasks):
    return [asdict(task) for task in tasks.values()]
