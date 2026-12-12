"""Use sealed Full Optimal runs and project their assignments onto Spot geometry."""

from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd

from mignet_ce.downstream.full_optimal.config import build_main_parser, load_experiments, resolve_training_profile
from mignet_ce.downstream.full_optimal.contracts import check_completed, identity, read_json, source_stamp, write_json
from mignet_ce.downstream.full_optimal.task_planner import build_tasks

from .recover import recover_keff_run


def _grn_bundle(edges):
    return {"edges": edges, "vim": edges.with_name("grn_vim.npy"),
            "summary": edges.with_name("grn_summary.tsv")}


def _training_conditions(dataset, settings):
    defaults = dict(zip(dataset.scales, dataset.prototype_k))
    prototype_overrides = settings.get("prototype_k_by_pair", {}).get(dataset.id, {})
    seed_overrides = settings.get("seed_by_pair", {}).get(dataset.id, {})
    for overrides, name in ((prototype_overrides, "prototype"), (seed_overrides, "seed")):
        if overrides.keys() - set(dataset.spec.pair_labels):
            raise ValueError(f"{dataset.id}: {name} overrides include an unknown time pair")
        for label, values in overrides.items():
            if values.keys() - defaults.keys():
                raise ValueError(f"{dataset.id}/{label}: {name} overrides include an unknown input scale")
    conditions = {}
    for label, pair in zip(dataset.spec.pair_labels, dataset.spec.pairs):
        seeds = seed_overrides.get(label, {})
        for scale, k in {**defaults, **prototype_overrides.get(label, {})}.items():
            if (type(k) is not int or k < 2
                    or (scale != "spot" and k >= dataset.level_k[dataset.scales.index(scale) - 1])):
                raise ValueError(f"{dataset.id}/{scale}/{label}: invalid prototype K={k}")
            seed = seeds.get(scale, settings["seed"])
            if type(seed) is not int or seed < 0:
                raise ValueError(f"{dataset.id}/{scale}/{label}: invalid seed={seed}")
            conditions[scale, pair] = (k, seed)
    return conditions


def _experiments(datasets, settings, *, scales=None):
    experiments = []
    for ds in datasets:
        conditions = _training_conditions(ds, settings)
        for scale in ds.scales:
            if scales is not None and scale not in scales:
                continue
            samples = {}
            for time in ds.spec.time_points:
                files = ds.paths(scale, time)
                data = {
                    "h5ad": files["h5ad"], "grn": _grn_bundle(files["grn"]),
                    "cci": {"matrix": files["cci"], "index": files["cci_index"]},
                }
                if scale != "spot":
                    data.update(spot_h5ad=ds.paths("spot", time)["h5ad"], spot_domain_map=files["map"])
                    if ds.spec.species == "mouse" and all(
                        path.is_file() for path in (files["h5ad"], *data["cci"].values(), *data["grn"].values())
                    ):
                        # These runs reuse both networks. The Formal loader can use the
                        # archived domain expression matrix without rebuilding raw counts.
                        with h5py.File(files["h5ad"], "r") as h5ad:
                            if "layers/count" not in h5ad and "layers/counts" not in h5ad:
                                data["counts_source"] = "processed"
                samples[time] = data
            pairs_by_training = {}
            for pair in ds.spec.pairs:
                pairs_by_training.setdefault(conditions[scale, pair], []).append(pair)
            for (k, seed), pairs in pairs_by_training.items():
                experiments.append({
                    "dataset_id": ds.id, "organ": ds.spec.organs[0], "species": ds.spec.species,
                    "input_scale": scale, "prototype_k": [k], "seeds": [seed],
                    "pairs": pairs, "samples": samples,
                })
    return experiments


def _experiment_files(experiment):
    for data in experiment["samples"].values():
        yield data["h5ad"]
        yield from data["grn"].values()
        yield from data["cci"].values()
        if "spot_h5ad" in data:
            yield data["spot_h5ad"]
            yield data["spot_domain_map"]


def missing_optimal_inputs(dataset):
    return sorted({str(path) for exp in _experiments([dataset], {"seed": 42})
                   for path in _experiment_files(exp) if not path.is_file()})


def _selection_identity(dataset, settings):
    experiments = _experiments([dataset], settings)
    paths = sorted({path for exp in experiments for path in _experiment_files(exp)})
    options = {name: value for name, value in settings.items()
               if name not in {"prototype_k_by_pair", "seed_by_pair", "keff_recovery"}}
    recovery = settings.get("keff_recovery", {}).get(dataset.id)
    if recovery:
        options["keff_recovery"] = recovery
    return identity((experiments, options, [source_stamp(path) for path in paths]))


def _arguments(settings, batch, root, devices, workers):
    return ["--batch-config", str(batch), "--output-root", str(root),
            "--training-profile", "legacy",
            "--epochs", str(settings["epochs"]), "--knn-k", str(settings["knn_k"]),
            "--local-dims", str(settings["local_dims"]), "--local-graph-mode", settings["local_graph_mode"],
            "--cpu-workers", str(workers), "--devices", *devices]


def _sealed_run(directory, task_id):
    result = check_completed(directory, task_id)
    if result is None:
        return None
    run = Path(result["run_directory"]).resolve()
    if run != directory.resolve() / "run":
        raise ValueError(f"Unexpected run path in Full Optimal completion: {directory}")
    return run, result["metrics"]


def _external_index(roots, task_ids):
    index = {}
    for root in roots:
        manifest = read_json(root / "manifest.json")
        if manifest["schema_version"] != 1:
            raise ValueError(f"Unsupported Full Optimal manifest: {root}")
        for task in manifest["tasks"]:
            key = task["key"]
            if task["kind"] != "train" or key not in task_ids or key in index:
                continue
            directory = Path(task["directory"]).resolve()
            if not directory.is_relative_to(root):
                raise ValueError(f"Run directory falls outside {root}: {directory}")
            if _sealed_run(directory, key) is not None:
                index[key] = directory
    return index


def _completed_directory(task, output, settings):
    if _sealed_run(task.directory, task.key) is not None:
        return task.directory
    row = task.payload
    pair = f"{row['source_time']}->{row['target_time']}"
    configured = settings.get("keff_recovery", {}).get(row["dataset_id"], {})
    if row["input_scale"] in configured.get(pair, ()):
        return recover_keff_run(task, output)
    return None


def run_optimal(datasets, output, settings, devices, workers, reuse):
    missing_inputs = sorted({path for ds in datasets for path in missing_optimal_inputs(ds)})
    if missing_inputs:
        raise ValueError("Missing Full Optimal inputs:\n  " + "\n  ".join(missing_inputs))
    identities = {ds.id: _selection_identity(ds, settings) for ds in datasets}
    own_root = output / "optimal"
    full_batch, train_batch = (output / "batches" / name for name in ("full.json", "train.json"))
    experiments = _experiments(datasets, settings)
    write_json(full_batch, {"experiments": experiments})
    args = resolve_training_profile(build_main_parser().parse_args(
        _arguments(settings, full_batch, own_root, devices, workers)))
    planned = [task for task in build_tasks(load_experiments(args), args, own_root).values()
               if task.kind == "train"]
    directories = _external_index(reuse, {task.key for task in planned})
    recovery_errors = {}

    def find_completed(task):
        if task.key in directories or task.key in recovery_errors:
            return
        try:
            directory = _completed_directory(task, output, settings)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            recovery_errors[task.key] = str(error)
        else:
            if directory is not None:
                directories[task.key] = directory

    pending = set()
    for task in planned:
        find_completed(task)
        if task.key not in directories and task.key not in recovery_errors:
            row = task.payload
            pending.add((row["dataset_id"], row["input_scale"], row["source_time"], row["target_time"]))
    if pending:
        # Keep all three reference samples in each reduced experiment. They fix the
        # maturity inputs and therefore preserve the task identity of a full batch.
        reduced = []
        for exp in experiments:
            pairs = [pair for pair in exp["pairs"]
                     if (exp["dataset_id"], exp["input_scale"], *pair) in pending]
            if pairs:
                reduced.append({**exp, "pairs": pairs})
        write_json(train_batch, {"experiments": reduced})
        command = _arguments(settings, train_batch, own_root, devices, workers)
        recovered = sum(path.parent == output / "optimal_recovered" for path in directories.values())
        print(f"Training {len(pending)} missing Full Optimal run(s); "
              f"reusing {len(directories) - recovered}, recovered {recovered}.", flush=True)
        returncode = subprocess.run([sys.executable, "-B", "-u", "-m", "mignet_ce.downstream.full_optimal",
                                     *command]).returncode
    else:
        returncode = 0

    records = {ds.id: [] for ds in datasets}
    failures = []
    for task in planned:
        find_completed(task)
        directory = directories.get(task.key)
        row = task.payload
        pair = (row["source_time"], row["target_time"])
        if directory is None:
            label = f"{row['dataset_id']} {row['input_scale']} {pair[0]}->{pair[1]}"
            detail = recovery_errors.get(task.key)
            failures.append(f"{label} (recovery: {detail})" if detail else label)
            continue
        records[row["dataset_id"]].append({"scale": row["input_scale"], "pair": pair,
                                          "k": row["k"], "seed": row["seed"],
                                          "task_id": task.key, "directory": directory})
    for ds in datasets:
        if len(records[ds.id]) == len(ds.scales) * len(ds.spec.pairs):
            if identities[ds.id] != _selection_identity(ds, settings):
                raise ValueError(f"{ds.id}: Full Optimal input files changed during training")
            write_json(output / "optimal_selection" / f"{ds.id}.json", {
                "identity": identities[ds.id], "runs": records[ds.id],
            })
    if failures:
        raise RuntimeError(f"Full Optimal exit {returncode}. Incomplete runs: {', '.join(failures)}")
    print(f"Saved selections for {len(datasets)} dataset(s).", flush=True)


def _project(run, side, stage, scale, k):
    csv_path = run / f"assignments_{side}.csv"
    labels = pd.read_csv(csv_path, dtype={"spot_id": str}).set_index("spot_id")
    ids = stage.units[scale]
    if not labels.index.equals(ids):
        raise ValueError(f"Checkpoint row IDs do not match the input H5AD: {csv_path}")
    soft = np.load(run / f"S_{side}.npy", allow_pickle=False)
    if (soft.shape != (len(ids), k) or not np.isfinite(soft).all() or (soft < 0).any()
            or not np.allclose(soft.sum(axis=1), 1, rtol=0, atol=1e-5)):
        raise ValueError(f"Invalid soft assignments: {run}/{side}")
    hard = soft.argmax(axis=1)
    if not np.array_equal(labels.hard_cluster.to_numpy(), hard):
        raise ValueError(f"Checkpoint and exported hard labels disagree: {csv_path}")
    return stage.memberships[scale].map(pd.Series(hard, index=ids))


def read_optimal(dataset, output, settings, stages):
    path = output / "optimal_selection" / f"{dataset.id}.json"
    selection = read_json(path)
    if selection["identity"] != _selection_identity(dataset, settings):
        raise ValueError(f"Inputs or training settings changed since the optimal selection: {path}")
    expected = _training_conditions(dataset, settings)
    saved = {(row["scale"], tuple(row["pair"])): row for row in selection["runs"]}
    if set(saved) != set(expected) or len(saved) != len(selection["runs"]):
        raise ValueError(f"Incomplete or duplicate optimal selection: {path}")
    metrics, projections = {}, {}
    for (scale, pair), (k, seed) in expected.items():
        row = saved[(scale, pair)]
        if row.get("k", k) != k or row.get("seed", settings["seed"]) != seed:
            raise ValueError(f"Unexpected K or seed in optimal selection: {path}/{scale}/{pair}")
        result = _sealed_run(Path(row["directory"]), row["task_id"])
        if result is None:
            raise ValueError(f"Missing or corrupted Full Optimal run: {row['directory']}")
        run, metrics[(scale, pair)] = result
        projections[(scale, pair)] = tuple(_project(run, side, stages[time], scale, k)
                                           for side, time in zip(("t", "tp"), pair))
    return metrics, projections
