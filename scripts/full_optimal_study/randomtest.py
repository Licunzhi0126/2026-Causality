"""Repeat the Full Optimal trainer with a single, archived pair preparation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import mkdtemp

from mignet_ce.downstream.full_optimal.collector import _write_csv, inspect_run
from mignet_ce.downstream.full_optimal.contracts import (
    check_completed, file_hash, identity, read_json, verify_stamps, write_json,
)
from mignet_ce.downstream.full_optimal.scheduler import output_lock, select_gpus
from mignet_ce.downstream.full_optimal.task_planner import code_version


RUNNER = "scripts.run_wyt_deltaei_coarse_grain"
TRAINING_OPTIONS = ("k", "epochs", "knn_k", "local_dims", "local_graph_mode")
FIXED_ARRAYS = ("maturity_t.npy", "maturity_tp.npy", "PIJ_micro_train.npy",
                "Z_micro_t.npy", "Z_micro_tp.npy")
CONFIDENCE_ARRAYS = ("maturity_confidence_t.npy", "maturity_confidence_tp.npy")
METRICS = ("trained_delta_EI", "CQ_induced", "closure_JS_direct_bits")
RUN_COLUMNS = ("trial", "seed", "repeat", "different_seeds", "same_seed", "status",
               "fixed_inputs_verified", *METRICS, "EI_micro_fixed", "selected_epoch",
               "Keff_t", "Keff_tp", "strict_checkpoint_found", "best_joint_fallback_used",
               "above_natural_level2", "error", "log", "run_directory")
SUMMARY_COLUMNS = ("group", "metric", "planned", "success", "failed", "pending", "mean", "sd",
                   "min", "max", "range", "natural_level2_delta_ei_bits", "above_natural_level2")


def _pair_dependency(directory, task_id):
    root = next((parent.parent for parent in directory.parents if parent.name == "optimal_runs"), None)
    if root is None:
        raise ValueError(f"Expected an archived Full Optimal run under optimal_runs: {directory}")
    manifest = root / "manifest.json"
    tasks = read_json(manifest)["tasks"] if manifest.is_file() else []
    tasks_by_id = {task["key"]: task for task in tasks}
    train = tasks_by_id.get(task_id)
    if train and train["kind"] == "train" and Path(train["directory"]).resolve() == directory:
        pair_id, = train["dependencies"]
        if pair_id in tasks_by_id:
            return Path(tasks_by_id[pair_id]["directory"]), pair_id

    # A later dataset-specific batch can replace the root manifest.
    for path in sorted((root / "logs" / task_id[:20]).glob("*.json")):
        worker = read_json(path)
        if worker["task"] == task_id and Path(worker["directory"]).resolve() == directory:
            pair, = worker["dependencies"]
            return Path(pair["directory"]), pair["task_id"]
    raise ValueError(f"Cannot locate the prepared pair for {task_id} in {manifest} or its worker logs.")


def _unit_order(run):
    orders = []
    for side in ("t", "tp"):
        with (run / f"assignments_{side}.csv").open(encoding="utf-8", newline="") as stream:
            orders.append(identity([row["spot_id"] for row in csv.DictReader(stream)]))
    return orders


def _training_args(plan, seed, run, device):
    arguments = plan["pair_arguments"].copy()
    arguments[arguments.index("--seed") + 1] = str(seed)
    for key in TRAINING_OPTIONS:
        arguments.extend(("--" + key.replace("_", "-"), str(plan["baseline_config"][key])))
    return [*arguments, "--prepared-cache", plan["cache"]["path"],
            "--out-dir", str(run), "--device", device]


def _verify_config(plan, config, seed, run, device):
    expected = {**plan["baseline_config"], "seed": seed, "out_dir": str(run), "device": device}
    differences = sorted(key for key in expected.keys() | config.keys()
                         if expected.get(key) != config.get(key))
    if differences:
        raise ValueError(f"Training configuration differs from the baseline: {', '.join(differences)}")


def _build_plan(settings, study_root):
    seeds = settings["seeds"]
    repeat_seed, repeat_count = settings["repeat_seed"], settings["repeat_count"]
    reference = settings["natural_level2_delta_ei_bits"]
    if (len(seeds) < 2 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds) or type(repeat_seed) is not int or repeat_seed not in seeds
            or type(repeat_count) is not int or repeat_count < 2 or not math.isfinite(reference)):
        raise ValueError("Use unique nonnegative seeds, include repeat_seed, and specify at least two repeats.")

    selection = study_root / "optimal_selection" / f"{settings['dataset_id']}.json"
    matches = [row for row in read_json(selection)["runs"]
               if row["scale"] == settings["input_scale"] and row["pair"] == settings["pair"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching scale and time pair in {selection}.")
    selected = matches[0]
    task_id = selected["task_id"]
    directory = Path(selected["directory"]).resolve()
    run = directory / "run"
    baseline = check_completed(directory, task_id)
    if baseline is None or Path(baseline["run_directory"]).resolve() != run:
        raise ValueError(f"Baseline run failed Full Optimal completion validation: {directory}")
    config = read_json(run / "config.json")
    if config["k"] != selected["k"] or config["seed"] != selected["seed"]:
        raise ValueError(f"Baseline K or seed differs from {selection}.")

    pair_directory, pair_id = _pair_dependency(directory, task_id)
    pair = check_completed(pair_directory, pair_id)
    if pair is None or pair.get("cache") != "prepared.pkl":
        raise ValueError(f"Prepared pair failed Full Optimal completion validation: {pair_directory}")
    cache = (pair_directory / pair["cache"]).resolve()
    pair_arguments = pair["arguments"]
    if pair_arguments.count("--seed") != 1:
        raise ValueError(f"Expected a single preparation seed in {pair_directory / 'pair.json'}.")
    frozen = (*FIXED_ARRAYS, *(name for name in CONFIDENCE_ARRAYS if (run / name).is_file()))
    trials = [{"trial": f"seed{seed}-repeat{repeat:02d}", "seed": seed, "repeat": repeat,
               "different_seeds": repeat == 1, "same_seed": seed == repeat_seed}
              for seed in seeds
              for repeat in range(1, (repeat_count if seed == repeat_seed else 1) + 1)]
    return {"settings": settings, "selection": str(selection), "baseline_task_id": task_id,
            "baseline_run": str(run), "baseline_config": config, "pair_task_id": pair_id,
            "baseline_metrics": {key: baseline["metrics"][key] for key in METRICS},
            "pair_arguments": pair_arguments, "cache": {"path": str(cache), "sha256": file_hash(cache)},
            "array_hashes": {name: file_hash(run / name) for name in frozen},
            "unit_order": _unit_order(run), "trials": trials}


def _preflight(plan, device):
    from scripts.run_wyt_deltaei_coarse_grain import build_argparser
    from wyt_deltaei_coarse_grain.training_config import build_training_config

    run = Path(plan["baseline_run"])
    seed = plan["baseline_config"]["seed"]
    backend = "cpu" if device == "cpu" else "cuda"
    arguments = build_argparser().parse_args(_training_args(plan, seed, run, backend))
    config = asdict(build_training_config(arguments))
    config["out_dir"] = str(config["out_dir"])
    _verify_config(plan, config, seed, run, backend)


def _verify_outputs(plan, run, seed, device):
    _verify_config(plan, read_json(run / "config.json"), seed, run, device)
    for name, digest in plan["array_hashes"].items():
        if file_hash(run / name) != digest:
            raise ValueError(f"Fixed input differs from the baseline: {name}")
    if _unit_order(run) != plan["unit_order"]:
        raise ValueError("Spot IDs or order differ from the baseline.")
    return inspect_run(run, {"seed": seed, **{key: plan["baseline_config"][key] for key in TRAINING_OPTIONS}})


def _run_trial(plan, trial, root, environment):
    verify_stamps([plan["cache"]])
    trial_root = root / "trials" / trial["trial"]
    trial_root.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=trial_root))
    run, log = attempt / "run", attempt / "train.log"
    seed, device = trial["seed"], plan["execution"]["backend"]
    command = [sys.executable, "-B", "-u", "-m", RUNNER, *_training_args(plan, seed, run, device)]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    verify_stamps([plan["cache"]])
    record = {"log": str(log), "run_directory": str(run), "fixed_inputs_verified": False}
    try:
        if result.returncode != 0:
            with log.open(encoding="utf-8", errors="replace") as stream:
                last_line = ""
                for line in stream:
                    if line.strip():
                        last_line = line.strip()
            raise ValueError(f"Trainer exit {result.returncode}. {last_line}")
        metrics = _verify_outputs(plan, run, seed, device)
        if any(not math.isfinite(metrics[key]) for key in METRICS):
            raise ValueError("Trainer produced a non-finite primary metric.")
        record.update(metrics, status="success", fixed_inputs_verified=True)
    except (OSError, ValueError, KeyError) as error:
        record.update(status="failed", error=str(error))
    write_json(trial_root / "result.json", record)
    print(f"  {record['status']} | {log}", flush=True)


def _report(plan, root):
    reference = plan["settings"]["natural_level2_delta_ei_bits"]
    runs = []
    for trial in plan["trials"]:
        path = root / "trials" / trial["trial"] / "result.json"
        result = read_json(path) if path.is_file() else {"status": "pending"}
        row = {**trial, **result}
        if row["status"] == "success":
            row["above_natural_level2"] = row["trained_delta_EI"] > reference
        runs.append(row)

    summary = []
    for group in ("different_seeds", "same_seed"):
        members = [row for row in runs if row[group]]
        successful = [row for row in members if row["status"] == "success"]
        counts = {"planned": len(members), "success": len(successful),
                  "failed": sum(row["status"] == "failed" for row in members),
                  "pending": sum(row["status"] == "pending" for row in members)}
        for metric in METRICS:
            values = [row[metric] for row in successful]
            row = {"group": group, "metric": metric, **counts}
            if values:
                row.update(mean=mean(values), min=min(values), max=max(values),
                           range=max(values) - min(values), sd=stdev(values) if len(values) > 1 else None)
            if metric == "trained_delta_EI":
                row.update(natural_level2_delta_ei_bits=reference,
                           above_natural_level2=sum(run["above_natural_level2"] for run in successful))
            summary.append(row)
        print(f"{group}: {counts['success']}/{counts['planned']} successful, "
              f"{counts['failed']} failed, {counts['pending']} pending", flush=True)
    _write_csv(root / "runs.csv", runs, RUN_COLUMNS)
    _write_csv(root / "summary.csv", summary, SUMMARY_COLUMNS)
    print(f"Reports: {root / 'runs.csv'}, {root / 'summary.csv'}", flush=True)
    return int(any(row["status"] != "success" for row in runs))


def _train(plan, root, device):
    uuid = select_gpus([device]).get(device)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid or "", "PYTHONHASHSEED": "0",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "NUMEXPR_NUM_THREADS": "1"}
    environment.setdefault("NUMBA_CACHE_DIR", str(root / "runtime_cache" / "numba"))
    plan["execution"] = {"backend": "cuda" if uuid else "cpu", "gpu_uuid": uuid,
                         "code_version": code_version(), "script_sha256": file_hash(__file__),
                         "environment": {key: environment.get(key) for key in (
                             "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                             "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "NUMEXPR_NUM_THREADS", "NUMBA_CACHE_DIR")}}
    manifest = root / "experiment.json"
    if manifest.exists():
        if read_json(manifest) != plan:
            raise ValueError(f"Experiment inputs or environment changed. Use a new --output-root: {root}")
    else:
        write_json(manifest, plan)
    for index, trial in enumerate(plan["trials"], 1):
        result = root / "trials" / trial["trial"] / "result.json"
        if not result.is_file():
            print(f"[{index}/{len(plan['trials'])}] {trial['trial']}", flush=True)
            _run_trial(plan, trial, root, environment)
    return _report(plan, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("plan", "train", "report"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/full_optimal/randomtest_mouse_heart.json"))
    parser.add_argument("--study-root", type=Path, default=Path("output/full_optimal_study"),
                        help="Existing Full Optimal Study output root containing optimal_selection")
    parser.add_argument("--output-root", type=Path, help="Experiment output (default: STUDY_ROOT/randomtest)")
    parser.add_argument("--device", default="cuda:0", help="One device for all trials, such as cuda:0 or cpu")
    args = parser.parse_args(argv)
    study_root = args.study_root.resolve()
    root = (args.output_root or study_root / "randomtest").resolve()
    try:
        if args.stage == "report":
            with output_lock(root):
                return _report(read_json(root / "experiment.json"), root)
        plan = _build_plan(read_json(args.config), study_root)
        _preflight(plan, args.device)
        print(f"Baseline: {plan['baseline_run']} | K={plan['baseline_config']['k']}", flush=True)
        print(f"Frozen input: {plan['cache']['path']} | SHA-256 {plan['cache']['sha256']}", flush=True)
        arguments = plan["pair_arguments"]
        for side in ("t", "tp"):
            print(f"Maturity {side}: {arguments[arguments.index(f'--maturity-{side}') + 1]}", flush=True)
        for trial in plan["trials"]:
            print(f"  {trial['trial']}", flush=True)
        if args.stage == "plan":
            return 0
        with output_lock(root):
            return _train(plan, root, args.device)
    except KeyboardInterrupt:
        print("Randomtest interrupted. Re-run train to complete the remaining trials.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as error:
        print(f"Full Optimal randomtest: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
