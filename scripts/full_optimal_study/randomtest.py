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

from mignet_ce.downstream.full_optimal.collector import _write_csv, collect, inspect_run
from mignet_ce.downstream.full_optimal.config import (
    build_main_parser, parse_experiment, positive_int, resolve_training_profile,
)
from mignet_ce.downstream.full_optimal.contracts import (
    check_completed, file_hash, identity, read_json, verify_stamps, write_json,
)
from mignet_ce.downstream.full_optimal.run_pipeline import _check_output_root, _dry_run
from mignet_ce.downstream.full_optimal.scheduler import output_lock, schedule, select_gpus
from mignet_ce.downstream.full_optimal.sensitivity.convergence import _audit_repeats, publish as publish_convergence
from mignet_ce.downstream.full_optimal.task_planner import REPO, Task, build_tasks, code_version, describe_plan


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
UNIFIED_STAGES = ("actual_stage1_epochs", "actual_stage2_epochs", "stage1_stop_reason", "stage2_stop_reason",
                  "stage1_best_epoch", "stage2_selected_epoch", "checkpoint_L_gap")
UNIFIED_METRICS = (*METRICS, "I_retained_bits", "checkpoint_L_gap", "hardK_t", "hardK_tp",
                   "actual_stage1_epochs", "actual_stage2_epochs")
COMPLETED = ("success", "reused")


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


def _validate_settings(settings):
    seeds = settings["seeds"]
    repeat_seed, repeat_count = settings["repeat_seed"], settings["repeat_count"]
    reference = settings["natural_level2_delta_ei_bits"]
    if (len(seeds) < 2 or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds) or type(repeat_seed) is not int or repeat_seed not in seeds
            or type(repeat_count) is not int or repeat_count < 2 or not math.isfinite(reference)):
        raise ValueError("Use unique nonnegative seeds, include repeat_seed, and specify at least two repeats.")


def _build_plan(settings, study_root):
    _validate_settings(settings)
    seeds = settings["seeds"]
    repeat_seed, repeat_count = settings["repeat_seed"], settings["repeat_count"]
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


def _report(plan, root, results=None):
    reference = plan["settings"]["natural_level2_delta_ei_bits"]
    runs = []
    for trial in plan["trials"]:
        path = root / "trials" / trial["trial"] / "result.json"
        if results is None:
            result = read_json(path) if path.is_file() else {"status": "pending"}
        else:
            result = results[trial["task_id"]]
        row = {**trial, **result}
        if row["status"] in COMPLETED:
            row["above_natural_level2"] = row["trained_delta_EI"] > reference
        runs.append(row)

    summary = []
    for group in ("different_seeds", "same_seed"):
        members = [row for row in runs if row[group]]
        successful = [row for row in members if row["status"] in COMPLETED]
        counts = {"planned": len(members), "success": len(successful),
                  "failed": sum(row["status"] in ("failed", "blocked") for row in members),
                  "pending": sum(row["status"] == "pending" for row in members)}
        for metric in (METRICS if results is None else UNIFIED_METRICS):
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
    columns = RUN_COLUMNS if results is None else (
        *RUN_COLUMNS, "task_id", "selected_checkpoint", "I_retained_bits", "hardK_t", "hardK_tp",
        *UNIFIED_STAGES, "device", "gpu_uuid", "micro_pij_sha256",
    )
    _write_csv(root / "runs.csv", runs, columns)
    _write_csv(root / "summary.csv", summary, SUMMARY_COLUMNS)
    print(f"Reports: {root / 'runs.csv'}, {root / 'summary.csv'}", flush=True)
    return int(any(row["status"] not in COMPLETED for row in runs))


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


def _unified_plan(settings, args, root):
    from .natural import load_dataset
    from .optimal import _experiments

    _validate_settings(settings)
    study_path = args.study_config.resolve()
    study = read_json(study_path)
    dataset_ids = [row for row in study["datasets"] if row["id"] == settings["dataset_id"]]
    if len(dataset_ids) != 1 or settings["input_scale"] != "spot":
        raise ValueError("Unified randomtest requires one Spot dataset from the study configuration.")
    data_base = (args.data_base or Path(study["data_base"])).resolve()
    dataset = load_dataset(dataset_ids[0], study_path, data_base, study["training"]["prototype_k"])
    matches = [row for row in _experiments([dataset], study["training"], scales=("spot",))
               if tuple(settings["pair"]) in row["pairs"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one Spot time pair {settings['pair']} in {study_path}.")
    pipeline_args = resolve_training_profile(build_main_parser().parse_args([
        "--output-root", str(root), "--devices", *(args.devices or ["auto"]),
        "--cpu-workers", str(args.cpu_workers), "--feature-seed", str(settings.get("feature_seed", 42)),
    ]))
    pipeline_args.training_repeats = {settings["repeat_seed"]: settings["repeat_count"]}
    raw = {**matches[0], "pairs": [settings["pair"]], "seeds": settings["seeds"],
           "prototype_k": pipeline_args.default_prototype_k}
    experiment = parse_experiment(raw, {}, data_base, pipeline_args)
    tasks = build_tasks([experiment], pipeline_args, root)
    trials = []
    for task in tasks.values():
        if task.kind == "train":
            seed, repeat = task.payload["seed"], task.payload["repeat"]
            trials.append({"task_id": task.key, "trial": f"seed{seed}-repeat{repeat:02d}",
                           "seed": seed, "repeat": repeat, "different_seeds": repeat == 1,
                           "same_seed": seed == settings["repeat_seed"]})
    pairs = {tasks[trial["task_id"]].dependencies for trial in trials}
    if len(trials) != len(settings["seeds"]) + settings["repeat_count"] - 1 or len(pairs) != 1:
        raise ValueError("Unified randomtest requires one shared prepared pair and the configured trial count.")
    plan = {"training_profile": "unified", "settings": settings, "trials": trials,
            "tasks": describe_plan(tasks)}
    return plan, tasks, pipeline_args


def _unified_report(plan, root):
    tasks = {row["key"]: Task(**{**row, "directory": Path(row["directory"]).resolve()}) for row in plan["tasks"]}
    if any(not task.directory.is_relative_to(root) for task in tasks.values()):
        raise ValueError("Randomtest task path is outside its output root.")
    state_file = root / "execution.json"
    states = read_json(state_file) if state_file.is_file() else {}
    results = {}
    completed = {}
    same_seed = {}
    fingerprints = {}
    for trial in plan["trials"]:
        key = trial["task_id"]
        task = tasks[key]
        if trial["same_seed"]:
            same_seed[key] = task
        result = check_completed(task.directory, key)
        state = states.setdefault(key, {"status": "pending"})
        if result is None:
            if state["status"] in COMPLETED:
                state.update(status="failed", error="Completed artifacts failed revalidation.")
            results[key] = state
            continue
        run = task.directory / "run"
        pair_id, = task.dependencies
        if pair_id not in fingerprints:
            pair = check_completed(tasks[pair_id].directory, pair_id)
            if pair is None:
                raise ValueError("Randomtest's shared prepared pair failed completion validation.")
            fingerprints[pair_id] = pair["fingerprints"]
        runtime = read_json(run / "reproducibility.json")
        if runtime["input_fingerprints"] != fingerprints[pair_id]:
            raise ValueError(f"Randomtest prepared inputs changed: {run}")
        gpu_uuid = runtime["environment"]["visible_device"] or None
        if trial["same_seed"] and gpu_uuid != plan["repeat_gpu_uuid"]:
            raise ValueError(f"Randomtest repeat ran on the wrong GPU: {run}")
        if state["status"] not in COMPLETED:
            state = states[key] = {"status": "reused"}
        summary = read_json(run / "summary.json")
        results[key] = {**state, **result["metrics"], "run_directory": str(run), "fixed_inputs_verified": True,
                        **{field: summary[field] for field in UNIFIED_STAGES if field != "stage2_selected_epoch"},
                        "stage2_selected_epoch": result["metrics"]["selected_epoch"] - summary["actual_stage1_epochs"],
                        "device": runtime["environment"]["device"],
                        "gpu_uuid": gpu_uuid,
                        "micro_pij_sha256": fingerprints[pair_id]["micro_pij"]}
        completed[key] = run
    collect(root, tasks, states)
    report_status = _report(plan, root, results)
    publish_convergence(root, tasks, "epochs")
    _audit_repeats(root, same_seed, completed)
    return report_status


def _run_unified(settings, args, root):
    plan, tasks, options = _unified_plan(settings, args, root)
    print(f"Randomtest: 1 shared prepared pair, {len(plan['trials'])} training tasks.", flush=True)
    if args.stage == "plan":
        return _dry_run(tasks)
    _check_output_root(root)
    devices = select_gpus(options.devices)
    if devices and args.repeat_device not in devices:
        raise ValueError("--repeat-device must be one of the GPUs selected by --devices.")
    plan["repeat_gpu_uuid"] = devices.get(args.repeat_device)
    if plan["repeat_gpu_uuid"]:
        options.gpu_by_seed = {settings["repeat_seed"]: plan["repeat_gpu_uuid"]}
    manifest = root / "experiment.json"
    with output_lock(root):
        if manifest.exists() and identity(read_json(manifest)) != identity(plan):
            raise ValueError(f"Experiment inputs, profile, or repeat GPU changed. Use a new --output-root: {root}")
        write_json(manifest, plan)
        states = schedule(root, tasks, options)
        write_json(root / "execution.json", states)
        return _unified_report(plan, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("plan", "train", "report"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/full_optimal/randomtest_mouse_heart.json"))
    parser.add_argument("--study-root", type=Path, default=Path("output/full_optimal_study"),
                        help="Existing Full Optimal Study output root containing optimal_selection")
    parser.add_argument("--output-root", type=Path, help="Experiment output under STUDY_ROOT by default")
    parser.add_argument("--device", default="cuda:0", help="One device for all trials, such as cuda:0 or cpu")
    parser.add_argument("--study-config", type=Path, default=REPO / "configs/full_optimal/paper_study.json")
    parser.add_argument("--data-base", type=Path, help="Data factory parent directory for the unified experiment")
    parser.add_argument("--devices", nargs="+", help="GPU list or auto for the unified experiment")
    parser.add_argument("--repeat-device", default="cuda:0", help="Fixed GPU for the unified same-seed repetitions")
    parser.add_argument("--cpu-workers", type=positive_int, default=64)
    args = parser.parse_args(argv)
    study_root = args.study_root.resolve()
    try:
        settings = read_json(args.config) if args.stage != "report" or args.output_root is None else {}
        unified = settings.get("training_profile") == "unified"
        subdirectory = "randomtest_unified" if unified else "randomtest"
        root = (args.output_root or study_root / subdirectory).resolve()
        if args.stage == "report":
            if not (root / "experiment.json").is_file():
                raise ValueError(f"Missing randomtest experiment manifest in {root}.")
            with output_lock(root):
                plan = read_json(root / "experiment.json")
                return _unified_report(plan, root) if plan.get("training_profile") == "unified" else _report(plan, root)
        if unified:
            return _run_unified(settings, args, root)
        plan = _build_plan(settings, study_root)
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
