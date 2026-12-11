"""Validate and summarize the per-epoch Formal Two-stage history."""

from collections import defaultdict
from math import ceil

from ..collector import _write_csv
from ..contracts import check_completed, file_hash, read_json, write_json


IDENTIFIERS = ("dataset_id", "input_scale", "source_time", "target_time", "k", "seed", "feature_seed",
               "epochs", "stage1_ratio")
TAIL_METRICS = ("loss", "delta_EI", "closure_quality", "L_gap", "hardK_t", "hardK_tp")
RAW_LOSS = {"ei_objective": "−ΔEI", "L_align": "Alignment", "L_closure": "Closure", "L_dev": "Development",
            "L_gap": "Occupancy gap", "L_keff": "Keff floor", "L_retain_norm": "Retained information",
            "L_retain_floor": "Retained floor", "L_ei_constraint": "EI constraint"}
WEIGHTED_LOSS = {"weighted_ei": "EI objective", "weighted_align": "Alignment", "weighted_closure": "Closure",
                 "weighted_dev": "Development", "weighted_gap": "Occupancy gap", "weighted_keff": "Keff floor",
                 "weighted_retain_norm": "Retained information", "weighted_retain_floor": "Retained floor",
                 "weighted_ei_constraint": "EI constraint", "weighted_stage2_cq": "Stage 2 CQ"}


def _read_history(run, metadata, verified):
    import numpy as np
    import pandas as pd

    config = read_json(run / "config.json")
    frame = pd.read_csv(run / "metrics.csv")
    budget = metadata["epochs"]
    boundary = min(budget - 1, max(1, round(budget * config["stage1_ratio"])))
    if config.get("prototype_policy") is not None:
        progress_file = run / "training_progress.json"
        if not verified and not progress_file.is_file():
            return None
        progress = read_json(progress_file)
        stage1, stage2 = progress["actual_stage1_epochs"], progress["actual_stage2_epochs"]
        if not 1 <= stage1 <= boundary or not 1 <= stage2 <= budget - boundary:
            if not verified:
                return None
            raise ValueError(f"Prototype actual epochs fall outside their stage caps in {run}")
        boundary, budget = stage1, stage1 + stage2
    if len(frame) != budget or frame["epoch"].tolist() != list(range(1, budget + 1)) or (
        frame["stage"].tolist() != ["stage1"] * boundary + ["stage2"] * (budget - boundary)
    ):
        if not verified:
            return None
        raise ValueError(f"Missing or misordered Stage 1 / Stage 2 epochs in {run}")
    frame["ei_objective"] = -frame["delta_EI"].where(frame["stage"] == "stage1", 0.0)
    if "weighted_ei" not in frame:
        frame["weighted_ei"] = config["lambda_ei"] * frame["ei_objective"]
    required = set(TAIL_METRICS) | RAW_LOSS.keys() | WEIGHTED_LOSS.keys() | {"EI_micro_fixed", "EI_macro"}
    if required - set(frame) or not np.isfinite(frame[list(required)].to_numpy(dtype=float)).all():
        raise ValueError(f"Incomplete or non-finite convergence metrics in {run}")
    if verified:
        summary = read_json(run / "summary.json")
        if not 1 <= summary["stage1_best_epoch"] <= boundary < summary["best_joint_epoch"] <= budget:
            raise ValueError(f"Checkpoint epochs are outside their stages in {run}")
    else:
        eligible = frame.loc[frame["stage1_eligible"].eq(True)]
        summary = {"stage1_best_epoch": int(eligible.loc[eligible["delta_EI"].idxmax(), "epoch"]),
                   "best_joint_epoch": None}
    return frame, boundary, summary


def _tail_rows(frame, summary, metadata):
    for stage in ("stage1", "stage2"):
        history = frame.loc[frame["stage"] == stage]
        tail = history.tail(ceil(len(history) / 10))
        epoch = summary["stage1_best_epoch"] if stage == "stage1" else summary["best_joint_epoch"]
        for name in TAIL_METRICS:
            values = tail[name]
            midpoint = max(1, len(values) // 2)
            yield {
                **metadata, "stage": stage, "metric": name, "stage_epochs": len(history),
                "tail_epochs": len(tail), "tail_start_epoch": int(tail["epoch"].iloc[0]),
                "tail_min": values.min(), "tail_max": values.max(), "tail_std": values.std(ddof=0),
                "tail_first_to_last": values.iloc[-1] - values.iloc[0],
                "tail_half_median_change": values.iloc[-midpoint:].median() - values.iloc[:midpoint].median(),
                "checkpoint_epoch": epoch, "checkpoint_value": frame.iloc[epoch - 1][name] if epoch else None,
                "final_value": history[name].iloc[-1],
            }


def _audit_repeats(output, tasks, completed):
    groups = defaultdict(list)
    for task in tasks.values():
        if task.kind == "train":
            key = tuple(task.payload.get(field) for field in IDENTIFIERS)
            groups[key].append(task)
    report = []
    for key, trials in groups.items():
        records = []
        for task in sorted(trials, key=lambda item: item.payload["repeat"]):
            if task.key not in completed:
                continue
            run = completed[task.key]
            files = ("metrics.csv", "PIJ_micro_train.npy", "PIJ_macro_train.npy", "S_t.npy", "S_tp.npy",
                     "checkpoint_consistency.json")
            records.append({
                "repeat": task.payload["repeat"], "task_id": task.key,
                "runtime": read_json(run / "reproducibility.json"),
                "files": {name: file_hash(run / name) for name in files},
            })
        differing = []
        if records:
            reference = records[0]
            for field in ("environment", "input_fingerprints"):
                if any(row["runtime"][field] != reference["runtime"][field] for row in records[1:]):
                    differing.append(field)
            for name, digest in reference["files"].items():
                if any(row["files"][name] != digest for row in records[1:]):
                    differing.append(name)
        status = "incomplete"
        if len(records) == len(trials):
            status = "different" if differing else "identical"
        report.append({**dict(zip(IDENTIFIERS, key)), "status": status, "differences": differing,
                       "planned_repeats": len(trials), "runs": records})
    write_json(output / "results" / "determinism.json", report)
    failed = [str(row["dataset_id"]) for row in report if row["status"] == "different"]
    if failed:
        raise ValueError(f"Same-seed repeats differ for {', '.join(failed)}. See results/determinism.json.")


def publish(output, tasks, experiment):
    completed = {}
    for key, task in tasks.items():
        if task.kind == "train":
            result = check_completed(task.directory, key)
            if result is not None:
                completed[key] = task.directory / "run"
    if experiment == "determinism":
        if any(task.kind == "train" and "repeat" not in task.payload for task in tasks.values()):
            raise ValueError("Use the determinism experiment's output directory.")
        _audit_repeats(output, tasks, completed)
        return

    from .plots import plot_history

    rows = []
    plotted = 0
    for key, task in tasks.items():
        run = task.directory / "run"
        if task.kind != "train" or not (run / "metrics.csv").is_file():
            continue
        metadata = {field: task.payload[field] for field in IDENTIFIERS}
        verified = key in completed
        history = _read_history(run, metadata, verified)
        if history is None:
            continue
        frame, boundary, summary = history
        plot_dir = output / "figures" / "convergence" / task.directory.relative_to(output / "optimal_runs")
        plot_history(frame, boundary, summary, metadata, plot_dir)
        rows.extend(_tail_rows(frame, summary, {**metadata, "task_id": key, "run_directory": str(run),
                                                "plot_directory": str(plot_dir), "verified_run": verified}))
        plotted += 1
    columns = (*IDENTIFIERS, "task_id", "run_directory", "plot_directory", "verified_run",
               "stage", "metric", "stage_epochs",
               "tail_epochs", "tail_start_epoch", "tail_min", "tail_max", "tail_std", "tail_first_to_last",
               "tail_half_median_change", "checkpoint_epoch", "checkpoint_value", "final_value")
    _write_csv(output / "results" / "convergence.csv", rows, columns)
    print(f"Published {plotted} complete training histories ({len(completed)} verified runs).", flush=True)
