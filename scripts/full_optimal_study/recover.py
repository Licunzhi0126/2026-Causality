"""Reaudit an existing Formal result affected by the legacy soft Keff export."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mignet_ce.downstream.full_optimal.collector import REQUIRED_TRAIN_ARTIFACTS, inspect_run
from mignet_ce.downstream.full_optimal.contracts import check_completed, file_hash, read_json, seal, write_json


def _keff_correction(run, task, failure):
    summary = read_json(run / "summary.json")
    consistency = read_json(run / "checkpoint_consistency.json")
    provenance = read_json(run / "feature_manifest.json")["provenance"]
    selected_epoch = consistency.get("selected_epoch")
    summary_epochs = [summary[field] for field in ("selected_epoch", "best_joint_epoch", "best_epoch")
                      if summary.get(field) is not None]
    if (consistency.get("passed") is not True or consistency.get("selected_checkpoint") != "best_joint.pt"
            or type(selected_epoch) is not int or selected_epoch < 1 or not summary_epochs
            or any(type(epoch) is not int or epoch != selected_epoch for epoch in summary_epochs)):
        raise ValueError(f"Checkpoint consistency could not be established: {run}")
    summary["selected_epoch"] = selected_epoch
    if (Path(provenance["h5ad_t"]).resolve() != Path(task.payload["source"]).resolve()
            or Path(provenance["h5ad_tp"]).resolve() != Path(task.payload["target"]).resolve()):
        raise ValueError(f"Checkpoint H5AD inputs do not match the planned task: {run}")

    changes = {}
    for side, stage in (("t", "source"), ("tp", "target")):
        assignment = np.load(run / f"S_{side}.npy", allow_pickle=False)
        if (assignment.ndim != 2 or not len(assignment) or assignment.shape[1] != task.payload["k"]
                or not np.isfinite(assignment).all() or (assignment < 0).any()
                or not np.allclose(assignment.sum(axis=1, dtype=np.float64), 1, atol=1e-5, rtol=0)):
            raise ValueError(f"Invalid checkpoint assignments: {run}/S_{side}.npy")
        key = f"Keff_{side}"
        saved = float(summary[key])
        legacy_usage = np.maximum(assignment.mean(axis=0), 1e-12)
        legacy = float(np.exp(-(legacy_usage * np.log(legacy_usage)).sum()))
        usage = np.maximum(assignment.mean(axis=0, dtype=np.float64), 1e-12)
        usage /= usage.sum()
        normalized = float(np.exp(-(usage * np.log(usage)).sum()))
        trainer = float(summary[f"Keff_{stage}"])
        checkpoint = consistency["metrics"][key]
        if (checkpoint["passed"] is not True
                or not np.isclose(legacy, saved, atol=1e-4, rtol=0)
                or not np.isclose(normalized, trainer, atol=1e-4, rtol=0)
                or not np.isclose(trainer, checkpoint["recomputed"], atol=1e-6, rtol=0)):
            raise ValueError(f"Saved {key} discrepancy is not explained by legacy Keff export: {run}")
        # Reproduce the existing auditor's failed comparison before correcting its input.
        legacy_usage /= legacy_usage.sum()
        original_audit = float(np.exp(-(legacy_usage * np.log(legacy_usage)).sum()))
        if failure.startswith(f"Saved {key} ") and np.isclose(original_audit, saved, atol=1e-3, rtol=0):
            raise ValueError(f"The recorded {key} audit failure could not be reproduced: {run}")
        changes[key] = {"exported": saved, "trainer": trainer, "original_audit": original_audit,
                        "normalized_float64": normalized}
        summary[key] = normalized
    return summary, changes


def recover_keff_run(task, output):
    """Publish a separate audited run after reproducing a recorded Keff-only rejection."""
    destination = output / "optimal_recovered" / task.key[:20]
    if destination.exists():
        if check_completed(destination, task.key) is None:
            raise ValueError(f"Saved Keff recovery failed validation: {destination}")
        return destination
    failure_path = task.directory / "error.json"
    if not failure_path.is_file():
        return None
    failure = read_json(failure_path)["message"]
    if not failure.startswith(("Saved Keff_t disagrees with assignments:", "Saved Keff_tp disagrees with assignments:")):
        return None

    run = task.directory / "run"
    artifacts = (*REQUIRED_TRAIN_ARTIFACTS, "checkpoint_consistency.json")
    if "feature_seed" in task.payload:
        artifacts += ("reproducibility.json",)
    hashes = {name: file_hash(run / name) for name in artifacts}
    summary, changes = _keff_correction(run, task, failure)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".keff-", dir=destination.parent) as folder:
        staging = Path(folder) / "recovery"
        audited_run = staging / "run"
        audited_run.mkdir(parents=True)
        for name in artifacts:
            if name == "summary.json":
                write_json(audited_run / name, summary)
                continue
            try:
                os.link(run / name, audited_run / name)
            except OSError:
                shutil.copyfile(run / name, audited_run / name)
        metrics = inspect_run(audited_run, task.payload)
        if hashes != {name: file_hash(run / name) for name in artifacts}:
            raise ValueError(f"Source run changed during Keff recovery: {run}")
        write_json(staging / "recovery.json", {
            "source_run_directory": str(run), "source_error": failure, "source_file_sha256": hashes,
            "corrections": changes, "selected_epoch": summary["selected_epoch"], "task_id": task.key,
        })
        seal(staging, task.key, {"run_directory": str(destination / "run"), "metrics": metrics},
             ["recovery.json", *(f"run/{name}" for name in artifacts)])
        staging.rename(destination)
    print(f"Recovered saved Keff export for {task.payload['dataset_id']} "
          f"{task.payload['source_time']}->{task.payload['target_time']} at {destination}", flush=True)
    return destination
