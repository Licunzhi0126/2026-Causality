"""Publish Prototype runs rejected only by the legacy Keff export."""

from math import isclose
from pickle import UnpicklingError
import sys

from ..full_optimal.collector import REQUIRED_TRAIN_ARTIFACTS, inspect_run
from ..full_optimal.contracts import MARKER, check_completed, file_hash, read_json, seal
from ..full_optimal.sensitivity.convergence import _read_history


def _recover_task(task, prepared):
    import torch

    run = task.directory / "run"
    files = {path.name for path in run.iterdir() if path.is_file()}
    required = {*REQUIRED_TRAIN_ARTIFACTS, "metrics.csv", "best_ei.pt", "training_progress.json",
                "reproducibility.json", "checkpoint_consistency.json"}
    if missing := required - files:
        raise ValueError(f"Incomplete training artifacts: {sorted(missing)}")
    runtime = read_json(run / "reproducibility.json")
    if prepared is None or runtime["input_fingerprints"] != prepared["fingerprints"]:
        raise ValueError("The prepared inputs could not be verified.")
    summary = read_json(run / "summary.json")
    consistency = read_json(run / "checkpoint_consistency.json")
    epoch = summary["best_joint_epoch"]
    if (file_hash(run / "best_ei.pt") != summary["stage1_checkpoint_sha256"]
            or consistency["passed"] is not True or consistency["selected_epoch"] != epoch):
        raise ValueError("The saved checkpoint consistency checks failed.")
    history, _, _ = _read_history(run, task.payload, verified=True)
    checkpoint = torch.load(run / "best_joint.pt", map_location="cpu", weights_only=True)
    if (checkpoint["epoch"] != epoch or summary["best_epoch"] != epoch
            or checkpoint["method"] != summary["method"]
            or checkpoint["selection"] != summary["best_joint_selection"]
            or checkpoint["loss_protocol"] != summary["loss_protocol"]):
        raise ValueError("The selected checkpoint does not match the saved training history.")
    row = history.iloc[epoch - 1]
    for name in ("delta_EI", "I_available", "I_retained", "closure_quality", "Keff_t", "Keff_tp"):
        if not isclose(float(checkpoint[name]), float(row[name]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Checkpoint and history disagree on {name}.")
    metrics = inspect_run(run, task.payload, legacy_keff=True)
    previous_keff = {name: summary[name] for name in ("Keff_t", "Keff_tp")}
    seal(task.directory, task.key, {
        "metrics": metrics, "run_directory": str(run), "legacy_keff": previous_keff,
    }, [f"run/{name}" for name in files])
    print(f"Recovered {run} from saved training: "
          f"Keff_t {previous_keff['Keff_t']:.8g} -> {metrics['Keff_t']:.8g}, "
          f"Keff_tp {previous_keff['Keff_tp']:.8g} -> {metrics['Keff_tp']:.8g}", flush=True)


def recover_keff_failures(tasks):
    failures = ("Saved Keff_t disagrees with assignments:", "Saved Keff_tp disagrees with assignments:")
    for task in tasks.values():
        if task.kind != "train" or "prototype_policy" not in task.payload:
            continue
        error_file = task.directory / "error.json"
        if (task.directory / MARKER).exists() or not error_file.is_file():
            continue
        try:
            if not read_json(error_file)["message"].startswith(failures):
                continue
            pair = tasks[task.dependencies[0]]
            prepared = check_completed(pair.directory, pair.key)
            _recover_task(task, prepared)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, ArithmeticError,
                EOFError, UnpicklingError) as error:
            print(f"Keff recovery failed for {task.key}: {error}", file=sys.stderr)
