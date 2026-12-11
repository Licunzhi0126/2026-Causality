"""Run the existing Formal training entry with one bound CUDA device or CPU."""

from __future__ import annotations

from contextlib import contextmanager
import json
from threading import Event, Thread
import time

from .collector import inspect_run, REQUIRED_TRAIN_ARTIFACTS
from .contracts import write_json
from .determinism import configure_training, training_environment


@contextmanager
def signal_cuda_ready(device, ready_path):
    if device == "cpu":
        yield
        return

    import torch

    torch.cuda.init()
    base = torch.cuda.memory_allocated()
    finished = Event()

    def watch():
        previous = 0
        peak = 0
        changed = time.monotonic()
        while not finished.wait(0.2):
            current = torch.cuda.memory_reserved()
            if current > peak:
                changed = time.monotonic()
                peak = current
            if current > base and previous == current and time.monotonic() - changed >= 1.0:
                ready_path.touch()
                return
            previous = current

    watcher = Thread(target=watch, name="cuda-memory-ready", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join()


def run_training(payload, dependency, directory, device, ready_path):
    configure_training(payload["seed"], payload["deterministic"])
    from scripts.run_wyt_deltaei_coarse_grain import main as train

    pair_directory, pair = dependency
    if pair["feature_seed"] != payload["feature_seed"]:
        raise ValueError("Prepared inputs use a different feature seed.")
    k = payload["k"]
    if not 2 <= k <= min(pair["size_t"], pair["size_tp"]):
        raise ValueError(f"Prototype K={k} must be at least 2 and no larger than either input size.")
    run_dir = directory / "run"
    arguments = [
        *pair["arguments"], "--prepared-cache", str(pair_directory / pair["cache"]),
        "--out-dir", str(run_dir), "--k", str(k), "--epochs", str(payload["epochs"]),
        "--seed", str(payload["seed"]), "--stage1-ratio", str(payload["stage1_ratio"]),
        "--knn-k", str(payload["knn_k"]), "--local-dims", str(payload["local_dims"]),
        "--local-graph-mode", payload["local_graph_mode"],
        "--device", "cpu" if device == "cpu" else "cuda",
    ]
    if "prototype_policy" in payload:
        if pair["hks"].get("solver_policy", "legacy") != payload["hks_solver"]:
            raise ValueError("Prepared inputs use a different HKS solver policy.")
        arguments += ["--prototype-policy", json.dumps(payload["prototype_policy"])]
    with signal_cuda_ready(device, ready_path):
        train(arguments)
    write_json(run_dir / "reproducibility.json", {
        "feature_seed": pair["feature_seed"], "train_seed": payload["seed"],
        "input_fingerprints": pair["fingerprints"], "environment": training_environment(device),
    })
    metrics = inspect_run(run_dir, payload)
    files = [str(path.relative_to(directory)) for path in run_dir.iterdir() if path.is_file()]
    if not set(REQUIRED_TRAIN_ARTIFACTS) <= {path.name for path in run_dir.iterdir()}:
        raise ValueError(f"Incomplete scientific artifacts: {run_dir}")
    return {"metrics": metrics, "run_directory": str(run_dir)}, files
