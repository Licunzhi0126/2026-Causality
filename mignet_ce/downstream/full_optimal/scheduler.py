"""Schedule subprocesses with a shared CPU budget and per-device GPU admission."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from .contracts import check_completed, read_json, write_json
from .progress import Progress


@dataclass(frozen=True)
class GPU:
    index: str
    uuid: str
    total_gib: float
    used_gib: float


def gpu_inventory():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, encoding="utf-8", timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return [GPU(index.strip(), uuid.strip(), float(total) / 1024, float(used) / 1024)
                for index, uuid, total, used in csv.reader(result.stdout.splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise RuntimeError(f"GPU memory monitoring unavailable: {error}") from error


def visible_gpus(inventory, mask):
    if mask is None:
        return sorted(inventory, key=lambda gpu: int(gpu.index))
    visible = []
    for item in (token.strip() for token in mask.split(",") if token.strip()):
        if item == "-1":
            break
        matches = [gpu for gpu in inventory if item == gpu.index or gpu.uuid.startswith(item)]
        if len(matches) != 1:
            raise ValueError(f"Cannot resolve CUDA_VISIBLE_DEVICES entry {item!r} to one physical GPU.")
        visible.append(matches[0])
    return visible


def select_gpus(devices):
    if devices == ["cpu"]:
        return {}
    if devices and "cpu" in devices:
        raise ValueError("--devices cpu cannot be combined with GPU devices.")
    visible = visible_gpus(gpu_inventory(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        raise ValueError("No visible GPU. Use --devices cpu for a CPU run.")
    selected = {}
    if devices == ["auto"]:
        devices = [f"cuda:{index}" for index in range(len(visible))]
    elif devices and "auto" in devices:
        raise ValueError("--devices auto cannot be combined with explicit devices.")
    for name in devices or ["cuda:0"]:
        if not name.startswith("cuda:") or not name[5:].isdigit() or int(name[5:]) >= len(visible):
            raise ValueError(f"GPU {name!r} is outside the visible CUDA device list.")
        gpu = visible[int(name[5:])]
        if gpu.uuid in selected.values():
            raise ValueError(f"GPU selected more than once: {name}")
        selected[name] = gpu.uuid
    return selected


def admission_threshold(gpu, configured):
    return configured if configured < gpu.total_gib else min(configured, gpu.total_gib * 0.85)


def can_dispatch(gpu, threshold, active, *, exclusive=False):
    """Check workers on this device. They may coexist only after CUDA is ready."""
    if gpu.used_gib >= admission_threshold(gpu, threshold):
        return False
    if exclusive:
        return not active
    return all(worker.ready.is_file() and not worker.exclusive for worker in active)


def available_cpu():
    limit = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        limit = min(limit, len(os.sched_getaffinity(0)))
    quota = os.environ.get("SLURM_CPUS_PER_TASK")
    if quota and quota.isdigit():
        limit = min(limit, int(quota))
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = cpu_max.read_text().split()
        if quota != "max":
            limit = min(limit, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, limit)


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".full_optimal.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another Full Optimal invocation owns {output}") from error
        yield


@dataclass
class Worker:
    task: object
    process: subprocess.Popen
    device: str
    uuid: str | None
    tokens: int
    attempt: int
    exclusive: bool
    ready: Path
    log: Path
    started: float
    reported_ready: bool = False


def _launch(output, task, dependencies, tokens, device, uuid, attempt, exclusive):
    # Preserve every failed or invalid attempt, including partial checkpoints.
    if task.directory.exists():
        previous = output / "previous" / task.key[:20] / uuid4().hex[:8]
        previous.parent.mkdir(parents=True, exist_ok=True)
        task.directory.rename(previous)
    task.directory.mkdir(parents=True)
    files = output / "logs" / task.key[:20]
    files.mkdir(parents=True, exist_ok=True)
    suffix = f"{attempt}-{uuid4().hex[:8]}"
    spec = files / f"{suffix}.json"
    ready = files / f"{suffix}.ready"
    log = files / f"{suffix}.log"
    write_json(spec, {"task": task.key, "kind": task.kind, "directory": str(task.directory),
                      "payload": task.payload, "dependencies": dependencies, "ready": str(ready),
                      "tokens": tokens, "device": device})
    environment = dict(os.environ)
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    environment.setdefault("NUMBA_CACHE_DIR", str(output / "runtime_cache" / "numba"))
    environment["CUDA_VISIBLE_DEVICES"] = uuid or ""
    if task.kind == "train" and task.payload.get("deterministic"):
        environment.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
    if task.kind in ("pair", "train"):
        seed_key = "feature_seed" if task.kind == "pair" else "seed"
        environment["PYTHONHASHSEED"] = str(task.payload.get(seed_key, 42))
    command = [sys.executable, "-B", "-u", "-m", "mignet_ce.downstream.full_optimal.run_pipeline",
               "--worker", str(spec)]
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, env=environment,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            if os.name == "nt" else 0,
        )
    return Worker(task, process, device, uuid, tokens, attempt, exclusive, ready, log, time.monotonic())


def _terminate(worker):
    if worker.process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(worker.process.pid), "/T", "/F"], check=False,
                           capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(worker.process.pid, signal.SIGTERM)
        worker.process.wait(timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        if worker.process.poll() is None:
            if os.name != "nt":
                os.killpg(worker.process.pid, signal.SIGKILL)
            else:
                worker.process.kill()
            worker.process.wait()


def _worker_error(worker, exit_code):
    try:
        result = read_json(worker.task.directory / "error.json")
        return str(result["message"]), result["kind"] == "cuda_oom"
    except (OSError, ValueError, KeyError):
        # The child's log still contains the Python error or native crash.
        return f"Worker exited with status {exit_code}. See {worker.log}", False


def _tokens(task, budget):
    if task.kind not in ("cci", "grn") or task.payload["bundle"]:
        return 1
    ceiling = 5 if os.name == "nt" else 33
    return min(ceiling, max(1, budget // 2))


def schedule(output, tasks, args):
    if args.stage == "collect":
        return {key: {"status": "reused" if check_completed(task.directory, key) is not None else "pending"}
                for key, task in tasks.items() if task.kind == "train"}
    pending = {key: task for key, task in tasks.items() if args.stage != "prepare" or task.kind != "train"}
    budget = min(available_cpu(), args.cpu_workers)
    devices = select_gpus(args.devices) if any(task.kind == "train" for task in pending.values()) else {}
    gpu_by_seed = getattr(args, "gpu_by_seed", {})
    if devices and set(gpu_by_seed.values()) - set(devices.values()):
        raise ValueError("A pinned training GPU is outside the selected devices.")
    active: dict[str, Worker] = {}
    states = {}
    retry = {}
    retry_started = {}
    launch_counts = {}
    blocked_since = None
    progress = Progress(sum(task.kind == "train" for task in pending.values()))
    events_path = output / "logs" / "scheduler.jsonl"
    events_path.parent.mkdir(parents=True, exist_ok=True)

    def event(name, **details):
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "event": name, **details}, default=str) + "\n")

    def finish(task, status, **details):
        pending.pop(task.key, None)
        states[task.key] = {"status": status, **details}
        event(status, task=task.key, kind=task.kind, **details)
        if task.kind == "train":
            progress.advance()

    event("start", budget=budget, devices=devices, configured_threshold_gib=args.gpu_memory_threshold)
    try:
        while pending or active:
            made_progress = False
            for key, worker in list(active.items()):
                code = worker.process.poll()
                if code is None:
                    if not worker.reported_ready and worker.ready.is_file():
                        worker.reported_ready = True
                        event("cuda_ready", task=key, device=worker.device, uuid=worker.uuid)
                    continue
                active.pop(key)
                made_progress = True
                details = {"device": worker.device, "attempt": worker.attempt, "log": str(worker.log),
                           "seconds": time.monotonic() - worker.started}
                if code == 0 and check_completed(worker.task.directory, key) is not None:
                    finish(worker.task, "success", **details)
                else:
                    message, oom = _worker_error(worker, code)
                    if oom and worker.uuid and not worker.exclusive:
                        retry[key] = worker.uuid
                        retry_started[key] = time.monotonic()
                        pending[key] = worker.task
                        event("oom_retry", task=key, message=message, **details)
                    else:
                        finish(worker.task, "failed", error=message, **details)

            readings = {}
            monitor_error = None
            if devices and any(task.kind == "train" for task in pending.values()):
                try:
                    readings = {gpu.uuid: gpu for gpu in gpu_inventory()}
                except RuntimeError as error:
                    monitor_error = str(error)
            cpu_used = sum(worker.tokens for worker in active.values())
            preparation_running = sum(worker.task.kind != "train" for worker in active.values())
            awaiting_gpu = []
            for key, task in list(pending.items()):
                prerequisites = [states.get(item, {}).get("status") for item in task.dependencies]
                if any(status in ("failed", "blocked") for status in prerequisites):
                    finish(task, "blocked", error="At least one dependency failed.")
                    made_progress = True
                    continue
                if any(status not in ("success", "reused") for status in prerequisites):
                    continue
                if args.resume and check_completed(task.directory, key) is not None:
                    finish(task, "reused")
                    made_progress = True
                    continue
                if args.stage == "train" and task.kind != "train":
                    finish(task, "blocked", error="Missing prepared task. Run --stage prepare or full first.")
                    made_progress = True
                    continue
                tokens = _tokens(task, budget)
                if cpu_used + tokens > budget:
                    continue
                if task.kind != "train" and preparation_running >= min(4, budget):
                    continue
                device, uuid = "cpu", None
                exclusive = key in retry
                threshold = None
                memory = None
                if task.kind == "train" and devices:
                    pinned = gpu_by_seed.get(task.payload.get("seed"))
                    used_devices = {worker.uuid for worker in active.values() if not worker.ready.is_file()}
                    reserved = {retry[item] for item in pending if item in retry and item != key}
                    choices = [(logical, readings[gpu]) for logical, gpu in devices.items()
                               if gpu in readings and gpu not in used_devices and gpu not in reserved
                               and (pinned is None or gpu == pinned)
                               and (not exclusive or gpu == retry[key])]
                    choices.sort(key=lambda entry: entry[1].total_gib - entry[1].used_gib, reverse=True)
                    for logical, gpu in choices:
                        workers = [worker for worker in active.values() if worker.uuid == gpu.uuid]
                        if can_dispatch(gpu, args.gpu_memory_threshold, workers, exclusive=exclusive):
                            device, uuid, memory = logical, gpu.uuid, gpu.used_gib
                            threshold = admission_threshold(gpu, args.gpu_memory_threshold)
                            break
                    if uuid is None:
                        if exclusive and time.monotonic() - retry_started[key] >= args.gpu_wait_timeout:
                            finish(task, "failed", error="Timed out waiting for an exclusive OOM retry.")
                            made_progress = True
                        else:
                            awaiting_gpu.append(task)
                        continue
                dependencies = [{"task_id": item, "directory": str(tasks[item].directory)}
                                for item in task.dependencies]
                attempt = launch_counts.get(key, 0) + 1
                launch_counts[key] = attempt
                pending.pop(key)
                try:
                    active[key] = _launch(output, task, dependencies, tokens, device, uuid, attempt, exclusive)
                except OSError as error:
                    finish(task, "failed", attempt=attempt, device=device, error=str(error))
                else:
                    cpu_used += tokens
                    preparation_running += task.kind != "train"
                    event("dispatch", task=key, kind=task.kind, uuid=uuid, device=device, attempt=attempt,
                          exclusive=exclusive, used_gib=memory, threshold_gib=threshold, cpu_used=cpu_used,
                          cpu_tokens=tokens, pid=getattr(active[key].process, "pid", None))
                made_progress = True
            if awaiting_gpu and not active and not made_progress:
                now = time.monotonic()
                blocked_since = blocked_since if blocked_since is not None else now
                if now - blocked_since >= args.gpu_wait_timeout:
                    for task in awaiting_gpu:
                        finish(task, "failed", error=monitor_error or "Timed out waiting for a selected GPU.")
            else:
                blocked_since = None
            if pending or active:
                time.sleep(0.2 if made_progress else 0.6)
    finally:
        for worker in active.values():
            _terminate(worker)
        progress.close()
    return states
