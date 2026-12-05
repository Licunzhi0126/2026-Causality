from types import SimpleNamespace
import time

import pytest

from mignet_ce.downstream.full_optimal.scheduler import GPU, admission_threshold, can_dispatch, visible_gpus
from mignet_ce.downstream.full_optimal import scheduler
from mignet_ce.downstream.full_optimal.contracts import seal, write_json
from mignet_ce.downstream.full_optimal.task_planner import Task


def test_gpu_initialization_threshold_and_exclusive_retry(tmp_path):
    card0 = GPU("0", "GPU-123", 24, 17)
    card1 = GPU("1", "GPU-456", 24, 19)
    marker = tmp_path / "ready"
    active = SimpleNamespace(ready=marker, exclusive=False)
    assert not can_dispatch(card0, 18, [active])
    marker.touch()
    assert can_dispatch(card0, 18, [active] * 4)
    assert not can_dispatch(card1, 18, [])
    assert not can_dispatch(card0, 18, [active], exclusive=True)
    assert can_dispatch(card0, 18, [], exclusive=True)
    active.exclusive = True
    assert not can_dispatch(card0, 18, [active])
    assert visible_gpus([card0, card1], "GPU-456,0") == [card1, card0]
    assert admission_threshold(GPU("0", "GPU-123", 8, 0), 18) == pytest.approx(6.8)


def test_two_devices_and_one_exclusive_retry(tmp_path, monkeypatch):
    uuid0, uuid1 = "GPU-A", "GPU-B"
    monkeypatch.setattr(scheduler, "select_gpus", lambda _: {"cuda:0": uuid0, "cuda:1": uuid1})
    monkeypatch.setattr(scheduler, "available_cpu", lambda: 2)
    monkeypatch.setattr(scheduler, "gpu_inventory", lambda: [
        GPU("0", uuid0, 24, 10), GPU("1", uuid1, 24, 15),
    ])
    launches = []

    def launch(output, task, dependencies, tokens, device, uuid, attempt, exclusive):
        launches.append((task.key, uuid, attempt, exclusive))
        task.directory.mkdir(exist_ok=True)
        oom = task.key == "first" and attempt == 1
        if oom:
            write_json(task.directory / "error.json", {"kind": "cuda_oom", "message": "CUDA out of memory"})
        else:
            (task.directory / "value").touch()
            seal(task.directory, task.key, {"value": 1}, ["value"])
        ready = task.directory / "ready"
        if not oom:
            ready.touch()
        process = SimpleNamespace(poll=lambda: 1 if oom else 0)
        return scheduler.Worker(task, process, device, uuid, tokens, attempt, exclusive, ready,
                                task.directory / "worker.log", time.monotonic())

    monkeypatch.setattr(scheduler, "_launch", launch)
    tasks = {key: Task("train", key, (), {}, tmp_path / key) for key in ("first", "second")}
    args = SimpleNamespace(stage="full", cpu_workers=2, devices=["cuda:0", "cuda:1"],
                           gpu_memory_threshold=18, gpu_wait_timeout=1, resume=True)
    states = scheduler.schedule(tmp_path, tasks, args)
    assert launches == [("first", uuid0, 1, False), ("second", uuid1, 1, False), ("first", uuid0, 2, True)]
    assert {state["status"] for state in states.values()} == {"success"}
