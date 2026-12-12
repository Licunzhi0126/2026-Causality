import csv
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from mignet_ce.downstream.full_optimal.config import load_experiments
from mignet_ce.downstream.full_optimal.contracts import read_json
from mignet_ce.downstream.full_optimal.task_planner import build_tasks
from mignet_ce.downstream.prototype import __main__ as prototype_cli
from mignet_ce.downstream.prototype.replay import replay_stop
from mignet_ce.pij.compare._shared.features import laplacian_hks_features
from mignet_ce.utils.matrix import soft_assignment_effective_count
from scripts.full_optimal_study.randomtest import UNIFIED_METRICS, _report, _unified_plan
from wyt_deltaei_coarse_grain.prototype_policy import PrototypePolicy
from wyt_deltaei_coarse_grain.two_stage_objective import within_macro_dynamics_loss


def test_prototype_plan_shares_one_hks_input_for_every_k(tmp_path, monkeypatch):
    def check(args):
        tasks = build_tasks(load_experiments(args), args, tmp_path / "runs")
        pairs = [task for task in tasks.values() if task.kind == "pair"]
        train = [task for task in tasks.values() if task.kind == "train"]
        assert len(pairs) == 4 and len(train) == 20
        for pair in pairs:
            trials = [task for task in train if task.dependencies == (pair.key,)]
            assert {task.payload["k"] for task in trials} == {40, 100, 200, 300, 500}
            assert all(task.payload["epochs"] == 6000 and task.payload["stage1_ratio"] == .5 for task in trials)
            assert pair.payload["hks_solver"] == "shift_invert"
            assert pair.payload["verify_hks_repeat"]
            assert pair.payload["compare_hks"] == (pair.payload["dataset_id"] != "salamandrid")
        return 0

    monkeypatch.setattr(prototype_cli, "run", check)
    argv = ["--output-root", str(Path(tmp_path) / "runs"), "--data-base", str(tmp_path), "--compare-hks"]
    assert prototype_cli.main(argv) == 0


def test_unified_profile_plans_four_k100_runs(tmp_path, monkeypatch):
    def check(args):
        jobs = build_tasks(load_experiments(args), args, tmp_path)
        runs = [task.payload for task in jobs.values() if task.kind == "train"]
        assert len(runs) == 4
        assert {(run["k"], run["epochs"], run["stage1_ratio"], run["seed"]) for run in runs} == {
            (100, 8000, .5, 42),
        }
        assert all(run["prototype_policy"]["stage2_min_eligible_fraction"] == .8 for run in runs)
        return 0

    monkeypatch.setattr(prototype_cli, "run", check)
    argv = ["--output-root", str(tmp_path), "--data-base", str(tmp_path), "--profile",
            str(prototype_cli.REPO / "configs/full_optimal/prototype_unified.json")]
    assert prototype_cli.main(argv) == 0


def test_unified_randomtest_shares_preparation_for_five_repeats_and_ten_seeds(tmp_path):
    directory = prototype_cli.REPO / "configs/full_optimal"
    settings = read_json(directory / "randomtest_mouse_heart_unified.json")
    args = SimpleNamespace(study_config=directory / "paper_study.json", data_base=tmp_path,
                           devices=["cpu"], cpu_workers=2)
    plan, tasks, _ = _unified_plan(settings, args, tmp_path)
    pair, = [task for task in tasks.values() if task.kind == "pair"]
    assert pair.payload["source_time"] == "12.5" and pair.payload["target_time"] == "13.5"
    assert pair.payload["feature_seed"] == 42 and pair.payload["hks_solver"] == "shift_invert"
    assert len(plan["trials"]) == 14
    assert sum(trial["same_seed"] for trial in plan["trials"]) == 5
    assert sum(trial["different_seeds"] for trial in plan["trials"]) == 10
    for trial in plan["trials"]:
        task = tasks[trial["task_id"]]
        assert task.dependencies == (pair.key,)
        assert (task.payload["k"], task.payload["epochs"], task.payload["stage1_ratio"]) == (100, 8000, .5)
        assert task.payload["prototype_policy"]["stage2_min_eligible_fraction"] == .8


def test_randomtest_report_counts_reused_trials_as_successful(tmp_path):
    trials = [{"trial": name, "task_id": name, "different_seeds": index == 0, "same_seed": True}
              for index, name in enumerate(("first", "repeat"))]
    plan = {"settings": {"natural_level2_delta_ei_bits": .5}, "trials": trials}
    values = dict.fromkeys(UNIFIED_METRICS, 1.)
    results = {trial["task_id"]: {"status": "reused", **values} for trial in trials}
    assert _report(plan, tmp_path, results) == 0
    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["group"]: row for row in csv.DictReader(stream) if row["metric"] == "trained_delta_EI"}
    assert rows["same_seed"]["success"] == rows["same_seed"]["above_natural_level2"] == "2"
    assert rows["different_seeds"]["success"] == "1"


def test_stage2_replay_requires_sustained_checkpoint_eligibility():
    legacy = PrototypePolicy(stage2_min=10, stage2_patience=2, check_every=1, stability_window=5)
    candidate = replace(legacy, stage2_min_eligible_fraction=.8)
    pattern = [True] + [False] * 8 + [True] * 4
    history = [dict(stage2_strict_eligible=value, I_retained=.3, closure_quality=.8, delta_EI=1.)
               for value in pattern]
    assert replay_stop(history, legacy, cap=20) == 10
    assert replay_stop(history, candidate, cap=20) == 13
    assert replay_stop(history, candidate, cap=13) is None
    history[-1]["closure_quality"] = .1
    history[-2]["closure_quality"] = .1
    history[-3]["closure_quality"] = .1
    assert replay_stop(history, candidate, cap=20) is None


def test_soft_effective_count_normalizes_large_float32_assignments():
    soft = np.full((11698, 500), .002, dtype=np.float32)
    np.testing.assert_allclose(soft_assignment_effective_count(soft), 500., atol=1e-9, rtol=0)


def test_sparse_shift_invert_hks_repeats_and_matches_legacy():
    rng = np.random.default_rng(46)
    n = 604
    links = sp.random(n, n, density=.012, random_state=rng, format="csr")
    adjacency = .5 * (links + links.T) + sp.diags([np.full(n - 1, .07)] * 2, [-1, 1])
    options = {"normalized": True, "n_components": 5, "seed": 42}
    diagnostics = {}
    shifted = laplacian_hks_features(adjacency, **options, solver="shift_invert", diagnostics=diagnostics)
    repeated = laplacian_hks_features(adjacency, **options, solver="shift_invert")
    legacy = laplacian_hks_features(adjacency, **options)
    np.testing.assert_array_equal(shifted, repeated)
    np.testing.assert_allclose(shifted, legacy, atol=1e-4, rtol=1e-4)
    assert diagnostics["eigenpairs"] == 6 and diagnostics["max_residual"] < 1e-5
    assert diagnostics["cutoff_gap"] > 0


def test_blocked_within_diagnostic_matches_full_computation():
    rng = torch.Generator().manual_seed(43)
    pij = torch.rand(13, 17, generator=rng)
    t = torch.softmax(torch.rand(13, 8, generator=rng), dim=1)
    tp = torch.softmax(torch.rand(17, 8, generator=rng), dim=1)
    expected = within_macro_dynamics_loss(pij, t, tp)
    actual = within_macro_dynamics_loss(pij, t, tp, rows_per_block=4)
    torch.testing.assert_close(actual, expected)
