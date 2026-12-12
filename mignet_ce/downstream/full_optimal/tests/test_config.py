import json

import pytest

from mignet_ce.downstream.full_optimal.config import build_main_parser, build_parser, load_experiments, resolve_training_profile
from mignet_ce.downstream.full_optimal.task_planner import build_tasks


def test_batch_relative_paths_and_explicit_override(tmp_path):
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"defaults": {"prototype_k": [3, 4]}, "experiments": [{
        "dataset_id": "fin", "species": "zebrafish", "samples": {
            "10": "a.h5ad", "12": {"h5ad": "b.h5ad", "counts_source": "counts"},
        }, "pairs": [["10", "12"]],
    }]}), encoding="utf-8")
    cli = ["--batch-config", str(path), "--output-root", str(tmp_path / "output")]
    args = build_parser().parse_args(cli)
    experiment, = load_experiments(args)
    assert experiment.samples["10"].h5ad == tmp_path / "a.h5ad"
    assert experiment.prototype_k == (3, 4)
    assert experiment.seeds == (42,)
    assert args.resume is True
    experiment, = load_experiments(build_parser().parse_args([*cli, "--prototype-k", "8", "9"]))
    assert experiment.prototype_k == (8, 9)


def test_duplicate_json_keys_fail(tmp_path):
    config = tmp_path / "batch.json"
    config.write_text('{"experiments": [], "experiments": []}', encoding="utf-8")
    args = build_parser().parse_args(["--batch-config", str(config), "--output-root", str(tmp_path)])
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_experiments(args)


def test_full_optimal_main_profile_resolves_training_defaults_and_preserves_k_overrides(tmp_path):
    batch = tmp_path / "batch.json"
    experiment = {"dataset_id": "heart", "species": "mouse", "pairs": [["11", "12"]],
                  "samples": {"11": "11.h5ad", "12": "12.h5ad"}}
    batch.write_text(json.dumps({"experiments": [experiment]}), encoding="utf-8")
    cli = ["--batch-config", str(batch), "--output-root", str(tmp_path)]
    parser = build_main_parser()
    args = resolve_training_profile(parser.parse_args(cli))
    train, = [task for task in build_tasks(load_experiments(args), args, tmp_path).values() if task.kind == "train"]
    assert train.payload["k"] == 100
    assert train.payload["epochs"] == 8000 and train.payload["stage1_ratio"] == .5
    assert train.payload["hks_solver"] == "shift_invert"
    assert train.payload["prototype_policy"]["stage2_min_eligible_fraction"] == .8

    legacy = resolve_training_profile(parser.parse_args([*cli, "--training-profile", "legacy"]))
    assert (legacy.epochs, legacy.stage1_ratio) == (1500, .45)
    assert load_experiments(legacy)[0].prototype_k == (40,)
    assert not hasattr(legacy, "prototype_policy")

    batch.write_text(json.dumps({"defaults": {"prototype_k": 20}, "experiments": [experiment]}), encoding="utf-8")
    assert load_experiments(args)[0].prototype_k == (20,)
    override = resolve_training_profile(parser.parse_args([*cli, "--prototype-k", "9", "--epochs", "9000"]))
    assert load_experiments(override)[0].prototype_k == (9,)
    assert override.epochs == 9000
