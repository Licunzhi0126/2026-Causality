import json

import pytest

from mignet_ce.downstream.full_optimal.config import build_parser, load_experiments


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
