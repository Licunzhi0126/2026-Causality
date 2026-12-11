import json

from mignet_ce.downstream.full_optimal.config import build_parser, load_experiments
from mignet_ce.downstream.full_optimal.task_planner import build_tasks


def test_three_pairs_three_k_two_seed(tmp_path):
    batch = tmp_path / "config.json"
    batch.write_text(json.dumps({"experiments": [{
        "dataset_id": "heart", "species": "mouse", "seeds": [42, 43], "prototype_k": [10, 20, 40],
        "samples": {time: f"{time}.h5ad" for time in ("11", "12", "13", "14")},
        "pairs": [["11", "12"], ["11", "13"], ["12", "13"]],
    }]}), encoding="utf-8")
    output = tmp_path / "output"
    args = build_parser().parse_args(["--batch-config", str(batch), "--output-root", str(output)])
    tasks = build_tasks(load_experiments(args), args, output)
    counts = {kind: sum(task.kind == kind for task in tasks.values())
              for kind in ("validate", "cci", "grn", "maturity", "pair", "train")}
    assert counts == dict(validate=4, cci=3, grn=3, maturity=1, pair=3, train=18)
    prepared = {task.key: task for task in tasks.values() if task.kind == "pair"}
    for task in tasks.values():
        if task.kind == "train":
            assert prepared[task.dependencies[0]].payload["feature_seed"] == 42
            assert "seed" not in prepared[task.dependencies[0]].payload
    maturity = next(task for task in tasks.values() if task.kind == "maturity")
    assert [sample["time"] for sample in maturity.payload["samples"]] == ["11", "12", "13", "14"]
    assert not output.exists()
