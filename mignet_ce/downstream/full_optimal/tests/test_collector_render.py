from mignet_ce.downstream.full_optimal.collector import collect
from mignet_ce.downstream.full_optimal.contracts import seal, write_json
from mignet_ce.downstream.full_optimal.render import render
from mignet_ce.downstream.full_optimal.run_pipeline import main
from mignet_ce.downstream.full_optimal.task_planner import Task, describe_plan


def test_render_reuses_metrics_without_writing_them(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "result").write_text("saved", encoding="utf-8")
    seal(run, "key", {"run_directory": str(run),
                      "metrics": {"trained_delta_EI": 0.2, "CQ_raw": 0.65}}, ["result"])
    task = Task("train", "key", (), {"dataset_id": "heart", "input_scale": "spot", "k": 40, "seed": 42,
                                     "source_time": "11.5", "target_time": "12.5", "epochs": 1500}, run)
    summary = collect(tmp_path, {"key": task}, {"key": {"status": "reused"}})
    assert summary["reused"] == 1
    path = tmp_path / "results" / "metrics.csv"
    before = path.read_bytes()
    output, = render(tmp_path, "default")
    assert output.is_file()
    assert path.read_bytes() == before


def test_collect_uses_saved_manifest_without_original_inputs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "result").touch()
    seal(run, "key", {"run_directory": str(run), "metrics": {"trained_delta_EI": 0.2}}, ["result"])
    task = Task("train", "key", (), {"dataset_id": "heart", "source": "missing.h5ad"}, run)
    write_json(tmp_path / "manifest.json", {"schema_version": 1, "tasks": describe_plan({"key": task})})
    assert main(["--stage", "collect", "--output-root", str(tmp_path)]) == 0
    assert "0.2" in (tmp_path / "results" / "metrics.csv").read_text(encoding="utf-8")
