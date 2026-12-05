import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from mignet_ce.downstream.full_optimal.applications import (
    CASE_FIELDS, case_key, mapped_table, publish_plan, read_csv, write_csv,
)
from mignet_ce.downstream.full_optimal.applications.fill_delta_ei import main as export
from mignet_ce.downstream.full_optimal.applications.prepare_clusters import inventory, local_k
from mignet_ce.downstream.full_optimal.applications.prepare_perturbations import (
    KEY_COLUMNS, RESULT_COLUMN, inventory as perturbation_inventory, validate_baseline,
)
from mignet_ce.downstream.full_optimal.contracts import read_json, write_json


TIMES = ("11.5", "12.5")


def h5ads(root):
    directory = root / "heart"
    directory.mkdir(parents=True)
    samples = {}
    for time in TIMES:
        path = directory / f"spot_heart_{time}.h5ad"
        data = anndata.AnnData(
            X=np.ones((5, 6), dtype=np.float32),
            obs=pd.DataFrame(index=[f"0{i}" for i in range(5)]),
            var=pd.DataFrame(index=[f"g{i}" for i in range(6)]),
        )
        data.layers["count"] = data.X.astype(np.int32)
        data.obsm["spatial"] = np.ones((5, 2))
        data.write_h5ad(path)
        samples[time] = path
    return samples


def test_alignment_and_deduplication_of_local_subsets(tmp_path):
    h5ads(tmp_path)
    for method in ("optimal", "seurat"):
        root = tmp_path / "heart" / "11.5_to_12.5" / method
        for side in ("t", "tp"):
            write_csv(root / f"assignments_{side}.csv", ("spot_id", "hard_cluster"), (
                {"spot_id": f"0{i}", "hard_cluster": "9" if i <= 2 else "1"}
                for i in reversed(range(5))
            ))
        write_csv(root / "merged_cluster_correspondence.csv",
                  ("source_cluster", "target_cluster", "source_size", "target_size"), [
            {"source_cluster": "9", "target_cluster": "9", "source_size": 3, "target_size": 3},
            {"source_cluster": "1", "target_cluster": "9", "source_size": 2, "target_size": 3},
        ])
    tables, cases, unique_inputs, time_scope = inventory(tmp_path)
    assert len(tables) == len(cases) == len(unique_inputs) == 2
    assert time_scope["heart"] == set(TIMES)
    assert {(time, ids) for _, time, ids in unique_inputs} == {(t, ("00", "01", "02")) for t in TIMES}
    assert all([row["status"] for row in t["rows"]] == ["planned", "skipped_small_cluster"]
               for t in tables)
    assert local_k(40, 44) == 6
    assert local_k(1, 4000) is None


def test_mixed_change_folder_and_shared_baseline_index(tmp_path_factory):
    root = tmp_path_factory.mktemp("cci")
    sample_root, networks = root / "h5ad", root / "npz"
    samples = h5ads(sample_root)
    condition = networks / "mixed_changes/hierarchy/increase/delete_20pct/rep10_seed1234"
    condition.mkdir(parents=True)
    for time in TIMES:
        base = networks / f"spot_heart_{time}"
        base.with_name(base.name + "_index.tsv").write_text("spot_id\n00\n01\n02\n03\n04\n")
        sparse.save_npz(base.with_name(base.name + "_CCI_total.npz"), sparse.eye(5).tocsr())
        sparse.save_npz(condition / f"{time}_{condition.name}.npz",
                        sparse.eye(5).tocsr())
    template = networks / "delta_EI_template.csv"
    write_csv(template, (*KEY_COLUMNS, RESULT_COLUMN), [
        dict(zip(KEY_COLUMNS, ("Original", "None", "None", "None"))),
        dict(zip(KEY_COLUMNS, ("hierarchy", "increase", "20%", "10"))),
    ])
    _, baseline, sizes = validate_baseline(networks, samples)
    table, data = perturbation_inventory(networks, template, baseline, sizes)
    assert data[0] == baseline
    assert table["rows"][1]["perturbation_seed"] == 1234
    assert set(data[1]) == set(TIMES)
    assert all(path.parent == condition for path in data[1].values())
    sparse.save_npz(data[1]["11.5"], sparse.eye(4).tocsr())
    with pytest.raises(ValueError, match="expected"):
        perturbation_inventory(networks, template, baseline, sizes)


def test_csv_export_keeps_order_and_leaves_failed_rows_blank(tmp_path):
    source, prepared, results, output = (tmp_path / name for name in ("source", "prep", "results", "exports"))
    file = source / "heart/merged_cluster_correspondence.csv"
    entries = [
        {"source_cluster": "4", "target_cluster": "7", "relation": "both"},
        {"source_cluster": "1", "target_cluster": "9", "relation": "forward"},
        {"source_cluster": "5", "target_cluster": "4", "relation": "reverse"},
    ]
    write_csv(file, tuple(entries[0]), entries)
    original = file.read_bytes()
    keys = tuple(entries[0])[:2]
    cases = [case_key("case_"+str(i), *TIMES, 8) for i in range(2)]
    rows = [
        {"key": ["4", "7"], "status": "scheduled", "case": cases[0]},
        {"key": ["1", "9"], "status": "scheduled", "case": cases[1]},
        {"key": ["5", "4"], "status": "skipped_small_cluster", "reason": "small cluster"},
    ]
    publish_plan(prepared, source, "clusters", [mapped_table(file, source, keys, "deltaEI", rows)], cases)
    write_json(results / "resolved_config.json", {"options": {"batch_config": prepared / "batch.json"}})
    write_json(results / "manifest.json", {
        "tasks": [{"key": str(i), "kind": "train", "payload": case} for i, case in enumerate(cases)],
    })
    status_columns = (*CASE_FIELDS, "task_id", "status", "error", "log")
    success = {**cases[0], "task_id": "0", "status": "success"}
    failed = {**cases[1], "task_id": "1", "status": "failed", "error": "no valid checkpoint"}
    write_csv(results / "task_status.csv", status_columns, (success, failed))
    write_csv(results / "results/metrics.csv", (*CASE_FIELDS, "task_id", "trained_delta_EI", "status",
                                               "run_directory"), ({**success, "trained_delta_EI": "0.125"},))
    args = ["--mapping", str(prepared / "csv_mapping.json"), "--results-root", str(results),
            "--output-root", str(output)]
    assert export(args) == 0
    headers, filled = read_csv(output / file.relative_to(source))
    assert headers[-1] == "deltaEI"
    assert filled == [{**row, "deltaEI": "0.125" if i == 0 else ""} for i, row in enumerate(entries)]
    assert file.read_bytes() == original
    assert read_json(output / "delta_ei_summary.json")["status"] == {
        "filled": 1, "failed": 1, "skipped_small_cluster": 1,
    }
    (prepared / "batch.json").write_text("changed")
    with pytest.raises(SystemExit) as error:
        export(args)
    assert error.value.code == 1


def test_csv_export_without_training_cases(tmp_path):
    source, prepared, output = (tmp_path / name for name in ("source", "prep", "exports"))
    table = source / "heart/merged_cluster_correspondence.csv"
    keys = ("source_cluster", "target_cluster")
    row = dict(zip(keys, ("3", "39")))
    write_csv(table, keys, [row])
    mapping = mapped_table(table, source, keys, "deltaEI", [
        {"key": ["3", "39"], "status": "preparation_failed", "reason": "Missing CCI."},
    ])
    publish_plan(prepared, source, "clusters", [mapping], [])
    assert export(["--mapping", str(prepared / "csv_mapping.json"), "--output-root", str(output)]) == 0
    columns, rows = read_csv(output / table.relative_to(source))
    assert columns[-1] == "deltaEI"
    assert rows == [{**row, "deltaEI": ""}]
    assert read_json(output / "delta_ei_summary.json")["status"] == {"preparation_failed": 1}
