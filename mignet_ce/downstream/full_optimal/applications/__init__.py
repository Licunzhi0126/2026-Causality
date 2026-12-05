"""Batch input and CSV export adapters for Full Optimal applications."""

from __future__ import annotations

from collections import Counter
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..contracts import check_completed, file_hash, identity, seal, source_stamp, write_json


CASE_FIELDS = ("dataset_id", "input_scale", "source_time", "target_time", "k", "seed")
SEED = 42


def read_csv(path, required=()):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        columns = table.fieldnames or []
        if len(columns) != len(set(columns)) or not set(required) <= set(columns):
            raise ValueError(f"{path}: invalid columns, expected {', '.join(required)}.")
        rows = list(table)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: a row has a different length from the header.")
    return columns, rows


def write_csv(path, columns, rows, *, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding=encoding,
                            newline="", delete=False) as file:
        temporary = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def outside_inputs(path, *sources):
    directory = path.resolve()
    for source in sources:
        if source is not None and directory.is_relative_to(source.resolve()):
            raise ValueError(f"Choose an output root outside the input directory {source}: {directory}.")
    return directory


def one_file(paths, description):
    existing = [path for path in dict.fromkeys(paths) if path.is_file()]
    if len(existing) != 1:
        state = "none" if not existing else ", ".join(map(str, existing))
        raise ValueError(f"{description}: expected one file, found {state}.")
    return existing[0]


def h5ad_units(path):
    from mignet_ce.io.h5ad_h5py import read_h5ad_axis_names
    units = tuple(map(str, read_h5ad_axis_names(path)[0]))
    if not units or len(units) != len(set(units)):
        raise ValueError(f"{path}: empty or duplicate Spot IDs.")
    return units


def maturity_rows(path, units):
    columns, rows = read_csv(path)
    convention = next(((ident, value) for ident, value in (("unit_id", "pseudotime"), ("spot_id", "maturity"))
                       if ident in columns and value in columns), None)
    if convention is None:
        raise ValueError(f"{path}: missing supported Spot ID and maturity columns.")
    by_id = {row[convention[0]]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(units):
        raise ValueError(f"{path}: maturity IDs must exactly match the full Spot H5AD.")
    return columns, by_id


def organ_maturity(organ, sources, work_root, supplied=None):
    """Resolve complete-organ CSVs or compute them jointly using the existing builder."""
    if supplied is not None:
        return {
            time: one_file((supplied / "spot" / f"{organ}_{time}_features.csv",
                            supplied / f"{organ}_{time}_features.csv"),
                           f"{organ} {time} maturity CSV")
            for time in sources
        }
    from ..maturity import build_maturity
    from ..task_planner import code_version

    samples = [{"time": time, "h5ad": source_stamp(path), "counts_source": None,
                "maturity": None, "spot_h5ad": None, "spot_domain_map": None}
               for time, path in sources.items()]
    key = identity((code_version(), "organ_maturity", organ, samples))
    directory = work_root / "maturity" / organ / key[:16]
    result = check_completed(directory, key)
    if result is None:
        directory.mkdir(parents=True, exist_ok=True)
        result, files = build_maturity({
            "organ": organ, "samples": samples, "input_scale": "spot",
            "external": False, "mixed_external": False,
        }, directory)
        seal(directory, key, result, files)
    return {time: directory / path for time, path in result["tables"].items()}


def case_key(dataset_id, source, target, k):
    return dict(zip(CASE_FIELDS, (dataset_id, "spot", source, target, k, SEED)))


def experiment(case, t, tp, organ):
    return {
        "dataset_id": case["dataset_id"], "organ": organ, "species": "mouse",
        "input_scale": case["input_scale"], "network_discovery": False,
        "samples": {case["source_time"]: t, case["target_time"]: tp},
        "pairs": [[case["source_time"], case["target_time"]]],
        "prototype_k": [case["k"]], "seeds": [case["seed"]],
    }


def mapped_table(path, root, columns, field, rows):
    return {"path": path.relative_to(root).as_posix(), "sha256": file_hash(path),
            "key_columns": list(columns), "result_column": field, "rows": rows}


def publish_plan(work_root, source_root, kind, tables, experiments):
    batch = work_root / "batch.json"
    mapping = work_root / "csv_mapping.json"
    write_json(batch, {"experiments": experiments})
    write_json(mapping, {
        "schema_version": 1, "kind": kind, "source_root": str(source_root),
        "batch_sha256": file_hash(batch), "tables": tables,
    })
    counts = Counter(row["status"] for table in tables for row in table["rows"])
    print(f"{len(experiments)} training cases, {dict(sorted(counts.items()))}.", flush=True)
    print(f"Batch: {batch}\nCSV mapping: {mapping}", flush=True)


def temp_h5ad(adata, path):
    """Commit a complete H5AD in the target directory, preserving its input file."""
    with NamedTemporaryFile(dir=path.parent, prefix="sample-", suffix=".h5ad", delete=False) as f:
        temporary = Path(f.name)
    adata.write_h5ad(temporary)
    os.replace(temporary, path)
