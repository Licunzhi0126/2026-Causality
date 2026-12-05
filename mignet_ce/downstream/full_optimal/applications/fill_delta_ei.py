"""Fill CSV copies from a verified Full Optimal result directory and the prepared row mapping."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from . import CASE_FIELDS, outside_inputs, read_csv, write_csv
from ..contracts import file_hash, read_json, write_json
from ..scheduler import output_lock


def case_tuple(row):
    return tuple(str(row[field]) for field in CASE_FIELDS)


def index_cases(rows, description):
    cases = {}
    for row in rows:
        key = case_tuple(row)
        if key in cases:
            raise ValueError(f"{description}: more than one result for {key}.")
        cases[key] = row
    return cases


def read_results(results, batch, mapping):
    if file_hash(batch) != mapping["batch_sha256"]:
        raise ValueError("The generated Batch JSON changed after the CSV mapping was written.")
    scheduled = {case_tuple(row["case"]) for table in mapping["tables"]
                 for row in table["rows"] if row["status"] == "scheduled"}
    if not scheduled:
        if read_json(batch)["experiments"]:
            raise ValueError("The Batch JSON contains experiments absent from the CSV mapping.")
        return {}, {}
    if results is None:
        raise ValueError("--results-root is required when the mapping contains scheduled training cases.")
    options = read_json(results / "resolved_config.json")["options"]
    if not options.get("batch_config") or Path(options["batch_config"]).resolve() != batch:
        raise ValueError("The Full Optimal result directory belongs to a different Batch JSON.")
    planned = read_json(results / "manifest.json")["tasks"]
    expected = {case_tuple(item["payload"]): item["key"] for item in planned if item["kind"] == "train"}
    if set(expected) != scheduled:
        raise ValueError("The Full Optimal training cases do not match the prepared CSV mapping.")
    _, metrics = read_csv(results / "results" / "metrics.csv",
                          (*CASE_FIELDS, "task_id", "trained_delta_EI", "status", "run_directory"))
    _, states = read_csv(results / "task_status.csv", (*CASE_FIELDS, "task_id", "status", "error", "log"))
    measurements = index_cases(metrics, "metrics.csv")
    attempts = index_cases(states, "task_status.csv")
    for source in (measurements, attempts):
        for key, row in source.items():
            if expected.get(key) != row["task_id"]:
                raise ValueError(f"Result task ID does not match the pipeline manifest for {key}.")
    return measurements, attempts


def fill_tables(mapping, measurements, attempts, output):
    source_root = Path(mapping["source_root"]).resolve()
    finished = []
    diagnostics = []
    for table in mapping["tables"]:
        relative = Path(table["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe CSV path in the mapping: {relative}.")
        source = (source_root / relative).resolve()
        if not source.is_relative_to(source_root):
            raise ValueError(f"The source CSV is outside its input root: {source}.")
        if file_hash(source) != table["sha256"]:
            raise ValueError(f"{source}: the original CSV changed. Prepare a fresh mapping.")
        key_fields, column = table["key_columns"], table["result_column"]
        columns, rows = read_csv(source, key_fields)
        if column not in columns:
            columns.append(column)
        elif column != columns[-1]:
            raise ValueError(f"{source}: {column!r} is not the final column.")
        by_key = {tuple(entry["key"]): entry for entry in table["rows"]}
        actual_keys = [tuple(row[field] for field in key_fields) for row in rows]
        if len(by_key) != len(table["rows"]) or len(set(actual_keys)) != len(actual_keys) or (
            set(actual_keys) != by_key.keys()
        ):
            raise ValueError(f"{source}: original rows do not match the mapping keys.")
        for row, key in zip(rows, actual_keys):
            entry = by_key[key]
            status, reason = entry["status"], entry.get("reason", "")
            measurement, attempt = {}, {}
            if status == "scheduled":
                case = case_tuple(entry["case"])
                measurement = measurements.get(case, {})
                attempt = attempts.get(case, {})
                status = attempt.get("status", "pending")
                reason = attempt.get("error", "")
                if measurement:
                    if status not in ("success", "reused") or measurement["status"] != status:
                        raise ValueError(f"{source}: incompatible training and metric statuses for {key}.")
                    try:
                        value = float(measurement["trained_delta_EI"])
                    except ValueError as error:
                        raise ValueError(f"{source}: invalid Delta EI for {key}.") from error
                    if not math.isfinite(value):
                        raise ValueError(f"{source}: nonfinite Delta EI for {key}.")
                    status = "filled"
                elif status in ("success", "reused"):
                    raise ValueError(f"{source}: missing metrics for completed case {key}.")
            row[column] = measurement.get("trained_delta_EI", "")
            diagnostics.append({
                "source_table": relative.as_posix(), "row_key": " | ".join(key), "status": status,
                "deltaEI": row[column], "reason": reason, "log": attempt.get("log", ""),
                "run_directory": measurement.get("run_directory", ""),
                **entry.get("case", {}),
            })
        destination = (output / relative).resolve()
        if not destination.is_relative_to(output):
            raise ValueError(f"Unsafe CSV output path: {destination}.")
        encoding = "utf-8-sig" if source.read_bytes().startswith(bytes.fromhex("efbbbf")) else "utf-8"
        finished.append((destination, columns, rows, encoding))
    for path, columns, rows, encoding in finished:
        write_csv(path, columns, rows, encoding=encoding)
    write_csv(output / "delta_ei_status.csv", (
        "source_table", "row_key", "status", "deltaEI", "reason", "log", "run_directory", *CASE_FIELDS,
    ), diagnostics)
    counts = Counter(row["status"] for row in diagnostics)
    write_json(output / "delta_ei_summary.json", {"tables": len(finished), "rows": len(diagnostics),
                                                  "status": dict(sorted(counts.items()))})
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, help="Required when the mapping contains training cases.")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        mapping_file = args.mapping.resolve()
        mapping = read_json(mapping_file)
        if mapping["schema_version"] != 1 or mapping["kind"] not in ("clusters", "perturbations"):
            raise ValueError(f"Unsupported application mapping in {mapping_file}.")
        results = args.results_root.resolve() if args.results_root else None
        output = outside_inputs(args.output_root, Path(mapping["source_root"]), results)
        measurements, attempts = read_results(results, mapping_file.with_name("batch.json"), mapping)
        with output_lock(output):
            counts = fill_tables(mapping, measurements, attempts, output)
        print(f"{dict(sorted(counts.items()))}\nCSV output: {output}")
        return 0
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Fill Delta EI: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
