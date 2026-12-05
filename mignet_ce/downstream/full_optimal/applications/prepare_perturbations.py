"""Map paired perturbed CCI matrices to Full Optimal experiments and the original template rows."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from . import (
    case_key, experiment, h5ad_units, mapped_table, maturity_rows, one_file, organ_maturity,
    outside_inputs, publish_plan, read_csv,
)
from ..config import positive_int
from ..contracts import existing_bundle, identity, source_stamp
from ..scheduler import output_lock


TIMES = ("11.5", "12.5")
KEY_COLUMNS = ("Feature", "Perturb", "pct", "NO.")
RESULT_COLUMN = "delta EI"
CONDITIONS = {
    ("hierarchy", "decrease"): "hierarchy/decrease",
    ("hierarchy", "increase"): "hierarchy/increase",
    ("hub_indegree", "decrease"): "hub/in_degree/decrease",
    ("hub_outdegree", "decrease"): "hub/out_degree/decrease",
    ("modularity", "increase"): "modularity/increase",
    ("random", "random"): "random_control/random",
}


def sample_stem(time):
    return f"spot_heart_{time}"


def assigned_spot(root, time):
    name = f"{sample_stem(time)}.h5ad"
    return one_file((root / "heart" / name, root / name), f"mouse heart {time} H5AD")


def grn_files(root, time):
    names = ("grn_edges.csv", "grn_vim.npy", "grn_summary.tsv")
    candidates = [tuple(directory / name for name in names) for directory in
                  (root / "spot" / sample_stem(time), root / sample_stem(time))]
    files = existing_bundle("GRN", [bundle for bundle in candidates if any(p.exists() for p in bundle)])
    if files is None:
        raise ValueError(f"No GRN bundle for {time} under {root}.")
    return dict(zip(("edges", "vim", "summary"), map(str, files)))


def check_shape(path, size):
    import numpy as np

    try:
        with ZipFile(path) as archive, archive.open("shape.npy") as stream:
            shape = tuple(np.load(stream, allow_pickle=False))
    except (BadZipFile, KeyError, ValueError) as error:
        raise ValueError(f"{path}: invalid sparse NPZ shape entry.") from error
    if shape != (size, size):
        raise ValueError(f"{path}: expected {(size, size)}, got {shape}.")


def validate_baseline(root, inputs):
    indexes, matrices, sizes = {}, {}, {}
    for time, h5ad in inputs.items():
        path = root / f"{sample_stem(time)}_index.tsv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter="\t")
            if next(reader, []) != ["spot_id"]:
                raise ValueError(f"{path}: expected a Spot ID index.")
            ids = tuple(row[0] for row in reader if len(row) == 1)
        if ids != h5ad_units(h5ad):
            raise ValueError(f"{path}: baseline CCI index does not match the H5AD order.")
        indexes[time] = path
        matrices[time] = root / f"{sample_stem(time)}_CCI_total.npz"
        sizes[time] = len(ids)
        check_shape(matrices[time], sizes[time])
    return indexes, matrices, sizes


def perturbation_files(root, key, sizes):
    feature, direction, pct, replicate = key
    if (feature, direction) not in CONDITIONS or not re.fullmatch(r"(1|5|10|20)%", pct):
        raise ValueError(f"Unknown perturbation condition {key}.")
    if not re.fullmatch(r"(?:0?[1-9]|10)", replicate):
        raise ValueError(f"Invalid perturbation replicate in {key}.")
    percent, number = int(pct[:-1]), int(replicate)
    subdir = Path(CONDITIONS[feature, direction]) / f"delete_{percent:02d}pct"
    roots = [root / subdir]
    if (feature, direction, percent) == ("hierarchy", "increase", 20):
        roots.append(root / "mixed_changes" / subdir)
    hits = [candidate for parent in roots for candidate in parent.glob(f"rep{number:02d}_seed*")
            if candidate.is_dir()]
    if len(hits) != 1:
        raise ValueError(f"{key}: expected exactly one replicate directory, found {hits}.")
    directory = hits[0]
    match = re.fullmatch(rf"rep{number:02d}_seed([0-9]+)", directory.name)
    if match is None:
        raise ValueError(f"{key}: invalid perturbation seed in {directory}.")
    files = {}
    for time, size in sizes.items():
        path = one_file(directory.glob(f"{time}*{directory.name}.npz"), f"{key} time {time}")
        check_shape(path, size)
        files[time] = path
    if set(directory.glob("*.npz")) != set(files.values()):
        raise ValueError(f"{key}: expected exactly one two-timepoint NPZ pair in {directory}.")
    return files, int(match[1])


def inventory(root, template, original, sizes, limit=None):
    columns, table = read_csv(template, (*KEY_COLUMNS, RESULT_COLUMN))
    if columns[-1] != RESULT_COLUMN:
        raise ValueError(f"{template}: {RESULT_COLUMN!r} must be the final column.")
    rows, files_by_row = [], []
    keys, matrix_paths = set(), set()
    original_count = 0
    selected = 0
    for line in table:
        key = tuple(line[field] for field in KEY_COLUMNS)
        if key in keys:
            raise ValueError(f"{template}: duplicate template key {key}.")
        keys.add(key)
        if key == ("Original", "None", "None", "None"):
            original_count += 1
            files, seed = original, None
            status = "planned"
        else:
            files, seed = perturbation_files(root, key, sizes)
            status = "planned" if limit is None or selected < limit else "not_selected"
            selected += status == "planned"
        if matrix_paths.intersection(files.values()):
            raise ValueError(f"{template}: reused an NPZ between separate conditions for {key}.")
        matrix_paths.update(files.values())
        rows.append({"key": list(key), "status": status, "perturbation_seed": seed})
        files_by_row.append(files)
    if original_count != 1:
        raise ValueError(f"{template}: expected one Original condition.")
    return mapped_table(template, root, KEY_COLUMNS, RESULT_COLUMN, rows), files_by_row


def build_experiments(table, files, h5ads, indexes, grns, maturities):
    fixed = {}
    for time in TIMES:
        h5ad = h5ads[time]
        maturity = maturities[time]
        maturity_rows(maturity, h5ad_units(h5ad))
        fixed[time] = {
            "h5ad": str(h5ad), "maturity": str(maturity), "grn": grns[time]
        }
    fixed_inputs = [source_stamp(path) for time in TIMES for path in (
        h5ads[time], indexes[time], maturities[time], *map(Path, grns[time].values())
    )]
    experiments = []
    for row, matrices in zip(table["rows"], files):
        if row["status"] == "not_selected":
            continue
        payload = [{**fixed[time], "cci": {"matrix": str(matrices[time]),
                                          "index": str(indexes[time])}} for time in TIMES]
        dataset_id = "heart_cci_" + identity((row["key"], row["perturbation_seed"], fixed_inputs,
                                              [source_stamp(matrices[time]) for time in TIMES]))[:16]
        fitted = case_key(dataset_id, *TIMES, 40)
        row.update(status="scheduled", case=fitted)
        experiments.append(experiment(fitted, *payload, "heart"))
    return experiments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--spot-root", type=Path, required=True)
    parser.add_argument("--grn-root", type=Path, required=True)
    parser.add_argument("--maturity-root", type=Path)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--limit-perturbations", type=positive_int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        root, spot, grn = (path.resolve() for path in (args.input_root, args.spot_root, args.grn_root))
        supplied = args.maturity_root.resolve() if args.maturity_root else None
        out = outside_inputs(args.work_root, root, spot, grn, supplied)
        h5ads = {time: assigned_spot(spot, time) for time in TIMES}
        indexes, original, sizes = validate_baseline(root, h5ads)
        grns = {time: grn_files(grn, time) for time in TIMES}
        table, files = inventory(root, root / "delta_EI_template.csv", original, sizes,
                                 args.limit_perturbations)
        states = Counter(row["status"] for row in table["rows"])
        print(f"{len(table['rows'])} complete CCI pairs, {dict(sorted(states.items()))}.", flush=True)
        if args.dry_run:
            return 0
        with output_lock(out):
            stages = {
                match[1]: path for path in next(iter(h5ads.values())).parent.glob("spot_heart_*.h5ad")
                if (match := re.fullmatch(r"spot_heart_([0-9]+(?:\.[0-9]+)?)", path.stem))
            }
            scope = h5ads if supplied else {time: stages[time] for time in sorted(stages, key=float)}
            maturities = organ_maturity("heart", scope, out, supplied)
            experiments = build_experiments(table, files, h5ads, indexes, grns, maturities)
            publish_plan(out, root, "perturbations", [table], experiments)
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Prepare perturbations: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
