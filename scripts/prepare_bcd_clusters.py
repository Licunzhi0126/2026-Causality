"""Align the BCD cluster tables to Day 7 -> 21 and prepare a Full Optimal batch."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mignet_ce.downstream.full_optimal.applications import (
    h5ad_units, maturity_rows, mapped_table, organ_maturity, outside_inputs, publish_plan, read_csv,
    temp_h5ad, write_csv,
)
from mignet_ce.downstream.full_optimal.applications.prepare_clusters import (
    METHODS, PAIR_COLUMNS, SIZE_COLUMNS, attach_results, local_k, network_tasks,
)
from mignet_ce.downstream.full_optimal.config import positive_float, positive_int
from mignet_ce.downstream.full_optimal.contracts import (
    check_completed, identity, read_json, seal, source_stamp, write_json,
)
from mignet_ce.downstream.full_optimal.maturity import build_maturity
from mignet_ce.downstream.full_optimal.scheduler import output_lock, schedule
from mignet_ce.downstream.full_optimal.task_planner import REPO, code_version


DAYS = ("7", "21")
PAIR = "7_to_21"
TABLE = "merged_cluster_correspondence.csv"
ASSIGNMENTS = ("assignments_t.csv", "assignments_tp.csv")
LABELS = ("spot_id", "hard_cluster")
PROBABILITY_COLUMNS = ("transition_probability", "forward_probability", "reverse_probability", "relation")
COUNTS = "X"


def read_assignments(path, units):
    columns, rows = read_csv(path, LABELS)
    if tuple(row["spot_id"] for row in rows) != units or any(not row["hard_cluster"] for row in rows):
        raise ValueError(f"Unexpected Spot order, IDs or labels: {path}")
    return columns, rows


def membership(assignments):
    groups = defaultdict(list)
    for row in assignments:
        groups[row["hard_cluster"]].append(row["spot_id"])
    return {label: tuple(ids) for label, ids in groups.items()}


def forward_correspondence(matrix_path, forward_reference, assignments, groups):
    """Apply the original row/column argmax rule to the forward Spot PIJ."""
    source, target = groups
    source_indices = {label: i for i, label in enumerate(source)}
    source_codes = np.array([source_indices[row["hard_cluster"]] for row in assignments[0]])
    target_labels = np.array([row["hard_cluster"] for row in assignments[1]])
    target_columns = [np.flatnonzero(target_labels == label) for label in target]
    pij = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    reference = np.load(forward_reference, mmap_mode="r", allow_pickle=False)
    shape = tuple(map(len, assignments))
    if pij.ndim != 2 or pij.shape != shape or reference.shape != shape:
        raise ValueError(f"Unexpected Day 7 -> 21 Spot PIJ shape: {matrix_path}")
    mass = np.zeros((len(source), len(target)), dtype=np.float64)
    for start in range(0, len(pij), 256):
        stop = min(start + 256, len(pij))
        block = np.asarray(pij[start:stop], dtype=np.float64)
        totals = block.sum(axis=1, keepdims=True)
        if not np.isfinite(block).all() or (block < 0).any() or (totals <= 0).any():
            raise ValueError(f"Invalid Spot PIJ at source rows {start}:{stop}: {matrix_path}")
        normalized = block / totals
        if not np.allclose(normalized, reference[start:stop], atol=1e-7, rtol=1e-6):
            raise ValueError(f"Forward Spot PIJ disagrees with the aligned spatial reference: {matrix_path}")
        block_mass = np.stack([normalized[:, cols].sum(axis=1) for cols in target_columns], axis=1)
        np.add.at(mass, source_codes[start:stop], block_mass)
    transition = mass / np.array([len(ids) for ids in source.values()])[:, None]
    forward = {(i, int(j)): "forward" for i, j in enumerate(transition.argmax(axis=1))}
    for j, i in enumerate(transition.argmax(axis=0)):
        index = (int(i), j)
        forward[index] = "both" if index in forward else "reverse"
    source_labels, target_names = tuple(source), tuple(target)
    rows = []
    for (i, j), relation in forward.items():
        a, b = source_labels[i], target_names[j]
        probability = float(transition[i, j])
        rows.append(dict(zip((*PAIR_COLUMNS, *SIZE_COLUMNS, *PROBABILITY_COLUMNS), (
            a, b, len(source[a]), len(target[b]), probability,
            probability if relation != "reverse" else "",
            probability if relation != "forward" else "", relation,
        ))))
    return rows


def checked_legacy_labels(raw_dir, group, assignments):
    for stamp, rows in zip(("t2", "t1"), assignments):
        path = raw_dir / "optimal" / f"spot_cluster_{stamp}_{group.lower()}.csv"
        _, legacy = read_csv(path, ("name", "cluster_id"))
        if [(row["name"], row["cluster_id"]) for row in legacy] != [
            (row["spot_id"], row["hard_cluster"]) for row in rows
        ]:
            raise ValueError(f"Optimal assignments disagree with the original labels: {path}")


def inventory(raw_root, cluster_root, groups, selectors):
    selected_cases, samples, tables = {}, {}, []
    for group, paths in groups.items():
        raw_dir = raw_root / group
        samples.update({(group, day): raw_dir / paths[day] for day in DAYS})
        units = {day: h5ad_units(samples[group, day]) for day in DAYS}
        pair_dir = cluster_root / group / "t1_to_t2"
        for method in METHODS:
            directory = pair_dir / method
            original = directory / TABLE
            columns, rows = read_csv(original, (*PAIR_COLUMNS, *SIZE_COLUMNS, *PROBABILITY_COLUMNS))
            on_disk_days = DAYS[::-1] if method == "optimal" else DAYS
            assigned = [read_assignments(directory / file, units[day])
                        for file, day in zip(ASSIGNMENTS, on_disk_days)]
            reported_shape = read_json(directory / "aggregation_summary.json")["pij_shape"]
            if reported_shape != [len(units[day]) for day in on_disk_days]:
                raise ValueError(f"Unexpected reported PIJ direction: {directory}")
            if method == "optimal":
                assigned.reverse()
            memberships = [membership(contents) for _, contents in assigned]
            if method == "optimal":
                checked_legacy_labels(raw_dir, group, [contents for _, contents in assigned])
                rows = forward_correspondence(
                    raw_dir / "optimal" / "PIJ_micro_train.npy",
                    pair_dir / "spatial" / "PIJ_source_to_target.npy",
                    [contents for _, contents in assigned], memberships,
                )
            if "deltaEI" in columns:
                raise ValueError(f"Expected an unfilled source correspondence table: {original}")
            seen, entries = set(), []
            for row in rows:
                labels = tuple(row[field] for field in PAIR_COLUMNS)
                if labels in seen:
                    raise ValueError(f"Duplicate cluster pair {labels}: {original}")
                seen.add(labels)
                member_pair = tuple(group_members.get(label, ()) for group_members, label in zip(memberships, labels))
                sizes = tuple(map(len, member_pair))
                if not all(sizes) or sizes != tuple(int(row[field]) for field in SIZE_COLUMNS):
                    raise ValueError(f"Assignment counts disagree for {labels}: {original}")
                k = local_k(*sizes)
                entry = {"key": list(labels), "source_size": sizes[0], "target_size": sizes[1]}
                if k is None:
                    entry.update(status="skipped_small_cluster", reason="Either side has fewer than three Spots.")
                elif selectors and (group, method, *labels) not in selectors:
                    entry.update(status="not_selected", reason="Outside the requested case selection.")
                else:
                    slot = (group, PAIR, method, *labels)
                    selected_cases[slot] = (DAYS, k, tuple(
                        (group, day, ids) for day, ids in zip(DAYS, member_pair)
                    ))
                    entry.update(status="planned", slot=list(slot), k=k)
                entries.append(entry)
            if not selectors or any((group, method) == key[:2] for key in selectors):
                tables.append((group, method, original, columns, rows, assigned, entries))
    if selectors:
        actual = {(group, method, *labels) for group, _, method, *labels in selected_cases}
        if selectors - actual:
            raise ValueError(f"Unknown or ineligible selected cluster pairs: {sorted(selectors - actual)}")
    return samples, tables, selected_cases


def materialize_correspondence(root, tables, samples):
    mapped = []
    for group, method, original, columns, rows, assigned, entries in tables:
        directory = root / group / PAIR / method
        output = directory / TABLE
        for name, (headers, assignments) in zip(ASSIGNMENTS, assigned):
            write_csv(directory / name, headers, assignments)
        write_csv(output, columns, rows)
        provenance = {
            "source_table": source_stamp(original), "days": list(DAYS),
            "samples": {day: source_stamp(samples[group, day]) for day in DAYS},
        }
        if method == "optimal":
            provenance["forward_spot_pij"] = source_stamp(
                samples[group, DAYS[0]].parent / "optimal" / "PIJ_micro_train.npy"
            )
        write_json(directory / "orientation.json", provenance)
        mapped.append(mapped_table(output, root, PAIR_COLUMNS, "deltaEI", entries))
    return mapped


def pair_maturity(group, inputs, scope):
    sources = [{"time": day, "h5ad": source_stamp(inputs[group, day]), "counts_source": COUNTS,
                "maturity": None, "spot_h5ad": None, "spot_domain_map": None} for day in DAYS]
    key = identity((code_version(), "bcd_pair_maturity", group, sources))
    directory = scope / "maturity" / group / key[:16]
    result = check_completed(directory, key)
    if result is None:
        directory.mkdir(parents=True, exist_ok=True)
        result, files = build_maturity({
            "organ": group, "input_scale": "spot", "samples": sources,
            "external": False, "mixed_external": False,
        }, directory)
        seal(directory, key, result, files)
    return {day: directory / table for day, table in result["tables"].items()}


def materialize_subsets(inputs, subsets, output, supplied_maturity):
    import anndata

    assets = {}
    grouped = defaultdict(list)
    for group, day, ids in subsets:
        grouped[group, day].append(ids)
    for group in sorted({group for group, _ in grouped}):
        print(f"{group}: resolving whole-section maturity for Day 7 and 21.", flush=True)
        if supplied_maturity is None:
            stages = pair_maturity(group, inputs, output)
        else:
            paths = {day: inputs[group, day] for day in DAYS}
            stages = organ_maturity(group, paths, output, supplied_maturity.resolve())
        for day in DAYS:
            if (group, day) not in grouped:
                continue
            path = inputs[group, day]
            stamp = source_stamp(path)
            maturity_stamp = source_stamp(stages[day])
            columns, indexed = maturity_rows(stages[day], h5ad_units(path))
            loaded = None
            for ids in sorted(grouped[group, day]):
                key = identity(("bcd_spot_subset", stamp, ids))
                directory = output / "subsets" / group / day / key[:16]
                h5ad = directory / "spots.h5ad"
                if check_completed(directory, key) is None:
                    loaded = anndata.read_h5ad(path) if loaded is None else loaded
                    directory.mkdir(parents=True, exist_ok=True)
                    temp_h5ad(loaded[list(ids)].copy(), h5ad)
                    seal(directory, key, {"spots": len(ids)}, ["spots.h5ad"])
                maturity_key = identity((key, maturity_stamp))
                maturity_dir = directory / "maturity" / maturity_key[:16]
                maturity = maturity_dir / "features.csv"
                if check_completed(maturity_dir, maturity_key) is None:
                    write_csv(maturity, columns, (indexed[unit] for unit in ids))
                    seal(maturity_dir, maturity_key, {"spots": len(ids)}, ["features.csv"])
                assets[group, day, ids] = {"h5ad": str(h5ad), "maturity": str(maturity), "counts_source": COUNTS}
    return assets


def small_grn_preflight(assets):
    """Check the exact legacy HVG path on small subsets before launching GENIE3."""
    small = [(subset, asset) for subset, asset in assets.items() if len(subset[2]) <= 4]
    if not small:
        return {}
    import sys
    import traceback

    import anndata

    sys.path.insert(0, str(REPO / "data_factory" / "lib"))
    import GRN_global

    failures = {}
    for subset, asset in small:
        try:
            GRN_global.preprocess_adata(anndata.read_h5ad(asset["h5ad"]))
        except ValueError as error:
            if not any(frame.name == "_highly_variable_genes_seurat_v3"
                       for frame in traceback.extract_tb(error.__traceback__)):
                raise
            failures[subset] = f"GRN HVG preflight failed for {asset['h5ad']}: {error}"
    print(f"GRN HVG preflight: {len(small) - len(failures)} passed, {len(failures)} failed.", flush=True)
    return failures


def bcd_network_tasks(assets, output, reference, threshold):
    """Reuse the cluster workers with explicit X counts and a dataset-specific CCI radius."""
    tasks, bindings = network_tasks(assets, output, reference, None)
    keys, updated = {}, {}
    for old_key, task in tasks.items():
        payload = {**task.payload, "counts_source": COUNTS}
        if task.kind == "cci":
            payload["distance_threshold"] = threshold
        dependencies = tuple(keys[item] for item in task.dependencies)
        key = identity((code_version(), task.kind, dependencies, payload))
        updated[key] = replace(task, key=key, payload=payload, dependencies=dependencies,
                               directory=task.directory.with_name(key[:16]))
        keys[old_key] = key
    return updated, {subset: {kind: keys[key] for kind, key in record.items()}
                     for subset, record in bindings.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=REPO / "configs/full_optimal/bcd_clusters.json")
    parser.add_argument("--spot-root", type=Path)
    parser.add_argument("--cluster-root", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--commot-reference", type=Path)
    parser.add_argument("--cpu-workers", type=positive_int, default=64)
    parser.add_argument("--maturity-root", type=Path, help="Existing B1/C1/D1 Day 7/21 feature CSV directory.")
    parser.add_argument("--case", nargs=4, action="append", default=[],
                        metavar=("GROUP", "METHOD", "SOURCE", "TARGET"))
    writing = parser.add_mutually_exclusive_group()
    writing.add_argument("--dry-run", action="store_true")
    writing.add_argument("--tables-only", action="store_true",
                         help="Write the forward correspondence tables without preparing networks.")
    args = parser.parse_args(argv)
    try:
        config = read_json(args.config)
        raw = (args.spot_root or REPO / config["spot_root"]).resolve()
        clusters = (args.cluster_root or REPO / config["cluster_root"]).resolve()
        output = outside_inputs(args.work_root or REPO / config["work_root"], raw, clusters,
                                args.maturity_root)
        reference = (args.commot_reference or REPO / config["commot_reference"]).resolve()
        threshold = positive_float(config["cci_distance_threshold"])
        samples, tables, cases = inventory(raw, clusters, config["groups"], set(map(tuple, args.case)))
        subsets = {subset for _, _, pair in cases.values() for subset in pair}
        for group, method, _, _, _, _, entries in tables:
            counts = Counter(row["status"] for row in entries)
            print(f"{group} {method} Day 7 -> 21: {dict(sorted(counts.items()))}", flush=True)
        print(f"{len(cases)} eligible pairs, {len(subsets)} unique subsets.", flush=True)
        if args.dry_run:
            if args.case:
                for slot, (_times, k, pair) in cases.items():
                    print(f"{slot[0]} {slot[2]} {slot[3]} -> {slot[4]}: "
                          f"{len(pair[0][2])} -> {len(pair[1][2])} Spots, K={k}")
            return 0
        with output_lock(output):
            source_root = output / "forward_tables"
            mapped = materialize_correspondence(source_root, tables, samples)
            if args.tables_only:
                print(f"Day 7 -> 21 correspondence tables: {source_root}", flush=True)
                return 0
            os.environ.setdefault("NUMBA_CACHE_DIR", str(output / "runtime_cache" / "numba"))
            assets = materialize_subsets(samples, subsets, output, args.maturity_root)
            failures = small_grn_preflight(assets)
            needed = set()
            for table in mapped:
                for row in table["rows"]:
                    if row["status"] != "planned":
                        continue
                    _, _, pair = cases[tuple(row["slot"])]
                    errors = [failures[key] for key in pair if key in failures]
                    if errors:
                        row.pop("slot")
                        row.update(status="preparation_failed", reason=" | ".join(errors))
                    else:
                        needed.update(pair)
            print(f"Preparing CCI (radius {threshold:g}) and GRN for {len(needed)} subsets.", flush=True)
            tasks, bindings = bcd_network_tasks({key: assets[key] for key in sorted(needed)}, output,
                                                reference, threshold)
            options = SimpleNamespace(stage="prepare", cpu_workers=args.cpu_workers, resume=True,
                                      gpu_memory_threshold=18.0)
            states = schedule(output, tasks, options)
            experiments = attach_results(mapped, cases, assets, tasks, bindings, states)
            for experiment in experiments:
                experiment["organ"] = "lung"
            publish_plan(output, source_root, "clusters", mapped, experiments)
        return 0 if experiments else 1
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        parser.exit(1, f"Prepare BCD clusters: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
