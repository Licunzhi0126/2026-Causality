"""Prepare local Spot H5ADs, build one CCI and GRN per subset, and write a Full Optimal batch."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import isqrt
from pathlib import Path
import re
from types import SimpleNamespace

from . import (
    case_key, experiment, h5ad_units, mapped_table, maturity_rows, organ_maturity,
    outside_inputs, publish_plan, read_csv, temp_h5ad, write_csv,
)
from ..config import positive_int
from ..contracts import check_completed, identity, seal, source_stamp
from ..scheduler import output_lock, schedule
from ..task_planner import REPO, Task, code_version


METHODS = ("optimal", "seurat", "spatial")
PAIR_COLUMNS = ("source_cluster", "target_cluster")
SIZE_COLUMNS = ("source_size", "target_size")
PAIR_PATTERN = re.compile(r"([0-9]+(?:\.[0-9]+)?)_to_([0-9]+(?:\.[0-9]+)?)")
NETWORK_FIELDS = {"cci": ("matrix", "index"), "grn": ("edges", "vim", "summary")}


def local_k(source_size, target_size):
    size = min(source_size, target_size)
    return min(40, max(2, isqrt(size)), size - 1) if size >= 3 else None


def sample_path(root, organ, time):
    return root / organ / f"spot_{organ}_{time}.h5ad"


def read_assignments(path, units):
    _, rows = read_csv(path, ("spot_id", "hard_cluster"))
    labels = {}
    for row in rows:
        unit, label = row["spot_id"], row["hard_cluster"]
        if unit in labels or not unit or not label:
            raise ValueError(f"{path}: duplicate or empty Spot assignment {unit!r}.")
        labels[unit] = label
    if set(labels) != set(units):
        raise ValueError(f"{path}: assignments do not match the H5AD Spot IDs.")
    by_cluster = defaultdict(list)
    for unit in units:
        by_cluster[labels[unit]].append(unit)
    return {cluster: tuple(ids) for cluster, ids in by_cluster.items()}


def discover_tables(root):
    tables = {}
    for path in sorted(root.glob("*/*/*/merged_cluster_correspondence.csv")):
        organ, pair, method, _ = path.relative_to(root).parts
        if method not in METHODS or not PAIR_PATTERN.fullmatch(pair):
            raise ValueError(f"Invalid experiment directory: {path.parent}")
        tables[organ, pair, method] = path
    if not tables:
        raise ValueError(f"No cluster correspondence tables under {root}.")
    return tables


def inventory(root, *, organ=None, pair=None, method=None, case=None, limit=None):
    available = discover_tables(root)
    source_times = defaultdict(set)
    table_specs = []
    samples = {}
    selected_cases = {}
    selected_count = 0
    used = set()
    for (label, time_pair, kind), path in available.items():
        times = PAIR_PATTERN.fullmatch(time_pair).groups()
        source_times[label].update(times)
        if any(selected is not None and selected != field for selected, field in
               ((organ, label), (pair, time_pair), (method, kind))):
            continue
        columns, pairs = read_csv(path, (*PAIR_COLUMNS, *SIZE_COLUMNS))
        if "deltaEI" in columns and columns[-1] != "deltaEI":
            raise ValueError(f"{path}: deltaEI must be the final column.")
        groups = []
        for time, postfix in zip(times, ("t", "tp")):
            sample = (label, time)
            if sample not in samples:
                samples[sample] = h5ad_units(sample_path(root, *sample))
            groups.append(read_assignments(path.with_name(f"assignments_{postfix}.csv"), samples[sample]))
        entries = []
        seen = set()
        for line in pairs:
            labels = tuple(line[field] for field in PAIR_COLUMNS)
            if labels in seen or any(group.get(key) is None for group, key in zip(groups, labels)):
                raise ValueError(f"{path}: invalid or duplicate cluster pair {labels}.")
            seen.add(labels)
            members = tuple(group[key] for group, key in zip(groups, labels))
            sizes = tuple(len(ids) for ids in members)
            if sizes != tuple(int(line[field]) for field in SIZE_COLUMNS):
                raise ValueError(f"{path}: cluster sizes disagree for {labels}.")
            k = local_k(*sizes)
            row = {"key": list(labels), "source_size": sizes[0], "target_size": sizes[1]}
            if k is None:
                row.update(status="skipped_small_cluster", reason="Either side has fewer than three Spots.")
            elif (case and labels != tuple(case)) or (limit is not None and selected_count >= limit):
                row.update(status="not_selected", reason="Outside the requested case selection.")
            else:
                slot = (label, time_pair, kind, *labels)
                subgroups = tuple((label, time, units) for time, units in zip(times, members))
                used.update(subgroups)
                selected_cases[slot] = (times, k, subgroups)
                selected_count += 1
                row.update(status="planned", slot=list(slot), k=k)
            entries.append(row)
        table_specs.append(mapped_table(path, root, PAIR_COLUMNS, "deltaEI", entries))
    if not table_specs or (case and not selected_cases):
        raise ValueError("The selection contains no matching eligible cluster pairs.")
    return table_specs, selected_cases, used, source_times


def prepare_subsets(root, work_root, subsets, source_times, supplied_maturity):
    import anndata

    assets = {}
    by_sample = defaultdict(list)
    for organ, time, units in subsets:
        by_sample[organ, time].append(units)
    for organ in sorted({key[0] for key in by_sample}):
        paths = {time: sample_path(root, organ, time) for time in sorted(source_times[organ], key=float)}
        maturity = organ_maturity(organ, paths, work_root, supplied_maturity)
        for time, parent in paths.items():
            if (organ, time) not in by_sample:
                continue
            input_stamp = source_stamp(parent)
            stage_stamp = source_stamp(maturity[time])
            loaded = None
            indexed = None
            for units in sorted(by_sample[organ, time]):
                key = identity(("spot_subset_v1", input_stamp, units))
                directory = work_root / "subsets" / organ / time / key[:16]
                h5ad = directory / "spots.h5ad"
                if check_completed(directory, key) is None:
                    if loaded is None:
                        loaded = anndata.read_h5ad(parent)
                    directory.mkdir(parents=True, exist_ok=True)
                    temp_h5ad(loaded[list(units)].copy(), h5ad)
                    seal(directory, key, {"spots": len(units)}, ["spots.h5ad"])
                table_key = identity(("subset_maturity_v1", key, stage_stamp))
                table_dir = directory / "maturity" / table_key[:16]
                table_path = table_dir / "features.csv"
                if check_completed(table_dir, table_key) is None:
                    if indexed is None:
                        columns, indexed = maturity_rows(maturity[time], h5ad_units(parent))
                    write_csv(table_path, columns, (indexed[unit] for unit in units))
                    seal(table_dir, table_key, {"spots": len(units)}, ["features.csv"])
                assets[organ, time, units] = {"h5ad": str(h5ad), "maturity": str(table_path)}
    return assets


def network_tasks(assets, work_root, reference, lr_table):
    """Prepare each unique subset using the existing Full Optimal worker kinds."""
    version = code_version()
    tasks, bindings = {}, {}
    mouse_db = reference / "commot/preprocessing/_data/LRdatabase/CellPhoneDB_v4.0/CellPhoneDBv4.0.mouse.csv"

    def register(kind, payload, dependencies, directory):
        key = identity((version, kind, dependencies, payload))
        task = Task(kind, key, dependencies, payload, directory / kind / key[:16])
        tasks[key] = task
        return key

    for substrate, sample in assets.items():
        organ, time, _ = substrate
        stamp = {"h5ad": source_stamp(sample["h5ad"]), "time": time, "counts_source": None}
        sample_id = identity(stamp)[:16]
        directory = work_root / "network_cache" / organ / time / sample_id
        check = register("validate", stamp, (), directory)
        bindings[substrate] = {}
        for kind in NETWORK_FIELDS:
            payload = {
                **stamp, "dataset_id": sample_id, "organ": organ, "species": "mouse", "input_scale": "spot",
                "problem": None, "bundle": None, "reference": source_stamp(lr_table) if kind == "cci" else None,
                "mouse_database": source_stamp(mouse_db) if kind == "cci" and lr_table is None else None,
                "commot_reference": str(reference), "distance_threshold": 200,
                "regulator_mode": "auto",
            }
            bindings[substrate][kind] = register(kind, payload, (check,), directory)
    return tasks, bindings


def attach_results(tables, cases, assets, tasks, bindings, states):
    experiments = []
    for table in tables:
        for row in table["rows"]:
            if row["status"] != "planned":
                continue
            slot = tuple(row.pop("slot"))
            times, k, substrates = cases[slot]
            all_bindings = [bindings[key] for key in substrates]
            failures = []
            bundled = []
            for substrate, keys in zip(substrates, all_bindings):
                result = dict(assets[substrate])
                for kind, key in keys.items():
                    state = states[key]
                    if state["status"] in ("success", "reused"):
                        saved = check_completed(tasks[key].directory, key)
                        if saved:
                            result[kind] = dict(zip(NETWORK_FIELDS[kind], saved["paths"]))
                            continue
                    root_key = tasks[key].dependencies[0]
                    failure = states[root_key] if state["status"] == "blocked" else state
                    failures.append(f"{Path(result['h5ad']).parent.name} {kind}: "
                                    f"{failure.get('error', 'Missing verified network artifact.')}"
                                    + (f" ({failure['log']})" if failure.get("log") else ""))
                bundled.append(result)
            if failures:
                row.update(status="preparation_failed", reason=" | ".join(failures))
                continue
            dataset_id = f"{slot[0]}_{slot[2]}_{identity((slot, bundled, all_bindings))[:16]}"
            fitted = case_key(dataset_id, *times, k)
            row.update(status="scheduled", case=fitted)
            experiments.append(experiment(fitted, *bundled, slot[0]))
    return experiments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--maturity-root", type=Path)
    parser.add_argument("--commot-reference", type=Path)
    parser.add_argument("--lr-table", type=Path)
    parser.add_argument("--cpu-workers", type=positive_int, default=64)
    parser.add_argument("--organ")
    parser.add_argument("--pair")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--case", nargs=2, metavar=("SOURCE", "TARGET"))
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.input_root.resolve()
        maturity = args.maturity_root.resolve() if args.maturity_root else None
        out = outside_inputs(args.work_root, root, maturity)
        tables, cases, subsets, source_times = inventory(
            root, organ=args.organ, pair=args.pair, method=args.method, case=args.case, limit=args.limit
        )
        stats = Counter(row["status"] for table in tables for row in table["rows"])
        print(f"{len(tables)} tables, {len(subsets)} unique eligible subsets, {dict(sorted(stats.items()))}.",
              flush=True)
        if args.dry_run:
            return 0
        reference = (args.commot_reference or REPO / "reference" / "COMMOT").resolve()
        lr_table = args.lr_table.resolve() if args.lr_table else None
        with output_lock(out):
            assets = prepare_subsets(root, out, subsets, source_times, maturity)
            tasks, bindings = network_tasks(assets, out, reference, lr_table)
            scheduler_args = SimpleNamespace(stage="prepare", cpu_workers=args.cpu_workers, resume=True,
                                              gpu_memory_threshold=18.0)
            states = schedule(out, tasks, scheduler_args)
            experiments = attach_results(tables, cases, assets, tasks, bindings, states)
            publish_plan(out, root, "clusters", tables, experiments)
        return 0 if experiments else 1
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Prepare clusters: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
