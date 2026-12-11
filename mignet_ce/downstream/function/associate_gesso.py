"""Relate cluster-level GESSO scores to source and target contributions to global DeltaEI."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, spearmanr

from .ei_contributions import EIContributions, decompose_ei


@dataclass(frozen=True)
class Assignment:
    spot_ids: tuple[str, ...]
    clusters: np.ndarray


def read_assignment(path: Path) -> Assignment:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"spot_id", "hard_cluster"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected spot_id and hard_cluster")
        rows = list(reader)
    spot_ids = tuple(row["spot_id"] for row in rows)
    if not spot_ids or not all(spot and spot.strip() for spot in spot_ids) or len(set(spot_ids)) != len(spot_ids):
        raise ValueError(f"{path}: spot IDs must be nonempty and unique")
    try:
        labels = np.array([int(row["hard_cluster"]) for row in rows], dtype=np.int64)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{path}: hard cluster IDs must be integers") from error
    return Assignment(spot_ids, labels)


def read_scores(path: Path, spot_ids: tuple[str, ...]) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(header) < 2 or header[0]:
            raise ValueError(f"{path}: expected an empty first header followed by spot IDs")
        scored_ids = tuple(header[1:])
        if not all(spot.strip() for spot in scored_ids) or len(set(scored_ids)) != len(scored_ids):
            raise ValueError(f"{path}: scored spot IDs must be nonempty and unique")
        expected_ids = set(spot_ids)
        supplied_ids = set(scored_ids)
        if expected_ids != supplied_ids:
            raise ValueError(
                f"{path}: spot IDs disagree with assignments "
                f"({len(expected_ids - supplied_ids)} missing, {len(supplied_ids - expected_ids)} extra)"
            )
        features = {}
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header) or not row[0].strip() or row[0] in features:
                raise ValueError(f"{path}:{line_number}: invalid score row or duplicate gene set")
            try:
                values = np.asarray(row[1:], dtype=float)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: scores must be numeric") from error
            if not np.isfinite(values).all():
                raise ValueError(f"{path}:{line_number}: scores must be finite")
            features[row[0]] = values
    if not features:
        raise ValueError(f"{path}: no gene-set scores")
    return pd.DataFrame(features, index=scored_ids).loc[list(spot_ids)]


def verify_checkpoint(run_dir: Path, parts: EIContributions) -> None:
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8-sig"))
    for name, observed, tolerance in (
        ("EI_micro_fixed", parts.micro_ei, 2e-4),
        ("EI_macro_best_checkpoint", parts.macro_ei, 2e-4),
        ("delta_EI_best_checkpoint", parts.macro_ei - parts.micro_ei, 5e-4),
    ):
        try:
            expected = float(summary[name])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: missing or invalid {name}") from error
        if not np.isclose(observed, expected, rtol=0, atol=tolerance):
            raise ValueError(f"{path}: {name}={expected:.9g} disagrees with PIJ value {observed:.9g}")


def summarize_endpoint(
    parts: EIContributions,
    endpoint: str,
    assignment: Assignment,
    scores: pd.DataFrame,
    sample: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    axis = 1 if endpoint == "source" else 0
    delta = parts.delta.sum(axis=axis)
    k = len(delta)
    spot_counts = np.bincount(assignment.clusters, minlength=k)
    scores_by_cluster = scores.groupby(assignment.clusters, sort=False).mean().reindex(range(k))
    contributions = pd.DataFrame({
        "endpoint": endpoint,
        "sample": sample,
        "cluster": np.arange(k),
        "n_spots": spot_counts,
        "micro_ei_contribution_bits": parts.micro.sum(axis=axis),
        "macro_ei_contribution_bits": parts.macro.sum(axis=axis),
        "delta_ei_contribution_bits": delta,
    })
    contributions = pd.concat([contributions, scores_by_cluster.add_prefix("score_")], axis=1)

    present = spot_counts > 0
    observed = delta[present]
    rows = []
    for feature in scores_by_cluster:
        activity = scores_by_cluster[feature].to_numpy()[present]
        n = len(activity)
        rho = p_value = np.nan
        if n >= 3 and np.unique(activity).size > 1 and np.unique(observed).size > 1:
            rho, p_value = spearmanr(activity, observed, alternative="two-sided")
        rows.append({
            "endpoint": endpoint,
            "sample": sample,
            "gene_set": feature,
            "n_clusters": n,
            "rho": rho,
            "p_value": p_value,
        })
    tests = pd.DataFrame(rows)
    tests["q_value"] = np.nan
    testable = tests["p_value"].notna()
    if testable.any():
        tests.loc[testable, "q_value"] = false_discovery_control(tests.loc[testable, "p_value"].to_numpy())
    return contributions, tests


def analyze(run_dir: Path, source_scores: Path, target_scores: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    micro = np.load(run_dir / "PIJ_micro_train.npy", mmap_mode="r", allow_pickle=False)
    macro = np.load(run_dir / "PIJ_macro_train.npy", mmap_mode="r", allow_pickle=False)
    if micro.ndim != 2 or macro.ndim != 2:
        raise ValueError("Micro and macro PIJ must be matrices")

    endpoints = []
    for axis, (endpoint, suffix, scores_path) in enumerate((
        ("source", "t", source_scores),
        ("target", "tp", target_scores),
    )):
        assignment_path = run_dir / f"assignments_{suffix}.csv"
        assignment = read_assignment(assignment_path)
        soft = np.load(run_dir / f"S_{suffix}.npy", mmap_mode="r", allow_pickle=False)
        if soft.shape != (micro.shape[axis], macro.shape[axis]) or not np.isfinite(soft).all():
            raise ValueError(f"S_{suffix}.npy does not match the micro and macro PIJ dimensions")
        if not np.array_equal(assignment.clusters, soft.argmax(axis=1)):
            raise ValueError(f"{assignment_path}: hard clusters disagree with S_{suffix}.npy")
        scores = read_scores(scores_path, assignment.spot_ids)
        endpoints.append((endpoint, assignment, scores, scores_path.stem.removesuffix("_GESSO_scores")))

    parts = decompose_ei(micro, macro, endpoints[0][1].clusters, endpoints[1][1].clusters)
    verify_checkpoint(run_dir, parts)
    source, target = (summarize_endpoint(parts, *inputs) for inputs in endpoints)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gesso-association-", dir=output_dir.parent) as staging:
        destination = Path(staging) / "tables"
        destination.mkdir()
        source[0].to_csv(destination / "source_cluster_contributions.csv", index=False)
        target[0].to_csv(destination / "target_cluster_contributions.csv", index=False)
        pd.concat([source[1], target[1]], ignore_index=True).to_csv(
            destination / "association_tests.csv", index=False,
        )
        destination.rename(output_dir)
    print(
        f"Global DeltaEI {parts.macro_ei - parts.micro_ei:.9g} bits. "
        f"Wrote {len(source[0])} source and {len(target[0])} target cluster rows to {output_dir}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Full Optimal global train artifact directory")
    parser.add_argument("--scores-t", required=True, type=Path, help="Source sample GESSO score CSV")
    parser.add_argument("--scores-tp", required=True, type=Path, help="Target sample GESSO score CSV")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the three result CSVs")
    args = parser.parse_args()
    try:
        analyze(args.run_dir, args.scores_t, args.scores_tp, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
