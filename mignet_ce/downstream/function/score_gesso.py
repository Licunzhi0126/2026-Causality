#!/usr/bin/env python3
"""Score spatial H5AD samples with GESSO and write gene-set-by-spot CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


K = 6
BETA = 0.33


def read_gmt(path: Path) -> dict[str, list[str]]:
    gene_sets = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            name = fields[0].strip()
            genes = list(dict.fromkeys(gene.strip() for gene in fields[2:] if gene.strip()))
            if not name or not genes:
                raise ValueError(f"{path}:{line_number}: expected a set name, description and genes")
            if name in gene_sets:
                raise ValueError(f"{path}:{line_number}: duplicate gene set {name!r}")
            gene_sets[name] = genes
    if not gene_sets:
        raise ValueError(f"No gene sets in {path}")
    return gene_sets


def discover_samples(input_path: Path) -> list[tuple[Path, Path]]:
    """Return each H5AD with the group path to retain under the output root."""
    if input_path.is_file() and input_path.suffix.lower() == ".h5ad":
        return [(input_path, Path())]
    if not input_path.is_dir():
        raise ValueError(f"Expected an H5AD file or directory: {input_path}")
    samples = []
    for path in sorted(input_path.rglob("*")):
        relative = path.relative_to(input_path)
        if path.suffix.lower() != ".h5ad" or any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file():
            samples.append((path, relative.parent))
    if not samples:
        raise ValueError(f"No H5AD files found under {input_path}")
    return samples


def score_h5ad(path: Path, gene_sets: dict[str, list[str]], counts_source: str, n_jobs: int):
    import anndata as ad
    from gesso import GESSO
    import numpy as np
    from scipy.sparse import issparse

    adata = ad.read_h5ad(path)
    for label, ids in (("Spot", adata.obs_names), ("Gene", adata.var_names)):
        if not len(ids) or ids.hasnans or not ids.is_unique or any(not x.strip() for x in ids):
            raise ValueError(f"{label} IDs must be nonempty and unique")

    layer = counts_source
    if layer == "auto":
        layer = next((name for name in ("count", "counts") if name in adata.layers), None)
        if layer is None:
            raise ValueError('Missing layers["count"] and layers["counts"]. Use --counts-source X for raw X.')
    if layer == "X":
        counts = adata.X
    else:
        if layer not in adata.layers:
            raise ValueError(f"Missing counts layer {layer!r}")
        counts = adata.layers[layer]
    if counts is None:
        raise ValueError(f"Missing counts matrix {layer!r}")
    values = counts.data if issparse(counts) else counts
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{layer!r} must contain finite, nonnegative raw counts")
    if values.dtype.kind == "f" and (values != np.floor(values)).any():
        raise ValueError(f"{layer!r} contains fractional values; select raw counts")

    if "spatial" not in adata.obsm:
        raise ValueError('Missing obsm["spatial"]')
    coordinates = np.asarray(adata.obsm["spatial"])
    if coordinates.shape != (adata.n_obs, 2) or not np.isfinite(coordinates).all():
        raise ValueError('obsm["spatial"] must have two finite coordinates per spot')
    if adata.n_obs <= K:
        raise ValueError(f"GESSO with k={K} requires more than {K} spots")

    available_genes = set(adata.var_names)
    matched_sets = {}
    for name, genes in gene_sets.items():
        matched = [gene for gene in genes if gene in available_genes]
        if matched:
            matched_sets[name] = matched
        else:
            print(f"{path.name}: skipping {name!r} (zero matched genes)", file=sys.stderr, flush=True)
    if not matched_sets:
        raise ValueError("No GMT genes matched H5AD var_names")
    print(
        f"{path.name}: {adata.n_obs} spots, counts={layer}, "
        f"{len(matched_sets)}/{len(gene_sets)} matched gene sets",
        flush=True,
    )

    model = GESSO.from_anndata(
        adata, layer=None if layer == "X" else layer, spatial_key="spatial",
        k=K, normalize_counts_method="normalize-log1p",
    )
    report = model.compute_gas(
        genesets_dict=matched_sets, beta=BETA, compute_method="cpu",
        n_jobs=n_jobs, store_gene_contributions=False,
    )
    scores = report.gas_df()
    if not scores.index.is_unique or set(scores.index) != set(adata.obs_names):
        raise ValueError("GESSO score spot IDs differ from the H5AD spot IDs")
    if not scores.columns.is_unique or set(scores.columns) != set(matched_sets):
        raise ValueError("GESSO score gene-set names differ from the matched GMT gene sets")
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("GESSO returned nonfinite scores")
    return scores.loc[adata.obs_names, list(matched_sets)].T


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One H5AD or a directory of H5AD files")
    parser.add_argument("--gene-sets-gmt", required=True, type=Path, help="GMT with IDs matching var_names")
    parser.add_argument("--output-root", required=True, type=Path, help="Destination for per-sample CSVs")
    parser.add_argument(
        "--counts-source", default="auto", choices=("auto", "count", "counts", "X"),
        help="Raw counts location (auto checks the count and counts layers)",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="GESSO CPU workers (default: 1)")
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")
    try:
        samples = discover_samples(args.input)
        gene_sets = read_gmt(args.gene_sets_gmt)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    failures = 0
    for path, group in samples:
        destination = args.output_root / group / path.stem / f"{path.stem}_GESSO_scores.csv"
        try:
            if destination.exists():
                raise FileExistsError(f"Output already exists: {destination}. Choose another output root.")
            scores = score_h5ad(path, gene_sets, args.counts_source, args.n_jobs)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".gesso-", dir=destination.parent) as staging:
                staged_csv = Path(staging) / destination.name
                scores.to_csv(staged_csv, index_label="", quoting=csv.QUOTE_NONNUMERIC, encoding="utf-8")
                if destination.exists():
                    raise FileExistsError(f"Output already exists: {destination}")
                staged_csv.replace(destination)
            print(f"Wrote {destination} ({scores.shape[0]} gene sets x {scores.shape[1]} spots)", flush=True)
        except ImportError as error:
            print(f"{error}. Install gesso-py[anndata]==0.2.0 in Python 3.12 or newer.", file=sys.stderr)
            return 1
        except Exception as error:
            print(f"{path}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
