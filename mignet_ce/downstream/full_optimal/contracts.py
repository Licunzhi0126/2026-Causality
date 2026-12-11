"""Validate external inputs and identify reproducible task artifacts."""

from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile
import os


CCI_NAMES = ("matrix", "index")
GRN_NAMES = ("edges", "vim", "summary")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w",
                                    suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, default=str, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def identity(value):
    data = json.dumps(value, default=str, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def prepared_fingerprints(prepared):
    import numpy as np

    def array_hash(value):
        if value is None:
            return None
        array = np.ascontiguousarray(value)
        digest = hashlib.sha256(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
        return digest.hexdigest()

    names = (
        "encoder_features_t", "encoder_features_tp", "micro_features_t", "micro_features_tp",
        "micro_pij", "maturity_t", "maturity_tp", "maturity_confidence_t", "maturity_confidence_tp",
        "coords_t", "coords_tp",
    )
    fingerprints = {name: array_hash(getattr(prepared, name)) for name in names}
    for side in ("t", "tp"):
        fingerprints[f"unit_ids_{side}"] = identity(list(getattr(prepared, f"unit_ids_{side}")))
        network = getattr(prepared, f"network_{side}").tocsr()
        fingerprints[f"network_{side}"] = identity([
            network.shape, *(array_hash(part) for part in (network.data, network.indices, network.indptr)),
        ])
    return fingerprints


@lru_cache(maxsize=2048)
def _hash_file(path, size, modified, created):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_hash(path):
    path = Path(path).resolve()
    info = path.stat()
    return _hash_file(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def source_stamp(path):
    if path is None:
        return None
    path = Path(path)
    return {"path": str(path), "sha256": file_hash(path) if path.is_file() else None}


def verify_stamps(stamps):
    for stamp in stamps:
        if stamp is not None and source_stamp(stamp["path"]) != stamp:
            raise ValueError(f"Input changed after planning: {stamp['path']}")


def existing_bundle(name, candidates):
    if len(candidates) > 1:
        paths = ", ".join(str(bundle[0]) for bundle in candidates)
        raise ValueError(f"Multiple {name} bundles found: {paths}. Specify the intended paths.")
    if not candidates:
        return None
    bundle = candidates[0]
    missing = [str(path) for path in bundle if not path.is_file()]
    if missing:
        raise ValueError(f"Incomplete {name} bundle, missing: {', '.join(missing)}")
    return bundle


def _finite(matrix, *, name, count=False):
    import numpy as np
    from scipy.sparse import issparse

    values = matrix.data if issparse(matrix) else np.asarray(matrix)
    if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite numeric values.")
    if count and (np.any(values < 0) or
                  (values.dtype.kind == "f" and np.any(values != np.floor(values)))):
        raise ValueError(f"{name} must contain nonnegative integer counts.")


def matrix_source(adata, declared):
    if declared == "processed":
        return declared, None
    source = declared or next((name for name in ("count", "counts") if name in adata.layers), None)
    if source is None:
        raise ValueError('Provide layers["count"] or layers["counts"], or declare counts_source.')
    if source == "X":
        return source, adata.X
    if source == "raw.X":
        if adata.raw is None:
            raise ValueError("Declared raw.X is missing.")
        raw_genes = adata.raw.var_names
        if not raw_genes.is_unique:
            raise ValueError("raw.X gene IDs must be unique.")
        positions = raw_genes.get_indexer(adata.var_names)
        if len(raw_genes) != adata.n_vars or (positions < 0).any():
            raise ValueError("Declared raw.X must have the same gene IDs as X.")
        matrix = adata.raw.X
        return source, matrix[:, positions] if not raw_genes.equals(adata.var_names) else matrix
    if source not in adata.layers:
        raise ValueError(f"Declared counts layer {source!r} is missing.")
    return source, adata.layers[source]


def validate_h5ad(path, declared=None):
    import anndata
    import numpy as np

    adata = anndata.read_h5ad(path)
    if min(adata.shape) == 0 or not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError(f"{path}: expected a nonempty matrix and unique unit/gene IDs.")
    if any(not str(name).strip() for name in (*adata.obs_names, *adata.var_names)):
        raise ValueError(f"{path}: empty unit or gene ID.")
    _finite(adata.X, name=f"{path} X")
    spatial = np.asarray(adata.obsm.get("spatial"))
    if spatial.shape != (adata.n_obs, 2) or spatial.dtype.kind not in "iuf" or not np.isfinite(spatial).all():
        raise ValueError(f"{path}: spatial coordinates must be finite with shape (n_obs, 2).")
    source, counts = matrix_source(adata, declared)
    if counts is not None:
        if counts.shape != adata.shape:
            raise ValueError(f"{path}: counts shape differs from X.")
        _finite(counts, name=f"{path} {source}", count=True)
    return {"units": adata.obs_names.astype(str).tolist(),
            "genes": adata.var_names.astype(str).tolist(), "counts_source": source}


def validate_cci(bundle, units):
    import numpy as np
    from scipy import sparse

    matrix_path, index_path = map(Path, bundle)
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader, [])
        if not header or header[0] not in {"spot_id", "domain_id", "unit_id"}:
            raise ValueError(f"Invalid CCI index header: {index_path}")
        rows = [row[0] for row in reader if row]
    if len(rows) != len(set(rows)) or set(rows) != set(units):
        raise ValueError(f"CCI index must match H5AD unit IDs exactly: {index_path}")
    matrix = sparse.load_npz(matrix_path).tocsr()
    if matrix.shape != (len(rows), len(rows)) or not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError(f"Invalid CCI matrix shape or weights: {matrix_path}")
    return matrix, rows


def validate_grn(bundle, genes):
    import numpy as np
    import pandas as pd

    edges_path, vim_path, summary_path = map(Path, bundle)
    edges = pd.read_csv(edges_path, dtype={"regulator": str, "target": str}, keep_default_na=False)
    if not {"regulator", "target", "weight"} <= set(edges):
        raise ValueError(f"Invalid GRN edges columns: {edges_path}")
    weight = pd.to_numeric(edges["weight"], errors="coerce").to_numpy()
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(f"Invalid GRN weights: {edges_path}")
    absent = (set(edges["regulator"]) | set(edges["target"])) - set(genes)
    if absent:
        raise ValueError(f"GRN gene IDs absent from H5AD: {sorted(absent)[:5]}")
    vim = np.load(vim_path, allow_pickle=False, mmap_mode="r")
    summary = pd.read_csv(summary_path, sep="\t")
    required = {"total_genes", "regulators_used", "edges_reported"}
    if len(summary) != 1 or not required <= set(summary):
        raise ValueError(f"Invalid GRN summary: {summary_path}")
    total, regulators, reported = (summary.at[0, name] for name in
                                   ("total_genes", "regulators_used", "edges_reported"))
    if not (0 < regulators <= total <= len(genes) and reported == len(edges)
            and vim.shape == (total, total)):
        raise ValueError(f"GRN summary disagrees with the matrix or edge table: {summary_path}")
    if vim.dtype.kind not in "iuf" or not np.isfinite(vim).all() or (vim < 0).any():
        raise ValueError(f"Invalid GRN importance matrix: {vim_path}")


MARKER = "completion.json"


def check_completed(directory, task_id):
    directory = Path(directory)
    try:
        data = read_json(directory / MARKER)
        if data["task_id"] != task_id or not data["files"] or not isinstance(data["results"], dict):
            return None
        for name, digest in data["files"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or file_hash(directory / path) != digest:
                return None
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return None
    return data["results"]


def seal(directory, task_id, results, files):
    directory = Path(directory)
    hashes = {str(Path(name)): file_hash(directory / name) for name in sorted(set(files))}
    write_json(directory / MARKER, {"task_id": task_id, "files": hashes, "results": results})
