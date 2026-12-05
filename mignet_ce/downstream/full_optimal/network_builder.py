"""Run the original network generators inside isolated workers."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

from .contracts import matrix_source, validate_cci, validate_grn, verify_stamps, write_json
from .task_planner import REPO


def _import_factory():
    lib = REPO / "data_factory" / "lib"
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))


def _commot_chunk_init(path, cfg):
    import CCI_IO_COMMOT as original

    original._PARALLEL_CFG = cfg
    original._PARALLEL_CT = original.load_commot(cfg.commot_reference_dir)
    _, original._PARALLEL_WORK, _ = original.prepare_commot_work(path, cfg, original._PARALLEL_CT)


def _portable_commot_chunks(original, path, cfg, ct, workers, chunk_size):
    """Reuse the existing LR chunk worker and exporter with explicit initialization."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    name, work, lr = original.prepare_commot_work(path, cfg, ct)
    if len(lr) <= 1:
        original.run_spatial_communication(work, cfg, ct, lr, pathway_sum=cfg.pathway_sum)
        original.export_commot_outputs(work, sample_name=name, cfg=cfg)
        return
    lr_dir = cfg.output_dir / f"{name}_COMMOT_by_LR"
    lr_dir.mkdir(parents=True)
    tasks = [(i, block.loc[:, ["ligand", "receptor", "pathway"]].astype(str).values.tolist(),
              str(lr_dir), name) for i, block in enumerate(original._split_ligrec(lr, chunk_size))]
    original.LOGGER.info("COMMOT %s: %d LR chunks, up to %d workers", name, len(tasks), workers)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_commot_chunk_init, initargs=(path, cfg)) as pool:
            records = [record for block in pool.map(original._parallel_lr_chunk_worker, tasks)
                       for record in block]
    else:
        original._PARALLEL_WORK = work
        original._PARALLEL_CFG = cfg
        original._PARALLEL_CT = ct
        records = [record for task in tasks for record in original._parallel_lr_chunk_worker(task)]
    original.export_commot_outputs_from_lr_files(
        work=work, sample_name=name, cfg=cfg, df_ligrec=lr, lr_records=records
    )


def generate_cci(payload, path, destination, tokens):
    _import_factory()
    import CCI_IO_COMMOT as original
    from commot_layer_runner import build_config, DEFAULT_LR_CHUNK_SIZE

    reference = payload["reference"]
    species = payload["species"]
    if reference is None and species != "mouse":
        raise FileNotFoundError(f"Generating CCI for {species} requires a species-specific LR table.")
    reference_dir = Path(payload["commot_reference"])
    lr_table = Path(reference["path"]) if reference else None
    cfg = build_config(
        original.CommotRunConfig, path.parent, destination,
        "spot" if payload["input_scale"] == "spot" else "domain",
        reference_dir, payload["distance_threshold"], species=species, lr_table=lr_table,
    )
    original.configure_logging()
    original.ensure_environment()
    ct = original.load_commot(reference_dir)
    # Keep the same per-LR computation on Windows and at low CPU budgets.
    # The original parallel entry inherits initialized data using fork.
    workers = max(1, tokens - 1)
    if sys.platform == "win32" or workers == 1:
        _portable_commot_chunks(original, path, cfg, ct, workers, DEFAULT_LR_CHUNK_SIZE)
    else:
        original.process_sample_parallel_lr(path, cfg, ct, inner_workers=workers,
                                            lr_chunk_size=DEFAULT_LR_CHUNK_SIZE)
    return (destination / f"{path.stem}_CCI_total.npz", destination / f"{path.stem}_index.tsv")


def generate_grn(payload, path, directory, schema, tokens):
    _import_factory()
    import GRN_global as original
    from grn_layer_runner import configure_grn_runtime, run_one

    reference = payload["reference"]
    tf_list = Path(reference["path"]) if reference else None
    mode = payload["regulator_mode"]
    if mode == "all_genes":
        tf_list = None
    if mode == "tf_only" and tf_list is None:
        raise FileNotFoundError("GRN tf_only requires a species-specific TF table.")
    strict = tf_list is not None and (mode == "tf_only" or payload["species"] != "mouse")
    configure_grn_runtime(original, threads=max(1, tokens - 1), tf_list=tf_list, strict_tf=strict)
    original.TF_CANDIDATE_FILES = [tf_list] if tf_list else []
    original.TF_SYMBOL_CACHE = None
    source = schema["counts_source"]
    if source == "processed":
        raise ValueError("Generating GRN with processed expression requires confirmed raw counts.")
    if payload["counts_source"] is not None:
        import anndata

        adata = anndata.read_h5ad(path)
        _, counts = matrix_source(adata, source)
        adata.layers["count"] = counts
        view = directory / "counts_input"
        view.mkdir()
        path = view / path.name
        adata.write_h5ad(path)
    row = run_one(path, directory, original, all_genes_as_regulators=tf_list is None)
    root = Path(row["output_dir"])
    files = tuple(root / name for name in ("grn_edges.csv", "grn_vim.npy", "grn_summary.tsv"))
    count = row["regulators_used"]
    effective = "tf_only" if strict or (tf_list and count < row["total_genes"]) else "all_genes"
    return files, {"counts_source": source, "regulator_mode": effective, "regulators_used": count}


def build_network(kind, payload, schema, directory, tokens):
    from scipy import sparse

    if payload["problem"]:
        raise ValueError(payload["problem"])
    verify_stamps([payload["h5ad"], *(payload["bundle"] or []), payload["reference"],
                   payload["mouse_database"]])
    path = Path(payload["h5ad"]["path"])
    details = {}
    if payload["bundle"]:
        bundle = tuple(Path(stamp["path"]) for stamp in payload["bundle"])
    else:
        if payload["reference"] and payload["reference"]["sha256"] is None:
            raise FileNotFoundError(payload["reference"]["path"])
        if kind == "cci":
            bundle = generate_cci(payload, path, directory, tokens)
        else:
            bundle, details = generate_grn(payload, path, directory, schema, tokens)
    if kind == "cci":
        matrix, ids = validate_cci(bundle, schema["units"])
        if ids != schema["units"]:
            order = {unit: i for i, unit in enumerate(ids)}
            positions = [order[unit] for unit in schema["units"]]
            aligned = directory / "aligned_cci.npz"
            index = directory / "aligned_index.tsv"
            sparse.save_npz(aligned, matrix[positions][:, positions])
            with index.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t")
                writer.writerow(["spot_id" if payload["input_scale"] == "spot" else "domain_id"])
                writer.writerows((unit,) for unit in schema["units"])
            bundle = aligned, index
            details["reordered_units"] = True
    else:
        validate_grn(bundle, schema["genes"])
    local = [str(path.relative_to(directory)) for path in bundle if path.is_relative_to(directory)]
    result = {"paths": [str(path) for path in bundle],
              "origin": "external" if payload["bundle"] else "generated", **details}
    write_json(directory / "network.json", result)
    return result, ["network.json", *local]
