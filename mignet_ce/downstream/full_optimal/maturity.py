"""Use the old developmental feature calculator and its CSV training boundary."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

from .contracts import matrix_source, validate_h5ad, verify_stamps, write_json


def _path(stamp):
    return Path(stamp["path"]) if stamp else None


def _read_stage(builder, path, stage, organ, declared):
    if declared is None:
        return builder._read_stage_data(organ, stage, path)
    adata = builder.ad.read_h5ad(path)
    _, counts = matrix_source(adata, declared)
    return builder._StageData(
        organ, stage, path, adata.obs_names.astype(str).tolist(),
        adata.var_names.astype(str).tolist(), counts if counts is not None else adata.X,
        adata.obs.copy(),
    )


def _stage_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _domain_inputs(sample, scale, organ):
    from mignet_ce.io.loaders import LayerDataResolver

    h5ad = _path(sample["h5ad"])
    root = next((parent.parent for parent in h5ad.parents if parent.name == scale), None)
    fallback = LayerDataResolver(root).paths(scale, organ, sample["time"]) if root else None
    mapping = _path(sample["spot_domain_map"]) or h5ad.with_name(f"{h5ad.stem}_spot_domain_map.csv")
    if not mapping.is_file() and sample["spot_domain_map"] is None and fallback:
        mapping = fallback.spot_domain_map
    spot = _path(sample["spot_h5ad"])
    if spot is None and root is not None:
        spot = LayerDataResolver(root).paths("spot", organ, sample["time"]).h5ad
    if spot is None or not spot.is_file() or mapping is None or not mapping.is_file():
        raise ValueError(f"{h5ad}: supply spot_h5ad and spot_domain_map or an aligned maturity CSV.")
    return h5ad, spot, mapping


def build_maturity(payload, directory):
    from mignet_ce.io import developmental_feature_builder as builder
    from mignet_ce.io.organ_paths import sample_stem
    from mignet_ce.downstream.formal_protocol import maturity_columns
    from wyt_deltaei_coarse_grain.development import load_maturity_csv

    samples = payload["samples"]
    for sample in samples:
        verify_stamps(sample[name] for name in ("h5ad", "maturity", "spot_h5ad", "spot_domain_map"))
    if payload["mixed_external"]:
        raise ValueError("Provide historical maturity CSVs for all trained time points or use automatic maturity.")
    times = [sample["time"] for sample in samples]
    if payload["external"]:
        paths = [_path(sample["maturity"]) for sample in samples]
        columns = maturity_columns(paths)
        for sample, path in zip(samples, paths):
            unit_ids = validate_h5ad(_path(sample["h5ad"]), sample["counts_source"])["units"]
            load_maturity_csv(path, unit_ids, id_column=columns["maturity_id_column"],
                              maturity_column=columns["maturity_column"])
        result = {"tables": dict(zip(times, map(str, paths))), "source": "external"}
        write_json(directory / "maturity.json", result)
        return result, ["maturity.json"]

    organ, scale = payload["organ"], payload["input_scale"]
    staged = directory / "domain_inputs"
    stages = []
    if scale == "spot":
        stages = [_read_stage(builder, _path(sample["h5ad"]), sample["time"], organ, sample["counts_source"])
                  for sample in samples]
    else:
        # The legacy aggregation reader expects the Data Factory layout. Only
        # inputs in this run's staging directory use that layout.
        for sample in samples:
            h5ad, spot, mapping = _domain_inputs(sample, scale, organ)
            time = sample["time"]
            stem = sample_stem(scale, organ, time)
            _stage_file(h5ad, staged / scale / organ / (stem + ".h5ad"))
            _stage_file(mapping, staged / scale / organ / (stem + "_spot_domain_map.csv"))
            validate_h5ad(spot)
            stages.append(_read_stage(builder, spot, time, organ, None))
    cfg = builder.DevelopmentalFeatureBuildConfig(
        data_root=staged, output_root=directory, organs=(organ,), time_points=tuple(times), layers=(scale,),
        seed=payload.get("feature_seed", 42),
    )
    tables, meta = builder.build_factory_proxy_features(stages, cfg)
    table_paths = {}
    for time in times:
        table = tables[time]
        if scale != "spot":
            table, _ = builder.aggregate_spot_features_to_domain_table(
                spot_table=table, data_root=staged, layer=scale, organ=organ, stage=time
            )
        builder.validate_output_table(table, cfg.velocity_components)
        name = f"{organ}_{time}_features.csv"
        table.to_csv(directory / name, index=False)
        table_paths[time] = name
    result = {"tables": table_paths, "source": "factory_proxy", "time_points": times,
              "velocity_components": cfg.velocity_components, "seed": cfg.seed, **meta}
    write_json(directory / "maturity.json", result)
    return result, ["maturity.json", *table_paths.values()]
