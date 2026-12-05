"""Measure the selected natural scales using the Formal Core protocol."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from mignet_ce.downstream.formal_core_analysis import natural_analysis as formal
from mignet_ce.downstream.full_optimal.contracts import file_hash, read_json, write_json
from mignet_ce.io.experiment_spec import ExperimentSpec, load_experiment
from mignet_ce.io.h5ad_h5py import read_h5ad_axis_names, read_h5ad_spatial
from mignet_ce.io.organ_paths import resolve_organ_paths


SCALE_LABELS = ("Spot", "Level 1", "Level 2")
PROTOCOL = "full_optimal_study_formal_natural_v1"


@dataclass(frozen=True)
class Dataset:
    spec: ExperimentSpec
    title: str
    root: Path
    cci_root: Path
    grn_root: Path
    reference_root: Path
    mouse_raw: Path | None
    level_k: tuple[int, int]
    prototype_k: tuple[int, int, int]

    @property
    def id(self):
        return self.spec.dataset_id

    @property
    def scales(self):
        return ("spot", *(f"seurat_k{k}" for k in self.level_k))

    def paths(self, scale, time):
        return resolve_organ_paths(self.root, scale, self.spec.organs[0], time,
                                   cci_root=self.cci_root, grn_root=self.grn_root)

    def natural_config(self, output):
        return formal.NaturalAnalysisConfig(
            data_root=self.root, output_root=output / "natural" / self.id,
            grn_root=self.grn_root, cci_root=self.cci_root, organ=self.spec.organs[0],
            pairs=self.spec.pairs, layers=self.scales, experiment=self.spec,
        )


def load_dataset(row, config, data_base, default_k):
    original = load_experiment(config.parent / row["profile"])
    organ = row["organ"]
    pairs = tuple(tuple(pair) for pair in row["pairs"])
    if (len(pairs) != 2 or any(len(pair) != 2 for pair in pairs)
            or pairs[0][1] != pairs[1][0] or not set(pairs) <= set(original.pairs)):
        raise ValueError(f"{row['id']}: choose two successive pairs from the profile")
    times = (pairs[0][0], pairs[0][1], pairs[1][1])
    level_k = tuple(row["level_k"])
    prototype_k = tuple(row.get("prototype_k", default_k))
    if (len(level_k) != 2 or len(prototype_k) != 3
            or any(type(k) is not int or k < 2 for k in (*level_k, *prototype_k))
            or level_k[0] <= level_k[1]
            or any(k >= n for k, n in zip(prototype_k[1:], level_k))):
        raise ValueError(f"{row['id']}: invalid natural or training K")
    root = (data_base / row["factory"]).resolve()
    spec = replace(original, dataset_id=row["id"], organs=(organ,), time_points=times, pairs=pairs,
                   organ_labels={organ: original.organ_labels[organ]},
                   stage_labels={time: original.stage_labels[time] for time in times},
                   raw_files={time: original.raw_files[time] for time in times} if original.raw_files else {})
    spec.validate()
    return Dataset(spec, row["title"], root, root / row.get("cci", "cci"), root / row.get("grn", "grn"),
                   root / row.get("references", "references"),
                   data_base / row["mouse_raw"] if "mouse_raw" in row else None, level_k, prototype_k)


def _inputs(cfg):
    return {name: {"path": str(path), "sha256": file_hash(path)}
            for name, path in formal.source_files(cfg).items()}


def _measurement_code():
    return file_hash(Path(formal.__file__))


def _validate_results(ei, metrics, cfg):
    pairs = cfg.experiment.pair_labels
    spot, fine, coarse = cfg.layers
    hierarchies = (f"{spot}->{fine}", f"{spot}->{coarse}", f"{fine}->{coarse}")
    for frame, field, labels in ((ei, "layer", cfg.layers), (metrics, "hierarchy", hierarchies)):
        if (len(frame) != len(pairs) * len(labels)
                or set(zip(frame.time_pair, frame[field])) != {(p, name) for p in pairs for name in labels}):
            raise ValueError(f"{cfg.experiment.dataset_id}: incomplete or duplicate natural results")
    baseline = ei.set_index(["time_pair", "layer"]).EI_bits
    if not np.isfinite(baseline).all():
        raise ValueError("Non-finite natural layer EI")
    for row in metrics.itertuples(index=False):
        lower, upper = row.hierarchy.split("->")
        expected = baseline[row.time_pair, upper] - baseline[row.time_pair, lower]
        mapping = "spot_domain_one_hot" if lower == "spot" else "spot_overlap_soft_contingency"
        if (not np.isclose(row.delta_EI_direct_bits, expected, rtol=0, atol=1e-10)
                or not -1e-8 <= row.closure_JS_direct_bits <= 1 + 1e-8
                or row.mapping_method != mapping or not 0 <= row.information_identity_error <= 1e-5
                or (np.isfinite(row.CQ) and not -1e-8 <= row.CQ <= 1 + 1e-8)
                or (not np.isfinite(row.CQ) and not (pd.isna(row.CQ) and row.signal_status == "low-signal"))):
            raise ValueError(f"Invalid natural measurement: {row.time_pair}/{row.hierarchy}")


def read_natural(dataset, output):
    cfg = dataset.natural_config(output)
    root = cfg.output_root
    manifest = read_json(root / "manifest.json")
    if (manifest["protocol"] != PROTOCOL or manifest["configuration"] != cfg.scientific_config()
            or manifest["inputs"] != _inputs(cfg)):
        raise ValueError(f"Natural results for {dataset.id} were created for different inputs or settings: {root}")
    files = (formal.EI_FILE, formal.CQ_FILE)
    if any(manifest["outputs"][name] != file_hash(root / name) for name in files):
        raise ValueError(f"Damaged natural result: {root}")
    ei, metrics = (pd.read_csv(root / name) for name in files)
    _validate_results(ei, metrics, cfg)
    return metrics


def run_natural(dataset, output):
    cfg = dataset.natural_config(output)
    root = cfg.output_root
    if (root / "manifest.json").is_file():
        read_natural(dataset, output)
        if read_json(root / "manifest.json")["measurement_code"] != _measurement_code():
            raise ValueError(f"Formal Core measurement code changed for {dataset.id}; use a new output root")
        print(f"{dataset.id}: verified natural results at {root}", flush=True)
        return
    report = formal.inspect_source_inputs(cfg, check_candidate_sizes=True)
    if not report["ready"]:
        raise ValueError(f"{dataset.id}: {report['missing_inputs'] + report['issues']}")
    inputs = _inputs(cfg)
    ei, metrics = formal._measure(cfg)
    _validate_results(ei, metrics, cfg)
    if inputs != _inputs(cfg):
        raise ValueError(f"{dataset.id}: natural inputs changed during calculation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".natural-", dir=root.parent) as folder:
        staging = Path(folder) / "results"
        staging.mkdir()
        frames = {formal.EI_FILE: ei, formal.CQ_FILE: metrics}
        for name, frame in frames.items():
            frame.to_csv(staging / name, index=False)
        write_json(staging / "manifest.json", {
            "protocol": PROTOCOL, "configuration": cfg.scientific_config(), "inputs": inputs,
            "measurement_code": _measurement_code(),
            "outputs": {name: file_hash(staging / name) for name in frames},
        })
        staging.rename(root)
    print(f"{dataset.id}: natural results saved at {root}", flush=True)


@dataclass(frozen=True)
class StageMap:
    coordinates: pd.DataFrame
    units: dict[str, pd.Index]
    memberships: dict[str, pd.Series]


def load_stage(dataset, time):
    spot = dataset.paths("spot", time)["h5ad"]
    ids = pd.Index(read_h5ad_axis_names(spot)[0], dtype=str, name="spot_id")
    xy = read_h5ad_spatial(spot)
    if (ids.empty or ids.has_duplicates or (ids.str.strip() == "").any()
            or xy is None or xy.shape != (len(ids), 2) or not np.isfinite(xy).all()):
        raise ValueError(f"Invalid Spot IDs or spatial coordinates: {spot}")
    units = {"spot": ids}
    memberships = {"spot": ids.to_series()}
    for scale, k in zip(dataset.scales[1:], dataset.level_k):
        files = dataset.paths(scale, time)
        domain_ids = pd.Index(read_h5ad_axis_names(files["h5ad"])[0], dtype=str)
        mapping = pd.read_csv(files["map"], usecols=["spot_id", "domain_id"], dtype=str).set_index("spot_id")
        labels = mapping.domain_id
        if (len(domain_ids) != k or domain_ids.has_duplicates or labels.index.has_duplicates
                or labels.index.hasnans or labels.isna().any() or set(labels.index) != set(ids)
                or set(labels) != set(domain_ids)):
            raise ValueError(f"Invalid Spot-to-domain membership: {files['map']}")
        units[scale], memberships[scale] = domain_ids, labels.reindex(ids)
    return StageMap(pd.DataFrame(xy, index=ids, columns=("x", "y")), units, memberships)
