"""Traceable table assembly from measured EI/CQ and saved trained coarse-grain outputs.

Never label an incomplete or proxy-input smoke run as a complete PNAS result.
"""
from __future__ import annotations
from pathlib import Path
import json
import math
import re
import pandas as pd
import numpy as np
from .methods import METHODS, LEGACY_METHODS, ORGANS
from mignet_ce.io.experiment_spec import validate_scopes
from mignet_ce.coarse_frontends.method_specs import (
    RETIRED_COARSE_METHODS, FORMAL_TWO_STAGE_PROTOCOL, validate_formal_protocol,
)
from mignet_ce.coarse_frontends.method_specs import (
    FORMAL_LOCAL_GRAPH_MODE, GRAPH_CONFIG_FIELDS, graph_configuration,
    saved_graph_configuration, validate_graph_configuration,
)

LEVELS = (("Spot -> K150", "spot", "seurat_k150"),
          ("K150 -> K40", "seurat_k150", "seurat_k40"),
          ("Spot -> K40", "spot", "seurat_k40"),
          ("K40 -> K10", "seurat_k40", "seurat_k10"),
          ("K150 -> K10", "seurat_k150", "seurat_k10"),
          ("Spot -> K10", "spot", "seurat_k10"))
SCALES = ("spot", "seurat_k150", "seurat_k40")
PAIRS = ("11.5->12.5", "12.5->13.5", "11.5->13.5")
TRAINED_DELTA_KEY = "trained_delta_EI"
OPTIMAL_TABLES = {
    "table_optimal_deltaei_cq": ("trained_delta_EI", "CQ_raw"),
    "table_optimal_js_hardk_keffhard": (
        "closure_JS_direct_bits", "HardK_minus_KeffHard_t", "HardK_minus_KeffHard_tp"),
}
NATURAL_TABLE = "table_natural_js_cq_deltaei"
LEGACY_NATURAL_HIERARCHIES = ("spot->seurat_k150", "seurat_k150->seurat_k40",
                              "spot->seurat_k40", "spot->seurat_k10")
NATURAL_HIERARCHIES = LEGACY_NATURAL_HIERARCHIES[:3]
NATURAL_METRICS = ("closure_JS_direct_bits", "CQ", "delta_EI_direct_bits")


def natural_hierarchies(layers=None):
    if layers is None:
        return NATURAL_HIERARCHIES
    spot, fine, coarse = layers
    return (f"{spot}->{fine}", f"{fine}->{coarse}", f"{spot}->{coarse}")


def natural_scale_label(layer):
    if layer == "spot":
        return "Spot"
    from mignet_ce.io.organ_paths import seurat_k
    return f"K{seurat_k(layer)}"


def build_natural_report_grid(frame: pd.DataFrame, *, organs=ORGANS, experiment=None, layers=None) -> pd.DataFrame:
    """One organ/hierarchy row; numeric JS, CQ and Delta EI for each time pair."""
    from .natural_analysis import requested_organs
    organs = requested_organs(organs, experiment=experiment)
    required = {"organ", "hierarchy", "time_pair", "mapping_method", *NATURAL_METRICS}
    if not required <= set(frame):
        raise ValueError(f"Missing natural report fields: {sorted(required - set(frame))}")
    rows = []
    for organ in organs:
        for hierarchy in natural_hierarchies(layers):
            row = {"Organ": organ, "Hierarchy": hierarchy}
            for pair in (experiment.pair_labels if experiment else PAIRS):
                hit = frame.loc[frame.organ.eq(organ) & frame.hierarchy.eq(hierarchy) & frame.time_pair.eq(pair)]
                if len(hit) != 1:
                    raise ValueError(f"{'Missing' if hit.empty else 'Duplicate'} natural condition: {organ}/{hierarchy}/{pair}")
                record = hit.iloc[0]
                if not hierarchy.startswith("spot->") and record.mapping_method != "spot_overlap_soft_contingency":
                    raise ValueError(f"Natural {hierarchy} requires soft-overlap provenance: {organ}/{pair}")
                for metric in NATURAL_METRICS:
                    value = float(record[metric])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite natural {metric}: {organ}/{hierarchy}/{pair}")
                    if metric != "delta_EI_direct_bits" and not -.00000001 <= value <= 1.00000001:
                        raise ValueError(f"Out-of-range natural {metric}: {organ}/{hierarchy}/{pair}")
                    row[f"{pair}::{metric}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def build_optimal_report_grid(frame: pd.DataFrame, metrics: tuple[str, ...], *, organs=ORGANS,
                              local_graph_mode=FORMAL_LOCAL_GRAPH_MODE, knn_k=30, local_dims=2, experiment=None) -> pd.DataFrame:
    """Organ 脳 input scale rows, with one measured set of metrics per time pair."""
    organs = validate_scopes(organs, experiment)
    expected_graph = graph_configuration("formal_two_stage", local_graph_mode=local_graph_mode,
                                         knn_k=knn_k, local_dims=local_dims)
    required = {"method", "organ", "input_scale", "time_pair", "loss_protocol", *metrics, *GRAPH_CONFIG_FIELDS}
    if not required <= set(frame):
        raise ValueError(f"Missing optimal report fields: {sorted(required - set(frame))}")
    rows = []
    for organ in organs:
        for scale in SCALES:
            row = {"Organ": organ, "Input scale": scale}
            for pair in (experiment.pair_labels if experiment else PAIRS):
                hit = frame.loc[frame.method.eq("formal_two_stage") & frame.organ.eq(organ)
                                 & frame.input_scale.eq(scale) & frame.time_pair.eq(pair)]
                if len(hit) != 1:
                    raise ValueError(f"{'Missing' if hit.empty else 'Duplicate'} run for {organ}/{scale}/{pair}; select one seed explicitly")
                record = hit.iloc[0]
                validate_formal_protocol(record.loss_protocol)
                actual_graph = saved_graph_configuration(record, method="formal_two_stage")
                validate_graph_configuration(actual_graph, expected_graph, context=f"{organ}/{scale}/{pair}")
                for metric in metrics:
                    value = float(record[metric])
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite {metric} for {organ}/{scale}/{pair}")
                    if metric != "trained_delta_EI" and value < -1e-9:
                        raise ValueError(f"Negative {metric} for {organ}/{scale}/{pair}")
                    if metric in {"CQ_raw", "closure_JS_direct_bits"} and value > 1 + 1e-6:
                        raise ValueError(f"Out-of-range {metric} for {organ}/{scale}/{pair}")
                    row[f"{pair}::{metric}"] = value
            rows.append(row)
    return pd.DataFrame(rows)


def _json(p: Path) -> dict:
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Not a JSON object: {p}")
    return obj


def _exact_one(frame: pd.DataFrame, **fields) -> float:
    hits = frame
    for key, value in fields.items():
        hits = hits[hits[key].eq(value)]
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one scientific measurement for {fields}; got {len(hits)}")
    value = float(hits.iloc[0]["EI_bits"])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite EI value for {fields}")
    return value


def build_ei_grid(ei: pd.DataFrame, *, require_k10: bool = True, pairs=PAIRS, layers=None) -> pd.DataFrame:
    required = {"time_pair", "layer", "EI_bits"}
    if not required <= set(ei):
        raise ValueError(f"EI CSV missing {sorted(required-set(ei))}")
    available = set(ei.layer.unique())
    if require_k10 and "seurat_k10" not in available:
        raise ValueError("Formal full EI existence table requires real K10. No K10 values may be fabricated.")
    levels = LEVELS if require_k10 else LEVELS[:3]
    if layers is not None:
        levels = []
        for hierarchy in natural_hierarchies(layers):
            lower, upper = hierarchy.split("->")
            levels.append((f"{natural_scale_label(lower)} -> {natural_scale_label(upper)}", lower, upper))
    rows = []
    for pair in pairs:
        row = {"Time pair": pair}
        for name, lower, upper in levels:
            row[name] = _exact_one(ei, time_pair=pair, layer=upper) - _exact_one(ei, time_pair=pair, layer=lower)
        rows.append(row)
    return pd.DataFrame(rows)


def build_cq_grid(cq: pd.DataFrame, *, require_k10: bool = True, pairs=PAIRS) -> pd.DataFrame:
    """Build the CQ table from measured values without low-signal labels or suppression."""
    required = {"time_pair", "hierarchy", "CQ"}
    if not required <= set(cq):
        raise ValueError(f"CQ CSV missing {sorted(required-set(cq))}")
    hierarchy = (("Spot -> K150", "spot->seurat_k150"), ("Spot -> K40", "spot->seurat_k40"),
                 ("Spot -> K10", "spot->seurat_k10"))
    if not require_k10:
        hierarchy = hierarchy[:2]
    rows = []
    for pair in pairs:
        row = {"Time pair": pair}
        for title, name in hierarchy:
            hit = cq.loc[cq.time_pair.eq(pair) & cq.hierarchy.eq(name)]
            if len(hit) != 1:
                raise ValueError(f"Expected one CQ entry for {name} {pair}; got {len(hit)}")
            value = float(hit.iloc[0]["CQ"])
            if not (np.isfinite(value) and 0 <= value <= 1 + 1e-6):
                raise ValueError(f"Invalid CQ at {name} {pair}: {value}")
            row[title] = value
        rows.append(row)
    return pd.DataFrame(rows)


def selected_candidate_natural(root: Path, config):
    """Validated fixed-alpha measurements, independent of sensitivity results."""
    from .natural_analysis import load_natural_results
    return load_natural_results(root, config)


def selected_candidate_sensitivity(root: Path, alpha: float, grn_method: str, transition: str = "KL+OT"):
    """Historical explicit-source compatibility; the current pipeline does not call this."""
    root = Path(root)
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError("Formal sensitivity completion manifest is required")
    manifest = _json(root / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError("Sensitivity run did not finish")
    ei = pd.read_csv(root / "alpha_layer_ei.csv")
    cq = pd.read_csv(root / "alpha_natural_cq.csv")
    if manifest.get("cci_feature") != "laplacian_hks":
        raise ValueError("Sensitivity manifest must identify CCI=laplacian_hks")
    def select(f):
        required = {"grn_feature", "transition", "alpha"}
        if not required <= set(f):
            raise ValueError(f"Sensitivity CSV lacks selector columns: {sorted(required-set(f))}")
        # Sensitivity CQ CSV intentionally omits per-row cci_feature;
        # the completed manifest records the single CCI representation.
        select_cci = f.cci_feature.eq("laplacian_hks") if "cci_feature" in f.columns else True
        s = f.loc[f.grn_feature.eq(grn_method) & select_cci & f.transition.eq(transition) & np.isclose(f.alpha, alpha)].copy()
        if s.empty:
            raise ValueError(f"No actual computed {grn_method}, 伪={alpha}, {transition} measurements")
        return s
    return select(ei), select(cq), manifest


def _infer_run_descriptors(run: Path, summary: dict, config: dict) -> dict:
    """Trust explicit saved metadata only; never infer a paper row from folder spelling."""
    merged = {**config, **summary}
    method = merged.get("method")
    if method not in (*METHODS, *LEGACY_METHODS):
        raise ValueError(f"No valid method in saved summary: {run}")
    scale = next((merged[k] for k in ("input_scale", "layer", "coarse_scale") if k in merged), None)
    pair = next((merged[k] for k in ("time_pair", "pair") if k in merged), None)
    if isinstance(pair, (list, tuple)) and len(pair) == 2:
        pair = f"{pair[0]}->{pair[1]}"
    if pair is not None:
        pair = str(pair).replace(":", "->").replace("_to_", "->")
    return {"method": method, "input_scale": scale, "time_pair": pair,
            "organ": merged.get("organ")}


def inspect_optimal_run(run_dir: Path, *, experiment=None) -> dict:
    p = Path(run_dir)
    if not (p / "summary.json").is_file():
        raise FileNotFoundError(f"Missing summary: {p}")
    summary = _json(p / "summary.json")
    manifest_path = p / "feature_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing feature manifest; method cannot be audited: {p}")
    feature = _json(manifest_path)
    config_path = next((p/f for f in ("pilot_config.json", "config.json") if (p/f).is_file()), None)
    config = _json(config_path) if config_path else {}
    desc = _infer_run_descriptors(p, summary, config)
    actual_graph = {name: config.get(name) for name in GRAPH_CONFIG_FIELDS}
    if desc["method"] == "formal_two_stage":
        validate_formal_protocol(summary.get("loss_protocol"))
        validate_formal_protocol(config.get("objective_version"))
        actual_graph = saved_graph_configuration(config, method=desc["method"])
        if (summary.get("selected_checkpoint") != "best_joint.pt"
                or summary.get("checkpoint_metric_state_consistent") is not True
                or not (p / "best_joint.pt").is_file()):
            raise ValueError(f"Formal Stage 2 checkpoint was not verified: {p}")
    provenance = feature.get("provenance", {})
    input_t = provenance.get("h5ad_t", "")
    input_tp = provenance.get("h5ad_tp", "")
    if desc["method"] == "formal_two_stage":
        if feature.get("method", desc["method"]) != desc["method"]:
            raise ValueError(f"Feature manifest method identity mismatch: {p}")
        if "loss_protocol" in provenance:
            validate_formal_protocol(provenance["loss_protocol"])
    source_scales = {scale for path in (input_t, input_tp) for scale in SCALES
                     if f"/{scale}/" in str(path).replace("\\", "/")}
    if len(source_scales) > 1 or (desc["input_scale"] and source_scales
                                and desc["input_scale"] not in source_scales):
        raise ValueError(f"Conflicting source input scales in saved metadata: {p}")
    if desc["input_scale"] is None:
        desc["input_scale"] = next((scale for scale in SCALES if f"/{scale}/" in str(input_t).replace("\\", "/")), None)
    if desc["time_pair"] is None and input_t and input_tp:
        # Exact time points taken from paths recorded by the completed source loader.
        match_t = re.search(r"_(?:[A-Za-z]+)_(\d+(?:\.\d+)?)\.h5ad$", str(input_t))
        match_tp = re.search(r"_(?:[A-Za-z]+)_(\d+(?:\.\d+)?)\.h5ad$", str(input_tp))
        if match_t and match_tp:
            desc["time_pair"] = f"{match_t.group(1)}->{match_tp.group(1)}"
    recorded_times = [re.search(r"_(?:[A-Za-z]+)_(\d+(?:\.\d+)?)\.h5ad$", str(path))
                      for path in (input_t, input_tp)]
    if all(recorded_times) and desc["time_pair"] != "->".join(match.group(1) for match in recorded_times):
        raise ValueError(f"Conflicting source time pair in saved metadata: {p}")
    if desc["input_scale"] not in SCALES or desc["time_pair"] not in (experiment.pair_labels if experiment else PAIRS):
        raise ValueError(f"Could not verify source input scale/time pair from saved manifest: {p}")
    source_organs = []
    for saved_input in (input_t, input_tp):
        match = re.search(r"_([A-Za-z]+)_\d+(?:\.\d+)?\.h5ad$", str(saved_input))
        if match:
            source_organs.append(match.group(1))
    identities = set(source_organs + ([desc["organ"]] if desc["organ"] else []))
    if len(identities) > 1:
        raise ValueError(f"Conflicting organ identities in saved inputs: {p}")
    desc["organ"] = next(iter(identities), None)
    if desc["method"] == "formal_two_stage" and desc["organ"] not in (experiment.organs if experiment else ORGANS):
        raise ValueError(f"Cannot verify organ identity from saved metadata: {p}")
    cci = provenance.get("cci_feature_method")
    alpha = provenance.get("alpha_cci")
    if cci != "laplacian_hks" or provenance.get("grn_feature_method") != "legacy_nmf" or alpha is None or not np.isclose(float(alpha), .20):
        raise ValueError(f"Saved feature protocol does not match frozen CCI=Lap/GRN=NMF/alpha=0.20: {p}")
    raw = summary.get(TRAINED_DELTA_KEY, summary.get("delta_EI_best_checkpoint"))
    if raw is None or not np.isfinite(float(raw)):
        raise ValueError(f"Missing finite trained Delta EI in summary.json: {p}")
    for field in ("EI_macro_best_checkpoint", "EI_micro_fixed", "Keff_t", "Keff_tp"):
        if field not in summary or not np.isfinite(float(summary[field])):
            raise ValueError(f"Missing finite {field} in summary.json: {p}")
    if not np.isclose(float(raw), float(summary["EI_macro_best_checkpoint"])-float(summary["EI_micro_fixed"]), atol=1e-4, rtol=0):
        raise ValueError(f"Saved trained Delta EI disagrees with EI_macro - EI_micro: {p}")
    # Independently check the persisted training transition matrix against summary.
    from mignet_ce.downstream.analysis.dynamic_closure.analysis import effective_information
    macro_path = p / "PIJ_macro_train.npy"
    if not macro_path.is_file():
        raise FileNotFoundError(f"Missing trained macro PIJ: {macro_path}")
    macro_pij = np.load(macro_path, allow_pickle=False)
    if macro_pij.ndim != 2 or not np.isfinite(macro_pij).all() or np.any(macro_pij < -1e-8):
        raise ValueError(f"Invalid trained macro PIJ: {macro_path}")
    if not np.allclose(macro_pij.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(f"Trained macro PIJ not row stochastic: {macro_path}")
    calculated_macro = effective_information(macro_pij)
    if not np.isclose(calculated_macro, float(summary["EI_macro_best_checkpoint"]), atol=2e-4, rtol=0):
        raise ValueError(f"Saved trained PIJ / EI_macro summary mismatch ({calculated_macro} vs {summary['EI_macro_best_checkpoint']}): {p}")
    # Explicitly compute information-retention CQ from the persisted micro PIJ and
    # learned soft assignments; this is an assignment-induced CQ, not a transition-prediction metric.
    from mignet_ce.downstream.analysis.dynamic_closure.analysis import information_closure_budget
    micro_path = p / "PIJ_micro_train.npy"
    st_path, stp_path = p / "S_t.npy", p / "S_tp.npy"
    for required_path in (micro_path, st_path, stp_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Cannot recompute induced CQ without saved micro PIJ/S: {required_path}")
    micro, st, stp = (np.load(fp, allow_pickle=False) for fp in (micro_path, st_path, stp_path))
    if any(arr.ndim != 2 or min(arr.shape) == 0 for arr in (micro, st, stp)):
        raise ValueError(f"Invalid micro PIJ/assignment dimensions: {p}")
    if macro_pij.shape != (st.shape[1], stp.shape[1]):
        raise ValueError(f"Macro PIJ/S shape mismatch: {p}")
    if micro.shape != (st.shape[0], stp.shape[0]):
        raise ValueError(f"Micro PIJ/S shape mismatch: {p}")
    if not np.all(np.isfinite(micro)) or not np.all(np.isfinite(st)) or not np.all(np.isfinite(stp)):
        raise ValueError(f"Non-finite micro PIJ or learned assignment: {p}")
    occupancy = {}
    for arr, label in ((st, "t"), (stp, "tp")):
        if np.any(arr < 0):
            raise ValueError(f"Negative assignment probabilities: {p}")
        if not np.allclose(arr.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"Assignment not row stochastic at {label}: {p}")
        usage = np.maximum(arr.mean(axis=0), 1e-12)
        usage /= usage.sum()
        verified_keff = float(np.exp(-np.sum(usage*np.log(usage))))
        if not np.isclose(verified_keff, float(summary[f"Keff_{label}"]), atol=1e-3, rtol=0):
            raise ValueError(f"Recomputed Keff_{label} mismatch at {p}")
        _, counts = np.unique(arr.argmax(axis=1), return_counts=True)
        hard_k = len(counts)
        usage_hard = counts / counts.sum()
        keff_hard = float(np.exp(-np.sum(usage_hard * np.log(usage_hard))))
        if desc["method"] == "formal_two_stage":
            if summary.get(f"hardK_{label}") != hard_k or not np.isclose(
                    float(summary.get(f"KeffHard_{label}", np.nan)), keff_hard, atol=1e-4, rtol=0):
                raise ValueError(f"Recomputed hard occupancy {label} mismatch: {p}")
        occupancy.update({f"hardK_{label}": hard_k, f"KeffHard_{label}": keff_hard,
                          f"HardK_minus_KeffHard_{label}": max(0., hard_k - keff_hard)})
    if not np.isclose(effective_information(micro.copy()), float(summary["EI_micro_fixed"]), atol=2e-4, rtol=0):
        raise ValueError(f"Saved micro PIJ / EI_micro summary mismatch: {p}")
    budget = information_closure_budget(micro, st, stp)
    # Direct prediction uses the persisted TRAINED macro kernel, not induced Q.
    from .closure_js import direct_js_bits
    direct_js = direct_js_bits(micro, st, stp, macro_pij)
    if budget["information_identity_error"] > 1e-5:
        raise ValueError(f"Information budget identity failed: {p}")
    k_value = int(summary.get("K", config.get("k", 0)))
    from mignet_ce.coarse_frontends.method_specs import NO_KEFF_EI_RETAIN_RATIOS
    no_floor = desc["method"] in {*NO_KEFF_EI_RETAIN_RATIOS, "single_stage_cq_only"}
    expected_policy = "iterative_no_floor" if no_floor else "legacy_floor"
    for saved in (config, summary):
        if saved.get("keff_policy", expected_policy) != expected_policy:
            raise ValueError(f"Saved Keff policy disagrees with method identity: {p}")
    configured_keff_min = config.get("keff_min")
    configured_checkpoint_min = config.get("checkpoint_keff_min")
    if no_floor and (configured_keff_min is not None or configured_checkpoint_min is not None
                     or config.get("lambda_keff", 0) != 0 or config.get("lambda_dead_usage", 0) != 0):
        raise ValueError(f"No-Keff method has Keff/dead-usage constraints: {p}")
    keff_min_resolved = None if no_floor else (float(configured_keff_min) if configured_keff_min is not None else 0.30 * k_value)
    checkpoint_keff_min_resolved = None if no_floor else (float(configured_checkpoint_min) if configured_checkpoint_min is not None else 0.25 * k_value)
    from mignet_ce.downstream.generalization_audit.tables import (
        CHECKPOINT_AUDIT_FIELDS, inspect_cq_checkpoint_selection,
    )
    selection_audit = {key: summary.get(key) for key in CHECKPOINT_AUDIT_FIELDS}
    if desc["method"] == "single_stage_cq_only":
        selection_audit = inspect_cq_checkpoint_selection(
            summary, available=float(budget["I_available_bits"]),
            retained=float(budget["I_macro_retained_bits"]), k=k_value, run_dir=p,
        )
    return {"method": desc["method"], "organ": desc["organ"], **actual_graph,
            "loss_protocol": summary.get("loss_protocol"),
            "input_scale": desc["input_scale"], "time_pair": desc["time_pair"],
            "seed": summary.get("seed", config.get("seed")), "epochs": summary.get("epochs", config.get("epochs")),
            "K": summary.get("K"), "trained_delta_EI": float(raw),
            "keff_policy": expected_policy,
            "ei_retain_ratio": config.get("ei_retain_ratio", NO_KEFF_EI_RETAIN_RATIOS.get(desc["method"],
                                               0.85 if desc["method"] == "maturity_cci_grn_two_stage" else None)),
            "strict_checkpoint_found": summary.get("strict_checkpoint_found"),
            "best_joint_fallback_used": summary.get("best_joint_fallback_used"),
            "selected_checkpoint": summary.get("selected_checkpoint"),
            **selection_audit,
            "keff_min_resolved": keff_min_resolved,
            "checkpoint_keff_min": checkpoint_keff_min_resolved,
            "Keff_t": float(summary["Keff_t"]), "Keff_tp": float(summary["Keff_tp"]),
            "hardK_t": summary.get("hardK_t"), "hardK_tp": summary.get("hardK_tp"),
            **occupancy,
            "CQ_induced": float(budget["closure_quality"]),
            "I_available_bits": float(budget["I_available_bits"]),
            "I_retained_bits": float(budget["I_macro_retained_bits"]),
            "CQ_raw": float(budget["closure_quality"]),
            "closure_JS_direct_bits": direct_js,
            "CCI": cci, "alpha": float(alpha), "run_dir": str(p.resolve()),
            "provenance": "persisted_train_PIJ_checkpoint_and_assignments_verified"}


def collect_optimal_runs(root: Path, *, local_graph_mode=FORMAL_LOCAL_GRAPH_MODE,
                         knn_k=30, local_dims=2, experiment=None) -> tuple[pd.DataFrame, list[str]]:
    expected_graph = graph_configuration("formal_two_stage", local_graph_mode=local_graph_mode,
                                         knn_k=knn_k, local_dims=local_dims)
    root = Path(root)
    if not root.exists():
        return pd.DataFrame(), [f"Optimal runs directory does not exist: {root}"]
    if not root.is_dir():
        return pd.DataFrame(), [f"Optimal runs root is not a directory: {root}"]
    runs = [root] if (root / "summary.json").is_file() else sorted({p.parent for p in root.rglob("summary.json")})
    if not runs:
        return pd.DataFrame(), [
            f"Found 0 summary.json under {root}. GRN/CCI input files are not trained optimal runs. "
            "Run the registered coarse-graining methods first and point --optimal-runs-root "
            "to their completed output directory; alternatively use --stage natural "
            "to generate only natural EI/CQ tables."
        ]
    good, errors = [], []
    for run in runs:
        try:
            # Historical retired results remain on disk but do not enter active tables.
            if _json(run / "summary.json").get("method") not in METHODS:
                continue
            row = inspect_optimal_run(run, experiment=experiment)
            validate_graph_configuration(row, expected_graph, context=run)
            good.append(row)
        except (ValueError, FileNotFoundError) as exc:
            errors.append(f"{run}: {exc}")
    return pd.DataFrame(good), errors


def build_optimal_grid(frame: pd.DataFrame, measure: str, *, require_complete: bool = True) -> pd.DataFrame:
    """Registered methods x three scales; no additional checkpoint selection."""
    if frame.empty:
        raise ValueError("No validated optimal runs")
    needed = {"method", "input_scale", "time_pair", measure}
    if not needed <= set(frame):
        raise ValueError(f"Optimal measurements lack {sorted(needed-set(frame))}")
    rows = []
    for method in METHODS:
        for scale in SCALES:
            row = {"Method": method, "Input scale": scale}
            for pair in PAIRS:
                selected = frame.loc[frame.method.eq(method) & frame.input_scale.eq(scale) & frame.time_pair.eq(pair)]
                if len(selected) > 1:
                    raise ValueError(f"Multiple runs found for {method}, {scale}, {pair}. Select seed/epochs explicitly; never cherry-pick")
                if not len(selected):
                    if require_complete:
                        raise ValueError(f"Missing {method} / {scale} / {pair}")
                    row[pair] = np.nan
                else:
                    row[pair] = float(selected.iloc[0][measure])
            rows.append(row)
    return pd.DataFrame(rows)


def build_optimal_triplet_grid(frame: pd.DataFrame, *, require_complete: bool=True) -> pd.DataFrame:
    """Three compact numeric subcells per time pair: DeltaEI | Keff_t | Keff_tp.

    No invented results or silent missing placeholders. The renderer groups columns
    visually under each time pair. Original source/target values are preserved.
    """
    if frame.empty:
        raise ValueError("No trained optimal runs")
    required={"method", "input_scale", "time_pair", "trained_delta_EI", "Keff_t", "Keff_tp"}
    if not required <= set(frame):
        raise ValueError(f"Missing trained optimal fields: {sorted(required - set(frame))}")
    rows=[]
    for method in METHODS:
        for scale in SCALES:
            row={"Method":method, "Input scale":scale}
            for pair in PAIRS:
                hit=frame.loc[frame.method.eq(method)&frame.input_scale.eq(scale)&frame.time_pair.eq(pair)]
                if len(hit)>1:
                    raise ValueError(f"Duplicate runs for {method}/{scale}/{pair}")
                if len(hit)==0:
                    if require_complete:
                        raise ValueError(f"Missing run for {method}/{scale}/{pair}")
                    continue
                for key in ("trained_delta_EI", "Keff_t", "Keff_tp"):
                    val=float(hit.iloc[0][key])
                    if not np.isfinite(val):
                        raise ValueError(f"Non-finite {key} at {method}/{scale}/{pair}")
                    row[f"{pair}::{key}"]=val
            rows.append(row)
    return pd.DataFrame(rows)
