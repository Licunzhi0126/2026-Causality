"""Verify the saved Formal artifacts and write the Full Optimal results table."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile

from .contracts import check_completed, read_json, write_json


REQUIRED_TRAIN_ARTIFACTS = (
    "config.json", "feature_manifest.json", "input_manifest.json", "summary.json", "best_joint.pt",
    "PIJ_micro_train.npy", "PIJ_macro_train.npy", "S_t.npy", "S_tp.npy",
    "assignments_t.csv", "assignments_tp.csv", "coords_t.npy", "coords_tp.npy",
    "maturity_t.npy", "maturity_tp.npy", "Z_micro_t.npy", "Z_micro_tp.npy",
)
METRICS_COLUMNS = (
    "dataset_id", "organ", "species", "input_scale", "source_time", "target_time", "k", "seed",
    "epochs", "stage1_ratio", "feature_seed", "deterministic", "repeat", "task_id", "status",
    "EI_micro_fixed", "EI_macro_best_checkpoint", "trained_delta_EI",
    "CQ_raw", "CQ_induced", "closure_JS_direct_bits", "I_available_bits", "I_retained_bits",
    "hardK_t", "hardK_tp", "Keff_t", "Keff_tp", "KeffHard_t", "KeffHard_tp",
    "selected_checkpoint", "selected_epoch", "strict_checkpoint_found", "best_joint_fallback_used",
    "loss_protocol", "run_directory",
)


def inspect_run(run, metadata, *, legacy_keff=False):
    import numpy as np
    from mignet_ce.coarse_frontends.method_specs import validate_formal_protocol
    from mignet_ce.downstream.analysis.dynamic_closure.analysis import (
        effective_information, information_closure_budget,
    )
    from mignet_ce.downstream.formal_core_analysis.closure_js import direct_js_bits
    from mignet_ce.utils.matrix import soft_assignment_effective_count

    run = Path(run)
    summary, config, feature = (read_json(run / name) for name in
                                ("summary.json", "config.json", "feature_manifest.json"))
    validate_formal_protocol(summary.get("loss_protocol"))
    validate_formal_protocol(config.get("objective_version"))
    if summary.get("selected_checkpoint") != "best_joint.pt" or (
        summary.get("checkpoint_metric_state_consistent") is not True
        or not (run / "best_joint.pt").is_file()
    ):
        raise ValueError(f"Unverified Formal checkpoint: {run}")
    provenance = feature["provenance"]
    if (feature.get("method") != "formal_two_stage"
            or provenance.get("cci_feature_method") != "laplacian_hks"
            or provenance.get("grn_feature_method") != "legacy_nmf"
            or not np.isclose(float(provenance.get("alpha_cci", -1)), .20)):
        raise ValueError(f"Formal feature protocol mismatch: {run}")
    for key in ("k", "epochs", "seed", "local_graph_mode", "knn_k", "local_dims", "stage1_ratio"):
        if key in metadata and metadata[key] != config.get(key):
            raise ValueError(f"Configuration differs for {key}: {run}")
    if "feature_seed" in metadata:
        runtime = read_json(run / "reproducibility.json")
        if (runtime["feature_seed"] != metadata["feature_seed"]
                or runtime["train_seed"] != config["seed"]
                or runtime["environment"]["deterministic"] != metadata["deterministic"]
                or provenance["feature_seed"] != runtime["feature_seed"]):
            raise ValueError(f"Reproducibility settings disagree with the trained configuration: {run}")
    if "prototype_policy" in metadata and (
        metadata["prototype_policy"] != summary.get("prototype_policy")
        or metadata["hks_solver"] != provenance.get("N", {}).get("solver_policy", "legacy")
        or summary.get("resolved_checkpoint_keff_min") is not None
    ):
        raise ValueError(f"Prototype checkpoint or HKS policy mismatch: {run}")
    micro, macro, source, target = (
        np.load(run / name, allow_pickle=False) for name in
        ("PIJ_micro_train.npy", "PIJ_macro_train.npy", "S_t.npy", "S_tp.npy")
    )
    js = direct_js_bits(micro, source, target, macro)
    micro_ei, macro_ei = effective_information(micro), effective_information(macro)
    delta = float(summary["delta_EI_best_checkpoint"])
    for actual, expected, atol, name in (
        (micro_ei, summary["EI_micro_fixed"], 2e-4, "micro EI"),
        (macro_ei, summary["EI_macro_best_checkpoint"], 2e-4, "macro EI"),
        (delta, summary["EI_macro_best_checkpoint"] - summary["EI_micro_fixed"], 1e-4, "delta EI"),
    ):
        if not np.isclose(actual, expected, atol=atol, rtol=0):
            raise ValueError(f"Saved {name} failed verification: {run}")
    occupancy = {}
    for name, assignment in (("t", source), ("tp", target)):
        _, counts = np.unique(assignment.argmax(axis=1), return_counts=True)
        hard_fractions = counts / counts.sum()
        effective_k = soft_assignment_effective_count(assignment)
        expected_keff = effective_k
        if legacy_keff:
            usage = np.clip(assignment.mean(axis=0), 1e-12, None)
            expected_keff = float(np.exp(-np.sum(usage * np.log(usage))))
        expected_counts = (
            (f"hardK_{name}", len(counts), 0),
            (f"Keff_{name}", expected_keff, 1e-3),
            (f"KeffHard_{name}", np.exp(-np.sum(hard_fractions * np.log(hard_fractions))), 1e-4),
        )
        for key, actual, atol in expected_counts:
            if not np.isclose(actual, summary[key], atol=atol, rtol=0):
                raise ValueError(f"Saved {key} disagrees with assignments: {run}")
            occupancy[key] = summary[key]
        occupancy[f"Keff_{name}"] = effective_k
    budget = information_closure_budget(micro, source, target)
    if budget["information_identity_error"] > 1e-5:
        raise ValueError(f"Information budget identity failed: {run}")
    return {
        "EI_micro_fixed": summary["EI_micro_fixed"],
        "EI_macro_best_checkpoint": summary["EI_macro_best_checkpoint"],
        "trained_delta_EI": delta, "CQ_raw": budget["closure_quality"],
        "CQ_induced": budget["closure_quality"], "closure_JS_direct_bits": js,
        "I_available_bits": budget["I_available_bits"],
        "I_retained_bits": budget["I_macro_retained_bits"],
        "selected_epoch": summary.get("selected_epoch", summary.get("best_epoch")),
        **occupancy,
        **{name: summary.get(name) for name in ("selected_checkpoint",
                                                "strict_checkpoint_found", "best_joint_fallback_used",
                                                "loss_protocol")},
    }


def _write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                                    suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)
    temporary.replace(path)


def collect(output, tasks, states):
    measured = []
    status = []
    for task in tasks.values():
        if task.kind != "train":
            continue
        common = {**task.payload, "task_id": task.key, **states.get(task.key, {"status": "pending"})}
        if common["status"] in ("success", "reused"):
            saved = check_completed(task.directory, task.key)
            if saved is None:
                common.update(status="failed", error="Completed artifacts failed revalidation.")
            else:
                measured.append({**common, **saved["metrics"], "run_directory": saved["run_directory"]})
        status.append(common)
    _write_csv(output / "results" / "metrics.csv", measured, METRICS_COLUMNS)
    _write_csv(output / "task_status.csv", status, (
        "task_id", "dataset_id", "input_scale", "source_time", "target_time", "k", "seed", "status",
        "attempt", "device", "seconds", "error", "log",
    ))
    counts = {name: sum(row["status"] == name for row in status)
              for name in ("success", "reused", "failed", "blocked", "pending")}
    write_json(output / "results" / "summary.json", {"total": len(status), **counts})
    return counts
