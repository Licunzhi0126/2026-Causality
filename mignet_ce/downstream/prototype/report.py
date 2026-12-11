"""Report Prototype outcomes on verified Full Optimal artifacts."""

from collections import defaultdict

from ..full_optimal.collector import _write_csv
from ..full_optimal.contracts import check_completed, read_json, write_json


CONDITION = ("dataset_id", "source_time", "target_time", "feature_seed", "seed", "k")
CHECKPOINT = ("EI_micro_fixed", "EI_macro_best_checkpoint", "trained_delta_EI", "CQ_induced",
              "closure_JS_direct_bits", "I_retained_bits", "hardK_t", "hardK_tp", "Keff_t", "Keff_tp",
              "strict_checkpoint_found", "best_joint_fallback_used", "selected_epoch")
STAGES = ("stage1_epoch_cap", "stage2_epoch_cap", "actual_stage1_epochs", "actual_stage2_epochs",
          "stage1_stop_reason", "stage2_stop_reason", "stage1_best_epoch", "stage1_best_delta_EI",
          "checkpoint_L_gap", "elapsed_seconds", "peak_cuda_memory_bytes")


def _plot_comparison(rows, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 10), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 2, sharex=True)
    fields = (
        ("ΔEI (bits)", {"trained_delta_EI": "Selected"}),
        ("Closure quality", {"CQ_induced": "CQ"}),
        ("Direct JS (bits)", {"closure_JS_direct_bits": "Direct JS"}),
        ("Occupied hard clusters", {"hardK_t": "Source", "hardK_tp": "Target"}),
        ("Occupancy gap", {"checkpoint_L_gap": "Gap"}),
        ("Actual epochs", {"actual_stage1_epochs": "Stage 1", "actual_stage2_epochs": "Stage 2"}),
        ("Training time (minutes)", {"elapsed_seconds": "Training time"}),
        ("Peak CUDA allocation (GiB)", {"peak_cuda_memory_bytes": "Peak allocated"}),
    )
    for axis, (title, series) in zip(axes.flat, fields):
        for field, label in series.items():
            values = [r[field] for r in rows]
            if all(value is None for value in values):
                axis.text(.5, .5, "CPU runs", transform=axis.transAxes, ha="center", va="center")
                continue
            divisor = {"elapsed_seconds": 60, "peak_cuda_memory_bytes": 2 ** 30}.get(field, 1)
            axis.plot([r["k"] for r in rows], [v / divisor if v is not None else None for v in values],
                      marker="o", label=label)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
        if len(series) > 1:
            axis.legend()
    for axis in axes[-1]:
        axis.set_xlabel("Initial prototype K")
        axis.set_xticks([r["k"] for r in rows])
    first = rows[0]
    figure.suptitle(f"{first['dataset_id']}  {first['source_time']} → {first['target_time']}  |  Seed {first['seed']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination.with_suffix(".png"), dpi=140)
    figure.savefig(destination.with_suffix(".pdf"))


def publish(output, tasks, *, preparation_only=False):
    pairs = {}
    for key, task in tasks.items():
        if task.kind != "pair":
            continue
        result = check_completed(task.directory, key)
        if result is not None:
            pairs[key] = {
                **{name: task.payload[name] for name in CONDITION[:4]},
                **{name: result.get(name) for name in ("size_t", "size_tp", "hks", "hks_comparison",
                                                        "hks_repeat_identical", "fingerprints")},
            }
    write_json(output / "results" / "hks_checks.json", pairs)
    if preparation_only:
        return

    from ..full_optimal.sensitivity.convergence import publish as publish_convergence

    rows = []
    groups = defaultdict(list)
    for key, task in tasks.items():
        if task.kind != "train":
            continue
        if "prototype_policy" not in task.payload:
            raise ValueError("Use a Prototype experiment output root.")
        result = check_completed(task.directory, key)
        if result is None:
            continue
        run = task.directory / "run"
        summary, runtime = (read_json(run / name) for name in ("summary.json", "reproducibility.json"))
        pair = pairs.get(task.dependencies[0])
        if pair is None or runtime["input_fingerprints"] != pair["fingerprints"]:
            raise ValueError(f"Prototype run does not match its prepared pair: {run}")
        values = {**{name: task.payload[name] for name in CONDITION},
                  **{name: result["metrics"][name] for name in CHECKPOINT},
                  **{name: summary[name] for name in STAGES},
                  "spots_t": pair["size_t"], "spots_tp": pair["size_tp"],
                  "hardK_fraction_t": result["metrics"]["hardK_t"] / task.payload["k"],
                  "hardK_fraction_tp": result["metrics"]["hardK_tp"] / task.payload["k"],
                  "micro_pij_sha256": pair["fingerprints"]["micro_pij"],
                  "hks_solver": task.payload["hks_solver"], "task_id": key, "run_directory": str(run)}
        rows.append(values)
        groups[tuple(values[name] for name in CONDITION[:-1])].append(values)
    for (dataset, source, target, feature_seed, seed), group in groups.items():
        if len({r["micro_pij_sha256"] for r in group}) != 1:
            raise ValueError(f"Different micro PIJs across K for {dataset} {source} → {target}.")
        _plot_comparison(sorted(group, key=lambda row: row["k"]), output / "figures" / "prototype" /
                         dataset / f"{source}_to_{target}" / f"feature{feature_seed}_seed{seed}")
    _write_csv(output / "results" / "prototype.csv", sorted(rows, key=lambda r: tuple(r[n] for n in CONDITION)),
               (*CONDITION, *CHECKPOINT, *STAGES, "spots_t", "spots_tp", "hardK_fraction_t", "hardK_fraction_tp",
                "micro_pij_sha256", "hks_solver", "task_id", "run_directory"))
    publish_convergence(output, tasks, "epochs")
