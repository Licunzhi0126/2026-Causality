"""Render full-resolution epoch series with the stage and checkpoint markers."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .convergence import RAW_LOSS, WEIGHTED_LOSS


def plot_history(frame, boundary, summary, metadata, directory):
    settings = (
        ("Total loss", {"loss": "Total"}),
        ("Effective information (bits)", {"EI_micro_fixed": "Micro EI", "EI_macro": "Macro EI"}),
        ("ΔEI (bits)", {"delta_EI": "ΔEI", "EI_loss_floor": "EI loss target",
                        "EI_checkpoint_floor": "Checkpoint EI floor"}),
        ("Closure quality", {"closure_quality": "CQ"}),
        ("Raw loss terms", RAW_LOSS),
        ("Weighted loss terms", WEIGHTED_LOSS),
        ("Occupancy gap", {"L_gap": "Gap"}),
        ("Occupied hard clusters", {"hardK_t": "Source", "hardK_tp": "Target"}),
    )
    if {"I_retained", "I_available"} <= set(frame):
        settings += (
            ("Retained information (bits)", {"I_retained": "Retained"}),
            ("Available information (bits)", {"I_available": "Available"}),
        )
    rows = len(settings) // 2
    figure = Figure(figsize=(13, 2.75 * rows), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 2, sharex=True)
    split = boundary + 0.5
    stage1, stage2 = frame.iloc[:boundary], frame.iloc[boundary:]
    for axis, (title, series) in zip(axes.flat, settings):
        axis.axvspan(0.5, split, color="#3b72a1", alpha=0.06, linewidth=0)
        axis.axvspan(split, len(frame) + 0.5, color="#207f66", alpha=0.06, linewidth=0)
        axis.axvline(split, color="#565b62", linestyle="--", linewidth=0.8)
        for epoch, color in ((summary["stage1_best_epoch"], "#3b72a1"),
                             (summary["best_joint_epoch"], "#207f66")):
            if epoch is not None:
                axis.axvline(epoch, color=color, linestyle=":", linewidth=0.9)
        for name, label in series.items():
            if name not in frame or (len(series) > 2 and not frame[name].fillna(0).ne(0).any()):
                continue
            line, = axis.plot(stage1["epoch"], stage1[name], linewidth=1.1, label=label)
            axis.plot(stage2["epoch"], stage2[name], color=line.get_color(), linewidth=1.1)
        axis.set(title=title, xlim=(0.5, len(frame) + 0.5))
        axis.grid(axis="y", alpha=0.17)
        if len(series) > 1:
            axis.legend(loc="best", fontsize=8, ncol=2, framealpha=0.85)
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    joint = summary["best_joint_epoch"]
    selected = f"Selected Stage 2 checkpoint at {joint}" if joint is not None else "Stage 2 checkpoint unverified"
    stop1, stop2 = summary.get("stage1_stop_reason"), summary.get("stage2_stop_reason")
    counts = f"Stage 1: {len(stage1)} epochs  |  Stage 2: {len(stage2)} epochs"
    if stop1 and stop2:
        counts = f"Stage 1: {len(stage1)} ({stop1})  |  Stage 2: {len(stage2)} ({stop2})"
    figure.suptitle(
        f"{metadata['dataset_id']}  {metadata['source_time']} → {metadata['target_time']}  |  "
        f"K={metadata['k']}  |  {counts}\n"
        f"Stage 1 checkpoint at {summary['stage1_best_epoch']}  |  {selected}", fontsize=14,
    )
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "convergence.png", dpi=145)
    figure.savefig(directory / "convergence.pdf")
