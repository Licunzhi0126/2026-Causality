"""Render the natural, comparison, multiscale and Direct JS figures."""

from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from mignet_ce.downstream.formal_core_analysis.paper_figure_layouts import centroid_connections

from .natural import Dataset, SCALE_LABELS, load_stage, read_natural
from .optimal import read_optimal


METHODS = ("Optimal", *SCALE_LABELS[1:])
INK, MUTED, SPOT = "#182632", "#4F6170", "#718798"
DELTA, CQ = "#235981", "#B8632C"
PAIR_COLORS = ("#245882", "#BA5A32")
MARKERS = ("D", "o", "^")


@dataclass(frozen=True)
class FigureData:
    dataset: Dataset
    stages: dict
    metrics: pd.DataFrame
    projections: dict


def _load(dataset, output, settings):
    natural = read_natural(dataset, output).set_index(["time_pair", "hierarchy"])
    stages = {time: load_stage(dataset, time) for time in dataset.spec.time_points}
    trained, projections = read_optimal(dataset, output, settings, stages)
    rows = []
    for index, pair in enumerate(dataset.spec.pairs):
        optimal = trained[("spot", pair)]
        comparisons = [(optimal["trained_delta_EI"], optimal["CQ_induced"], optimal["closure_JS_direct_bits"])]
        for scale in dataset.scales[1:]:
            row = natural.loc[("->".join(pair), f"spot->{scale}"), :]
            comparisons.append((row.delta_EI_direct_bits, row.CQ, row.closure_JS_direct_bits))
        for method, (delta, cq, js) in zip(METHODS, comparisons):
            if (not np.isfinite(delta) or not -1e-8 <= js <= 1 + 1e-8
                    or (not pd.isna(cq) and not -1e-8 <= cq <= 1 + 1e-8)):
                raise ValueError(f"Invalid plotted metric: {dataset.id}/{pair}/{method}")
            rows.append({"dataset_id": dataset.id, "pair": index, "source_time": pair[0], "target_time": pair[1],
                         "method": method, "delta_ei_bits": delta, "cq": cq, "direct_js_bits": js})
    return FigureData(dataset, stages, pd.DataFrame(rows), projections)


def _pair_label(dataset, pair):
    return " → ".join(dataset.spec.stage_labels[time] for time in pair)


def _cluster_colors(labels):
    if pd.api.types.is_integer_dtype(labels.dtype):
        codes = labels.to_numpy()
    else:
        codes, _ = pd.factorize(labels, sort=True)
    return matplotlib.colormaps["turbo"]((.11 + codes * .61803398875) % 1)


def _heading(fig, title, subtitle):
    fig.text(.06, .965, title, color=INK, fontsize=17, weight="semibold", va="top")
    fig.text(.06, .91, subtitle, color=MUTED, fontsize=11, va="top")


def _natural_plot(data, level):
    ds = data.dataset
    scale, name = ds.scales[level], SCALE_LABELS[level]
    fig, axes = plt.subplots(1, 3, figsize=(12, 7.2))
    fig.subplots_adjust(left=.09, right=.975, bottom=.16, top=.86, wspace=.15)
    _heading(fig, ds.title, f"Natural clustering · {name}")
    fig.text(.035, .70, name, rotation=90, ha="center", va="center", color=MUTED, fontsize=10)
    fig.text(.035, .33, "Spot", rotation=90, ha="center", va="center", color=MUTED, fontsize=10)
    for ax, time in zip(axes, ds.spec.time_points):
        stage = data.stages[time]
        lower, upper, height = .03, 1.19, 1.0
        members, centers, segments = centroid_connections(
            stage.coordinates.reset_index(), stage.memberships[scale].rename("domain_id").reset_index(),
            "domain_id", lower, upper, yscale=height,
        )
        colors = _cluster_colors(members.domain_id)
        point_size = np.clip(8000 / len(members), .25, 3.0)
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=.24, alpha=.16, rasterized=True))
        ax.scatter(members.xn, lower + height * members.yn, s=point_size, color=SPOT,
                   linewidths=0, alpha=.67, rasterized=True)
        ax.scatter(members.xn, upper + height * members.yn, s=point_size, c=colors,
                   linewidths=0, alpha=.85, rasterized=True)
        ax.scatter(centers.xn, upper + height * centers.yn, s=5,
                   c=_cluster_colors(pd.Series(centers.index)), linewidths=.22, edgecolors="white")
        ax.set(xlim=(-.02, 1.02), ylim=(0, 2.23), aspect="equal")
        ax.axis("off")
        ax.text(.5, -.016, ds.spec.stage_labels[time], transform=ax.transAxes, ha="center", va="top",
                fontsize=10, weight="medium", color=INK)
    for index, (left, right) in enumerate(zip(axes[:-1], axes[1:])):
        x1, x2 = (axis.get_position().x0 + axis.get_position().width / 2 for axis in (left, right))
        row = data.metrics.loc[data.metrics.pair.eq(index) & data.metrics.method.eq(name)].iloc[0]
        left.annotate("", xy=(x2 - .025, .092), xytext=(x1 + .025, .092),
                      xycoords=fig.transFigure, textcoords=fig.transFigure,
                      arrowprops={"arrowstyle": "->", "color": SPOT, "lw": .85}, annotation_clip=False)
        fig.text((x1 + x2) / 2, .056, f"ΔEI {row.delta_ei_bits:+.3f} bits", ha="center", color=INK, fontsize=10)
    return fig


def _body_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E7EA", linewidth=.65)
    ax.tick_params(colors=MUTED, labelsize=10, length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#97A7AE")


def _bars(data):
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    fig.subplots_adjust(left=.13, right=.87, top=.78, bottom=.24)
    _heading(fig, data.dataset.title, "Coarse-graining metrics by time pair")
    right = ax.twinx()
    _body_axes(ax)
    right.spines[["top", "left", "bottom"]].set_visible(False)
    right.spines["right"].set_color("#97A7AE")
    width = .27
    cols = np.array([0, 1, 2, 3.75, 4.75, 5.75])
    delta, cq = data.metrics.delta_ei_bits, data.metrics.cq.to_numpy(float)
    ax.bar(cols - width / 2, delta, width=width, color=DELTA, zorder=3)
    valid = np.isfinite(cq)
    right.bar(cols[valid] + width / 2, cq[valid], width=width, color=CQ, zorder=3)
    for x in cols[~valid]:
        right.annotate("NA", (x + width / 2, 0), xytext=(0, 4), textcoords="offset points", ha="center",
                       fontsize=8, color=CQ)
    bottom = min(0.0, float(delta.min()) * 1.15)
    top = max(float(delta.max()) * 1.15, -bottom / 2, .05)
    ax.set_ylim(bottom, top)
    right.set_ylim(bottom / top * 1.05, 1.05)
    right.set_yticks(np.linspace(0, 1, 5))
    ax.axhline(0, color="#A4B1B8", linewidth=.85)
    ax.set_xticks(cols, METHODS * 2)
    ax.set_ylabel("ΔEI (bits)", color=DELTA)
    right.set_ylabel("CQ", color=CQ)
    ax.tick_params(axis="y", colors=DELTA)
    right.tick_params(axis="y", colors=CQ)
    for center, pair in zip((cols[1], cols[4]), data.dataset.spec.pairs):
        ax.text(center, -.18, _pair_label(data.dataset, pair), transform=ax.get_xaxis_transform(),
                ha="center", color=INK, fontsize=10, weight="medium")
    fig.legend(handles=(Patch(color=DELTA, label="ΔEI"), Patch(color=CQ, label="CQ")),
               loc="upper right", bbox_to_anchor=(.88, .875), frameon=False, ncols=2)
    fig.text(.13, .055, "Natural levels use the Formal Core Spot PIJ. Optimal uses its training Spot PIJ.",
             color=MUTED, fontsize=8.5)
    return fig


def _spatial(ax, stage, labels):
    coordinates = stage.coordinates
    size = np.clip(5300 / len(coordinates), .23, 3.1)
    color = SPOT if labels is None else _cluster_colors(labels)
    ax.scatter(coordinates.x, coordinates.y, color=color, s=size, linewidths=0, alpha=.88, rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def _multiscale(data):
    ds = data.dataset
    fig = plt.figure(figsize=(13, 8.5))
    _heading(fig, ds.title, "Optimal coarse-graining across input scales")
    grid = fig.add_gridspec(2, 3, left=.11, right=.973, top=.84, bottom=.08, hspace=.25, wspace=.17)
    upper, lower = (grid[row, 0].get_position(fig) for row in range(2))
    divider = (upper.y0 + lower.y1) / 2
    fig.add_artist(Line2D([.11, .973], [divider, divider], transform=fig.transFigure,
                          linewidth=.65, color="#D7E1E6"))
    for col in range(2):
        left, right = (grid[0, i].get_position(fig) for i in (col, col + 1))
        divider = (left.x1 + right.x0) / 2
        fig.add_artist(Line2D([divider, divider], [.08, .84], transform=fig.transFigure,
                              linewidth=.65, color="#D7E1E6"))
    for col, (scale, label) in enumerate(zip(ds.scales, SCALE_LABELS)):
        for row in range(2):
            cell = grid[row, col]
            box = cell.get_position(fig)
            if row == 0:
                fig.text((box.x0 + box.x1) / 2, box.y1 + .018, label, ha="center",
                         fontsize=11, weight="semibold", color=INK)
            if col == 0:
                fig.text(.026, (box.y0 + box.y1) / 2, ("Input", "Optimal output")[row], rotation=90,
                         ha="center", va="center", fontsize=10, color=INK)
            maps = cell.subgridspec(2, 2, wspace=.08, hspace=.30)
            for band, pair in enumerate(ds.spec.pairs):
                for side, time in enumerate(pair):
                    ax = fig.add_subplot(maps[band, side])
                    stage = data.stages[time]
                    labels = (stage.memberships[scale] if scale != "spot" else None) if row == 0 else (
                        data.projections[(scale, pair)][side])
                    _spatial(ax, stage, labels)
                    ax.set_title(ds.spec.stage_labels[time], fontsize=8, pad=1, color=MUTED)
                    if side == col == 0:
                        ax.text(-.07, .5, str(band + 1), transform=ax.transAxes,
                                ha="right", va="center", fontsize=8, color=MUTED)
    fig.text(.11, .033, "   ·   ".join(f"{i}  {_pair_label(ds, pair)}" for i, pair in enumerate(ds.spec.pairs, 1)),
             fontsize=9, color=MUTED)
    return fig


def _js_limits(metrics):
    x, y = metrics.delta_ei_bits, metrics.direct_js_bits
    pad = max(float(x.max() - x.min()) * .07, abs(float(x.max())) * .03, .005)
    ypad = max(float(y.max() - y.min()) * .07, .005)
    return ((float(x.min()) - pad, float(x.max()) + pad),
            (max(0., float(y.min()) - ypad), min(1., float(y.max()) + ypad)))


def _js_plot(data, limits):
    fig, ax = plt.subplots(figsize=(7.9, 5.55))
    fig.subplots_adjust(left=.14, right=.96, top=.78, bottom=.22)
    _heading(fig, data.dataset.title, "Direct Jensen–Shannon divergence")
    _body_axes(ax)
    for marker, method in zip(MARKERS, METHODS):
        for row in data.metrics.loc[data.metrics.method.eq(method)].itertuples(index=False):
            ax.scatter(row.delta_ei_bits, row.direct_js_bits, marker=marker,
                       color=PAIR_COLORS[row.pair], edgecolors="white", linewidths=.65, s=80, zorder=4,
                       clip_on=False)
    ax.set(xlim=limits[0], ylim=limits[1], xlabel="ΔEI (bits)", ylabel="Direct JS (bits)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6))
    colors = [Line2D([], [], color=color, lw=2, label=_pair_label(data.dataset, pair))
              for color, pair in zip(PAIR_COLORS, data.dataset.spec.pairs)]
    markers = [Line2D([], [], marker=marker, linestyle="none", color=MUTED, label=method)
               for marker, method in zip(MARKERS, METHODS)]
    fig.legend(handles=colors + markers, loc="lower center", bbox_to_anchor=(.55, .077), frameon=False,
               ncols=5, fontsize=8.8, columnspacing=1.1)
    fig.text(.14, .04, "Natural levels use the Formal Core Spot PIJ. Optimal uses its training Spot PIJ.",
             fontsize=8, color=MUTED)
    return fig


def render(datasets, output, settings):
    figures = [_load(dataset, output, settings) for dataset in datasets]
    table = pd.concat((data.metrics for data in figures), ignore_index=True)
    limits = _js_limits(table)
    with TemporaryDirectory(prefix=".figures-", dir=output) as tmp:
        staging = Path(tmp)
        for data in figures:
            folder = staging / data.dataset.id
            folder.mkdir()
            plots = (("natural_level1", _natural_plot, (data, 1)), ("natural_level2", _natural_plot, (data, 2)),
                     ("delta_ei_cq", _bars, (data,)), ("optimal_multiscale", _multiscale, (data,)),
                     ("direct_js", _js_plot, (data, limits)))
            for name, plot, args in plots:
                fig = plot(*args)
                try:
                    for ext in ("png", "pdf"):
                        fig.savefig(folder / f"{name}.{ext}", dpi=240, facecolor="white")
                finally:
                    plt.close(fig)
        table.to_csv(staging / "figure_data.csv", index=False)
        root = output / "figures"
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                target = root / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        print(f"Wrote {len(figures) * 5} figures (PNG and PDF) to {root}", flush=True)
