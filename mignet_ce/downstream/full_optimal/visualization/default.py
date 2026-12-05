"""Compare Delta EI and induced CQ for each dataset and input scale."""

import csv
from collections import defaultdict
import hashlib
import re


def render(metrics, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with metrics.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset_id"], row["input_scale"]].append(row)
    figures = []
    for (dataset, scale), records in sorted(groups.items()):
        pairs = list(dict.fromkeys((row["source_time"], row["target_time"]) for row in records))
        figure, axes = plt.subplots(2, 1, figsize=(max(6, len(pairs) * 1.1), 6),
                                    sharex=True, layout="constrained")
        display = defaultdict(dict)
        for row in records:
            pair = row["source_time"], row["target_time"]
            display[row["k"], row["seed"], row["epochs"]].setdefault(pair, []).append(row)
        for (k, seed, epochs), series in sorted(display.items(), key=lambda item: tuple(map(int, item[0]))):
            for axis, metric, ylabel in zip(axes, ("trained_delta_EI", "CQ_raw"), ("ΔEI (bits)", "CQ")):
                x = [i for i, pair in enumerate(pairs) for _ in series.get(pair, ())]
                y = [float(row[metric]) for pair in pairs for row in series.get(pair, ())]
                axis.scatter(x, y, s=22, label=f"K={k}, seed={seed}, epochs={epochs}")
                axis.set_ylabel(ylabel)
        names = [f"{t} → {tp}" for t, tp in pairs]
        axes[-1].set_xticks(range(len(pairs)), names, rotation=30 if len(pairs) > 5 else 0)
        axes[0].legend(loc="best", fontsize=8)
        figure.suptitle(f"{dataset} · {scale}")
        directory.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{dataset}-{scale}")[:60]
        suffix = hashlib.sha256(f"{dataset}/{scale}".encode()).hexdigest()[:8]
        path = directory / f"{stem}-{suffix}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        figures.append(path)
    return figures
