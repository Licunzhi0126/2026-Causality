"""Compare compatible legacy and Full Optimal runs using the same report metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .collector import inspect_run
from .contracts import read_json


def compare(legacy, new):
    import numpy as np

    legacy, new = Path(legacy), Path(new)
    configurations = [read_json(root / "config.json") for root in (legacy, new)]
    ignored = {"out_dir", "device", "resume", "schema_version", "log_every"}
    configs = [{key: value for key, value in config.items() if key not in ignored}
               for config in configurations]
    configuration_differences = sorted(key for key in configs[0].keys() | configs[1].keys()
                                       if configs[0].get(key) != configs[1].get(key))
    def assignment_ids(root, time):
        with (root / f"assignments_{time}.csv").open(encoding="utf-8", newline="") as stream:
            return [row["spot_id"] for row in csv.DictReader(stream)]

    unit_order_matches = all(assignment_ids(legacy, time) == assignment_ids(new, time)
                             for time in ("t", "tp"))
    arrays = {}
    for name in ("maturity_t", "maturity_tp", "Z_micro_t", "Z_micro_tp", "PIJ_micro_train"):
        a, b = (np.load(root / f"{name}.npy", allow_pickle=False) for root in (legacy, new))
        matches = a.shape == b.shape and np.allclose(a, b, atol=1e-6, rtol=1e-5)
        arrays[name] = {"old_shape": a.shape, "new_shape": b.shape, "matches": bool(matches),
                        "max_absolute_error": float(np.max(np.abs(a - b))) if a.shape == b.shape else None}
    metrics = [inspect_run(root, {}) for root in (legacy, new)]
    thresholds = {"EI_micro_fixed": 2e-4, "trained_delta_EI": .01, "CQ_raw": .01,
                  "closure_JS_direct_bits": .01}
    differences = {key: {"old": metrics[0][key], "new": metrics[1][key],
                         "absolute_difference": abs(metrics[0][key] - metrics[1][key]),
                         "threshold": tolerance} for key, tolerance in thresholds.items()}
    comparable_checkpoints = all(metrics[0][key] == metrics[1][key] for key in (
        "loss_protocol", "selected_checkpoint", "strict_checkpoint_found", "best_joint_fallback_used"
    ))
    selected_epochs_match = metrics[0]["selected_epoch"] == metrics[1]["selected_epoch"]
    return {
        "passed": not configuration_differences and unit_order_matches and
        all(item["matches"] for item in arrays.values()) and comparable_checkpoints and
        all(item["absolute_difference"] <= item["threshold"] for item in differences.values()),
        "configuration_differences": configuration_differences, "unit_order_matches": unit_order_matches,
        "prepared_arrays": arrays, "differences": differences, "old_metrics": metrics[0],
        "new_metrics": metrics[1], "checkpoint_selection_matches": comparable_checkpoints,
        "selected_epochs_match": selected_epochs_match,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(args.legacy, args.new)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
