"""Replay Stage 2 stopping against saved per-epoch Prototype metrics."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from wyt_deltaei_coarse_grain.prototype_policy import Improvement, PrototypePolicy

from ..full_optimal.contracts import check_completed, read_json
from ..full_optimal.sensitivity.convergence import _read_history
from ..full_optimal.task_planner import REPO


def replay_stop(history, policy, cap):
    improvement = Improvement(policy.stage2_min_delta)
    for epoch, row in enumerate(history, 1):
        if row["stage2_strict_eligible"]:
            improvement.observe(epoch, row["I_retained"])
        if epoch >= cap:
            break
        if (improvement.plateau(epoch, policy.stage2_min, policy.stage2_patience, policy.check_every)
                and policy.stage2_stable(history[:epoch], epoch)):
            return epoch
    return None


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=REPO / "configs/full_optimal/prototype_unified.json")
    parser.add_argument("--prototype-k", type=int, nargs="+")
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    profile = read_json(args.profile)
    fraction = profile["prototype_policy"]["stage2_min_eligible_fraction"]
    selected_k = set(args.prototype_k or profile["prototype_k"])
    verified = 0
    for task in read_json(root / "manifest.json")["tasks"]:
        payload = task["payload"]
        if task["kind"] != "train" or payload["k"] not in selected_k:
            continue
        directory = Path(task["directory"]).resolve()
        if not directory.is_relative_to(root) or "prototype_policy" not in payload:
            parser.error(f"Invalid Prototype run path or policy: {directory}")
        if check_completed(directory, task["key"]) is None:
            print(f"Skipped unverified task {task['key']}")
            continue
        run = directory / "run"
        frame, boundary, summary = _read_history(run, payload, verified=True)
        policy = PrototypePolicy(**payload["prototype_policy"])
        candidate = replace(policy, stage2_min_eligible_fraction=fraction)
        candidate.validate(payload["k"], summary["stage1_epoch_cap"], summary["stage2_epoch_cap"])
        stage2 = frame.iloc[boundary:]
        columns = ["stage2_strict_eligible", "I_retained", "closure_quality", "delta_EI"]
        if (not stage2[columns[0]].isin([True, False]).all()
                or not np.isfinite(stage2[columns[1:]].to_numpy(dtype=float)).all()):
            parser.error(f"Invalid Stage 2 replay metrics: {run}")
        history = stage2[columns].to_dict("records")
        first_stop = replay_stop(history, candidate, summary["stage2_epoch_cap"])
        selected = summary["best_joint_epoch"] - boundary
        later_checkpoint = first_stop is not None and selected > first_stop
        print(f"{payload['dataset_id']} K={payload['k']} seed={payload['seed']} "
              f"observed={len(history)} original_stop={summary['stage2_stop_reason']} "
              f"min_eligible_fraction={fraction:g} replay_stop={first_stop or 'none_observed'} "
              f"selected={selected} selected_after_replay_stop={later_checkpoint}")
        verified += 1
    if not verified:
        parser.error(f"No verified Prototype histories for K={sorted(selected_k)} in {root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
