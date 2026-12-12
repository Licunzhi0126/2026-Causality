"""Run end-to-end Formal Two-stage coarse graining from H5AD inputs."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import signal
import sys
import traceback
from uuid import uuid4

from .config import build_main_parser, load_experiments, resolve_training_profile
from .contracts import check_completed, read_json, seal, validate_h5ad, verify_stamps, write_json
from .task_planner import Task, build_tasks, code_version, describe_plan


def _dependency(spec):
    directory = Path(spec["directory"])
    result = check_completed(directory, spec["task_id"])
    if result is None:
        raise ValueError(f"Dependency is missing or invalid: {directory}")
    return directory, result


def _work(spec):
    directory = Path(spec["directory"])
    payload, kind = spec["payload"], spec["kind"]
    dependencies = [_dependency(value) for value in spec["dependencies"]]
    if kind == "validate":
        source = payload["h5ad"]
        verify_stamps([source])
        schema = validate_h5ad(source["path"], payload["counts_source"])
        write_json(directory / "sample.json", schema)
        return schema, ["sample.json"]
    if kind in ("cci", "grn"):
        from .network_builder import build_network

        return build_network(kind, payload, dependencies[0][1], directory, spec["tokens"])
    if kind == "maturity":
        from .maturity import build_maturity

        return build_maturity(payload, directory)
    if kind == "pair":
        from .preparation import prepare_pair

        return prepare_pair(payload, dependencies, directory)
    if kind == "train":
        from .training import run_training

        return run_training(payload, dependencies[0], directory, spec["device"], Path(spec["ready"]))
    raise ValueError(f"Unknown worker kind: {kind}")


def _worker(path):
    spec = read_json(path)
    try:
        result, files = _work(spec)
        seal(spec["directory"], spec["task"], result, files)
        return 0
    except Exception as error:
        message = str(error)
        oom = spec["device"] != "cpu" and "out of memory" in message.lower() and (
            "cuda" in message.lower() or "cublas" in message.lower()
        )
        write_json(Path(spec["directory"]) / "error.json",
                   {"kind": "cuda_oom" if oom else "error", "message": message})
        traceback.print_exc()
        return 1


def _dry_run(tasks):
    from .contracts import validate_cci, validate_grn

    checks = {}
    sizes = {}
    errors = []
    for task in tasks.values():
        payload = task.payload
        if task.kind == "validate":
            try:
                checks[task.key] = validate_h5ad(payload["h5ad"]["path"], payload["counts_source"])
                sizes[payload["h5ad"]["path"]] = len(checks[task.key]["units"])
            except (ValueError, OSError, ImportError) as error:
                errors.append(str(error))
        if task.kind not in ("cci", "grn"):
            continue
        inputs = checks.get(task.dependencies[0])
        if payload["problem"]:
            errors.append(payload["problem"])
        elif inputs is not None and payload["bundle"]:
            network = [item["path"] for item in payload["bundle"]]
            try:
                if task.kind == "cci":
                    validate_cci(network, inputs["units"])
                else:
                    validate_grn(network, inputs["genes"])
            except (ValueError, OSError, ImportError) as error:
                errors.append(str(error))
        elif not payload["bundle"]:
            reference = payload["reference"]
            if reference is not None and reference["sha256"] is None:
                errors.append(f"Missing species reference: {reference['path']}")
            if reference is None and task.kind == "cci" and payload["species"] != "mouse":
                errors.append(f"Generating CCI for {payload['species']} requires a species-specific LR table.")
            if reference is None and task.kind == "grn" and payload["regulator_mode"] == "tf_only":
                errors.append("GRN tf_only requires a species-specific TF table.")
    training = [task for task in tasks.values() if task.kind == "train"]
    print(f"Planned {len(training)} training task(s), {len(tasks) - len(training)} preparation task(s).")
    for task in tasks.values():
        data = task.payload
        if task.kind == "train":
            for name in ("source", "target"):
                size = sizes.get(data[name])
                if size is not None and data["k"] > size:
                    errors.append(f"Prototype K={data['k']} exceeds {size} units in {data[name]}.")
            print(f"{data['dataset_id']}/{data['input_scale']}: {data['source_time']} -> "
                  f"{data['target_time']}, K={data['k']}, seed={data['seed']}, "
                  f"feature_seed={data['feature_seed']}, epochs={data['epochs']}, "
                  f"stage1_ratio={data['stage1_ratio']:g}, repeat={data.get('repeat', 1)}")
        if task.kind in ("cci", "grn"):
            source = " / ".join(path["path"] for path in data["bundle"]) if data["bundle"] else "generate"
            print(f"  {data['dataset_id']}/{data['input_scale']}/{data['time']} {task.kind}: {source}")
    for error in dict.fromkeys(errors):
        print(error, file=sys.stderr)
    return int(bool(errors))


def _check_output_root(output):
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output root is not a directory: {output}")
    if not output.exists():
        return
    if (output / ".full_optimal.lock").is_file():
        return
    if any(output.iterdir()):
        raise ValueError(f"Use an empty directory or an existing Full Optimal output root: {output}")


def _uses_prototype_policy(tasks):
    return any(task.kind == "train" and "prototype_policy" in task.payload for task in tasks.values())


def _publish_reports(output, tasks, args):
    if getattr(args, "experiment", None) == "prototype" or _uses_prototype_policy(tasks):
        from ..prototype.report import publish

        publish(output, tasks, preparation_only=args.stage == "prepare")
    elif getattr(args, "experiment", None) is not None:
        from .sensitivity.convergence import publish

        publish(output, tasks, args.experiment)


def _collect_published(output, args):
    from .collector import collect
    from .scheduler import output_lock

    manifest = read_json(output / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported result manifest in {output}")
    include_pairs = getattr(args, "experiment", None) == "prototype" or any(
        row["kind"] == "train" and "prototype_policy" in row["payload"] for row in manifest["tasks"]
    )
    tasks = {}
    for row in manifest["tasks"]:
        if row["kind"] == "train" or (include_pairs and row["kind"] == "pair"):
            task = Task(**{**row, "directory": Path(row["directory"]).resolve()})
            if not task.directory.is_relative_to(output):
                raise ValueError(f"Task directory is outside the result root: {task.directory}")
            tasks[task.key] = task
    if not args.resume:
        raise ValueError("--stage collect requires existing artifacts and cannot use --no-resume.")
    if args.dry_run:
        print(f"Found {sum(task.kind == 'train' for task in tasks.values())} training task(s) in the result manifest.")
        return 0
    with output_lock(output):
        state_path = output / "execution.json"
        previous = read_json(state_path) if state_path.is_file() else {}
        if getattr(args, "recover_keff", False):
            from ..prototype.recovery import recover_keff_failures

            recover_keff_failures(tasks)
        states = {}
        for key, task in tasks.items():
            if task.kind != "train":
                continue
            if check_completed(task.directory, key) is not None:
                states[key] = previous.get(key, {"status": "reused"})
                if states[key]["status"] not in ("success", "reused"):
                    states[key] = {"status": "reused"}
            else:
                state = previous.get(key, {})
                states[key] = state if state.get("status") in ("blocked", "failed") else {"status": "pending"}
        result = collect(output, tasks, states)
        _publish_reports(output, tasks, args)
        if args.visualization != "none":
            from .render import render

            render(output, args.visualization)
        return int(any(result[name] for name in ("blocked", "failed", "pending")))


def _run(args):
    from .collector import collect
    from .scheduler import output_lock, schedule

    output = args.output_root.resolve()
    if args.stage == "collect":
        return _collect_published(output, args)
    experiments = load_experiments(args)
    if args.dry_run:
        return _dry_run(build_tasks(experiments, args, output))
    _check_output_root(output)
    root = output
    if not args.resume:
        if args.stage == "train":
            raise ValueError(f"--stage {args.stage} requires --resume to read existing artifacts.")
        output = output / "attempts" / uuid4().hex[:12]
        print(f"New attempt output: {output}", flush=True)
    tasks = build_tasks(experiments, args, output)
    with output_lock(root):
        manifest = {"schema_version": 1, "code_version": code_version(), "tasks": describe_plan(tasks)}
        write_json(output / "manifest.json", manifest)
        write_json(output / "resolved_config.json", {
            "options": vars(args), "output_root": output, "method": "formal_two_stage",
            "experiments": [asdict(experiment) for experiment in experiments],
        })
        states = schedule(output, tasks, args)
        write_json(output / "execution.json", states)
        if args.stage != "prepare":
            collect(output, tasks, states)
            _publish_reports(output, tasks, args)
            if args.visualization != "none":
                from .render import render

                render(output, args.visualization)
        elif getattr(args, "experiment", None) == "prototype" or _uses_prototype_policy(tasks):
            _publish_reports(output, tasks, args)
        return int(any(status["status"] in ("failed", "blocked", "pending") for status in states.values()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "--worker":
        return _worker(argv[1])
    parser = build_main_parser()
    args = parser.parse_args(argv)
    if args.stage != "collect":
        try:
            resolve_training_profile(args)
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(str(error))
    return run(args)


def run(args):
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        return _run(args)
    except KeyboardInterrupt:
        print("Full Optimal interrupted. Incomplete tasks are eligible for retry.", file=sys.stderr)
        return 130
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"Full Optimal: {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
