"""Run or re-render the separate Full Optimal natural and multiscale study."""

import argparse
from dataclasses import replace
from pathlib import Path
from shlex import join
import sys

from mignet_ce.downstream.formal_core_analysis import natural_analysis as formal
from mignet_ce.downstream.full_optimal.contracts import read_json, write_json
from mignet_ce.downstream.full_optimal.scheduler import output_lock

from .natural import load_dataset, run_natural
from .optimal import missing_optimal_inputs, run_optimal


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", required=True, choices=("plan", "factory-plan", "natural", "optimal", "render"))
    parser.add_argument("--config", type=Path, default=Path("configs/full_optimal/paper_study.json"))
    parser.add_argument("--data-base", type=Path, help="Override the configured data factory parent directory")
    parser.add_argument("--output-root", type=Path, default=Path("output/full_optimal_study"))
    parser.add_argument("--dataset", nargs="+", help="Limit input checks or computation to selected dataset IDs")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--cpu-workers", type=int, default=64)
    parser.add_argument("--reuse-optimal", type=Path, action="append", default=[],
                        help="Read a prior Full Optimal output root. Repeat for several roots.")
    parser.add_argument("--commot-reference-dir", type=Path, default=Path("COMMOT/reference/COMMOT"),
                        help="Reference path used in the optional factory commands")
    return parser


def _plan(datasets, output):
    ready = True
    for ds in datasets:
        cfg = ds.natural_config(output)
        natural_missing = {str(path) for path in formal.source_files(cfg).values() if not path.is_file()}
        training_missing = set(missing_optimal_inputs(ds)) - natural_missing
        print(f"{ds.id}: {'READY' if not (natural_missing or training_missing) else 'MISSING'} | "
              f"{', '.join(cfg.experiment.pair_labels)} | natural {ds.level_k} | prototypes {ds.prototype_k}")
        for name, missing in (("Natural and training", natural_missing), ("Training only", training_missing)):
            for path in sorted(missing):
                print(f"  {name}: {path}")
        ready = ready and not natural_missing and not training_missing
    return 0 if ready else 2


def _factory_plan(datasets, output, commot):
    work = output / "factory"
    for ds in datasets:
        if ds.cci_root != ds.root / "cci" or ds.grn_root != ds.root / "grn":
            raise ValueError(f"{ds.id}: the factory writes to canonical cci/ and grn/ directories")
        if not missing_optimal_inputs(ds):
            print(f"# {ds.id}: required inputs already exist")
            continue
        spec = replace(ds.spec, dataset_id=f"full_optimal_study_{ds.id}")
        profile = work / ds.id / "experiment.json"
        candidates = profile.with_name("candidates.json")
        write_json(profile, spec.to_dict())
        write_json(candidates, {spec.dataset_id: {"fine": [ds.level_k[0]], "coarse": [ds.level_k[1]]}})
        common = ["python", "-B", "-u", "data_factory/scripts/run_species_factory.py",
                  "--experiment-config", str(profile), "--k-candidates", str(candidates),
                  "--data-root", str(ds.root), "--existing-factory"]
        print(f"\n# {ds.id}")
        if any(not ds.paths("spot", time)["h5ad"].is_file() for time in spec.time_points):
            raw = ["--mouse-raw-root", str(ds.mouse_raw)] if ds.mouse_raw is not None else []
            print(join([*common, *raw, "--steps", "inputs", "--resume"]))
        print(join([*common, "--plan-r"]))
        print("# Copy each Rscript command printed above to the R terminal before running the next command.")
        print(join([*common, "--reference-root", str(ds.reference_root), "--commot-reference-dir", str(commot),
                    "--steps", "domains", "cci", "grn", "--domains-in-place", "--resume"]))


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    config = args.config.resolve()
    try:
        raw = read_json(config)
        base = args.data_base or Path(raw["data_base"])
        settings = raw["training"]
        datasets = [load_dataset(row, config, base, settings["prototype_k"]) for row in raw["datasets"]]
        if not datasets or len({ds.id for ds in datasets}) != len(datasets):
            raise ValueError("Configure at least one dataset, with unique IDs")
        if args.dataset:
            if args.stage == "render":
                raise ValueError("Render uses the full config to set the shared Direct JS axes")
            unknown = set(args.dataset) - {ds.id for ds in datasets}
            if unknown:
                raise ValueError(f"Unknown dataset(s): {', '.join(sorted(unknown))}")
            datasets = [ds for ds in datasets if ds.id in args.dataset]
        if args.stage == "plan":
            return _plan(datasets, output)
        with output_lock(output / ".study"):
            if args.stage == "factory-plan":
                _factory_plan(datasets, output, args.commot_reference_dir)
            elif args.stage == "natural":
                for dataset in datasets:
                    run_natural(dataset, output)
            elif args.stage == "optimal":
                run_optimal(datasets, output, settings, args.devices, args.cpu_workers,
                            [path.resolve() for path in args.reuse_optimal])
            else:
                from .plots import render
                render(datasets, output, settings)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        print(f"Full Optimal study: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
