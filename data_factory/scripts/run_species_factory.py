"""Run the selected species factory with immutable inputs and audited resume."""
from pathlib import Path
import argparse
from contextlib import contextmanager
import csv
import json
import shlex
import shutil
import subprocess
import sys
from uuid import uuid4

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "data_factory" / "lib")]
from mignet_ce.io.experiment_spec import load_candidate_ks, load_experiment
from mignet_ce.io.organ_paths import sample_stem, seurat_k
from factory_common import RAW_E1S1_ROOT, raw_stage_path


SEURAT_SCRIPT = Path("data_factory/scripts/03_run_seurat_k40.R")
DOMAIN_OUTPUT_SUFFIXES = (".h5ad", "_spot_domain_map.csv", "_spots_with_domain.h5ad")


def layer_file(root, spec, layer, stage, suffix=".h5ad"):
    return root / layer / (spec.organs[0] if spec.output_layout == "nested" else "") / (sample_stem(layer, spec.organs[0], stage) + suffix)


def execution_log_path(root, spec, existing_factory=False):
    name = (f"species_factory_execution_{spec.dataset_id}.json" if existing_factory
            else "species_factory_execution.json")
    return root / "manifests" / name


def verified_spot_inputs(root, spec, *, existing_factory=False):
    from species_adapter import sha256

    journal = execution_log_path(root, spec, existing_factory)
    if not journal.is_file():
        raise ValueError(f"Build Spot inputs before registering independent Seurat: {journal}")
    log = json.loads(journal.read_text(encoding="utf-8"))
    if log["experiment"] != spec.metadata():
        raise ValueError(f"Spot inputs belong to a different profile: {journal}")
    mouse = spec.species == "mouse" and not spec.raw_files
    inputs = {}
    for stage in spec.time_points:
        spot = layer_file(root, spec, "spot", stage)
        key = f"inputs:spot:{stage}" if mouse or existing_factory else "inputs:spot"
        recorded = log["jobs"].get(key, {}).get("outputs", {}).get(str(spot.resolve()))
        if not recorded or not spot.is_file() or sha256(spot) != recorded:
            raise ValueError(f"Missing or changed verified Spot input: {spot}")
        inputs[spot.as_posix()] = recorded
    return inputs


def external_input_binding(root, spec):
    from species_adapter import sha256

    return {"experiment": spec.metadata(), "data_root": root.as_posix(),
            "spot_sha256": verified_spot_inputs(root, spec),
            "seurat_script_sha256": sha256(REPO / SEURAT_SCRIPT)}


def prepare_external_domains(root, spec, staging, layers):
    binding = external_input_binding(root, spec)
    staging.mkdir(parents=True, exist_ok=True)
    manifest = staging / "seurat_handoff.json"
    checksums = staging / "seurat_inputs.sha256"
    if not manifest.is_file() and any(path != checksums for path in staging.iterdir()):
        raise FileExistsError(f"Prepare the handoff in a new Seurat staging directory: {staging}")
    sums = f"{binding['seurat_script_sha256']}  {SEURAT_SCRIPT.as_posix()}\n" + "".join(
        f"{digest}  {path}\n" for path, digest in binding["spot_sha256"].items())
    for path, content in ((checksums, sums), (manifest, json.dumps(binding, indent=2) + "\n")):
        if path.is_file():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Existing Seurat handoff no longer matches these inputs: {path}")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
    print(f"[Seurat handoff] {checksums}: {len(spec.time_points)} verified Spot inputs", flush=True)
    print(f"[Seurat handoff] {len(layers) - 1} K values, {len(spec.time_points) * (len(layers) - 1)} jobs",
          flush=True)


def external_domain_outputs(root, spec, staging, tasks):
    manifest = staging / "seurat_handoff.json"
    if not manifest.is_file():
        raise ValueError(f"Prepare independent Seurat first: missing {manifest}")
    binding = external_input_binding(root, spec)
    if json.loads(manifest.read_text(encoding="utf-8")) != binding:
        raise ValueError(f"Seurat handoff does not match current Spot inputs and R script: {manifest}")
    return read_seurat_outputs(root, spec, staging, tasks)


def read_seurat_outputs(root, spec, output_root, tasks, *, allow_existing=False):
    reports = {}
    outputs = {}
    for layer, stage in tasks:
        manifests = output_root / "manifests"
        candidates = [manifests / f"domain_manifest_{layer}_{stage}.csv",
                      manifests / f"domain_manifest_{layer}.csv"]
        if allow_existing:
            candidates.insert(0, manifests / f"domain_manifest_{spec.organs[0]}_{layer}_{stage}.csv")
        report = next((candidate for candidate in candidates if candidate.is_file()), candidates[-1])
        if report not in reports:
            if report.is_file():
                with report.open(newline="", encoding="utf-8-sig") as stream:
                    reports[report] = list(csv.DictReader(stream))
            elif allow_existing:
                reports[report] = []
            else:
                raise FileNotFoundError(report)
        rows = [row for row in reports[report] if row.get("stage") == stage and row.get("organ") == spec.organs[0]]
        if len(rows) > 1 or (not rows and not allow_existing):
            raise ValueError(f"Expected one R result for {layer}/{stage}: {report}")
        spot = layer_file(root, spec, "spot", stage)
        domain = layer_file(output_root, spec, layer, stage)
        row = rows[0] if rows else None
        if row is not None:
            if row.get("status") != "written":
                raise ValueError(f"Seurat failed for {layer}/{stage}: {row.get('reason')}")
            k = seurat_k(layer)
            if (row.get("k") != str(k) or row.get("n_domains") != str(k)
                    or Path(row.get("input_file", "")).resolve() != spot.resolve()
                    or Path(row.get("output_file", "")).resolve() != domain.resolve()):
                raise ValueError(f"R manifest does not match the planned {layer}/{stage}: {report}")
        for suffix in DOMAIN_OUTPUT_SUFFIXES:
            path = layer_file(output_root, spec, layer, stage, suffix)
            if not path.is_file() or not path.resolve().is_relative_to(output_root):
                raise ValueError(f"Missing or invalid Seurat file: {path}")
        outputs[layer, stage] = (domain, row)
    return outputs


def list_r_commands(root, spec, layers):
    commands, issues = [], []
    for stage in spec.time_points:
        spot = layer_file(root, spec, "spot", stage)
        if not spot.is_file():
            issues.append(f"Missing Spot input: {spot}")
    for layer in layers[1:]:
        for stage in spec.time_points:
            paths = [layer_file(root, spec, layer, stage, suffix) for suffix in DOMAIN_OUTPUT_SUFFIXES]
            if all(path.is_file() for path in paths):
                continue
            if any(path.exists() for path in paths):
                issues.append(f"Incomplete Seurat outputs for {layer}/{stage}: {paths[0].parent}")
                continue
            commands.append(shlex.join(["Rscript", SEURAT_SCRIPT.as_posix(),
                                       "--spot-root", str(root / "spot"), "--output-root", str(root / layer),
                                       "--output-layout", spec.output_layout, "--k", str(seurat_k(layer)),
                                       "--sample-names", sample_stem("spot", spec.organs[0], stage),
                                       "--manifest-name", f"domain_manifest_{spec.organs[0]}_{layer}_{stage}.csv"]))
    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        return 2
    print("\n".join(commands) if commands else "# All requested Seurat files are present.", flush=True)
    return 0


def species_reference_issues(refs, spec, existing_factory):
    from species_adapter import sha256

    manifest = refs / "reference_manifest.json"
    required = ("lr_pairs.tsv", "tf_list.txt")
    issues = [f"Missing or empty species reference: {refs / name}" for name in required
              if not (refs / name).is_file() or not (refs / name).stat().st_size]
    if not manifest.is_file():
        return issues if existing_factory else [f"Prepare the curated LR/TF bundle first: {manifest}", *issues]
    ref = json.loads(manifest.read_text(encoding="utf-8"))
    previous = ref.get("experiment", {})
    profile = previous.get("profile", {})
    compatible = (profile.get("species") == spec.species and set(spec.organs) <= set(profile.get("organs", []))
                  and profile.get("gene_column") == spec.gene_column) if existing_factory else previous == spec.metadata()
    if ref.get("status") != "complete" or not compatible:
        issues.append("Reference bundle profile mismatch/incomplete")
    for name, digest in ref.get("outputs", {}).items():
        if existing_factory and name not in required:
            continue
        if not (refs / name).is_file() or sha256(refs / name) != digest:
            issues.append(f"Reference hash mismatch: {name}")
    return issues


def stage_external_domain(work, spec, layer, stage, source, row):
    output = layer_file(work, spec, layer, stage)
    output.parent.mkdir(parents=True)
    for artifact in (source, *sorted(source.parent.glob(f"{source.stem}_*"))):
        if artifact.is_file():
            shutil.copy2(artifact, output.parent / artifact.name)
    manifest = work / "manifests" / f"domain_manifest_{layer}_{stage}.csv"
    manifest.parent.mkdir()
    with manifest.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow({**row, "output_file": str(output)})


def validate_domain(root, spec, layer, stage, *, spot_root=None):
    import numpy as np
    import pandas as pd
    from species_adapter import ad
    spot = ad.read_h5ad(layer_file(spot_root or root, spec, "spot", stage))
    domain = ad.read_h5ad(layer_file(root, spec, layer, stage))
    frame = pd.read_csv(layer_file(root, spec, layer, stage, "_spot_domain_map.csv"), dtype=str)
    expected = seurat_k(layer)
    if domain.n_obs != expected or not domain.obs_names.is_unique:
        raise ValueError("Wrong domain count/IDs")
    if (not {"spot_id", "domain_id", "x", "y"} <= set(frame) or frame.spot_id.duplicated().any()
            or set(frame.spot_id) != set(spot.obs_names) or set(frame.domain_id) != set(domain.obs_names)):
        raise ValueError("Domain map does not cover the exact spot/domain axes")
    if not np.isfinite(frame[["x", "y"]].to_numpy(float)).all():
        raise ValueError("Domain map coordinates are not finite")
    if list(domain.var_names) != list(spot.var_names):
        raise ValueError("Seurat changed canonical gene IDs/order")
    def counts(a):
        return a.layers["counts"] if "counts" in a.layers else a.X
    import scipy.sparse as sp
    assignments = frame.set_index("spot_id").loc[spot.obs_names, "domain_id"]
    column = {value: i for i, value in enumerate(domain.obs_names)}
    membership = sp.csr_matrix((np.ones(spot.n_obs), (np.arange(spot.n_obs), assignments.map(column))),
                               shape=(spot.n_obs, domain.n_obs))
    difference = sp.csr_matrix(membership.T @ counts(spot) - counts(domain))
    if difference.nnz and not np.allclose(difference.data, 0, atol=1e-8):
        raise ValueError("Domain counts disagree with the actual member-spot sums")
    return {"stage": stage, "layer": layer, "n_domains": expected,
            "min_domain_spots": int(frame.domain_id.value_counts().min()),
            "max_domain_spots": int(frame.domain_id.value_counts().max())}


@contextmanager
def factory_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".species_factory.lock").open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another factory invocation is active in {root}") from exc
        yield


def audit_factory(root, spec, layers, *, existing_factory=False, include_developmental=True):
    from species_adapter import sha256

    journal = execution_log_path(root, spec, existing_factory)
    log = json.loads(journal.read_text(encoding="utf-8")) if journal.is_file() else {}
    jobs = log.get("jobs", {}) if log.get("experiment") == spec.metadata() else {}
    expected = {}
    mouse = spec.species == "mouse" and not spec.raw_files
    for stage in spec.time_points:
        spot = layer_file(root, spec, "spot", stage)
        expected.setdefault(f"inputs:spot:{stage}" if mouse or existing_factory else "inputs:spot", []).append(spot)
        for layer in layers:
            stem = sample_stem(layer, spec.organs[0], stage)
            if layer != "spot":
                expected[f"{layer}:{stage}"] = [layer_file(root, spec, layer, stage, suffix)
                                                for suffix in DOMAIN_OUTPUT_SUFFIXES]
            expected[f"cci:{layer}:{stage}"] = [root / "cci" / layer / (stem + suffix)
                                                 for suffix in ("_CCI_total.npz", "_index.tsv")]
            expected[f"grn:{layer}:{stage}"] = [root / "grn" / layer / stem / "grn_edges.csv"]
    if include_developmental:
        features = {name: value for key, job in jobs.items() if key.startswith("developmental")
                    for name, value in job.get("outputs", {}).items()}
        jobs["features"] = {"outputs": features}
        expected["features"] = [root / "developmental_features" / layer / f"{spec.organs[0]}_{stage}_features.csv"
                                for layer in layers for stage in spec.time_points]
    problems = []
    for key, paths in expected.items():
        recorded = jobs.get(key, {}).get("outputs", {})
        for path in paths:
            digest = recorded.get(str(path.resolve()))
            if not digest or not path.is_file() or sha256(path) != digest:
                problems.append(str(path))
    counts = {"spot": len(spec.time_points), "domains": (len(layers) - 1) * len(spec.time_points),
              "cci": len(layers) * len(spec.time_points), "grn": len(layers) * len(spec.time_points)}
    if include_developmental:
        counts["developmental"] = len(expected["features"])
    print(json.dumps({"status": "incomplete" if problems else "complete", "expected": counts,
                      "unverified_files": problems}, indent=2), flush=True)
    return 2 if problems else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--source-root", type=Path, help="Raw profile inputs when stored outside data-root")
    p.add_argument("--existing-factory", action="store_true",
                   help="Keep existing Spot, references and complete network files in a shared factory root")
    p.add_argument("--plan-r", action="store_true", help="Print R commands for missing Seurat samples")
    p.add_argument("--reference-root", type=Path)
    domain_options = p.add_mutually_exclusive_group()
    domain_options.add_argument("--external-domains-root", type=Path,
                                help="Shared R output directory. With domains, import and verify existing Seurat files")
    domain_options.add_argument("--domains-in-place", action="store_true",
                                help="Verify and register Seurat files already produced by R under data-root")
    p.add_argument("--k-candidates", type=Path, help="Dataset-specific fine/coarse candidate K lists")
    p.add_argument("--mouse-raw-root", type=Path, default=RAW_E1S1_ROOT)
    p.add_argument("--mouse-tf-source", type=Path,
                   help="Optional mouse TF list. By default all genes selected for mouse GRN are candidate regulators")
    p.add_argument("--commot-reference-dir", type=Path, default=REPO / "reference/COMMOT")
    p.add_argument("--stage-id", nargs="+", help="Limit inputs/domains/CCI/GRN to these stages")
    p.add_argument("--layer", nargs="+", help="Limit domains/CCI/GRN to these layers")
    p.add_argument("--steps", nargs="+", choices=("inputs", "prepare_domains", "domains", "cci", "grn", "developmental"),
                   default=["inputs", "domains", "cci", "grn", "developmental"])
    p.add_argument("--rscript", default="Rscript")
    p.add_argument("--r-conda-env", help="Run Rscript through conda run in this environment")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--grn-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--audit", action="store_true", help="Verify the full candidate build without writing")
    a = p.parse_args()
    spec = load_experiment(a.experiment_config)
    if len(spec.organs) != 1:
        p.error("The factory expects one scope per profile")
    mouse = spec.species == "mouse" and not spec.raw_files
    ks = load_candidate_ks(a.k_candidates, spec) if a.k_candidates else ((150,), (40,))
    layers = ("spot", *(f"seurat_k{k}" for group in ks for k in group))
    requested = tuple(a.layer or layers)
    stages = tuple(a.stage_id or spec.time_points)
    root = a.data_root.resolve()
    source_root = (a.source_root or root).resolve()
    if (a.existing_factory or a.plan_r) and not a.k_candidates:
        p.error("--existing-factory and --plan-r require --k-candidates")
    if a.existing_factory and a.external_domains_root is not None:
        p.error("Use --domains-in-place with an existing factory")
    if a.plan_r:
        return list_r_commands(root, spec, layers)
    if a.external_domains_root is not None:
        a.external_domains_root = a.external_domains_root.resolve()
        protected = (root / name for name in ("spot", "cci", "grn", "manifests", "developmental_features",
                                             ".factory_work", *layers[1:]))
        if root.is_relative_to(a.external_domains_root) or any(
                a.external_domains_root.is_relative_to(path) for path in protected):
            p.error("Use a separate Seurat staging directory with --external-domains-root")
        if not a.k_candidates:
            p.error("--external-domains-root requires --k-candidates")
    if a.audit:
        if not a.k_candidates or a.layer or a.stage_id:
            p.error("--audit expects the full candidate profile")
        return audit_factory(root, spec, layers, existing_factory=a.existing_factory,
                             include_developmental="developmental" in a.steps)
    if len(set(requested)) != len(requested) or not set(requested) <= set(layers):
        p.error(f"Select unique layers from {layers}")
    if len(set(stages)) != len(stages) or not set(stages) <= set(spec.time_points):
        p.error(f"Select unique stages from {spec.time_points}")
    if "developmental" in a.steps and (a.layer or a.stage_id):
        p.error("Developmental features require the full time and layer configuration")
    if "inputs" in a.steps and a.stage_id and not mouse:
        p.error("Species inputs must be prepared for the full profile")
    if "prepare_domains" in a.steps and (a.external_domains_root is None or "domains" in a.steps
                                        or a.layer or a.stage_id):
        p.error("prepare_domains requires --external-domains-root and the full profile, before domains")
    if a.domains_in_place and (not a.k_candidates or "domains" not in a.steps or "inputs" in a.steps):
        p.error("--domains-in-place requires --k-candidates and the domains step after Spot and R")
    refs = a.reference_root or root / "references"
    raw_stages = stages if not a.existing_factory else tuple(
        stage for stage in stages if "inputs" in a.steps and not layer_file(root, spec, "spot", stage).is_file())
    raw_inputs = ([raw_stage_path(a.mouse_raw_root, stage) for stage in raw_stages] if mouse
                  else [source_root / spec.raw_files[stage] for stage in raw_stages])
    issues = [f"Missing raw input: {path}" for path in raw_inputs if not path.is_file()]
    r_command = (["conda", "run", "--no-capture-output", "-n", a.r_conda_env] if a.r_conda_env else [])
    r_command += [a.rscript]
    domain_mode = None
    if "domains" in a.steps:
        domain_mode = "in_place" if a.domains_in_place else "external_r" if a.external_domains_root else "managed_r"
    run_r = domain_mode == "managed_r"
    if run_r and not shutil.which(r_command[0]):
        issues.append(f"Executable not found: {r_command[0]}")
    elif run_r:
        probe = subprocess.run([*r_command, "--vanilla", "-e",
            'p<-c("Seurat","zellkonverter","SingleCellExperiment"); b<-p[!sapply(p,requireNamespace,quietly=TRUE)]; '
            'if(length(b)){cat(paste(b,collapse=", "));quit(status=2)}'], capture_output=True, text=True)
        if probe.returncode:
            issues.append("Missing R dependencies: " + (probe.stdout.strip() or probe.stderr.strip()))
    mouse_lr = a.commot_reference_dir / "commot/preprocessing/_data/LRdatabase/CellPhoneDB_v4.0/CellPhoneDBv4.0.mouse.csv"
    if mouse and "cci" in a.steps and not mouse_lr.is_file():
        issues.append(f"Mouse CellPhoneDB reference not found: {mouse_lr}")
    if mouse and "grn" in a.steps and a.mouse_tf_source is not None and not a.mouse_tf_source.is_file():
        issues.append(f"Mouse TF list not found: {a.mouse_tf_source}")
    if not mouse and set(a.steps) & {"cci", "grn"}:
        issues.extend(species_reference_issues(refs, spec, a.existing_factory))
    jobs = {step: [[layer, stage] for layer in requested for stage in stages
                   if step != "domains" or layer != "spot"]
            for step in a.steps if step in ("domains", "cci", "grn")}
    upstream_spots = set(stages) if "inputs" in a.steps else set()
    upstream_domains = {tuple(task) for task in jobs.get("domains", [])}
    required = {("spot", stage) for _, stage in upstream_domains}
    required.update(tuple(task) for step in ("cci", "grn") for task in jobs.get(step, []))
    if "developmental" in a.steps:
        required.update((layer, stage) for layer in layers for stage in spec.time_points)
    if "prepare_domains" in a.steps:
        required.update(("spot", stage) for stage in spec.time_points)
    if a.existing_factory and "inputs" not in a.steps:
        required.update(("spot", stage) for stage in stages)
    for layer, stage in sorted(required):
        if (layer == "spot" and stage in upstream_spots) or (layer, stage) in upstream_domains:
            continue
        path = layer_file(root, spec, layer, stage)
        if not path.is_file():
            issues.append(f"Missing prerequisite H5AD: {path}")
    if a.dry_run and domain_mode in ("in_place", "external_r") and not issues:
        try:
            if a.domains_in_place:
                if not a.existing_factory:
                    verified_spot_inputs(root, spec)
                read_seurat_outputs(root, spec, root, jobs["domains"], allow_existing=a.existing_factory)
            else:
                external_domain_outputs(root, spec, a.external_domains_root, jobs["domains"])
        except (OSError, ValueError) as exc:
            issues.append(str(exc))
    plan = {"experiment": spec.metadata(), "data_root": str(root), "reference_root": str(refs),
            "steps": a.steps, "issues": issues, "expected_layer_samples": len(requested) * len(stages),
            "layers": list(requested), "time_points": list(stages), "network_and_domain_jobs": jobs,
            "domain_mode": domain_mode,
            "external_domains_root": str(a.external_domains_root) if a.external_domains_root else None,
            "status": "dry_run" if a.dry_run else "preflight"}
    if mouse and "grn" in a.steps:
        plan["grn_regulators"] = "all_selected_genes" if a.mouse_tf_source is None else "mouse_tf_list_with_legacy_fallback"
    print(json.dumps(plan, indent=2), flush=True)
    if a.dry_run or issues:
        return 2 if issues else 0
    with factory_lock(root):
        return run_steps(a, spec, root, refs, layers, stages, jobs, r_command, mouse_lr)


def run_steps(a, spec, root, refs, layers, stages, jobs, r_command, mouse_lr):
    from species_adapter import prepare_inputs, read_counts, sha256, write_spot_sample, ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    mouse = spec.species == "mouse" and not spec.raw_files
    all_mouse_regulators = mouse and a.mouse_tf_source is None
    existing_factory = getattr(a, "existing_factory", False)
    source_root = (a.source_root or root).resolve()
    ref_manifest = refs / "reference_manifest.json"
    log_path = execution_log_path(root, spec, existing_factory)
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {"experiment": spec.metadata(), "jobs": {}}
    if log["experiment"] != spec.metadata() or (log_path.exists() and not a.resume):
        raise ValueError("Existing factory log requires matching --resume")
    if a.k_candidates and not existing_factory and not log_path.exists() and any((root / name).exists() for name in (
            "spot", "cci", "grn", "developmental_features", *layers[1:])):
        raise FileExistsError("Start the candidate factory with a clean output tree and run inputs first")

    def save_log():
        # The execution journal is mutable; raw inputs and completed outputs are immutable.
        log_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = log_path.with_suffix(".json.part")
        temporary.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        temporary.replace(log_path)

    def execute(key, inputs, outputs, run, validate=None, *, staged=False, parameters=None):
        signature = {str(path.resolve()): sha256(path) for path in inputs}
        old = log["jobs"].get(key)
        if old and not old.get("pending"):
            if (old["inputs"] != signature or old.get("parameters") != parameters or any(
                    not q.is_file() or old["outputs"].get(str(q.resolve())) != sha256(q) for q in outputs)):
                if existing_factory:
                    raise ValueError(f"Stale/incomplete factory outputs: {key}; check files in {root}")
                raise ValueError(f"Stale/incomplete factory outputs: {key}; preserve them and use a new data-root")
            if validate:
                validate(root)
            print(f"[reuse] {key}", flush=True)
            return
        if old is None:
            if run is not None and any(q.exists() for q in outputs):
                raise FileExistsError(f"Unverified partial/existing job: {key}")
            print(f"[{'register' if run is None else 'run'}] {key}", flush=True)
            work = root / ".factory_work" / uuid4().hex if staged else root
            if run is not None:
                run(work)
            qc = validate(work) if validate else None
            old = {"inputs": signature, "parameters": parameters, "qc": qc}
            if staged:
                for report in (work / "manifests").glob("*.csv"):
                    contents = report.read_text(encoding="utf-8")
                    report.write_text(contents.replace(str(work), str(root)).replace(
                        work.as_posix(), root.as_posix()), encoding="utf-8")
                for q in outputs:
                    if not (work / q.relative_to(root)).is_file():
                        raise ValueError(f"Task did not produce {q}: {key}")
                publish = {p.relative_to(work).as_posix(): sha256(p) for p in work.rglob("*")
                           if p.is_file() and p.name != "skipped_jobs.csv"}
                for relative in publish:
                    if (root / relative).exists():
                        raise FileExistsError(root / relative)
                old["pending"] = {"work": work.relative_to(root).as_posix(), "files": publish}
            else:
                old["outputs"] = {str(q.resolve()): sha256(q) for q in outputs}
            log["jobs"][key] = old
            save_log()
        pending = old.get("pending")
        if pending is None:
            return
        if old["inputs"] != signature or old.get("parameters") != parameters:
            raise ValueError(f"Inputs changed during task publication: {key}")
        work = (root / pending["work"]).resolve()
        if not work.is_relative_to(root / ".factory_work"):
            raise ValueError(f"Invalid pending task directory: {work}")
        published = {}
        for relative, digest in pending["files"].items():
            source, target = work / relative, root / relative
            if not source.resolve().is_relative_to(work) or not target.resolve().is_relative_to(root):
                raise ValueError(f"Invalid pending artifact: {relative}")
            if target.exists():
                if source.exists() or sha256(target) != digest:
                    raise ValueError(f"Conflicting pending output: {target}")
            else:
                if not source.is_file() or sha256(source) != digest:
                    raise ValueError(f"Missing/corrupt pending output: {source}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
            published[str(target.resolve())] = digest
        old["outputs"] = published
        old.pop("pending")
        save_log()

    def extract_mouse_spot(work, stage):
        subprocess.run([sys.executable, "-B", str(REPO / "data_factory/scripts/01_extract_organ_spots.py"),
                        "--input-root", str(a.mouse_raw_root), "--output-root", str(work),
                        "--stages", stage, "--organs", spec.organs[0]], check=True, cwd=REPO)
        generated = layer_file(work, spec, "spot", stage)
        if not generated.is_file():
            raise ValueError(f"Mouse spot extraction produced no sample: {stage}")
        suffix = f"{spec.organs[0]}_{stage}" if existing_factory else stage
        (work / "manifests/extraction_manifest.csv").rename(work / f"manifests/extraction_manifest_{suffix}.csv")

    if existing_factory:
        for stage in stages:
            output = layer_file(root, spec, "spot", stage)
            key = f"inputs:spot:{stage}"
            recorded = log["jobs"].get(key)
            if output.exists() and (recorded is None or not recorded.get("pending")):
                def validate_spot(work):
                    path = layer_file(work, spec, "spot", stage)
                    spot = ad.read_h5ad(path, backed="r")
                    try:
                        if not spot.n_obs or not spot.n_vars or not spot.obs_names.is_unique or not spot.var_names.is_unique:
                            raise ValueError(f"Invalid or empty Spot H5AD: {path}")
                        return {"n_spots": spot.n_obs, "n_genes": spot.n_vars}
                    finally:
                        spot.file.close()
                inputs = [Path(name) for name in recorded["inputs"]] if recorded else []
                execute(key, inputs, [output], None, validate_spot)
                continue
            if "inputs" not in a.steps:
                raise ValueError(f"Prepare the missing Spot first: {output}")
            source = (raw_stage_path(a.mouse_raw_root, stage) if mouse else
                      source_root / spec.raw_files[stage])
            def create_missing_spot(work):
                if mouse:
                    extract_mouse_spot(work, stage)
                else:
                    write_spot_sample(read_counts(source, spec), spec, stage, source, sha256(source),
                                      layer_file(work, spec, "spot", stage))
            execute(key, [source], [output], create_missing_spot, staged=True)
    elif "inputs" in a.steps:
        if mouse:
            for stage in stages:
                source = raw_stage_path(a.mouse_raw_root, stage)
                output = layer_file(root, spec, "spot", stage)
                execute(f"inputs:spot:{stage}", [source], [output],
                        lambda work: extract_mouse_spot(work, stage), staged=True)
        elif a.k_candidates:
            manifest = Path("manifests/species_input_manifest.json")
            outputs = [layer_file(root, spec, "spot", stage) for stage in spec.time_points]
            def materialize(work):
                report = prepare_inputs(spec, work, source_root=source_root)
                for sample in report["samples"]:
                    sample["output"] = str(layer_file(root, spec, "spot", sample["stage"]))
                (work / manifest).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
            execute("inputs:spot", [source_root / spec.raw_files[stage] for stage in spec.time_points],
                    [*outputs, root / manifest], materialize, staged=True)
        else:
            prepare_inputs(spec, root, resume=a.resume, source_root=source_root)
    external_root = getattr(a, "external_domains_root", None)
    in_place = getattr(a, "domains_in_place", False)
    if "prepare_domains" in a.steps:
        prepare_external_domains(root, spec, external_root, layers)
    if "domains" in a.steps:
        r_script = REPO / SEURAT_SCRIPT
        script_hash = sha256(r_script) if a.k_candidates and not in_place else None
        external = external_domain_outputs(root, spec, external_root, jobs["domains"]) if external_root else {}
        if in_place:
            if not existing_factory:
                verified_spot_inputs(root, spec)
            read_seurat_outputs(root, spec, root, jobs["domains"], allow_existing=existing_factory)
        for layer, stage in jobs["domains"]:
            k = seurat_k(layer)
            key = f"{layer}:{stage}"
            spot = layer_file(root, spec, "spot", stage)
            outputs = [layer_file(root, spec, layer, stage, suffix) for suffix in DOMAIN_OUTPUT_SUFFIXES]
            if in_place:
                recorded = log["jobs"].get(key)
                parameters = (recorded.get("parameters") if recorded and not recorded.get("pending")
                              else {"target_k": k, "seurat_source": "in_place"})
                execute(key, [spot], outputs, None, lambda work: validate_domain(work, spec, layer, stage),
                        parameters=parameters)
                continue
            def cluster(work):
                if external_root:
                    stage_external_domain(work, spec, layer, stage, *external[layer, stage])
                    return
                command = [*r_command, str(r_script),
                       "--spot-root", str(root / "spot"), "--output-root", str(work / layer),
                       "--output-layout", spec.output_layout, "--k", str(k),
                       "--sample-names", sample_stem("spot", spec.organs[0], stage),
                       "--manifest-name", f"domain_manifest_{layer}_{stage}.csv"]
                subprocess.run(command, check=True, cwd=REPO)
            parameters = {"target_k": k, "seurat_script_sha256": script_hash} if script_hash else None
            if external_root:
                parameters["external_seurat_root"] = external_root.as_posix()
            execute(key, [spot], outputs,
                    cluster, lambda work: validate_domain(work, spec, layer, stage, spot_root=root),
                    staged=True, parameters=parameters)
    for step in ("cci", "grn"):
        if step not in a.steps:
            continue
        for layer, stage in jobs[step]:
            stem = sample_stem(layer, spec.organs[0], stage)
            h5ad = layer_file(root, spec, layer, stage)
            output = root / step / layer
            scope = f"{spec.organs[0]}_" if existing_factory else ""
            manifest_name = f"{step}_manifest_{scope}{layer}_{stage}.csv"
            if step == "cci":
                from commot_layer_runner import run_commot_layer
                outputs = [output / (stem + suffix) for suffix in ("_CCI_total.npz", "_index.tsv")]
                def run(work):
                    run_commot_layer(root / layer, work / step / layer, "spot" if layer == "spot" else "domain",
                        manifest_name, commot_reference_dir=a.commot_reference_dir,
                        workers=a.workers, manifest_root=work / "manifests", sample_names=[stem],
                        dis_thr=spec.distance_threshold, species=spec.species,
                        lr_table=None if mouse else refs / "lr_pairs.tsv",
                        min_cell_pct=spec.min_cell_pct, expression_layer=None if mouse else "counts")
                def validate(work):
                    units = ad.read_h5ad(h5ad, backed="r")
                    try:
                        mat = sp.load_npz(work / outputs[0].relative_to(root))
                        idx = pd.read_csv(work / outputs[1].relative_to(root), sep="\t", dtype=str).iloc[:, 0]
                        if (mat.shape != (units.n_obs, units.n_obs) or list(idx) != list(units.obs_names)
                                or not np.isfinite(mat.data).all() or np.any(mat.data < 0) or not np.any(mat.data > 0)):
                            raise ValueError("Invalid/empty CCI or index mismatch")
                        return {"n_units": units.n_obs, "nnz": int(mat.nnz), "total_weight": float(mat.sum()),
                                "zero_sender_fraction": float(np.mean(np.asarray(mat.sum(axis=1)).ravel() == 0)),
                                "zero_receiver_fraction": float(np.mean(np.asarray(mat.sum(axis=0)).ravel() == 0)),
                                "weak_components": int(sp.csgraph.connected_components(
                                    mat, directed=True, connection="weak", return_labels=False))}
                    finally:
                        units.file.close()
            else:
                from grn_layer_runner import run_grn_layer
                outputs = [output / stem / "grn_edges.csv"]
                def run(work):
                    run_grn_layer(root / layer, work / step / layer, manifest_name,
                        sample_names=[stem], threads=a.grn_threads,
                        tf_list=a.mouse_tf_source if mouse else refs / "tf_list.txt",
                        strict_tf=not mouse, manifest_root=work / "manifests",
                        all_genes_as_regulators=all_mouse_regulators)
                def validate(work):
                    edges = work / outputs[0].relative_to(root)
                    frame = pd.read_csv(edges)
                    if frame.empty or not {"regulator", "target", "weight"} <= set(frame):
                        raise ValueError("Invalid/empty GRN")
                    if not np.isfinite(frame.weight).all() or (frame.weight < 0).any():
                        raise ValueError("Invalid GRN weights")
                    units = ad.read_h5ad(h5ad, backed="r")
                    try:
                        if not (set(frame.regulator) | set(frame.target)) <= set(units.var_names):
                            raise ValueError("GRN gene IDs do not match canonical expression genes")
                    finally:
                        units.file.close()
                    curated = (None if mouse else {g.strip().upper() for g in
                               (refs / "tf_list.txt").read_text(encoding="utf-8").splitlines() if g.strip()})
                    if curated is not None and not set(frame.regulator.str.upper()) <= curated:
                        raise ValueError("GRN includes regulators outside the curated TF list")
                    qc = {"n_edges": len(frame), "n_regulators": frame.regulator.nunique(),
                          "n_targets": frame.target.nunique(), "strict_species_tf": not mouse}
                    if all_mouse_regulators:
                        summary = edges.with_name("grn_summary.tsv")
                        if summary.is_file() or work != root:
                            stats = pd.read_csv(summary, sep="\t")
                            if len(stats) != 1 or stats["total_genes"].iloc[0] != stats["regulators_used"].iloc[0]:
                                raise ValueError(f"GRN did not use all selected genes as candidate regulators: {summary}")
                            qc["candidate_regulators"] = int(stats["regulators_used"].iloc[0])
                    return qc
            if mouse:
                if step == "cci":
                    reference_inputs = [mouse_lr]
                else:
                    reference_inputs = [a.mouse_tf_source] if a.mouse_tf_source is not None else []
            else:
                reference_inputs = [refs / ("lr_pairs.tsv" if step == "cci" else "tf_list.txt")]
                if ref_manifest.is_file():
                    reference_inputs.insert(0, ref_manifest)
            key = f"{step}:{layer}:{stage}"
            register = existing_factory and all(path.is_file() for path in outputs)
            parameters = {"regulator_mode": "all_selected_genes"} if step == "grn" and all_mouse_regulators else None
            execute(key, [h5ad, *reference_inputs], outputs, None if register else run, validate,
                    staged=not register, parameters=parameters)
    if "developmental" in a.steps:
        from mignet_ce.io.developmental_feature_builder import DevelopmentalFeatureBuildConfig, build_developmental_features
        outputs = [root / "developmental_features" / layer / f"{spec.organs[0]}_{t}_features.csv"
                   for layer in layers for t in spec.time_points]
        inputs = [layer_file(root, spec, layer, t) for layer in layers for t in spec.time_points]
        inputs += [layer_file(root, spec, layer, t, "_spot_domain_map.csv") for layer in layers[1:] for t in spec.time_points]
        previous_features = {path: digest for key, job in log["jobs"].items() if key.startswith("developmental")
                             for path, digest in job.get("outputs", {}).items()}
        for path in outputs:
            digest = previous_features.get(str(path.resolve()))
            if digest is not None and (not path.is_file() or sha256(path) != digest):
                raise ValueError(f"Stale developmental output {path}")
        new_layers = tuple(layer for layer in layers if any(
            str((root / "developmental_features" / layer / f"{spec.organs[0]}_{t}_features.csv").resolve()) not in previous_features
            for t in spec.time_points))
        if new_layers:
            missing_outputs = [path for path in outputs if path.parent.name in new_layers]
            key = "developmental" if not previous_features else "developmental:" + ",".join(new_layers)
            spot_features = [p for p in outputs if p.parent.name == "spot"] if "spot" not in new_layers else []
            def build_developmental(work):
                copies = []
                for path in spot_features:
                    copy = work / path.relative_to(root)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, copy)
                    copies.append(copy)
                feature_root = work / "developmental_features"
                build_developmental_features(DevelopmentalFeatureBuildConfig(
                    root, feature_root, organs=spec.organs, time_points=spec.time_points, layers=new_layers))
                for copy in copies:
                    copy.unlink()
                if previous_features:
                    report = feature_root / "manifest/developmental_features_manifest.csv"
                    report.rename(report.with_name("developmental_features_" + "_".join(new_layers) + ".csv"))
            execute(key, [*inputs, *spot_features], missing_outputs, build_developmental,
                    staged=bool(a.k_candidates))
    log["status"] = "selected_steps_complete"
    save_log()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
