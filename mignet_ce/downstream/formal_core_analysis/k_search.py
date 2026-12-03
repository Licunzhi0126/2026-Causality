"""Run the fixed-alpha natural experiment for configured Seurat candidates."""

from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from mignet_ce.io.experiment_spec import guard_output_profile, load_candidate_ks
from .natural_analysis import (
    CQ_FILE, EI_FILE, NaturalAnalysisConfig, _measure, _sha256, inspect_source_inputs,
    source_fingerprints,
)
from .plots import draw_natural_figure, save_natural_table
from .tables import NATURAL_TABLE, build_ei_grid, build_natural_report_grid, natural_hierarchies


PROTOCOL = "formal_core_natural_k_search_v1"


def valid_k_combinations(groups):
    return tuple((fine, coarse) for fine, coarse in product(*groups) if fine > coarse)


def summarize_candidates(ei: pd.DataFrame, experiment, groups):
    pairs = experiment.pair_labels
    candidates = {f"seurat_k{k}": (group, k)
                  for group, group_ks in zip(("Level 1", "Level 2"), groups) for k in group_ks}
    wide = ei.pivot(index="time_pair", columns="layer", values="EI_bits")
    if set(pairs) != set(wide.index) or set(wide.columns) != {"spot", *candidates}:
        raise ValueError("Candidate EI does not cover exactly the planned pairs and layers")
    wide = wide.loc[list(pairs)]
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Missing or non-finite candidate EI")
    delta = wide.loc[:, list(candidates)].sub(wide["spot"], axis=0)
    adjacent = {f"{t}->{tp}" for t, tp in zip(experiment.time_points, experiment.time_points[1:])}
    rows = []
    for pair in pairs:
        for layer, (group, k) in candidates.items():
            rows.append({"time_pair": pair, "adjacent": pair in adjacent, "level": group, "K": k,
                         "EI_spot_bits": wide.at[pair, "spot"], "EI_K_bits": wide.at[pair, layer],
                         "delta_EI_bits": delta.at[pair, layer]})
    scores = []
    for fine, coarse in valid_k_combinations(groups):
        gains = delta[[f"seurat_k{fine}", f"seurat_k{coarse}"]]
        both = gains.gt(0).all(axis=1)
        stepwise = both & gains.iloc[:, 1].gt(gains.iloc[:, 0])
        near = [pair for pair in pairs if pair in adjacent]
        scores.append({"fine_K": fine, "coarse_K": coarse, "time_pairs": len(pairs),
                       "joint_positive_pairs": int(both.sum()), "joint_positive_fraction": float(both.mean()),
                       "stepwise_positive_pairs": int(stepwise.sum()), "adjacent_pairs": len(near),
                       "adjacent_joint_positive_pairs": int(both.loc[near].sum()),
                       "mean_spot_relative_delta_EI_bits": gains.to_numpy().mean()})
    ranked = pd.DataFrame(scores).sort_values(
        ["joint_positive_pairs", "mean_spot_relative_delta_EI_bits", "fine_K", "coarse_K"],
        ascending=[False, False, True, True], ignore_index=True)
    ranked["selected"] = ranked.index == 0
    best = ranked.iloc[0]
    ties = ranked.joint_positive_pairs.eq(best.joint_positive_pairs) & ranked.mean_spot_relative_delta_EI_bits.eq(
        best.mean_spot_relative_delta_EI_bits)
    ranked["tied_with_best"] = ties
    return pd.DataFrame(rows), ranked, ("spot", f"seurat_k{int(best.fine_K)}", f"seurat_k{int(best.coarse_K)}")


def save_candidate_heatmap(detail: pd.DataFrame, experiment, path: Path) -> None:
    import matplotlib.pyplot as plt

    pairs = experiment.pair_labels
    columns = list(dict.fromkeys(detail.K))
    values = detail.pivot(index="time_pair", columns="K", values="delta_EI_bits").loc[list(pairs), columns]
    bound = max(float(np.abs(values.to_numpy()).max()), 1e-6)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.05 * len(columns)), max(4.1, .36 * len(pairs) + 2.2)),
                           layout="constrained")
    image = ax.imshow(values, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    totals = values.gt(0).sum(axis=0)
    ax.set_xticks(range(len(columns)), [f"K{k}\n{totals[k]}/{len(pairs)} positive" for k in columns])
    ax.set_yticks(range(len(pairs)), [
        " → ".join(experiment.stage_labels[stage] for stage in pair.split("->"))
        for pair in pairs])
    for row, numbers in enumerate(values.to_numpy()):
        for column, value in enumerate(numbers):
            ax.text(column, row, f"{value:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > .6 * bound else "#1c2835")
    ax.set_title(f"{experiment.organ_labels[experiment.organs[0]]} · Candidate scales")
    fig.colorbar(image, ax=ax, label="ΔEI relative to Spot (bits)")
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def run_search(args) -> int:
    spec = args.experiment
    if (args.stage != "natural" or spec is None or len(args.organs) != 1
            or args.sensitivity_root is not None or args.skip_render):
        raise ValueError("--k-candidates requires --stage natural, one scope and an experiment config")
    groups = load_candidate_ks(args.k_candidates, spec)
    combinations = valid_k_combinations(groups)
    layers = ("spot", *(f"seurat_k{k}" for group in groups for k in group))
    out = args.output_root
    cfg = NaturalAnalysisConfig(
        args.data_root, out, args.grn_root, args.cci_root, organ=args.organs[0], alpha=args.alpha,
        pairs=spec.pairs, layers=layers, experiment=spec,
    )
    settings = {"configuration": cfg.scientific_config(), "fine": list(groups[0]),
                "coarse": list(groups[1]), "figure_pair": args.figure_pair}
    guard_output_profile(out, spec)
    source = inspect_source_inputs(cfg, figure_pair=args.figure_pair, check_candidate_sizes=True)
    plan = {"status": "dry_run" if args.dry_run else "preflight", "protocol": PROTOCOL,
            "experiment": spec.metadata(), "layers": list(layers), "pairs": list(spec.pair_labels),
            "expected_candidate_ei_rows": len(layers) * len(spec.pairs),
            "expected_combinations": len(combinations), "inputs": source}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run or not source["ready"]:
        return 0 if source["ready"] else 2

    fingerprints = source_fingerprints(cfg)
    manifest_path = out / "natural_output_manifest.json"
    if manifest_path.is_file():
        if not args.resume:
            raise FileExistsError(f"Use --resume to validate the completed run at {out}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("status"), previous.get("protocol"), previous.get("settings"), previous.get("inputs")) != (
                "natural_complete", PROTOCOL, settings, fingerprints):
            raise ValueError("Natural settings or inputs changed. Use a new output directory")
        for relative, digest in previous["outputs"].items():
            if _sha256(out / relative) != digest:
                raise ValueError(f"Natural output hash mismatch: {out / relative}")
        print(f"Validated completed natural results: {out}", flush=True)
        return 0
    if out.exists():
        raise FileExistsError(f"Incomplete natural output already exists: {out}")

    ei, cq = _measure(cfg, macro_pairs=[(f"seurat_k{fine}", f"seurat_k{coarse}")
                                        for fine, coarse in combinations])
    detail, ranked, selected = summarize_candidates(ei, spec, groups)
    selected_ei = ei.loc[ei.layer.isin(selected)]
    selected_cq = cq.loc[cq.hierarchy.isin(natural_hierarchies(selected))]
    main_table = build_natural_report_grid(selected_cq.assign(organ=cfg.organ), organs=(cfg.organ,),
                                           experiment=spec, layers=selected)
    ei_grid = build_ei_grid(selected_ei, require_k10=False, pairs=spec.pair_labels, layers=selected)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".natural_k_", dir=out.parent) as workspace:
        stage = Path(workspace) / "results"
        guard_output_profile(stage, spec, write=True)
        for name in ("natural_analysis", "tables", "figures"):
            (stage / name).mkdir()
        selected_ei.to_csv(stage / "natural_analysis" / EI_FILE, index=False)
        selected_cq.to_csv(stage / "natural_analysis" / CQ_FILE, index=False)
        detail.to_csv(stage / "tables/candidate_delta_ei.csv", index=False)
        ranked.to_csv(stage / "tables/k_combination_coverage.csv", index=False)
        main_table.to_csv(stage / "tables" / f"{NATURAL_TABLE}.csv", index=False)
        save_natural_table(main_table, stage / "tables" / NATURAL_TABLE, organs=(cfg.organ,),
                           experiment=spec, layers=selected)
        save_candidate_heatmap(detail, spec, stage / "figures/candidate_delta_ei")
        draw_natural_figure(cfg.data_root, ei_grid, args.figure_pair, stage / "figures/figure1_natural",
                            require_k10=False, organ=cfg.organ, experiment=spec, layers=selected)
        manifest = {"status": "natural_complete", "protocol": PROTOCOL, "settings": settings,
                    "natural_layers": list(selected), "inputs": fingerprints,
                    "selection_rule": ["joint_positive_pairs_desc", "mean_spot_relative_delta_EI_bits_desc",
                                       "fine_K_asc", "coarse_K_asc"],
                    "outputs": {path.relative_to(stage).as_posix(): _sha256(path)
                                for path in sorted(stage.rglob("*")) if path.is_file()}}
        (stage / manifest_path.name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
        stage.rename(out)
    print(f"Natural K search complete: {' / '.join(selected)} at {out}", flush=True)
    return 0
