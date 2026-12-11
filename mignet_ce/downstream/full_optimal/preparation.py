"""Build the unchanged Formal frontend's prepared input in a CPU worker."""

from pathlib import Path

from .contracts import prepared_fingerprints, write_json


def prepare_pair(payload, dependencies, directory):
    from dataclasses import fields, replace
    from joblib.externals import cloudpickle
    from mignet_ce.coarse_frontends import CoarseFrontendRequest, prepare_coarse_input
    from mignet_ce.downstream.formal_protocol import maturity_columns, reset_seed
    from scripts.run_wyt_deltaei_coarse_grain import build_argparser

    directory = Path(directory)
    maturity_directory, maturity = dependencies[0]
    t, tp = payload["source_time"], payload["target_time"]
    maturity_t, maturity_tp = (maturity_directory / maturity["tables"][time] for time in (t, tp))
    maturity_options = maturity_columns((maturity_t, maturity_tp))
    cci_t, grn_t, cci_tp, grn_tp = [result["paths"] for _, result in dependencies[1:]]
    feature_seed = payload["feature_seed"]
    arguments = [
        "--method", "formal_two_stage", "--h5ad-t", payload["source"], "--h5ad-tp", payload["target"],
        "--cci-t", cci_t[0], "--cci-index-t", cci_t[1], "--cci-tp", cci_tp[0], "--cci-index-tp", cci_tp[1],
        "--grn-t", grn_t[0], "--grn-tp", grn_tp[0], "--maturity-t", str(maturity_t),
        "--maturity-tp", str(maturity_tp), "--alpha-cci", "0.20", "--cci-feature-method", "laplacian_hks",
        "--grn-feature-method", "legacy_nmf",
        "--maturity-id-column", maturity_options["maturity_id_column"],
        "--maturity-column", maturity_options["maturity_column"],
    ]
    if "hks_solver" in payload:
        arguments += ["--hks-solver", payload["hks_solver"]]
    parsed = build_argparser().parse_args([
        *arguments, "--seed", str(feature_seed), "--k", "40", "--out-dir", str(directory),
    ])
    request = CoarseFrontendRequest(**{field.name: getattr(parsed, field.name)
                                       for field in fields(CoarseFrontendRequest)
                                       if hasattr(parsed, field.name)})
    reset_seed(feature_seed)
    prepared = prepare_coarse_input("formal_two_stage", request)
    prepared.validate()
    with (directory / "prepared.pkl").open("wb") as stream:
        cloudpickle.dump(prepared, stream)
    result = {"arguments": arguments, "cache": "prepared.pkl",
              "feature_seed": feature_seed, "fingerprints": prepared_fingerprints(prepared),
              "size_t": len(prepared.unit_ids_t), "size_tp": len(prepared.unit_ids_tp)}
    if "hks_solver" in payload:
        result["hks"] = prepared.provenance["N"]
        if payload["compare_hks"]:
            import numpy as np

            reset_seed(feature_seed)
            legacy = prepare_coarse_input("formal_two_stage", replace(request, hks_solver="legacy"))
            if (prepared.unit_ids_t != legacy.unit_ids_t or prepared.unit_ids_tp != legacy.unit_ids_tp):
                raise ValueError("HKS comparison changed the prepared unit order.")
            result["hks_comparison"] = {
                "source_hks_max_abs": float(np.max(np.abs(prepared.feature_blocks_t["N"] - legacy.feature_blocks_t["N"]))),
                "target_hks_max_abs": float(np.max(np.abs(prepared.feature_blocks_tp["N"] - legacy.feature_blocks_tp["N"]))),
                "micro_pij_max_abs": float(np.max(np.abs(prepared.micro_pij - legacy.micro_pij))),
                "micro_ei_change_bits": float(prepared.micro_ei - legacy.micro_ei),
            }
            del legacy
        if payload["verify_hks_repeat"]:
            reset_seed(feature_seed)
            repeated = prepare_coarse_input("formal_two_stage", request)
            if prepared_fingerprints(repeated) != result["fingerprints"]:
                raise ValueError("Repeated Prototype HKS preparation produced different inputs.")
            result["hks_repeat_identical"] = True
    write_json(directory / "pair.json", result)
    return result, ["pair.json", "prepared.pkl"]
