"""Build the unchanged Formal frontend's prepared input in a CPU worker."""

from pathlib import Path

from .contracts import prepared_fingerprints, write_json


def prepare_pair(payload, dependencies, directory):
    from dataclasses import fields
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
    write_json(directory / "pair.json", result)
    return result, ["pair.json", "prepared.pkl"]
