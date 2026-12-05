import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from mignet_ce.downstream.full_optimal.contracts import source_stamp
from mignet_ce.downstream.full_optimal.maturity import build_maturity
from mignet_ce.io.developmental_feature_builder import (
    DevelopmentalFeatureBuildConfig, build_developmental_features,
)
from wyt_deltaei_coarse_grain.development import load_maturity_csv


def test_generated_maturity_matches_legacy_csv_loader(tmp_path):
    rng = np.random.default_rng(11)
    source = tmp_path / "data" / "spot" / "heart"
    source.mkdir(parents=True)
    samples = []
    times = ["11.5", "12.5", "13.5", "14.5"]
    for time in times:
        path = source / f"spot_heart_{time}.h5ad"
        counts = rng.poisson(2, (6, 12))
        data = anndata.AnnData(sparse.csr_matrix(counts), obs=pd.DataFrame(index=[f"{i:03}" for i in range(6)]))
        data.layers["count"] = data.X
        data.write_h5ad(path)
        samples.append({"time": time, "h5ad": source_stamp(path), "counts_source": None,
                        "spot_h5ad": None, "spot_domain_map": None, "maturity": None})
    legacy = tmp_path / "legacy"
    build_developmental_features(DevelopmentalFeatureBuildConfig(
        data_root=tmp_path / "data", output_root=legacy, organs=("heart",), time_points=times
    ))
    target = tmp_path / "new"
    target.mkdir()
    result, _ = build_maturity({"samples": samples, "organ": "heart", "input_scale": "spot",
                                "external": False, "mixed_external": False}, target)
    for time in times:
        old_file = legacy / "spot" / f"heart_{time}_features.csv"
        new_file = target / result["tables"][time]
        assert old_file.read_text() == new_file.read_text()
        kwargs = {"unit_ids": [f"{i:03}" for i in reversed(range(6))],
                  "id_column": "unit_id", "maturity_column": "pseudotime"}
        np.testing.assert_array_equal(load_maturity_csv(old_file, **kwargs).values,
                                      load_maturity_csv(new_file, **kwargs).values)
