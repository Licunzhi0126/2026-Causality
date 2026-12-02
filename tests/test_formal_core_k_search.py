"""Exercise an adaptive natural run with physically distinct candidate inputs."""
import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from mignet_ce.downstream.formal_core_analysis.run_pipeline import main
from mignet_ce.io.organ_paths import resolve_organ_paths


def test_natural_k_search_computes_and_renders_the_actual_layers(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("ot")
    ad = pytest.importorskip("anndata")
    experiment = tmp_path / "profile.json"
    experiment.write_text(json.dumps({
        "dataset_id": "demo_search", "species": "zebrafish", "organs": ["heart"],
        "time_points": ["1", "2"], "pairs": [["1", "2"]],
        "organ_labels": {"heart": "Heart"}, "stage_labels": {"1": "1 dpa", "2": "2 dpa"},
        "raw_files": {},
    }), encoding="utf-8")
    ks = tmp_path / "ks.json"
    ks.write_text(json.dumps({"demo_search": {"fine": [4, 5], "coarse": [2, 3]}}), encoding="utf-8")
    data = tmp_path / "data"
    output = tmp_path / "out"
    rng = np.random.default_rng(19)
    genes = [f"g{i}" for i in range(6)]
    spots = [f"s{i}" for i in range(9)]
    for stage in ("1", "2"):
        for layer, n in (("spot", 9), ("seurat_k4", 4), ("seurat_k5", 5),
                         ("seurat_k2", 2), ("seurat_k3", 3)):
            paths = resolve_organ_paths(data, layer, "heart", stage)
            units = spots if layer == "spot" else [f"d{i}" for i in range(n)]
            for path in paths.values():
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
            ad.AnnData(X=sp.csr_matrix(rng.uniform(.1, 5., (n, len(genes)))),
                       obs=pd.DataFrame(index=units), var=pd.DataFrame(index=genes)).write_h5ad(paths["h5ad"])
            sp.save_npz(paths["cci"], sp.csr_matrix(rng.uniform(.1, 1., (n, n))))
            pd.DataFrame({"unit_id": units}).to_csv(paths["cci_index"], sep="\t", index=False)
            pd.DataFrame({"regulator": genes, "target": genes[1:] + genes[:1],
                          "weight": np.ones(len(genes))}).to_csv(paths["grn"], index=False)
            if paths["map"] is not None:
                pd.DataFrame({"spot_id": spots, "domain_id": [units[i % n] for i in range(len(spots))],
                              "x": np.arange(len(spots)), "y": np.arange(len(spots)) % 3}
                             ).to_csv(paths["map"], index=False)

    args = ["--stage", "natural", "--experiment-config", str(experiment), "--k-candidates", str(ks),
            "--data-root", str(data), "--cci-root", str(data / "cci"), "--grn-root", str(data / "grn"),
            "--output-root", str(output)]
    assert main([*args, "--dry-run"]) == 0
    assert not output.exists()
    assert main(args) == 0
    assert main([*args, "--resume"]) == 0
    result = json.loads((output / "natural_output_manifest.json").read_text(encoding="utf-8"))
    assert result["status"] == "natural_complete"
    _, fine, coarse = result["natural_layers"]
    assert fine in ("seurat_k4", "seurat_k5")
    assert coarse in ("seurat_k2", "seurat_k3")
    candidates = pd.read_csv(output / "tables/candidate_delta_ei.csv")
    ranked = pd.read_csv(output / "tables/k_combination_coverage.csv")
    table = pd.read_csv(output / "tables/table_natural_js_cq_deltaei.csv")
    assert set(candidates.K) == {2, 3, 4, 5}
    assert len(ranked) == 4 and ranked.selected.sum() == 1
    assert table.Hierarchy.tolist() == [f"spot->{fine}", f"{fine}->{coarse}", f"spot->{coarse}"]
    assert (output / "figures/figure1_natural.png").is_file()
    assert (output / "figures/candidate_delta_ei.pdf").is_file()
    (output / "tables/candidate_delta_ei.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="output hash mismatch"):
        main([*args, "--resume"])
