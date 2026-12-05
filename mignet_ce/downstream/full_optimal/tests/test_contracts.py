import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from mignet_ce.downstream.full_optimal.contracts import validate_cci, validate_grn, validate_h5ad


def test_standard_counts_and_spatial_contract(tmp_path):
    path = tmp_path / "sample.h5ad"
    data = anndata.AnnData(
        X=sparse.csr_matrix([[.5, 1.2], [1., 2.]]),
        obs=pd.DataFrame(index=["01", "02"]), var=pd.DataFrame(index=["a", "b"]),
        obsm={"spatial": np.array([[0, 0], [1, 1]])},
    )
    data.layers["counts"] = sparse.csr_matrix([[1, 2], [1, 2]])
    data.write_h5ad(path)
    assert validate_h5ad(path)["counts_source"] == "counts"
    data.layers["counts"] = data.X
    data.write_h5ad(path)
    with pytest.raises(ValueError, match="integer counts"):
        validate_h5ad(path)
    assert validate_h5ad(path, "processed")["units"] == ["01", "02"]


def test_network_shapes_and_ids(tmp_path):
    matrix, index = tmp_path / "cci.npz", tmp_path / "index.tsv"
    sparse.save_npz(matrix, sparse.csr_matrix([[0., 2.], [1., 0.]]))
    index.write_text("spot_id\n02\n01\n", encoding="utf-8")
    assert validate_cci((matrix, index), ["01", "02"])[1] == ["02", "01"]
    index.write_text("spot_id\n01\n01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="match H5AD"):
        validate_cci((matrix, index), ["01", "02"])
    edges, vim, summary = (tmp_path / name for name in ("edges.csv", "vim.npy", "summary.tsv"))
    edges.write_text("regulator,target,weight\na,b,1\n", encoding="utf-8")
    np.save(vim, [[0., 1.], [0., 0.]])
    summary.write_text("total_genes\tregulators_used\tedges_reported\n2\t1\t1\n", encoding="utf-8")
    validate_grn((edges, vim, summary), ["a", "b"])
    with pytest.raises(ValueError, match="absent"):
        validate_grn((edges, vim, summary), ["a", "c"])
