from pathlib import Path

from mignet_ce.downstream.full_optimal.config import build_parser
from mignet_ce.downstream.full_optimal.task_planner import REPO
from mignet_ce.downstream.formal_core_analysis.run_pipeline import build_argparser as formal_parser
from scripts.run_wyt_deltaei_coarse_grain import build_argparser


def test_full_optimal_has_independent_defaults_and_path(tmp_path):
    new = build_parser().parse_args([
        "--h5ad-t", "a.h5ad", "--h5ad-tp", "b.h5ad", "--times", "11", "12",
        "--species", "mouse", "--output-root", str(tmp_path),
    ])
    old = build_argparser()
    formal = formal_parser()
    assert old.get_default("alpha_cci") == .01
    assert formal.get_default("maturity_mode") == "existing"
    assert new.alpha_cci == formal.get_default("alpha") == .20
    assert new.epochs == formal.get_default("epochs") == old.get_default("epochs") == 1500
    assert new.knn_k == formal.get_default("knn_k") == 30
    assert new.local_graph_mode == formal.get_default("local_graph_mode") == "all_features"
    assert (REPO / "mignet_ce" / "downstream" / "formal_core_analysis" / "run_pipeline.py").is_file()
    assert new.output_root == Path(tmp_path)
