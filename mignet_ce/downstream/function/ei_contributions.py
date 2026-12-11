"""Decompose saved global EI into contributions indexed by macrostate pair."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mignet_ce.downstream.analysis.dynamic_closure.analysis import EPS, row_normalize


@dataclass(frozen=True)
class EIContributions:
    micro: np.ndarray
    macro: np.ndarray
    delta: np.ndarray
    micro_ei: float
    macro_ei: float


def _group_ei(
    matrix: np.ndarray,
    source_clusters: np.ndarray,
    target_clusters: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, float]:
    """Accumulate EI in row blocks using the effect marginal of the full matrix."""
    n_source, n_target = matrix.shape
    block_size = max(1, 1_000_000 // n_target)
    starts = range(0, n_source, block_size)
    effect = np.zeros(n_target, dtype=float)
    for start in starts:
        block = matrix[start : start + block_size]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("PIJ must contain finite, nonnegative values")
        effect += row_normalize(block).sum(axis=0)
    denominator = np.maximum(row_normalize(effect[None, :])[0], EPS)

    grouped = np.zeros(shape, dtype=float)
    global_ei = 0.0
    for start in starts:
        block = row_normalize(matrix[start : start + block_size])
        cells = np.where(block > EPS, block * np.log2(np.maximum(block, EPS) / denominator), 0.0) / n_source
        global_ei += float(cells.sum())
        by_target = np.zeros((len(block), shape[1]), dtype=float)
        np.add.at(by_target.T, target_clusters, cells.T)
        np.add.at(grouped, source_clusters[start : start + len(block)], by_target)
    if not np.isclose(grouped.sum(), global_ei, rtol=0, atol=1e-9):
        raise ValueError("Cluster-pair EI contributions do not sum to the global EI")
    return grouped, global_ei


def decompose_ei(
    micro_pij: np.ndarray,
    macro_pij: np.ndarray,
    source_clusters: np.ndarray,
    target_clusters: np.ndarray,
) -> EIContributions:
    """Use the saved macrostate IDs as zero-based row and column indices."""
    for label, matrix in (("Micro", micro_pij), ("Macro", macro_pij)):
        if matrix.ndim != 2 or not all(matrix.shape) or matrix.dtype.kind not in "iuf":
            raise ValueError(f"{label} PIJ must be a nonempty real matrix")
    for axis, clusters in enumerate((source_clusters, target_clusters)):
        if clusters.shape != (micro_pij.shape[axis],) or clusters.dtype.kind not in "iu":
            raise ValueError("Expected one integer hard cluster per microstate, in PIJ order")
        if (clusters < 0).any() or (clusters >= macro_pij.shape[axis]).any():
            raise ValueError("A hard cluster index is outside the trained macro PIJ")

    shape = macro_pij.shape
    micro, micro_ei = _group_ei(micro_pij, source_clusters, target_clusters, shape)
    macro, macro_ei = _group_ei(macro_pij, np.arange(shape[0]), np.arange(shape[1]), shape)
    delta = macro - micro
    totals = (delta.sum(axis=1).sum(), delta.sum(axis=0).sum())
    if not np.allclose(totals, macro_ei - micro_ei, rtol=0, atol=1e-9):
        raise ValueError("Source and target contributions must each sum to global DeltaEI")
    return EIContributions(micro, macro, delta, micro_ei, macro_ei)
