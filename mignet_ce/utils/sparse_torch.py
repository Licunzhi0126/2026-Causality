"""Multiply a fixed sparse matrix by trainable values with ordered CUDA sums."""

import numpy as np
import torch


class _SparseMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, matrix):
        ctx.matrix = matrix
        return matrix.multiply(values, matrix.forward_rows)

    @staticmethod
    def backward(ctx, grad):
        matrix = ctx.matrix
        return matrix.multiply(grad, matrix.transpose_rows), None


class DeterministicSparseMatrix:
    """Fixed CSR coefficients with gradients for the dense right operand."""

    def __init__(self, matrix, device):
        self.forward_rows = self._pack(matrix, device)
        self.transpose_rows = self._pack(matrix.T, device)

    @staticmethod
    def _pack(matrix, device):
        csr = matrix.tocsr(copy=True).astype(np.float32)
        csr.sum_duplicates()
        csr.sort_indices()
        rows = []
        start = 0
        while start < csr.shape[0]:
            begin = csr.indptr[start]
            # Keep each temporary edge-by-feature gather bounded on large graphs.
            stop = int(np.searchsorted(csr.indptr, int(begin) + 131072, side="right")) - 1
            stop = max(stop, start + 1)
            end = csr.indptr[stop]
            rows.append((
                torch.as_tensor(csr.indices[begin:end], dtype=torch.long, device=device),
                torch.as_tensor(csr.data[begin:end], device=device),
                torch.as_tensor(np.diff(csr.indptr[start:stop + 1]), dtype=torch.long, device=device),
            ))
            start = stop
        return rows

    @staticmethod
    def multiply(values, rows):
        blocks = []
        for indices, weights, lengths in rows:
            if indices.numel() == 0:
                blocks.append(values.new_zeros((lengths.numel(), values.shape[1])))
                continue
            products = values.index_select(0, indices) * weights[:, None]
            blocks.append(torch.segment_reduce(products, "sum", lengths=lengths, unsafe=True))
        return torch.cat(blocks, dim=0) if blocks else values.new_empty((0, values.shape[1]))

    def matmul(self, values):
        return _SparseMultiply.apply(values, self)

    def transpose(self, dim0, dim1):
        result = object.__new__(type(self))
        result.forward_rows = self.transpose_rows
        result.transpose_rows = self.forward_rows
        return result


def adjacency_matmul(adjacency, values):
    if isinstance(adjacency, DeterministicSparseMatrix):
        return adjacency.matmul(values)
    if adjacency.layout != torch.strided:
        return torch.sparse.mm(adjacency, values)
    return adjacency @ values
