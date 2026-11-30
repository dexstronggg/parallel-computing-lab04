"""Two communication variants for the controlled comparisons."""

import numpy as np
from mpi4py import MPI

from kernels.lab01.mpi_common import distribute_parameters
from kernels.lab02.operations import transpose_product, row_layout


def packed_ax(comm, matrix, x):
    # Input contract: matrix coefficients are integers representable by int8.
    x, counts, offsets = distribute_parameters(comm, matrix, x)
    local = np.empty((counts[comm.rank], x.size), dtype=np.int8)
    source = target = answer = None
    if comm.rank == 0:
        packed = matrix.astype(np.int8)
        source = [packed, counts*x.size, offsets*x.size, MPI.INT8_T]
        answer = np.empty(matrix.shape[0])
        target = [answer, counts, offsets, MPI.DOUBLE]
    comm.Scatterv(source, local)
    comm.Gatherv(local.astype(np.float64) @ x, target)
    return answer


class SplitSum:
    """Substitute Reduce_scatter + Gatherv for the final vector Reduce."""
    def __init__(self, comm):
        self.comm = comm

    def __getattr__(self, name):
        return getattr(self.comm, name)

    def Reduce(self, partial, answer, op, root):
        counts, offsets = row_layout(partial.size, self.comm.size)
        block = np.empty(counts[self.comm.rank])
        self.comm.Reduce_scatter(partial, block, counts, op=op)
        target = [answer, counts, offsets, MPI.DOUBLE] if (
            self.comm.rank == root) else None
        self.comm.Gatherv(block, target, root=root)


def split_atx(comm, matrix, vector):
    return transpose_product(SplitSum(comm), matrix, vector)
