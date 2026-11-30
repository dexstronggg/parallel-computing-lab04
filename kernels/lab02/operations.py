"""Collective float64 operations for a row-block decomposition."""

import numpy as np
from mpi4py import MPI


def row_layout(rows, processes):
    base, extra = divmod(rows, processes)
    ranks = np.arange(processes, dtype=np.int64)
    return base + (ranks < extra).astype(np.int64), (
        base * ranks + np.minimum(ranks, extra)
    )


def dot_square(comm, vector, everywhere=False):
    """Return the squared norm on root or every rank."""
    rows = comm.bcast(vector.size if comm.rank == 0 else None, root=0)
    counts, offsets = row_layout(rows, comm.size)
    local = np.empty(counts[comm.rank])
    source = [vector, counts, offsets, MPI.DOUBLE] if comm.rank == 0 else None
    comm.Scatterv(source, local, root=0)
    partial = np.array(np.dot(local, local))
    total = np.empty(()) if everywhere or comm.rank == 0 else None
    if everywhere:
        comm.Allreduce(partial, total, op=MPI.SUM)
    else:
        comm.Reduce(partial, total, op=MPI.SUM, root=0)
    return total


def transpose_product(comm, matrix, vector):
    """Compute A.T @ x with matching row and vector slices; return on root."""
    root = comm.rank == 0
    rows, cols = comm.bcast(matrix.shape if root else None, root=0)
    counts, offsets = row_layout(rows, comm.size)
    local_matrix = np.empty((counts[comm.rank], cols))
    local_vector = np.empty(counts[comm.rank])
    matrix_source = vector_source = None
    if root:
        matrix_source = [matrix, counts * cols, offsets * cols, MPI.DOUBLE]
        vector_source = [vector, counts, offsets, MPI.DOUBLE]
    comm.Scatterv(matrix_source, local_matrix, root=0)
    comm.Scatterv(vector_source, local_vector, root=0)
    partial = local_matrix.T @ local_vector
    result = np.empty(cols) if root else None
    comm.Reduce(partial, result, op=MPI.SUM, root=0)
    return result
