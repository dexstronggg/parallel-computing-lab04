"""Root-only file I/O and the common setup for row decomposition."""

import numpy as np
from mpi4py import MPI

from .common import options, read_problem


def auxiliary_arrays_determination(rows, processes):
    block, extra = divmod(rows, processes)
    ranks = np.arange(processes, dtype=np.int64)
    counts = block + (ranks < extra).astype(np.int64)
    offsets = block * ranks + np.minimum(ranks, extra)
    return counts, offsets


def distribute_parameters(comm, matrix, vector):
    shape = np.empty(2, dtype=np.int64)
    if comm.rank == 0:
        shape[:] = matrix.shape
    comm.Bcast(shape, root=0)
    rows, columns = shape
    if comm.rank != 0:
        vector = np.empty(columns)
    comm.Bcast(vector, root=0)
    counts, offsets = auxiliary_arrays_determination(rows, comm.size)
    return vector, counts, offsets


def run(multiply):
    args = options("Results_parallel.dat")
    comm = MPI.COMM_WORLD
    matrix = vector = error = None
    if comm.rank == 0:
        try:
            matrix, vector = read_problem(args.data)
        except (OSError, ValueError) as exc:
            error = str(exc)
    # Notify every rank before the first buffer collective.
    error = comm.bcast(error, root=0)
    if error:
        raise SystemExit(error)
    result = multiply(comm, matrix, vector)
    if comm.rank == 0:
        np.savetxt(args.output, result, fmt="%.17g")
