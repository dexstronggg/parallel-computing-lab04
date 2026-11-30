"""Block-row multiplication with variable-count collectives."""

import numpy as np
from mpi4py import MPI

from .mpi_common import distribute_parameters, run


def multiply(comm, matrix, vector):
    vector, counts, offsets = distribute_parameters(comm, matrix, vector)
    block = np.empty((counts[comm.rank], vector.size))
    source = target = result = None
    if comm.rank == 0:
        # Scatterv counts scalars in the matrix, Gatherv counts rows.
        source = [matrix, counts * vector.size, offsets * vector.size,
                  MPI.DOUBLE]
        result = np.empty(matrix.shape[0])
        target = [result, counts, offsets, MPI.DOUBLE]
    comm.Scatterv(source, block, root=0)
    comm.Gatherv(block @ vector, target, root=0)
    return result


if __name__ == "__main__":
    run(multiply)
