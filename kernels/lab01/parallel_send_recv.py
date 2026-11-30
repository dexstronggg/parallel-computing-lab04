"""Block-row multiplication using one pair of message tags."""

import numpy as np

from .mpi_common import distribute_parameters, run


def multiply(comm, matrix, vector):
    vector, counts, offsets = distribute_parameters(comm, matrix, vector)
    matrix_tag, result_tag = 10, 11
    if comm.rank:
        block = np.empty((counts[comm.rank], vector.size))
        comm.Recv(block, source=0, tag=matrix_tag)
        comm.Send(block @ vector, dest=0, tag=result_tag)
        return None

    for peer in range(1, comm.size):
        start = offsets[peer]
        block = matrix[start:start + counts[peer]]
        comm.Send(block, dest=peer, tag=matrix_tag)

    result = np.empty(matrix.shape[0])
    result[:counts[0]] = matrix[:counts[0]] @ vector
    for peer in range(1, comm.size):
        start = offsets[peer]
        comm.Recv(result[start:start + counts[peer]], source=peer,
                  tag=result_tag)
    return result


if __name__ == "__main__":
    run(multiply)
