"""Reference implementation with explicit accumulation in row order."""

import numpy as np

from .common import options, read_problem


def sequential_mat_vec_mult(matrix, vector):
    result = np.empty(matrix.shape[0])
    for index, row in enumerate(matrix):
        total = 0.0
        for coefficient, value in zip(row, vector):
            total += coefficient * value
        result[index] = total
    return result


def main():
    args = options("Results_sequential.dat")
    result = sequential_mat_vec_mult(*read_problem(args.data))
    np.savetxt(args.output, result, fmt="%.17g")


if __name__ == "__main__":
    main()
