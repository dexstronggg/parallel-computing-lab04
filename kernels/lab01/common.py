"""Text format and command-line options shared by the three programs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def read_params(directory):
    n, m = map(int, (directory / "in.dat").read_text().split())
    if min(m, n) < 1:
        raise ValueError("Matrix dimensions must be positive")
    return n, m


def read_matrix(directory, n, m):
    return np.loadtxt(directory / "AData.dat").reshape(m, n)


def read_vector(directory, n):
    return np.loadtxt(directory / "xData.dat").reshape(n)


def read_problem(directory):
    n, m = read_params(directory)
    return read_matrix(directory, n, m), read_vector(directory, n)


def options(default_output):
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path(default_output))
    return parser.parse_args()
