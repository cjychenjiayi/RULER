"""Optional Numba acceleration for exhaustive TSP 2-opt descent."""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    from numba import njit
except ImportError as exc:  # pragma: no cover - depends on the runtime environment
    raise RuntimeError(
        "full_delta_jit requires numba; install the dependencies in requirements.txt"
    ) from exc


_MATRIX_CACHE: dict[
    int,
    tuple[list[list[int]], np.ndarray[Any, np.dtype[np.int64]]],
] = {}


@njit(cache=True)
def _descent(tour: np.ndarray, distance_matrix: np.ndarray) -> np.ndarray:
    n = len(tour)
    while True:
        improved = False
        for i in range(n - 1):
            a = tour[(i - 1) % n]
            b = tour[i]
            for j in range(i + 1, n):
                if i == 0 and j == n - 1:
                    continue
                c = tour[j]
                d = tour[(j + 1) % n]
                delta = (
                    distance_matrix[a, c]
                    + distance_matrix[b, d]
                    - distance_matrix[a, b]
                    - distance_matrix[c, d]
                )
                if delta < 0:
                    left = i
                    right = j
                    while left < right:
                        value = tour[left]
                        tour[left] = tour[right]
                        tour[right] = value
                        left += 1
                        right -= 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            return tour


def full_two_opt_descent_jit(distance_matrix: list[list[int]], tour: list[int]) -> list[int]:
    key = id(distance_matrix)
    cached = _MATRIX_CACHE.get(key)
    if cached is None or cached[0] is not distance_matrix:
        matrix = np.asarray(distance_matrix, dtype=np.int64)
        # Holding the source object prevents Python from reusing its id for a
        # later instance while this cache entry exists.
        _MATRIX_CACHE[key] = (distance_matrix, matrix)
    else:
        matrix = cached[1]
    candidate = np.asarray(tour, dtype=np.int64).copy()
    return _descent(candidate, matrix).tolist()
