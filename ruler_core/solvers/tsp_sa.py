"""TSPLIB parsing and simulated annealing for TSP."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TSPInstance:
    name: str
    edge_weight_type: str
    coords: list[tuple[float, float]]
    distance_matrix: list[list[int]]

    @property
    def dimension(self) -> int:
        return len(self.coords)


def load_tsplib(path: str | Path) -> TSPInstance:
    path = Path(path)
    name = path.stem
    dimension = None
    edge_weight_type = "EUC_2D"
    coords: list[tuple[float, float]] = []
    in_coords = False

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line == "NODE_COORD_SECTION":
            in_coords = True
            continue
        if in_coords:
            parts = line.split()
            if len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
            continue
        if ":" in line:
            key, value = [part.strip() for part in line.split(":", 1)]
        else:
            parts = line.split()
            if len(parts) < 2:
                continue
            key, value = parts[0], parts[-1]
        if key == "NAME":
            name = value
        elif key == "DIMENSION":
            dimension = int(value)
        elif key == "EDGE_WEIGHT_TYPE":
            edge_weight_type = value

    if dimension is not None and len(coords) != dimension:
        raise ValueError(f"{path}: expected {dimension} coords, found {len(coords)}")
    if not coords:
        raise ValueError(f"{path}: no NODE_COORD_SECTION found")
    matrix = _distance_matrix(coords, edge_weight_type)
    return TSPInstance(name=name, edge_weight_type=edge_weight_type, coords=coords, distance_matrix=matrix)


def tour_length(distance_matrix: list[list[int]], tour: list[int]) -> int:
    total = 0
    n = len(tour)
    for idx in range(n):
        total += distance_matrix[tour[idx]][tour[(idx + 1) % n]]
    return int(total)


def _distance_matrix(coords: list[tuple[float, float]], edge_weight_type: str) -> list[list[int]]:
    n = len(coords)
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = _distance(coords[i], coords[j], edge_weight_type)
            matrix[i][j] = d
            matrix[j][i] = d
    return matrix


def _distance(a: tuple[float, float], b: tuple[float, float], edge_weight_type: str) -> int:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    if edge_weight_type == "ATT":
        rij = math.sqrt((dx * dx + dy * dy) / 10.0)
        tij = int(rij + 0.5)
        return tij if tij >= rij else tij + 1
    if edge_weight_type == "CEIL_2D":
        return int(math.ceil(math.sqrt(dx * dx + dy * dy)))
    if edge_weight_type == "GEO":
        latitude_a, longitude_a = (_geo_radians(value) for value in a)
        latitude_b, longitude_b = (_geo_radians(value) for value in b)
        q1 = math.cos(longitude_a - longitude_b)
        q2 = math.cos(latitude_a - latitude_b)
        q3 = math.cos(latitude_a + latitude_b)
        cosine = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
        central_angle = math.acos(max(-1.0, min(1.0, cosine)))
        return int(6378.388 * central_angle + 1.0)
    return int(math.sqrt(dx * dx + dy * dy) + 0.5)


def _geo_radians(coordinate: float) -> float:
    degrees = int(coordinate)
    minutes = coordinate - degrees
    return math.pi * (degrees + 5.0 * minutes / 3.0) / 180.0


def _initial_tour(instance: TSPInstance, mode: str, rng: random.Random) -> list[int]:
    n = instance.dimension
    if mode == "random":
        tour = list(range(n))
        rng.shuffle(tour)
        return tour
    nearest = _nearest_neighbor_tour(instance.distance_matrix, start=0)
    if mode == "hybrid":
        # Keep the broad nearest-neighbor structure but perturb enough to create
        # a harder annealing trajectory.
        tour = list(nearest)
        swaps = max(1, n // 10)
        for _ in range(swaps):
            i, j = rng.sample(range(n), 2)
            tour[i], tour[j] = tour[j], tour[i]
        return tour
    return nearest


def _nearest_neighbor_tour(distance_matrix: list[list[int]], start: int) -> list[int]:
    n = len(distance_matrix)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    current = start
    while unvisited:
        nxt = min(unvisited, key=lambda node: distance_matrix[current][node])
        tour.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return tour


def _random_segment(n: int, rng: random.Random) -> tuple[int, int]:
    i = rng.randint(0, n - 2)
    j = rng.randint(i + 1, n - 1)
    return i, j


def _two_opt_delta(distance_matrix: list[list[int]], tour: list[int], i: int, j: int) -> int:
    n = len(tour)
    if i == 0 and j == n - 1:
        return 0
    a = tour[(i - 1) % n]
    b = tour[i]
    c = tour[j]
    d = tour[(j + 1) % n]
    before = distance_matrix[a][b] + distance_matrix[c][d]
    after = distance_matrix[a][c] + distance_matrix[b][d]
    return int(after - before)


def _swap_delta(distance_matrix: list[list[int]], tour: list[int], i: int, j: int) -> int:
    if i == j:
        return 0
    n = len(tour)
    affected_edges = {(i - 1) % n, i % n, (j - 1) % n, j % n}

    def node_at(position: int) -> int:
        position %= n
        if position == i:
            return tour[j]
        if position == j:
            return tour[i]
        return tour[position]

    before = sum(
        distance_matrix[tour[position]][tour[(position + 1) % n]]
        for position in affected_edges
    )
    after = sum(
        distance_matrix[node_at(position)][node_at(position + 1)]
        for position in affected_edges
    )
    return int(after - before)


def _relocate_delta(
    distance_matrix: list[list[int]],
    tour: list[int],
    source: int,
    insert_after: int,
) -> int:
    """Return the cyclic-tour delta for moving one node after another."""
    n = len(tour)
    if source == insert_after or insert_after == (source - 1) % n:
        return 0
    previous = tour[(source - 1) % n]
    node = tour[source]
    following = tour[(source + 1) % n]
    left = tour[insert_after]
    right = tour[(insert_after + 1) % n]
    removed = (
        distance_matrix[previous][following]
        - distance_matrix[previous][node]
        - distance_matrix[node][following]
    )
    inserted = (
        distance_matrix[left][node]
        + distance_matrix[node][right]
        - distance_matrix[left][right]
    )
    return int(removed + inserted)


def _apply_relocate(tour: list[int], source: int, insert_after: int) -> None:
    if source == insert_after or insert_after == (source - 1) % len(tour):
        return
    node = tour.pop(source)
    adjusted_insert_after = insert_after - int(insert_after > source)
    tour.insert(adjusted_insert_after + 1, node)


def _accept_uphill(
    delta: int,
    temperature: float,
    initial_temperature: float,
    acceptance_mode: str,
    rng: random.Random,
) -> bool:
    if acceptance_mode == "threshold":
        return delta <= 0.01 * max(initial_temperature, 1e-9) + temperature
    if temperature <= 1e-12:
        return False
    return rng.random() < math.exp(-float(delta) / temperature)
