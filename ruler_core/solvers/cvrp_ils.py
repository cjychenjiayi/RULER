"""Shared fixed-budget PyVRP intensification for CVRP search backends."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .cvrp_sa import CVRPInstance, InstanceCacheKey, _instance_cache_key


@dataclass(frozen=True)
class CVRPIlsResult:
    feasible: bool
    cost: int | None
    order: list[int]
    routes: list[list[int]]
    iterations: int
    runtime_ms: float
    used_incumbent: bool


_PYVRP_DATA_CACHE: dict[
    tuple[InstanceCacheKey, int | None],
    tuple[Any, dict[int, int], dict[int, int]],
] = {}


def pyvrp_problem_data(instance: CVRPInstance, *, max_vehicles: int | None = None):
    """Build PyVRP data under the exact integer metric used by ruler_core."""
    key = (_instance_cache_key(instance), max_vehicles)
    cached = _PYVRP_DATA_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        from pyvrp import Client, Depot, ProblemData, VehicleType
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pyvrp is required for the CVRP ILS intensifier") from exc

    depot = int(instance.depot_index)
    customers = [idx for idx in range(instance.dimension) if idx != depot]
    old_to_new = {depot: 0}
    old_to_new.update({old: idx + 1 for idx, old in enumerate(customers)})
    new_to_old = {new: old for old, new in old_to_new.items()}
    order = [depot, *customers]
    matrix = np.asarray(instance.distance_matrix, dtype=np.int64)[np.ix_(order, order)]

    # First-fit decreasing estimates the fleet size when the instance omits it.
    bin_loads: list[int] = []
    for demand in sorted((instance.demands[idx] for idx in customers), reverse=True):
        for bin_idx, load in enumerate(bin_loads):
            if load + demand <= instance.capacity:
                bin_loads[bin_idx] += int(demand)
                break
        else:
            bin_loads.append(int(demand))
    declared = int(instance.declared_vehicles or 0)
    fleet_size = max(
        1,
        int(max_vehicles)
        if max_vehicles is not None
        else declared if declared > 0 else len(bin_loads),
    )

    data = ProblemData(
        clients=[
            Client(
                float(instance.coords[idx][0]),
                float(instance.coords[idx][1]),
                delivery=[int(instance.demands[idx])],
                name=str(idx),
            )
            for idx in customers
        ],
        depots=[
            Depot(
                float(instance.coords[depot][0]),
                float(instance.coords[depot][1]),
                name=str(depot),
            )
        ],
        vehicle_types=[
            VehicleType(num_available=fleet_size, capacity=[int(instance.capacity)])
        ],
        distance_matrices=[matrix],
        duration_matrices=[matrix],
    )
    cached = (data, old_to_new, new_to_old)
    _PYVRP_DATA_CACHE[key] = cached
    return cached


def solve_cvrp_ils(
    instance: CVRPInstance,
    routes: list[list[int]],
    config: dict[str, Any],
    *,
    max_iterations: int,
    seed: int,
    use_incumbent: bool,
    max_vehicles: int | None = None,
) -> CVRPIlsResult:
    """Run fixed-budget ILS and return its best feasible route set."""
    from pyvrp import (
        IteratedLocalSearchParams,
        PenaltyParams,
        Solution,
        SolveParams,
        solve,
    )
    from pyvrp.search import NeighbourhoodParams
    from pyvrp.stop import MaxIterations

    max_iterations = max(1, int(max_iterations))
    data, old_to_new, new_to_old = pyvrp_problem_data(
        instance,
        max_vehicles=max_vehicles,
    )
    start_mode = str(config.get("ils_start_mode", "incumbent"))
    initial_solution = None
    if use_incumbent and start_mode != "restart" and len(routes) <= data.num_vehicles:
        try:
            initial_solution = Solution(
                data,
                [
                    [old_to_new[node] for node in route]
                    for route in routes
                    if route
                ],
            )
        except (KeyError, RuntimeError, ValueError):
            initial_solution = None

    history_length = _as_int(config, "ils_history_length", 300, low=1)
    num_neighbours = min(
        max(1, instance.customer_count - 1),
        _as_int(config, "ils_num_neighbours", 50, low=1),
    )
    exhaustive = bool(config.get("ils_exhaustive_on_best", True))
    params = SolveParams(
        ils=IteratedLocalSearchParams(
            num_iters_no_improvement=max(50, 4 * history_length),
            history_length=history_length,
            exhaustive_on_best=exhaustive,
        ),
        penalty=PenaltyParams(),
        neighbourhood=NeighbourhoodParams(num_neighbours=num_neighbours),
    )
    begin = time.perf_counter()
    result = solve(
        data,
        stop=MaxIterations(max_iterations),
        seed=max(0, int(seed)) % (2**31 - 1),
        collect_stats=False,
        display=False,
        params=params,
        initial_solution=initial_solution,
    )
    runtime_ms = (time.perf_counter() - begin) * 1000.0
    iterations = int(result.num_iterations)
    if not result.is_feasible() or not np.isfinite(float(result.cost())):
        return CVRPIlsResult(
            feasible=False,
            cost=None,
            order=[],
            routes=[],
            iterations=iterations,
            runtime_ms=float(runtime_ms),
            used_incumbent=initial_solution is not None,
        )

    improved_routes = [
        [new_to_old[int(node)] for node in route.visits()]
        for route in result.best.routes()
    ]
    return CVRPIlsResult(
        feasible=True,
        cost=int(round(float(result.cost()))),
        order=[node for route in improved_routes for node in route],
        routes=[list(route) for route in improved_routes],
        iterations=iterations,
        runtime_ms=float(runtime_ms),
        used_incumbent=initial_solution is not None,
    )


def _as_int(config: dict[str, Any], name: str, default: int, *, low: int) -> int:
    try:
        value = int(round(float(config.get(name, default))))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(low), value)
