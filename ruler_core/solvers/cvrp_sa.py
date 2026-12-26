"""CVRPLIB parsing and simulated annealing for capacitated VRP."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CVRPInstance:
    name: str
    capacity: int
    coords: list[tuple[float, float]]
    demands: list[int]
    depot_index: int
    distance_matrix: list[list[int]]
    declared_vehicles: int | None = None

    @property
    def dimension(self) -> int:
        return len(self.coords)

    @property
    def customer_count(self) -> int:
        return self.dimension - 1


def load_cvrplib(path: str | Path) -> CVRPInstance:
    path = Path(path)
    lines = path.read_text().splitlines()
    first_line = next((line.strip() for line in lines if line.strip()), "")
    if first_line.startswith("depots ") and " points " in first_line and " demands " in first_line:
        return _load_ml4co_cvrp(path, first_line)

    name = path.stem
    dimension = None
    capacity = None
    edge_weight_type = "EUC_2D"
    coords_by_id: dict[int, tuple[float, float]] = {}
    demands_by_id: dict[int, int] = {}
    depot_ids: list[int] = []
    section = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line == "EOF":
            break
        if line in {"NODE_COORD_SECTION", "DEMAND_SECTION", "DEPOT_SECTION"}:
            section = line
            continue

        if section == "NODE_COORD_SECTION":
            parts = line.split()
            if len(parts) >= 3:
                node_id = int(parts[0])
                coords_by_id[node_id] = (float(parts[1]), float(parts[2]))
            continue
        if section == "DEMAND_SECTION":
            parts = line.split()
            if len(parts) >= 2:
                demands_by_id[int(parts[0])] = int(float(parts[1]))
            continue
        if section == "DEPOT_SECTION":
            depot_id = int(line.split()[0])
            if depot_id == -1:
                section = None
            else:
                depot_ids.append(depot_id)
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
        elif key == "CAPACITY":
            capacity = int(float(value))
        elif key == "EDGE_WEIGHT_TYPE":
            edge_weight_type = value

    if edge_weight_type != "EUC_2D":
        raise ValueError(f"{path}: unsupported EDGE_WEIGHT_TYPE {edge_weight_type!r}")
    if dimension is None:
        raise ValueError(f"{path}: missing DIMENSION")
    if capacity is None:
        raise ValueError(f"{path}: missing CAPACITY")
    if len(coords_by_id) != dimension:
        raise ValueError(f"{path}: expected {dimension} coords, found {len(coords_by_id)}")
    if len(demands_by_id) != dimension:
        raise ValueError(f"{path}: expected {dimension} demands, found {len(demands_by_id)}")
    if len(depot_ids) != 1:
        raise ValueError(f"{path}: expected one depot, found {depot_ids}")

    node_ids = list(range(1, dimension + 1))
    missing_coords = [node_id for node_id in node_ids if node_id not in coords_by_id]
    missing_demands = [node_id for node_id in node_ids if node_id not in demands_by_id]
    if missing_coords or missing_demands:
        raise ValueError(f"{path}: non-contiguous node ids; missing coords={missing_coords}, demands={missing_demands}")

    coords = [coords_by_id[node_id] for node_id in node_ids]
    demands = [demands_by_id[node_id] for node_id in node_ids]
    depot_index = depot_ids[0] - 1
    if demands[depot_index] != 0:
        raise ValueError(f"{path}: depot demand should be 0, got {demands[depot_index]}")
    if max(demands) > capacity:
        raise ValueError(f"{path}: customer demand exceeds vehicle capacity")

    return CVRPInstance(
        name=name,
        capacity=capacity,
        coords=coords,
        demands=demands,
        depot_index=depot_index,
        distance_matrix=_distance_matrix(coords),
        declared_vehicles=_vehicles_from_name(name),
    )


def _load_ml4co_cvrp(path: Path, line: str) -> CVRPInstance:
    """Parse ML4CO-Bench CVRP rows and map them into the internal CVRP shape."""
    tokens = line.split()
    try:
        depots_idx = tokens.index("depots")
        points_idx = tokens.index("points")
        demands_idx = tokens.index("demands")
        capacity_idx = tokens.index("capacity")
    except ValueError as exc:
        raise ValueError(f"{path}: invalid ML4CO CVRP row") from exc

    depot_values = [float(token) for token in tokens[depots_idx + 1:points_idx]]
    point_values = [float(token) for token in tokens[points_idx + 1:demands_idx]]
    demand_values = [int(round(float(token))) for token in tokens[demands_idx + 1:capacity_idx]]
    if capacity_idx + 1 >= len(tokens):
        raise ValueError(f"{path}: missing ML4CO capacity value")
    capacity = int(round(float(tokens[capacity_idx + 1])))

    if len(depot_values) != 2:
        raise ValueError(f"{path}: expected one depot coordinate pair, found {len(depot_values) // 2}")
    if len(point_values) % 2 != 0:
        raise ValueError(f"{path}: odd number of customer coordinate values")

    raw_coords = [(depot_values[0], depot_values[1])]
    raw_coords.extend(
        (point_values[idx], point_values[idx + 1])
        for idx in range(0, len(point_values), 2)
    )
    if len(demand_values) != len(raw_coords) - 1:
        raise ValueError(
            f"{path}: expected {len(raw_coords) - 1} demands, found {len(demand_values)}"
        )
    if capacity <= 0:
        raise ValueError(f"{path}: capacity should be positive")
    if demand_values and max(demand_values) > capacity:
        raise ValueError(f"{path}: customer demand exceeds vehicle capacity")

    scale = 1000.0 if max(max(abs(x), abs(y)) for x, y in raw_coords) <= 1.0 else 1.0
    coords = [(x * scale, y * scale) for x, y in raw_coords]
    demands = [0] + demand_values
    name = path.stem
    return CVRPInstance(
        name=name,
        capacity=capacity,
        coords=coords,
        demands=demands,
        depot_index=0,
        distance_matrix=_distance_matrix(coords),
        declared_vehicles=_vehicles_from_name(name),
    )


def route_cost(instance: CVRPInstance, order: list[int], config: dict[str, Any]) -> tuple[int, list[list[int]]]:
    routes = decode_routes(instance, order, config)
    total = 0
    depot = instance.depot_index
    matrix = instance.distance_matrix
    for route in routes:
        if not route:
            continue
        total += matrix[depot][route[0]]
        for left, right in zip(route, route[1:]):
            total += matrix[left][right]
        total += matrix[route[-1]][depot]
    fleet_policy = str(config.get("fleet_policy", "unbounded"))
    if (
        fleet_policy == "benchmark"
        and instance.declared_vehicles is not None
        and not instance.name.upper().startswith("X-")
        and len(routes) > instance.declared_vehicles
    ):
        total += 1_000_000_000 * (len(routes) - instance.declared_vehicles)
    return int(total), routes


InstanceCacheKey = tuple[str, int, tuple[int, ...], int, int | None]


def _instance_cache_key(instance: CVRPInstance) -> InstanceCacheKey:
    return (
        instance.name,
        instance.capacity,
        tuple(instance.demands),
        instance.depot_index,
        instance.declared_vehicles,
    )


_FIXED_FLEET_PARTITION_CACHE: dict[InstanceCacheKey, list[list[int]]] = {}
_EXPLICIT_ROUTE_CACHE: dict[
    tuple[InstanceCacheKey, tuple[int, ...]],
    list[list[int]],
] = {}


def clear_registered_routes(instance: CVRPInstance) -> None:
    """Remove search-produced route boundaries associated with one instance."""
    instance_key = _instance_cache_key(instance)
    stale_keys = [
        key for key in _EXPLICIT_ROUTE_CACHE
        if key[0] == instance_key
    ]
    for key in stale_keys:
        del _EXPLICIT_ROUTE_CACHE[key]


def register_routes_for_order(
    instance: CVRPInstance,
    order: list[int],
    routes: list[list[int]],
) -> None:
    """Preserve route boundaries for a flattened, externally improved solution."""
    customers = [idx for idx in range(instance.dimension) if idx != instance.depot_index]
    flattened = [customer for route in routes for customer in route]
    if sorted(flattened) != sorted(customers) or flattened != list(order):
        raise ValueError("routes must contain the flattened customer order exactly once")
    if any(load > instance.capacity for load in route_loads(instance, routes)):
        raise ValueError("cannot register a capacity-infeasible route set")
    key = (_instance_cache_key(instance), tuple(order))
    _EXPLICIT_ROUTE_CACHE[key] = [list(route) for route in routes]


def decode_routes(instance: CVRPInstance, order: list[int], config: dict[str, Any]) -> list[list[int]]:
    fleet_policy = str(config.get("fleet_policy", "unbounded"))
    if fleet_policy == "fixed_partition" and instance.declared_vehicles is not None:
        key = (_instance_cache_key(instance), tuple(order))
        cached = _EXPLICIT_ROUTE_CACHE.get(key)
        if cached is not None:
            return [list(route) for route in cached]

        rank = {customer: idx for idx, customer in enumerate(order)}
        partition = _fixed_fleet_partition(instance)
        routes = [
            sorted(group, key=rank.__getitem__)
            for group in partition
            if group
        ]
        routes.sort(key=lambda route: min(rank[customer] for customer in route))
        return routes

    split_policy = str(config.get("split_policy", "greedy"))
    target_fill = float(config.get("target_fill", 0.95))
    capacity = instance.capacity
    routes: list[list[int]] = []
    route: list[int] = []
    load = 0

    for customer in order:
        demand = instance.demands[customer]
        if route and load + demand > capacity:
            routes.append(route)
            route = []
            load = 0
        elif (
            split_policy == "target_fill"
            and route
            and load >= target_fill * capacity
            and load + demand > 0.5 * capacity
        ):
            routes.append(route)
            route = []
            load = 0
        route.append(customer)
        load += demand
    if route:
        routes.append(route)
    return routes


def _fixed_fleet_partition(instance: CVRPInstance) -> list[list[int]]:
    """Build an instance-only capacity partition for a declared fixed fleet."""
    key = _instance_cache_key(instance)
    cached = _FIXED_FLEET_PARTITION_CACHE.get(key)
    if cached is not None:
        return cached

    fleet_size = int(instance.declared_vehicles or 0)
    if fleet_size <= 0:
        raise ValueError("fixed-fleet decoding requires a declared vehicle count")
    customers = [idx for idx in range(instance.dimension) if idx != instance.depot_index]
    if sum(instance.demands[idx] for idx in customers) > fleet_size * instance.capacity:
        raise ValueError("customer demand exceeds the declared fleet capacity")

    # Best-fit decreasing handles the common case without an optional solver.
    groups: list[list[int]] = [[] for _ in range(fleet_size)]
    loads = [0] * fleet_size
    ordered = sorted(customers, key=lambda idx: (-instance.demands[idx], idx))
    failed = False
    for customer in ordered:
        demand = instance.demands[customer]
        feasible = [
            idx for idx, load in enumerate(loads)
            if load + demand <= instance.capacity
        ]
        if not feasible:
            failed = True
            break
        group_idx = max(feasible, key=lambda idx: (loads[idx], -idx))
        groups[group_idx].append(customer)
        loads[group_idx] += demand

    if failed:
        groups = _solve_fixed_fleet_partition(instance, customers, fleet_size)

    if any(load > instance.capacity for load in route_loads(instance, groups)):
        raise RuntimeError("fixed-fleet partition produced an overloaded route")
    flattened = [customer for group in groups for customer in group]
    if sorted(flattened) != sorted(customers):
        raise RuntimeError("fixed-fleet partition lost or duplicated customers")
    _FIXED_FLEET_PARTITION_CACHE[key] = [list(group) for group in groups]
    return _FIXED_FLEET_PARTITION_CACHE[key]


def _solve_fixed_fleet_partition(
    instance: CVRPInstance,
    customers: list[int],
    fleet_size: int,
) -> list[list[int]]:
    """Find a feasible partition when deterministic BFD cannot pack the fleet."""
    try:
        from pyvrp import solve
        from pyvrp.stop import FirstFeasible, MaxRuntime, MultipleCriteria

        from .cvrp_ils import pyvrp_problem_data

        data, _, new_to_old = pyvrp_problem_data(instance)
        result = solve(
            data,
            stop=MultipleCriteria([FirstFeasible(), MaxRuntime(30.0)]),
            seed=0,
            collect_stats=False,
            display=False,
        )
        if result.is_feasible():
            routes = [
                [new_to_old[int(node)] for node in route.visits()]
                for route in result.best.routes()
            ]
            routes.extend([] for _ in range(fleet_size - len(routes)))
            if len(routes) == fleet_size:
                return routes
    except ImportError:
        pass

    # CP-SAT remains a dependency-light fallback for environments without
    # PyVRP or for cases where its first-feasible search reaches the time cap.
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "ortools is required when best-fit cannot construct the declared fleet"
        ) from exc

    model = cp_model.CpModel()
    assignments = {
        (customer_idx, vehicle_idx): model.new_bool_var(
            f"assign_{customer_idx}_{vehicle_idx}"
        )
        for customer_idx in range(len(customers))
        for vehicle_idx in range(fleet_size)
    }
    for customer_idx in range(len(customers)):
        model.add_exactly_one(
            assignments[customer_idx, vehicle_idx]
            for vehicle_idx in range(fleet_size)
        )

    total_demand = sum(instance.demands[customer] for customer in customers)
    total_slack = fleet_size * instance.capacity - total_demand
    minimum_load = max(0, instance.capacity - total_slack)
    loads = []
    for vehicle_idx in range(fleet_size):
        load = model.new_int_var(
            minimum_load,
            instance.capacity,
            f"load_{vehicle_idx}",
        )
        model.add(
            load
            == sum(
                instance.demands[customer]
                * assignments[customer_idx, vehicle_idx]
                for customer_idx, customer in enumerate(customers)
            )
        )
        loads.append(load)

    # Vehicle labels are interchangeable. Sorting their loads removes label
    # symmetry without tying any customer to a particular load class.
    for vehicle_idx in range(1, fleet_size):
        model.add(loads[vehicle_idx - 1] >= loads[vehicle_idx])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        raise RuntimeError("could not construct a capacity-feasible declared fleet")

    return [
        [
            customer
            for customer_idx, customer in enumerate(customers)
            if solver.value(assignments[customer_idx, vehicle_idx])
        ]
        for vehicle_idx in range(fleet_size)
    ]


def route_loads(instance: CVRPInstance, routes: list[list[int]]) -> list[int]:
    return [sum(instance.demands[customer] for customer in route) for route in routes]


def _distance_matrix(coords: list[tuple[float, float]]) -> list[list[int]]:
    n = len(coords)
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            distance = int(math.sqrt(dx * dx + dy * dy) + 0.5)
            matrix[i][j] = distance
            matrix[j][i] = distance
    return matrix


def _initial_order(instance: CVRPInstance, mode: str, rng: random.Random) -> list[int]:
    customers = [idx for idx in range(instance.dimension) if idx != instance.depot_index]
    if mode == "random":
        rng.shuffle(customers)
        return customers
    if mode == "nearest":
        return _nearest_order(instance, customers)
    order = _sweep_order(instance, customers)
    if mode == "hybrid":
        order = list(order)
        for _ in range(max(1, len(order) // 8)):
            i, j = rng.sample(range(len(order)), 2)
            order[i], order[j] = order[j], order[i]
    return order


def _nearest_order(instance: CVRPInstance, customers: list[int]) -> list[int]:
    unvisited = set(customers)
    current = instance.depot_index
    order = []
    while unvisited:
        nxt = min(unvisited, key=lambda node: instance.distance_matrix[current][node])
        order.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return order


def _sweep_order(instance: CVRPInstance, customers: list[int]) -> list[int]:
    depot_x, depot_y = instance.coords[instance.depot_index]
    return sorted(
        customers,
        key=lambda idx: math.atan2(instance.coords[idx][1] - depot_y, instance.coords[idx][0] - depot_x),
    )


def _mutate_order_with_type(
    order: list[int],
    move_mix: str,
    rng: random.Random,
) -> tuple[list[int], str]:
    """Mutate a giant tour and expose the sampled move for online diagnostics."""

    candidate = list(order)
    n = len(candidate)
    if n < 2:
        return candidate, "none"
    move = _choose_move(move_mix, rng)
    if move == "reverse":
        i, j = sorted(rng.sample(range(n), 2))
        candidate[i:j + 1] = reversed(candidate[i:j + 1])
    elif move == "relocate":
        i, j = rng.sample(range(n), 2)
        item = candidate.pop(i)
        candidate.insert(j, item)
    else:
        i, j = rng.sample(range(n), 2)
        candidate[i], candidate[j] = candidate[j], candidate[i]
    return candidate, move


def _choose_move(move_mix: str, rng: random.Random) -> str:
    weights = {
        "mostly_reverse": (0.7, 0.2, 0.1),
        "balanced": (0.34, 0.33, 0.33),
        "mostly_relocate": (0.2, 0.65, 0.15),
        "mostly_swap": (0.25, 0.15, 0.6),
    }.get(move_mix, (0.34, 0.33, 0.33))
    roll = rng.random()
    if roll < weights[0]:
        return "reverse"
    if roll < weights[0] + weights[1]:
        return "relocate"
    return "swap"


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


def _vehicles_from_name(name: str) -> int | None:
    marker = "-k"
    if marker not in name:
        return None
    try:
        return int(name.rsplit(marker, 1)[1])
    except ValueError:
        return None
