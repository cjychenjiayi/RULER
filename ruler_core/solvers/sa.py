"""Online simulated annealing phases for TSP and CVRP routing benchmarks."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from heapq import nsmallest
from typing import Any

from .cvrp_sa import (
    CVRPInstance,
    _accept_uphill as _accept_cvrp_uphill,
    _choose_move,
    _initial_order,
    _mutate_order_with_type,
    decode_routes,
    route_cost,
    route_loads,
)
from .tsp_sa import (
    TSPInstance,
    _accept_uphill as _accept_tsp_uphill,
    _initial_tour,
    _apply_relocate,
    _random_segment,
    _relocate_delta,
    _swap_delta,
    _two_opt_delta,
    tour_length,
)
from .cvrp_ils import solve_cvrp_ils


_MOVE_STAT_KEYS = (
    "attempts",
    "accepted",
    "improving",
    "uphill_accepted",
    "uphill_proposals",
    "uphill_delta_sum",
    "improving_proposals",
    "improving_delta_sum",
)

_NEAREST_CANDIDATE_CACHE: dict[
    tuple[int, int],
    tuple[list[list[int]], tuple[tuple[int, ...], ...]],
] = {}


def _empty_move_stats(names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    return {
        name: {key: 0.0 for key in _MOVE_STAT_KEYS}
        for name in names
    }


def _ensure_move_stats(
    stats: dict[str, dict[str, float]],
    name: str,
) -> dict[str, float]:
    return stats.setdefault(name, {key: 0.0 for key in _MOVE_STAT_KEYS})


def _copy_move_stats(
    stats: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    return {name: dict(values) for name, values in stats.items()}


def _move_metric_values(
    values: dict[str, float],
    *,
    total_iterations: int,
    objective_scale: float,
    temperature: float,
) -> dict[str, float]:
    attempts = float(values.get("attempts", 0.0))
    accepted = float(values.get("accepted", 0.0))
    improving = float(values.get("improving", 0.0))
    uphill_proposals = float(values.get("uphill_proposals", 0.0))
    uphill_delta_sum = float(values.get("uphill_delta_sum", 0.0))
    improving_delta_sum = float(values.get("improving_delta_sum", 0.0))
    mean_uphill_delta = uphill_delta_sum / max(1.0, uphill_proposals)
    return {
        "attempt_rate": attempts / max(1, total_iterations),
        "accept_rate": accepted / max(1.0, attempts),
        "improving_rate": improving / max(1.0, attempts),
        "gain_ratio_per_attempt": (
            improving_delta_sum
            / max(1.0, attempts)
            / max(1.0, objective_scale)
        ),
        "mean_uphill_delta": mean_uphill_delta,
        "temperature_to_uphill_delta": (
            float(temperature) / max(1e-9, mean_uphill_delta)
            if uphill_proposals > 0
            else 0.0
        ),
    }


def _move_phase_metrics(
    stats: dict[str, dict[str, float]],
    start_stats: dict[str, dict[str, float]],
    *,
    names: tuple[str, ...],
    phase_iterations: int,
    objective_scale: float,
    temperature: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    productivities: dict[str, float] = {}
    for name in names:
        current = _ensure_move_stats(stats, name)
        previous = start_stats.get(name, {})
        delta = {
            key: float(current.get(key, 0.0)) - float(previous.get(key, 0.0))
            for key in _MOVE_STAT_KEYS
        }
        values = _move_metric_values(
            delta,
            total_iterations=phase_iterations,
            objective_scale=objective_scale,
            temperature=temperature,
        )
        for metric, value in values.items():
            out[f"{name}_{metric}"] = float(value)
        productivities[name] = values["gain_ratio_per_attempt"]
    productive = max(names, key=lambda name: productivities[name])
    out["productive_move_family"] = productive
    out["productive_move_gain_ratio_per_attempt"] = float(productivities[productive])
    return out


def _move_state_metrics(
    stats: dict[str, dict[str, float]],
    *,
    names: tuple[str, ...],
    iterations: int,
    objective_scale: float,
    temperature: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    productivities: dict[str, float] = {}
    for name in names:
        values = _move_metric_values(
            _ensure_move_stats(stats, name),
            total_iterations=iterations,
            objective_scale=objective_scale,
            temperature=temperature,
        )
        for metric, value in values.items():
            out[f"{name}_{metric}"] = float(value)
        productivities[name] = values["gain_ratio_per_attempt"]
    productive = max(names, key=lambda name: productivities[name])
    out["productive_move_family"] = productive
    out["productive_move_gain_ratio_per_attempt"] = float(productivities[productive])
    return out


@dataclass
class TSPOnlineSAState:
    tour: list[int]
    current_length: int
    best_tour: list[int]
    best_length: int
    initial_length: int
    temperature: float
    initial_temperature: float
    iterations: int = 0
    accepted_moves: int = 0
    improving_moves: int = 0
    uphill_accepted: int = 0
    uphill_proposals: int = 0
    uphill_delta_sum: float = 0.0
    improving_proposals: int = 0
    improving_delta_sum: float = 0.0
    reheats: int = 0
    best_iteration: int = 0
    no_improve: int = 0
    move_stats: dict[str, dict[str, float]] = field(
        default_factory=lambda: _empty_move_stats(("two_opt", "relocate", "swap"))
    )
    samples: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "TSPOnlineSAState":
        return TSPOnlineSAState(
            tour=list(self.tour),
            current_length=int(self.current_length),
            best_tour=list(self.best_tour),
            best_length=int(self.best_length),
            initial_length=int(self.initial_length),
            temperature=float(self.temperature),
            initial_temperature=float(self.initial_temperature),
            iterations=int(self.iterations),
            accepted_moves=int(self.accepted_moves),
            improving_moves=int(self.improving_moves),
            uphill_accepted=int(self.uphill_accepted),
            uphill_proposals=int(self.uphill_proposals),
            uphill_delta_sum=float(self.uphill_delta_sum),
            improving_proposals=int(self.improving_proposals),
            improving_delta_sum=float(self.improving_delta_sum),
            reheats=int(self.reheats),
            best_iteration=int(self.best_iteration),
            no_improve=int(self.no_improve),
            move_stats={name: dict(values) for name, values in self.move_stats.items()},
            samples=[dict(row) for row in self.samples],
        )


@dataclass
class CVRPOnlineSAState:
    order: list[int]
    current_cost: int
    current_routes: list[list[int]]
    best_order: list[int]
    best_cost: int
    best_routes: list[list[int]]
    initial_cost: int
    initial_route_count: int
    temperature: float
    initial_temperature: float
    iterations: int = 0
    accepted_moves: int = 0
    improving_moves: int = 0
    uphill_accepted: int = 0
    uphill_proposals: int = 0
    uphill_delta_sum: float = 0.0
    improving_proposals: int = 0
    improving_delta_sum: float = 0.0
    reheats: int = 0
    best_iteration: int = 0
    no_improve: int = 0
    intensifier: str = "none"
    intensifier_iterations: int = 0
    intensifier_applications: int = 0
    intensifier_incumbent_applications: int = 0
    intensifier_restart_applications: int = 0
    intensifier_cost_gain: int = 0
    intensifier_runtime_ms: float = 0.0
    pre_intensifier_initial_cost: int = 0
    move_stats: dict[str, dict[str, float]] = field(
        default_factory=lambda: _empty_move_stats(("reverse", "relocate", "swap"))
    )
    samples: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "CVRPOnlineSAState":
        return CVRPOnlineSAState(
            order=list(self.order),
            current_cost=int(self.current_cost),
            current_routes=[list(route) for route in self.current_routes],
            best_order=list(self.best_order),
            best_cost=int(self.best_cost),
            best_routes=[list(route) for route in self.best_routes],
            initial_cost=int(self.initial_cost),
            initial_route_count=int(self.initial_route_count),
            temperature=float(self.temperature),
            initial_temperature=float(self.initial_temperature),
            iterations=int(self.iterations),
            accepted_moves=int(self.accepted_moves),
            improving_moves=int(self.improving_moves),
            uphill_accepted=int(self.uphill_accepted),
            uphill_proposals=int(self.uphill_proposals),
            uphill_delta_sum=float(self.uphill_delta_sum),
            improving_proposals=int(self.improving_proposals),
            improving_delta_sum=float(self.improving_delta_sum),
            reheats=int(self.reheats),
            best_iteration=int(self.best_iteration),
            no_improve=int(self.no_improve),
            intensifier=str(self.intensifier),
            intensifier_iterations=int(self.intensifier_iterations),
            intensifier_applications=int(self.intensifier_applications),
            intensifier_incumbent_applications=int(
                self.intensifier_incumbent_applications
            ),
            intensifier_restart_applications=int(
                self.intensifier_restart_applications
            ),
            intensifier_cost_gain=int(self.intensifier_cost_gain),
            intensifier_runtime_ms=float(self.intensifier_runtime_ms),
            pre_intensifier_initial_cost=int(self.pre_intensifier_initial_cost),
            move_stats={name: dict(values) for name, values in self.move_stats.items()},
            samples=[dict(row) for row in self.samples],
        )


def initialize_tsp_online_sa(instance: TSPInstance, config: dict[str, Any], *, seed: int) -> TSPOnlineSAState:
    rng = random.Random(seed)
    tour = _initial_tour(instance, str(config.get("initial_solution", "nearest")), rng)
    length = tour_length(instance.distance_matrix, tour)
    initial_temperature = max(float(config.get("initial_temperature", 50.0)), 1e-9)
    return TSPOnlineSAState(
        tour=list(tour),
        current_length=int(length),
        best_tour=list(tour),
        best_length=int(length),
        initial_length=int(length),
        temperature=float(initial_temperature),
        initial_temperature=float(initial_temperature),
    )


def initialize_cvrp_online_sa(
    instance: CVRPInstance,
    config: dict[str, Any],
    *,
    seed: int,
    intensifier: str = "none",
    intensifier_bootstrap_iterations: int = 0,
) -> CVRPOnlineSAState:
    rng = random.Random(seed)
    order = _initial_order(instance, str(config.get("initial_solution", "sweep")), rng)
    cost, routes = route_cost(instance, order, config)
    initial_temperature = max(float(config.get("initial_temperature", 100.0)), 1e-9)
    state = CVRPOnlineSAState(
        order=list(order),
        current_cost=int(cost),
        current_routes=[list(route) for route in routes],
        best_order=list(order),
        best_cost=int(cost),
        best_routes=[list(route) for route in routes],
        initial_cost=int(cost),
        initial_route_count=len(routes),
        temperature=float(initial_temperature),
        initial_temperature=float(initial_temperature),
        intensifier=str(intensifier),
        pre_intensifier_initial_cost=int(cost),
    )
    if intensifier == "pyvrp_ils" and intensifier_bootstrap_iterations > 0:
        _apply_cvrp_ils(
            instance,
            state,
            config,
            max_iterations=intensifier_bootstrap_iterations,
            seed=seed * 1000 + 983,
            use_incumbent=False,
        )
        state.initial_cost = int(state.best_cost)
        state.initial_route_count = len(state.best_routes)
    return state


def run_tsp_online_phase(
    instance: TSPInstance,
    parent: TSPOnlineSAState,
    config: dict[str, Any],
    *,
    phase_iterations: int,
    seed: int,
    schedule_mode: str = "legacy",
    reheat_horizon_iterations: int | None = None,
) -> tuple[TSPOnlineSAState, dict[str, Any]]:
    state = parent.clone()
    rng = random.Random(seed)
    begin = time.perf_counter()

    phase_iterations = int(phase_iterations)
    previous_initial_temperature = max(float(state.initial_temperature), 1e-9)
    previous_temperature = float(state.temperature)
    target_initial_temperature = max(float(config.get("initial_temperature", 50.0)), 1e-9)
    state.temperature = _phase_temperature(
        state.temperature,
        previous_initial_temperature,
        target_initial_temperature,
    )
    state.initial_temperature = target_initial_temperature
    phase_start_temperature = float(state.temperature)
    cooling_rate = float(config.get("cooling_rate", 0.98))
    markov_chain_factor = float(config.get("markov_chain_factor", 5.0))
    reheat_threshold = float(config.get("reheat_threshold", 0.25))
    reheat_factor = float(config.get("reheat_factor", 2.0))
    two_opt_bias = float(config.get("two_opt_bias", 0.8))
    secondary_move = str(config.get("secondary_move", "relocate"))
    acceptance_mode = str(config.get("acceptance_mode", "metropolis"))
    candidate_move_probability = float(config.get("candidate_move_probability", 0.0))
    candidate_neighbor_count = int(config.get("candidate_neighbor_count", 0))

    n = instance.dimension
    chain_length = max(1, int(round(markov_chain_factor * n)))
    reheat_horizon = max(1, int(reheat_horizon_iterations or phase_iterations))
    reheat_after = max(1, int(reheat_threshold * reheat_horizon))
    sample_every = max(1, phase_iterations // 5)
    schedule_mode = _normalize_schedule_mode(schedule_mode)

    start_best = state.best_length
    start_current = state.current_length
    start_iter = state.iterations
    start_accepted = state.accepted_moves
    start_improving = state.improving_moves
    start_uphill = state.uphill_accepted
    start_uphill_proposals = state.uphill_proposals
    start_uphill_delta_sum = state.uphill_delta_sum
    start_improving_proposals = state.improving_proposals
    start_improving_delta_sum = state.improving_delta_sum
    start_reheats = state.reheats
    start_move_stats = _copy_move_stats(state.move_stats)
    cooling_events = 0
    candidate_guided_attempts = 0
    candidate_guided_improving = 0
    candidate_lists = _nearest_candidates(
        instance.distance_matrix,
        candidate_neighbor_count,
    )
    positions = {node: index for index, node in enumerate(state.tour)}

    for local_iter in range(1, phase_iterations + 1):
        state.iterations += 1
        guided = bool(
            candidate_lists
            and rng.random() < candidate_move_probability
        )
        if rng.random() < two_opt_bias:
            if guided:
                i, j = _candidate_two_opt_indices(
                    state.tour, positions, candidate_lists, rng
                )
            else:
                i, j = _random_segment(n, rng)
            delta = _two_opt_delta(instance.distance_matrix, state.tour, i, j)
            move = ("2opt", i, j)
            move_name = "two_opt"
        elif secondary_move == "relocate":
            if guided:
                i, j = _candidate_directed_indices(
                    state.tour, positions, candidate_lists, rng
                )
            else:
                i, j = rng.sample(range(n), 2)
            delta = _relocate_delta(instance.distance_matrix, state.tour, i, j)
            move = ("relocate", i, j)
            move_name = "relocate"
        else:
            if guided:
                i, j = _candidate_directed_indices(
                    state.tour, positions, candidate_lists, rng
                )
            else:
                i, j = sorted(rng.sample(range(n), 2))
            delta = _swap_delta(instance.distance_matrix, state.tour, i, j)
            move = ("swap", i, j)
            move_name = "swap"

        if guided:
            candidate_guided_attempts += 1
            if delta < 0:
                candidate_guided_improving += 1

        move_stats = _ensure_move_stats(state.move_stats, move_name)
        move_stats["attempts"] += 1

        if delta > 0:
            state.uphill_proposals += 1
            state.uphill_delta_sum += float(delta)
            move_stats["uphill_proposals"] += 1
            move_stats["uphill_delta_sum"] += float(delta)
        elif delta < 0:
            state.improving_proposals += 1
            state.improving_delta_sum += float(-delta)
            move_stats["improving_proposals"] += 1
            move_stats["improving_delta_sum"] += float(-delta)

        accept = delta <= 0 or _accept_tsp_uphill(
            delta,
            state.temperature,
            target_initial_temperature,
            acceptance_mode,
            rng,
        )
        if accept:
            if move[0] == "2opt":
                state.tour[move[1]:move[2] + 1] = reversed(state.tour[move[1]:move[2] + 1])
                for index in range(move[1], move[2] + 1):
                    positions[state.tour[index]] = index
            elif move[0] == "relocate":
                _apply_relocate(state.tour, move[1], move[2])
                positions = {node: index for index, node in enumerate(state.tour)}
            else:
                state.tour[move[1]], state.tour[move[2]] = state.tour[move[2]], state.tour[move[1]]
                positions[state.tour[move[1]]] = move[1]
                positions[state.tour[move[2]]] = move[2]
            move_stats["accepted"] += 1
            state.current_length += int(delta)
            state.accepted_moves += 1
            if delta < 0:
                state.improving_moves += 1
                move_stats["improving"] += 1
            elif delta > 0:
                state.uphill_accepted += 1
                move_stats["uphill_accepted"] += 1

            if state.current_length < state.best_length:
                state.best_length = int(state.current_length)
                state.best_tour = list(state.tour)
                state.best_iteration = int(state.iterations)
                state.no_improve = 0
            else:
                state.no_improve += 1
        else:
            state.no_improve += 1

        schedule_iteration = state.iterations if schedule_mode == "global" else local_iter
        if schedule_iteration % chain_length == 0:
            state.temperature *= cooling_rate
            cooling_events += 1
        if state.no_improve >= reheat_after:
            state.temperature = min(target_initial_temperature, max(state.temperature * reheat_factor, state.temperature + 1e-9))
            state.reheats += 1
            state.no_improve = 0

        if local_iter == 1 or local_iter % sample_every == 0 or local_iter == phase_iterations:
            state.samples.append({
                "iteration": int(state.iterations),
                "current_length": int(state.current_length),
                "best_length": int(state.best_length),
                "temperature": float(state.temperature),
                "accepted_moves": int(state.accepted_moves),
                "improving_moves": int(state.improving_moves),
                "uphill_accepted": int(state.uphill_accepted),
            })

    phase_accepted = state.accepted_moves - start_accepted
    phase_improving = state.improving_moves - start_improving
    phase_uphill = state.uphill_accepted - start_uphill
    phase_uphill_proposals = state.uphill_proposals - start_uphill_proposals
    phase_uphill_delta_sum = state.uphill_delta_sum - start_uphill_delta_sum
    phase_improving_proposals = state.improving_proposals - start_improving_proposals
    phase_improving_delta_sum = state.improving_delta_sum - start_improving_delta_sum
    mean_uphill_delta = phase_uphill_delta_sum / max(1, phase_uphill_proposals)
    mean_improving_delta = phase_improving_delta_sum / max(1, phase_improving_proposals)
    metrics = {
        "phase_iterations": int(phase_iterations),
        "best_length_delta": int(start_best - state.best_length),
        "best_length_delta_ratio": float((start_best - state.best_length) / max(1.0, float(start_best))),
        "current_length_delta": int(start_current - state.current_length),
        "current_length_delta_ratio": float(
            (start_current - state.current_length) / max(1.0, float(start_current))
        ),
        "accepted_moves": int(phase_accepted),
        "improving_moves": int(phase_improving),
        "uphill_accepted": int(phase_uphill),
        "reheats": int(state.reheats - start_reheats),
        "accepted_rate": phase_accepted / max(1, phase_iterations),
        "improving_rate": phase_improving / max(1, phase_iterations),
        "uphill_accept_rate": phase_uphill / max(1, phase_iterations),
        "uphill_proposal_rate": phase_uphill_proposals / max(1, phase_iterations),
        "improving_proposal_rate": phase_improving_proposals / max(1, phase_iterations),
        "uphill_acceptance_fraction": phase_uphill / max(1, phase_uphill_proposals),
        "mean_uphill_delta": float(mean_uphill_delta),
        "mean_improving_delta": float(mean_improving_delta),
        "initial_temperature_to_uphill_delta": float(target_initial_temperature / max(1e-9, mean_uphill_delta)),
        "improving_share_accepted": phase_improving / max(1, phase_accepted),
        "uphill_share_accepted": phase_uphill / max(1, phase_accepted),
        "current_best_gap_ratio": (state.current_length - state.best_length) / max(1.0, float(state.best_length)),
        "moves_per_node": float(phase_iterations / max(1, n)),
        "schedule_mode": schedule_mode,
        "effective_chain_length": int(chain_length),
        "reheat_horizon_iterations": int(reheat_horizon),
        "effective_reheat_after": int(reheat_after),
        "cooling_events": int(cooling_events),
        "stagnation_fraction": _phase_stagnation_fraction(state.best_iteration, start_iter, phase_iterations),
        "temperature_ratio": float(state.temperature / max(target_initial_temperature, 1e-9)),
        "previous_initial_temperature": float(previous_initial_temperature),
        "target_initial_temperature": float(target_initial_temperature),
        "temperature_before_rescale": float(previous_temperature),
        "temperature_at_phase_start": float(phase_start_temperature),
        "runtime_ms": float((time.perf_counter() - begin) * 1000.0),
        "candidate_move_probability": float(candidate_move_probability),
        "candidate_neighbor_count": int(candidate_neighbor_count),
        "candidate_guided_attempt_rate": float(
            candidate_guided_attempts / max(1, phase_iterations)
        ),
        "candidate_guided_improving_rate": float(
            candidate_guided_improving / max(1, candidate_guided_attempts)
        ),
    }
    metrics.update(_move_phase_metrics(
        state.move_stats,
        start_move_stats,
        names=("two_opt", "relocate", "swap"),
        phase_iterations=phase_iterations,
        objective_scale=float(start_best),
        temperature=target_initial_temperature,
    ))
    return state, metrics


def run_cvrp_online_phase(
    instance: CVRPInstance,
    parent: CVRPOnlineSAState,
    config: dict[str, Any],
    *,
    phase_iterations: int,
    seed: int,
    schedule_mode: str = "legacy",
    reheat_horizon_iterations: int | None = None,
    intensifier_iterations: int = 0,
) -> tuple[CVRPOnlineSAState, dict[str, Any]]:
    state = parent.clone()
    rng = random.Random(seed)
    begin = time.perf_counter()

    phase_iterations = int(phase_iterations)
    # Changing split controls changes how the current order is decoded. Treat
    # that as part of the solver state transition and keep the best feasible
    # route plan seen so far.
    state.current_cost, state.current_routes = route_cost(instance, state.order, config)
    candidate_best_cost, candidate_best_routes = route_cost(instance, state.best_order, config)
    if candidate_best_cost < state.best_cost:
        state.best_cost = int(candidate_best_cost)
        state.best_routes = [list(route) for route in candidate_best_routes]
        state.best_iteration = int(state.iterations)

    previous_initial_temperature = max(float(state.initial_temperature), 1e-9)
    previous_temperature = float(state.temperature)
    target_initial_temperature = max(float(config.get("initial_temperature", 100.0)), 1e-9)
    state.temperature = _phase_temperature(
        state.temperature,
        previous_initial_temperature,
        target_initial_temperature,
    )
    state.initial_temperature = target_initial_temperature
    phase_start_temperature = float(state.temperature)
    cooling_rate = float(config.get("cooling_rate", 0.985))
    markov_chain_factor = float(config.get("markov_chain_factor", 6.0))
    reheat_threshold = float(config.get("reheat_threshold", 0.25))
    reheat_factor = float(config.get("reheat_factor", 2.0))
    acceptance_mode = str(config.get("acceptance_mode", "metropolis"))
    candidate_move_probability = float(config.get("candidate_move_probability", 0.0))
    candidate_neighbor_count = int(config.get("candidate_neighbor_count", 0))

    n = len(state.order)
    chain_length = max(1, int(round(markov_chain_factor * max(1, n))))
    reheat_horizon = max(1, int(reheat_horizon_iterations or phase_iterations))
    reheat_after = max(1, int(reheat_threshold * reheat_horizon))
    sample_every = max(1, phase_iterations // 5)
    schedule_mode = _normalize_schedule_mode(schedule_mode)

    start_best = state.best_cost
    start_current = state.current_cost
    start_route_count = len(state.current_routes)
    start_iter = state.iterations
    start_accepted = state.accepted_moves
    start_improving = state.improving_moves
    start_uphill = state.uphill_accepted
    start_uphill_proposals = state.uphill_proposals
    start_uphill_delta_sum = state.uphill_delta_sum
    start_improving_proposals = state.improving_proposals
    start_improving_delta_sum = state.improving_delta_sum
    start_reheats = state.reheats
    start_capacity_fill = _mean([
        load / instance.capacity for load in route_loads(instance, state.current_routes)
    ])
    start_move_stats = _copy_move_stats(state.move_stats)
    start_intensifier_iterations = int(state.intensifier_iterations)
    start_intensifier_applications = int(state.intensifier_applications)
    start_intensifier_incumbent = int(state.intensifier_incumbent_applications)
    start_intensifier_restart = int(state.intensifier_restart_applications)
    start_intensifier_gain = int(state.intensifier_cost_gain)
    start_intensifier_runtime = float(state.intensifier_runtime_ms)
    cooling_events = 0
    candidate_guided_attempts = 0
    candidate_guided_improving = 0
    candidate_lists = _nearest_candidates(
        instance.distance_matrix,
        candidate_neighbor_count,
    )

    for local_iter in range(1, phase_iterations + 1):
        state.iterations += 1
        guided = bool(
            candidate_lists
            and rng.random() < candidate_move_probability
        )
        if guided:
            candidate_order, move_name = _candidate_cvrp_move(
                state.order,
                str(config.get("move_mix", "balanced")),
                candidate_lists,
                rng,
            )
            candidate_guided_attempts += 1
        else:
            candidate_order, move_name = _mutate_order_with_type(
                state.order,
                str(config.get("move_mix", "balanced")),
                rng,
            )
        candidate_cost, candidate_routes = route_cost(instance, candidate_order, config)
        delta = candidate_cost - state.current_cost
        if guided and delta < 0:
            candidate_guided_improving += 1
        move_stats = _ensure_move_stats(state.move_stats, move_name)
        move_stats["attempts"] += 1

        if delta > 0:
            state.uphill_proposals += 1
            state.uphill_delta_sum += float(delta)
            move_stats["uphill_proposals"] += 1
            move_stats["uphill_delta_sum"] += float(delta)
        elif delta < 0:
            state.improving_proposals += 1
            state.improving_delta_sum += float(-delta)
            move_stats["improving_proposals"] += 1
            move_stats["improving_delta_sum"] += float(-delta)

        accept = delta <= 0 or _accept_cvrp_uphill(
            delta,
            state.temperature,
            target_initial_temperature,
            acceptance_mode,
            rng,
        )
        if accept:
            move_stats["accepted"] += 1
            state.order = candidate_order
            state.current_cost = int(candidate_cost)
            state.current_routes = [list(route) for route in candidate_routes]
            state.accepted_moves += 1
            if delta < 0:
                state.improving_moves += 1
                move_stats["improving"] += 1
            elif delta > 0:
                state.uphill_accepted += 1
                move_stats["uphill_accepted"] += 1

            if state.current_cost < state.best_cost:
                state.best_order = list(state.order)
                state.best_cost = int(state.current_cost)
                state.best_routes = [list(route) for route in state.current_routes]
                state.best_iteration = int(state.iterations)
                state.no_improve = 0
            else:
                state.no_improve += 1
        else:
            state.no_improve += 1

        schedule_iteration = state.iterations if schedule_mode == "global" else local_iter
        if schedule_iteration % chain_length == 0:
            state.temperature *= cooling_rate
            cooling_events += 1
        if state.no_improve >= reheat_after:
            state.temperature = min(target_initial_temperature, max(state.temperature * reheat_factor, state.temperature + 1e-9))
            state.reheats += 1
            state.no_improve = 0

        if local_iter == 1 or local_iter % sample_every == 0 or local_iter == phase_iterations:
            state.samples.append({
                "iteration": int(state.iterations),
                "current_cost": int(state.current_cost),
                "best_cost": int(state.best_cost),
                "current_route_count": len(state.current_routes),
                "best_route_count": len(state.best_routes),
                "temperature": float(state.temperature),
                "accepted_moves": int(state.accepted_moves),
                "improving_moves": int(state.improving_moves),
                "uphill_accepted": int(state.uphill_accepted),
            })

    # Preserve the controller-owned SA response before the fixed downstream
    # intensifier can collapse distinct sibling trajectories to the same cost.
    pre_intensifier_best_cost = int(state.best_cost)
    pre_intensifier_current_cost = int(state.current_cost)
    pre_intensifier_best_route_count = int(len(state.best_routes))
    if state.intensifier == "pyvrp_ils" and intensifier_iterations > 0:
        _apply_cvrp_ils(
            instance,
            state,
            config,
            max_iterations=intensifier_iterations,
            seed=seed * 1000 + 991,
            use_incumbent=True,
        )

    phase_accepted = state.accepted_moves - start_accepted
    phase_improving = state.improving_moves - start_improving
    phase_uphill = state.uphill_accepted - start_uphill
    phase_uphill_proposals = state.uphill_proposals - start_uphill_proposals
    phase_uphill_delta_sum = state.uphill_delta_sum - start_uphill_delta_sum
    phase_improving_proposals = state.improving_proposals - start_improving_proposals
    phase_improving_delta_sum = state.improving_delta_sum - start_improving_delta_sum
    mean_uphill_delta = phase_uphill_delta_sum / max(1, phase_uphill_proposals)
    mean_improving_delta = phase_improving_delta_sum / max(1, phase_improving_proposals)
    current_capacity_fill = _mean([
        load / instance.capacity for load in route_loads(instance, state.current_routes)
    ])
    declared_vehicles = instance.declared_vehicles or len(state.best_routes)
    metrics = {
        "phase_iterations": int(phase_iterations),
        "best_cost_delta": int(start_best - state.best_cost),
        "best_cost_delta_ratio": float((start_best - state.best_cost) / max(1.0, float(start_best))),
        "current_cost_delta": int(start_current - state.current_cost),
        "current_cost_delta_ratio": float(
            (start_current - state.current_cost) / max(1.0, float(start_current))
        ),
        "route_count_delta": int(start_route_count - len(state.current_routes)),
        "accepted_moves": int(phase_accepted),
        "improving_moves": int(phase_improving),
        "uphill_accepted": int(phase_uphill),
        "reheats": int(state.reheats - start_reheats),
        "accepted_rate": phase_accepted / max(1, phase_iterations),
        "improving_rate": phase_improving / max(1, phase_iterations),
        "uphill_accept_rate": phase_uphill / max(1, phase_iterations),
        "uphill_proposal_rate": phase_uphill_proposals / max(1, phase_iterations),
        "improving_proposal_rate": phase_improving_proposals / max(1, phase_iterations),
        "uphill_acceptance_fraction": phase_uphill / max(1, phase_uphill_proposals),
        "mean_uphill_delta": float(mean_uphill_delta),
        "mean_improving_delta": float(mean_improving_delta),
        "initial_temperature_to_uphill_delta": float(target_initial_temperature / max(1e-9, mean_uphill_delta)),
        "improving_share_accepted": phase_improving / max(1, phase_accepted),
        "uphill_share_accepted": phase_uphill / max(1, phase_accepted),
        "current_best_gap_ratio": (state.current_cost - state.best_cost) / max(1.0, float(state.best_cost)),
        "current_route_count": int(len(state.current_routes)),
        "best_route_count": int(len(state.best_routes)),
        "excess_routes": int(max(0, len(state.best_routes) - declared_vehicles)),
        "mean_capacity_fill": float(current_capacity_fill),
        "capacity_fill_delta": float(current_capacity_fill - start_capacity_fill),
        "moves_per_customer": float(phase_iterations / max(1, n)),
        "schedule_mode": schedule_mode,
        "effective_chain_length": int(chain_length),
        "reheat_horizon_iterations": int(reheat_horizon),
        "effective_reheat_after": int(reheat_after),
        "cooling_events": int(cooling_events),
        "stagnation_fraction": _phase_stagnation_fraction(state.best_iteration, start_iter, phase_iterations),
        "temperature_ratio": float(state.temperature / max(target_initial_temperature, 1e-9)),
        "previous_initial_temperature": float(previous_initial_temperature),
        "target_initial_temperature": float(target_initial_temperature),
        "temperature_before_rescale": float(previous_temperature),
        "temperature_at_phase_start": float(phase_start_temperature),
        "runtime_ms": float((time.perf_counter() - begin) * 1000.0),
        "candidate_move_probability": float(candidate_move_probability),
        "candidate_neighbor_count": int(candidate_neighbor_count),
        "candidate_guided_attempt_rate": float(
            candidate_guided_attempts / max(1, phase_iterations)
        ),
        "candidate_guided_improving_rate": float(
            candidate_guided_improving / max(1, candidate_guided_attempts)
        ),
        "pre_intensifier_best_cost": pre_intensifier_best_cost,
        "pre_intensifier_current_cost": pre_intensifier_current_cost,
        "pre_intensifier_best_route_count": pre_intensifier_best_route_count,
        "pre_intensifier_best_cost_delta": int(
            start_best - pre_intensifier_best_cost
        ),
        "pre_intensifier_best_cost_delta_ratio": float(
            (start_best - pre_intensifier_best_cost)
            / max(1.0, float(start_best))
        ),
        "post_intensifier_best_cost": int(state.best_cost),
        "intensifier": str(state.intensifier),
        "intensifier_iterations": int(
            state.intensifier_iterations - start_intensifier_iterations
        ),
        "intensifier_applications": int(
            state.intensifier_applications - start_intensifier_applications
        ),
        "intensifier_incumbent_applications": int(
            state.intensifier_incumbent_applications - start_intensifier_incumbent
        ),
        "intensifier_restart_applications": int(
            state.intensifier_restart_applications - start_intensifier_restart
        ),
        "intensifier_cost_gain": int(
            state.intensifier_cost_gain - start_intensifier_gain
        ),
        "intensifier_runtime_ms": float(
            state.intensifier_runtime_ms - start_intensifier_runtime
        ),
    }
    ils_iterations = int(metrics["intensifier_iterations"])
    ils_gain = int(metrics["intensifier_cost_gain"])
    history_length = _as_int(config, "ils_history_length", 300, low=1)
    requested_start = str(config.get("ils_start_mode", "incumbent"))
    if metrics["intensifier_incumbent_applications"]:
        effective_start = "incumbent"
    elif metrics["intensifier_restart_applications"]:
        effective_start = "restart"
    else:
        effective_start = "none"
    metrics.update({
        "intensifier_gain_ratio": float(ils_gain / max(1.0, float(start_best))),
        "ils_history_length_effective": int(history_length),
        "ils_no_improvement_horizon": int(max(50, 4 * history_length)),
        "intensifier_to_history_ratio": float(ils_iterations / max(1, history_length)),
        "intensifier_start_mode": requested_start,
        "intensifier_effective_start_mode": effective_start,
    })
    metrics.update(_move_phase_metrics(
        state.move_stats,
        start_move_stats,
        names=("reverse", "relocate", "swap"),
        phase_iterations=phase_iterations,
        objective_scale=float(start_best),
        temperature=target_initial_temperature,
    ))
    return state, metrics


def summarize_tsp_online_state(state: TSPOnlineSAState, *, reference_length: float | None = None) -> dict[str, Any]:
    out = {
        "solver": "simulated_annealing",
        "iterations": int(state.iterations),
        "initial_length": int(state.initial_length),
        "current_length": int(state.current_length),
        "best_length": int(state.best_length),
        "accepted_moves": int(state.accepted_moves),
        "improving_moves": int(state.improving_moves),
        "uphill_accepted": int(state.uphill_accepted),
        "reheats": int(state.reheats),
        "accepted_rate": state.accepted_moves / max(1, state.iterations),
        "improving_rate": state.improving_moves / max(1, state.iterations),
        "uphill_accept_rate": state.uphill_accepted / max(1, state.iterations),
        "uphill_proposal_rate": state.uphill_proposals / max(1, state.iterations),
        "improving_proposal_rate": state.improving_proposals / max(1, state.iterations),
        "uphill_acceptance_fraction": state.uphill_accepted / max(1, state.uphill_proposals),
        "mean_uphill_delta": state.uphill_delta_sum / max(1, state.uphill_proposals),
        "mean_improving_delta": state.improving_delta_sum / max(1, state.improving_proposals),
        "initial_temperature_to_uphill_delta": state.initial_temperature / max(
            1e-9, state.uphill_delta_sum / max(1, state.uphill_proposals)
        ),
        "stagnation_fraction": (state.iterations - state.best_iteration) / max(1, state.iterations),
        "temperature": float(state.temperature),
        "temperature_ratio": float(state.temperature / max(state.initial_temperature, 1e-9)),
        "improvement_ratio": (state.initial_length - state.best_length) / max(1.0, float(state.initial_length)),
    }
    out.update(_move_state_metrics(
        state.move_stats,
        names=("two_opt", "relocate", "swap"),
        iterations=state.iterations,
        objective_scale=float(state.initial_length),
        temperature=state.initial_temperature,
    ))
    if reference_length is not None:
        scale = max(1.0, float(reference_length))
        out["reference_length"] = float(reference_length)
        out["relative_gap"] = float((state.best_length - reference_length) / scale)
        out["best_fraction_of_reference"] = float(state.best_length / scale)
    return out


def summarize_cvrp_online_state(
    instance: CVRPInstance,
    state: CVRPOnlineSAState,
    *,
    reference_cost: float | None = None,
) -> dict[str, Any]:
    loads = route_loads(instance, state.best_routes)
    declared_vehicles = instance.declared_vehicles or len(state.best_routes)
    out = {
        "solver": "simulated_annealing",
        "iterations": int(state.iterations),
        "initial_cost": int(state.initial_cost),
        "current_cost": int(state.current_cost),
        "best_cost": int(state.best_cost),
        "accepted_moves": int(state.accepted_moves),
        "improving_moves": int(state.improving_moves),
        "uphill_accepted": int(state.uphill_accepted),
        "reheats": int(state.reheats),
        "accepted_rate": state.accepted_moves / max(1, state.iterations),
        "improving_rate": state.improving_moves / max(1, state.iterations),
        "uphill_accept_rate": state.uphill_accepted / max(1, state.iterations),
        "uphill_proposal_rate": state.uphill_proposals / max(1, state.iterations),
        "improving_proposal_rate": state.improving_proposals / max(1, state.iterations),
        "uphill_acceptance_fraction": state.uphill_accepted / max(1, state.uphill_proposals),
        "mean_uphill_delta": state.uphill_delta_sum / max(1, state.uphill_proposals),
        "mean_improving_delta": state.improving_delta_sum / max(1, state.improving_proposals),
        "initial_temperature_to_uphill_delta": state.initial_temperature / max(
            1e-9, state.uphill_delta_sum / max(1, state.uphill_proposals)
        ),
        "stagnation_fraction": (state.iterations - state.best_iteration) / max(1, state.iterations),
        "temperature": float(state.temperature),
        "temperature_ratio": float(state.temperature / max(state.initial_temperature, 1e-9)),
        "improvement_ratio": (state.initial_cost - state.best_cost) / max(1.0, float(state.initial_cost)),
        "best_route_count": int(len(state.best_routes)),
        "current_route_count": int(len(state.current_routes)),
        "excess_routes": int(max(0, len(state.best_routes) - declared_vehicles)),
        "mean_capacity_fill": _mean([load / instance.capacity for load in loads]),
        "intensifier": str(state.intensifier),
        "intensifier_iterations": int(state.intensifier_iterations),
        "intensifier_applications": int(state.intensifier_applications),
        "intensifier_incumbent_applications": int(
            state.intensifier_incumbent_applications
        ),
        "intensifier_restart_applications": int(
            state.intensifier_restart_applications
        ),
        "intensifier_cost_gain": int(state.intensifier_cost_gain),
        "intensifier_runtime_ms": float(state.intensifier_runtime_ms),
        "pre_intensifier_initial_cost": int(state.pre_intensifier_initial_cost),
    }
    out.update(_move_state_metrics(
        state.move_stats,
        names=("reverse", "relocate", "swap"),
        iterations=state.iterations,
        objective_scale=float(state.initial_cost),
        temperature=state.initial_temperature,
    ))
    if reference_cost is not None:
        scale = max(1.0, float(reference_cost))
        out["reference_cost"] = float(reference_cost)
        out["relative_gap"] = float((state.best_cost - reference_cost) / scale)
        out["best_fraction_of_reference"] = float(state.best_cost / scale)
    return out


def _apply_cvrp_ils(
    instance: CVRPInstance,
    state: CVRPOnlineSAState,
    config: dict[str, Any],
    *,
    max_iterations: int,
    seed: int,
    use_incumbent: bool,
) -> None:
    result = solve_cvrp_ils(
        instance,
        state.best_routes,
        config,
        max_iterations=max_iterations,
        seed=seed,
        use_incumbent=use_incumbent,
    )
    state.intensifier_iterations += int(result.iterations)
    state.intensifier_applications += 1
    state.intensifier_runtime_ms += float(result.runtime_ms)
    if result.used_incumbent:
        state.intensifier_incumbent_applications += 1
    else:
        state.intensifier_restart_applications += 1
    if not result.feasible or result.cost is None or result.cost >= state.best_cost:
        return
    gain = int(state.best_cost - result.cost)
    state.intensifier_cost_gain += gain
    state.order = list(result.order)
    state.current_cost = int(result.cost)
    state.current_routes = [list(route) for route in result.routes]
    state.best_order = list(result.order)
    state.best_cost = int(result.cost)
    state.best_routes = [list(route) for route in result.routes]
    state.best_iteration = int(state.iterations)
    state.no_improve = 0


def _as_int(config: dict[str, Any], name: str, default: int, *, low: int) -> int:
    try:
        value = int(round(float(config.get(name, default))))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(low), value)


def _phase_temperature(current: float, previous_initial: float, target_initial: float) -> float:
    current = max(float(current), 1e-12)
    previous_initial = max(float(previous_initial), 1e-9)
    target_initial = max(float(target_initial), 1e-9)
    relative_temperature = min(1.0, max(0.03, current / previous_initial))
    return float(relative_temperature * target_initial)


def _nearest_candidates(
    distance_matrix: list[list[int]],
    count: int,
) -> tuple[tuple[int, ...], ...]:
    count = max(0, int(count))
    if count == 0:
        return ()
    key = (id(distance_matrix), count)
    cached = _NEAREST_CANDIDATE_CACHE.get(key)
    if cached is not None and cached[0] is distance_matrix:
        return cached[1]
    candidates = tuple(
        tuple(
            nsmallest(
                min(count, max(0, len(row) - 1)),
                (other for other in range(len(row)) if other != node),
                key=row.__getitem__,
            )
        )
        for node, row in enumerate(distance_matrix)
    )
    _NEAREST_CANDIDATE_CACHE[key] = (distance_matrix, candidates)
    return candidates


def _candidate_two_opt_indices(
    order: list[int],
    positions: dict[int, int],
    candidates: tuple[tuple[int, ...], ...],
    rng: random.Random,
) -> tuple[int, int]:
    edge_start = rng.randrange(len(order))
    near_nodes = candidates[order[edge_start]]
    if not near_nodes:
        return tuple(sorted(rng.sample(range(len(order)), 2)))
    other_edge_start = positions[rng.choice(near_nodes)]
    left, right = sorted((edge_start, other_edge_start))
    first, second = left + 1, right
    if first >= second:
        return tuple(sorted(rng.sample(range(len(order)), 2)))
    return first, second


def _candidate_directed_indices(
    order: list[int],
    positions: dict[int, int],
    candidates: tuple[tuple[int, ...], ...],
    rng: random.Random,
) -> tuple[int, int]:
    first = rng.randrange(len(order))
    near_nodes = candidates[order[first]]
    if not near_nodes:
        return tuple(rng.sample(range(len(order)), 2))
    second = positions[rng.choice(near_nodes)]
    if first == second:
        return tuple(rng.sample(range(len(order)), 2))
    return first, second


def _candidate_cvrp_move(
    order: list[int],
    move_mix: str,
    candidates: tuple[tuple[int, ...], ...],
    rng: random.Random,
) -> tuple[list[int], str]:
    candidate = list(order)
    positions = {node: index for index, node in enumerate(candidate)}
    first = rng.randrange(len(candidate))
    near_nodes = [node for node in candidates[candidate[first]] if node in positions]
    if not near_nodes:
        return _mutate_order_with_type(order, move_mix, rng)
    second = positions[rng.choice(near_nodes)]
    if first == second:
        return _mutate_order_with_type(order, move_mix, rng)
    move = _choose_move(move_mix, rng)
    if move == "reverse":
        left, right = sorted((first, second))
        candidate[left:right + 1] = reversed(candidate[left:right + 1])
    elif move == "relocate":
        item = candidate.pop(first)
        insert_at = second - int(second > first)
        candidate.insert(insert_at + 1, item)
    else:
        candidate[first], candidate[second] = candidate[second], candidate[first]
    return candidate, move


def _normalize_schedule_mode(value: str) -> str:
    mode = str(value or "legacy").strip().lower()
    if mode not in {"legacy", "global"}:
        raise ValueError(f"unknown SA schedule mode: {value!r}")
    return mode


def _phase_stagnation_fraction(best_iteration: int, start_iter: int, phase_iterations: int) -> float:
    if best_iteration <= start_iter:
        return 1.0
    return float((start_iter + phase_iterations - best_iteration) / max(1, phase_iterations))


def _mean(values, default: float = 0.0) -> float:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return float(default)
    return float(sum(clean) / len(clean))
