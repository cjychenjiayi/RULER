"""Online discrete PSO-2opt phases for CVRP benchmarks."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .cvrp_sa import (
    CVRPInstance,
    _fixed_fleet_partition,
    _initial_order,
    route_cost,
    route_loads,
)
from .cvrp_ils import solve_cvrp_ils


CVRP_PSO_DECODER = {
    "split_policy": "greedy",
    "target_fill": 0.95,
    "fleet_policy": "benchmark",
}


@dataclass
class CVRPParticle:
    position: list[int]
    velocity: list[tuple[int, int]]
    best_position: list[int]
    best_cost: int

    def clone(self) -> "CVRPParticle":
        return CVRPParticle(
            position=list(self.position),
            velocity=[tuple(item) for item in self.velocity],
            best_position=list(self.best_position),
            best_cost=int(self.best_cost),
        )


@dataclass
class CVRPOnlinePSOState:
    particles: list[CVRPParticle]
    global_best: list[int]
    global_best_cost: int
    global_best_routes: list[list[int]]
    initial_best_cost: int
    evaluations: int
    best_evaluation: int
    iterations: int = 0
    total_best_improvements: int = 0
    no_improve_evaluations: int = 0
    local_search_applications: int = 0
    intensifier: str = "none"
    intensifier_iterations: int = 0
    intensifier_applications: int = 0
    intensifier_incumbent_applications: int = 0
    intensifier_restart_applications: int = 0
    pre_intensifier_initial_cost: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)
    injected_route_archive: dict[
        tuple[int, ...], tuple[int, list[list[int]]]
    ] = field(default_factory=dict)

    def clone(self) -> "CVRPOnlinePSOState":
        return CVRPOnlinePSOState(
            particles=[particle.clone() for particle in self.particles],
            global_best=list(self.global_best),
            global_best_cost=int(self.global_best_cost),
            global_best_routes=[list(route) for route in self.global_best_routes],
            initial_best_cost=int(self.initial_best_cost),
            evaluations=int(self.evaluations),
            best_evaluation=int(self.best_evaluation),
            iterations=int(self.iterations),
            total_best_improvements=int(self.total_best_improvements),
            no_improve_evaluations=int(self.no_improve_evaluations),
            local_search_applications=int(self.local_search_applications),
            intensifier=str(self.intensifier),
            intensifier_iterations=int(self.intensifier_iterations),
            intensifier_applications=int(self.intensifier_applications),
            intensifier_incumbent_applications=int(
                self.intensifier_incumbent_applications
            ),
            intensifier_restart_applications=int(
                self.intensifier_restart_applications
            ),
            pre_intensifier_initial_cost=int(self.pre_intensifier_initial_cost),
            samples=[dict(row) for row in self.samples],
            injected_route_archive={
                order: (int(cost), [list(route) for route in routes])
                for order, (cost, routes) in getattr(
                    self, "injected_route_archive", {}
                ).items()
            },
        )


def _pso_route_cost(
    instance: CVRPInstance,
    order: list[int],
    state: CVRPOnlinePSOState | None = None,
) -> tuple[int, list[list[int]]]:
    if state is not None:
        archived = getattr(state, "injected_route_archive", {}).get(tuple(order))
        if archived is not None:
            cost, routes = archived
            return int(cost), [list(route) for route in routes]
        # Legacy states can carry an explicit incumbent without an archive.
        if order == state.global_best:
            return int(state.global_best_cost), [
                list(route) for route in state.global_best_routes
            ]
    return route_cost(instance, order, CVRP_PSO_DECODER)


def initialize_cvrp_online_pso(
    instance: CVRPInstance,
    config: dict[str, Any],
    *,
    seed: int,
    intensifier: str = "none",
    intensifier_bootstrap_iterations: int = 0,
) -> CVRPOnlinePSOState:
    rng = random.Random(seed)
    particle_count = _as_int(config, "particle_count", 32, low=2)
    init_mode = str(config.get("initialization", "hybrid"))
    fixed_fleet_seed = None
    if instance.declared_vehicles and not instance.name.upper().startswith("X-"):
        fixed_fleet_seed = [
            customer
            for route in _fixed_fleet_partition(instance)
            for customer in route
        ]
    particles = []
    for idx in range(particle_count):
        if idx == 0 and fixed_fleet_seed is not None:
            position = list(fixed_fleet_seed)
        else:
            mode = init_mode
            if init_mode == "hybrid":
                mode = ["sweep", "nearest", "random"][idx % 3]
            position = _initial_order(instance, mode, rng)
        cost, _routes = _pso_route_cost(instance, position)
        particles.append(CVRPParticle(position=position, velocity=[], best_position=list(position), best_cost=int(cost)))
    best_particle = min(particles, key=lambda particle: particle.best_cost)
    best_cost, routes = _pso_route_cost(instance, best_particle.best_position)
    state = CVRPOnlinePSOState(
        particles=particles,
        global_best=list(best_particle.best_position),
        global_best_cost=int(best_cost),
        global_best_routes=[list(route) for route in routes],
        initial_best_cost=int(best_cost),
        evaluations=len(particles),
        best_evaluation=len(particles),
        intensifier=str(intensifier),
        pre_intensifier_initial_cost=int(best_cost),
    )
    if intensifier == "pyvrp_ils" and intensifier_bootstrap_iterations > 0:
        _apply_pyvrp_intensifier(
            instance,
            state,
            config,
            max_iterations=intensifier_bootstrap_iterations,
            seed=seed * 1000 + 991,
            use_incumbent=False,
        )
        state.initial_best_cost = int(state.global_best_cost)
    _sample_state(instance, state)
    return state


def run_cvrp_online_pso_phase(
    instance: CVRPInstance,
    parent: CVRPOnlinePSOState,
    config: dict[str, Any],
    *,
    phase_evaluations: int,
    seed: int,
    intensifier_iterations: int = 0,
) -> tuple[CVRPOnlinePSOState, dict[str, Any]]:
    state = parent.clone()
    rng = random.Random(seed)
    begin = time.perf_counter()
    phase_evaluations = int(phase_evaluations)
    start_best = int(state.global_best_cost)
    start_evaluations = int(state.evaluations)
    start_improvements = int(state.total_best_improvements)
    start_local_search = int(state.local_search_applications)
    start_intensifier_iterations = int(state.intensifier_iterations)
    start_intensifier_applications = int(state.intensifier_applications)
    start_intensifier_incumbent_applications = int(
        state.intensifier_incumbent_applications
    )
    start_intensifier_restart_applications = int(
        state.intensifier_restart_applications
    )
    start_route_count = len(state.global_best_routes)
    start_personal_best_gap = _personal_best_mean_gap_ratio(state)

    requested_target_count = _as_int(config, "particle_count", 32, low=2)
    target_count = min(
        requested_target_count,
        len(state.particles) + max(0, phase_evaluations),
    )
    _resize_particles(instance, state, config, target_count, rng)
    resize_evaluations = max(0, int(state.evaluations - start_evaluations))
    update_budget = max(0, phase_evaluations - resize_evaluations)

    updates_per_cycle = _as_int(config, "updates_per_phase", target_count, low=1)
    inertia_rate = float(config.get("inertia_rate", 0.55))
    cognitive_rate = float(config.get("cognitive_rate", 0.65))
    social_rate = float(config.get("social_rate", 0.8))
    random_swap_rate = float(config.get("random_swap_rate", 0.18))
    local_search_rate = float(config.get("local_search_rate", 0.35))
    velocity_limit = _as_int(config, "velocity_limit", 24, low=1)
    perturbation_strength = float(config.get("perturbation_strength", 0.05))

    produced = 0
    personal_best_improvements = 0
    local_search_improvements = 0
    local_search_cost_gain = 0
    velocity_lengths: list[int] = []
    while produced < update_budget:
        particle_indices = list(range(len(state.particles)))
        rng.shuffle(particle_indices)
        for particle_idx in particle_indices[: min(updates_per_cycle, len(particle_indices))]:
            if produced >= update_budget:
                break
            particle = state.particles[particle_idx]
            velocity = _compose_velocity(
                particle,
                state.global_best,
                rng,
                inertia_rate=inertia_rate,
                cognitive_rate=cognitive_rate,
                social_rate=social_rate,
                random_swap_rate=random_swap_rate,
                perturbation_strength=perturbation_strength,
                velocity_limit=velocity_limit,
            )
            velocity_lengths.append(len(velocity))
            candidate = _apply_swaps(particle.position, velocity)
            if rng.random() < local_search_rate:
                candidate, local_search_gain = _bounded_local_search(
                    instance, candidate, rng, state=state
                )
                state.local_search_applications += 1
                local_search_improvements += int(local_search_gain > 0)
                local_search_cost_gain += int(local_search_gain)
            cost, routes = _pso_route_cost(instance, candidate, state)
            particle.position = candidate
            particle.velocity = velocity
            if cost < particle.best_cost:
                particle.best_position = list(candidate)
                particle.best_cost = int(cost)
                personal_best_improvements += 1
            state.evaluations += 1
            produced += 1
            if cost < state.global_best_cost:
                state.global_best = list(candidate)
                state.global_best_cost = int(cost)
                state.global_best_routes = [list(route) for route in routes]
                state.best_evaluation = int(state.evaluations)
                state.total_best_improvements += 1
                state.no_improve_evaluations = 0
            else:
                state.no_improve_evaluations += 1
        state.iterations += 1
        _sample_state(instance, state)

    intensifier_gain = 0
    intensifier_runtime_ms = 0.0
    if state.intensifier == "pyvrp_ils" and intensifier_iterations > 0:
        before = int(state.global_best_cost)
        intensifier_runtime_ms = _apply_pyvrp_intensifier(
            instance,
            state,
            config,
            max_iterations=intensifier_iterations,
            seed=seed * 1000 + 997,
            use_incumbent=True,
        )
        intensifier_gain = max(0, before - int(state.global_best_cost))

    phase_intensifier_incumbent = int(
        state.intensifier_incumbent_applications
        - start_intensifier_incumbent_applications
    )
    phase_intensifier_restart = int(
        state.intensifier_restart_applications
        - start_intensifier_restart_applications
    )
    requested_intensifier_start = str(config.get("ils_start_mode", "incumbent"))
    if phase_intensifier_incumbent > 0:
        effective_intensifier_start = "incumbent"
    elif phase_intensifier_restart > 0:
        effective_intensifier_start = "restart"
    else:
        effective_intensifier_start = "none"

    actual = max(0, int(state.evaluations - start_evaluations))
    phase_local_search = int(state.local_search_applications - start_local_search)
    unique_positions = len({tuple(particle.position) for particle in state.particles})
    unique_personal_bests = len({tuple(particle.best_position) for particle in state.particles})
    particle_count = max(1, len(state.particles))
    best_cost_delta = int(start_best - state.global_best_cost)
    personal_best_mean_gap = _personal_best_mean_gap_ratio(state)
    mean_velocity_length = _mean(velocity_lengths)
    phase_scale = max(1.0, float(start_best))
    history_length = _as_int(config, "ils_history_length", 300, low=1)
    no_improvement_horizon = max(50, 4 * history_length)
    phase_intensifier_iterations = int(
        state.intensifier_iterations - start_intensifier_iterations
    )
    metrics = {
        "phase_iterations": int(phase_evaluations),
        "phase_evaluations": int(phase_evaluations),
        "particle_updates": int(produced),
        "resize_evaluations": int(resize_evaluations),
        "particle_count_requested": int(requested_target_count),
        "particle_count_effective": int(target_count),
        "best_objective_delta": best_cost_delta,
        "best_cost_delta": best_cost_delta,
        "best_cost_delta_ratio": float(best_cost_delta / phase_scale),
        "best_improvements": int(state.total_best_improvements - start_improvements),
        "recent_improvement_rate": (state.total_best_improvements - start_improvements) / max(1, produced),
        "personal_best_improvements": int(personal_best_improvements),
        "personal_best_improvement_rate": personal_best_improvements / max(1, produced),
        "stagnation_fraction": min(1.0, max(0.0, state.no_improve_evaluations / max(1, phase_evaluations))),
        "local_search_applications": phase_local_search,
        "local_search_application_rate": phase_local_search / max(1, produced),
        "local_search_improvements": int(local_search_improvements),
        "local_search_success_rate": local_search_improvements / max(1, phase_local_search),
        "local_search_cost_gain": int(local_search_cost_gain),
        "local_search_mean_gain_ratio": float(
            local_search_cost_gain / max(1, phase_local_search) / phase_scale
        ),
        "intensifier": str(state.intensifier),
        "intensifier_iterations": phase_intensifier_iterations,
        "ils_history_length_effective": int(history_length),
        "ils_no_improvement_horizon": int(no_improvement_horizon),
        "intensifier_to_history_ratio": float(
            phase_intensifier_iterations / max(1, history_length)
        ),
        "intensifier_to_no_improvement_horizon_ratio": float(
            phase_intensifier_iterations / max(1, no_improvement_horizon)
        ),
        "intensifier_applications": int(
            state.intensifier_applications - start_intensifier_applications
        ),
        "intensifier_start_mode": requested_intensifier_start,
        "intensifier_effective_start_mode": effective_intensifier_start,
        "intensifier_start_mode_fallback": bool(
            effective_intensifier_start not in {"none", requested_intensifier_start}
        ),
        "intensifier_incumbent_applications": phase_intensifier_incumbent,
        "intensifier_restart_applications": phase_intensifier_restart,
        "intensifier_cost_gain": int(intensifier_gain),
        "intensifier_gain_ratio": float(intensifier_gain / phase_scale),
        "intensifier_runtime_ms": float(intensifier_runtime_ms),
        "mean_velocity_length": mean_velocity_length,
        "mean_velocity_length_ratio": float(mean_velocity_length / max(1, velocity_limit)),
        "zero_velocity_fraction": sum(length == 0 for length in velocity_lengths) / max(1, len(velocity_lengths)),
        "unique_position_ratio": unique_positions / particle_count,
        "unique_personal_best_ratio": unique_personal_bests / particle_count,
        "personal_best_mean_gap_ratio": personal_best_mean_gap,
        "personal_best_mean_gap_delta": float(start_personal_best_gap - personal_best_mean_gap),
        "route_count_delta": int(start_route_count - len(state.global_best_routes)),
        "runtime_ms": float((time.perf_counter() - begin) * 1000.0),
    }
    return state, metrics


def summarize_cvrp_online_pso_state(
    instance: CVRPInstance,
    state: CVRPOnlinePSOState,
) -> dict[str, Any]:
    loads = route_loads(instance, state.global_best_routes)
    nominal_vehicles = instance.declared_vehicles or len(state.global_best_routes)
    fixed_fleet = not instance.name.upper().startswith("X-")
    particle_count = max(1, len(state.particles))
    unique_positions = len({tuple(particle.position) for particle in state.particles})
    unique_personal_bests = len({tuple(particle.best_position) for particle in state.particles})
    personal_best_costs = [float(particle.best_cost) for particle in state.particles]
    personal_best_spread = (
        (max(personal_best_costs) - min(personal_best_costs)) / max(1.0, float(state.global_best_cost))
        if personal_best_costs else 0.0
    )
    out = {
        "evaluations": int(state.evaluations),
        "iterations": int(state.iterations),
        "particle_count": int(len(state.particles)),
        "initial_best_cost": int(state.initial_best_cost),
        "best_cost": int(state.global_best_cost),
        "best_route_count": int(len(state.global_best_routes)),
        "excess_routes": int(
            max(0, len(state.global_best_routes) - nominal_vehicles)
            if fixed_fleet else 0
        ),
        "routes_above_nominal_k": int(
            max(0, len(state.global_best_routes) - nominal_vehicles)
        ),
        "mean_capacity_fill": _mean([load / instance.capacity for load in loads]),
        "total_best_improvements": int(state.total_best_improvements),
        "no_improve_evaluations": int(state.no_improve_evaluations),
        "stagnation_fraction": float(state.no_improve_evaluations / max(1, state.evaluations)),
        "local_search_applications": int(state.local_search_applications),
        "local_search_application_rate": float(state.local_search_applications / max(1, state.evaluations)),
        "intensifier": str(state.intensifier),
        "intensifier_iterations": int(state.intensifier_iterations),
        "intensifier_applications": int(state.intensifier_applications),
        "intensifier_incumbent_applications": int(
            state.intensifier_incumbent_applications
        ),
        "intensifier_restart_applications": int(
            state.intensifier_restart_applications
        ),
        "pre_intensifier_initial_cost": int(state.pre_intensifier_initial_cost),
        "bootstrap_gain_ratio": float(
            (state.pre_intensifier_initial_cost - state.initial_best_cost)
            / max(1.0, float(state.pre_intensifier_initial_cost))
        ),
        "mean_velocity_length": _mean([len(particle.velocity) for particle in state.particles]),
        "zero_velocity_fraction": sum(not particle.velocity for particle in state.particles) / particle_count,
        "unique_position_ratio": unique_positions / particle_count,
        "unique_personal_best_ratio": unique_personal_bests / particle_count,
        "personal_best_cost_spread_ratio": float(personal_best_spread),
        "personal_best_mean_gap_ratio": _personal_best_mean_gap_ratio(state),
        "improvement_ratio": float((state.initial_best_cost - state.global_best_cost) / max(1.0, float(state.initial_best_cost))),
    }
    return out


def _compose_velocity(
    particle: CVRPParticle,
    global_best: list[int],
    rng: random.Random,
    *,
    inertia_rate: float,
    cognitive_rate: float,
    social_rate: float,
    random_swap_rate: float,
    perturbation_strength: float,
    velocity_limit: int,
) -> list[tuple[int, int]]:
    velocity: list[tuple[int, int]] = []
    for swap in particle.velocity:
        if rng.random() < inertia_rate:
            velocity.append(tuple(swap))
    if rng.random() < cognitive_rate:
        velocity.extend(_swap_sequence(particle.position, particle.best_position, limit=velocity_limit))
    if rng.random() < social_rate:
        velocity.extend(_swap_sequence(particle.position, global_best, limit=velocity_limit))
    n = len(particle.position)
    random_swaps = int(round(random_swap_rate * max(1, perturbation_strength * n)))
    for _ in range(max(0, random_swaps)):
        if n >= 2:
            velocity.append(tuple(rng.sample(range(n), 2)))
    if len(velocity) > velocity_limit:
        rng.shuffle(velocity)
        velocity = velocity[:velocity_limit]
    return velocity


def _swap_sequence(current: list[int], target: list[int], *, limit: int) -> list[tuple[int, int]]:
    pos = {value: idx for idx, value in enumerate(current)}
    temp = list(current)
    swaps: list[tuple[int, int]] = []
    for idx, value in enumerate(target):
        if idx >= len(temp) or temp[idx] == value:
            continue
        j = pos[value]
        old_value = temp[idx]
        temp[idx], temp[j] = temp[j], temp[idx]
        pos[value] = idx
        pos[old_value] = j
        swaps.append((idx, j))
        if len(swaps) >= limit:
            break
    return swaps


def _apply_swaps(position: list[int], velocity: list[tuple[int, int]]) -> list[int]:
    out = list(position)
    n = len(out)
    for i, j in velocity:
        if 0 <= i < n and 0 <= j < n:
            out[i], out[j] = out[j], out[i]
    return out


def _resize_particles(instance: CVRPInstance, state: CVRPOnlinePSOState, config: dict[str, Any], target_count: int, rng: random.Random) -> None:
    if len(state.particles) > target_count:
        state.particles = sorted(state.particles, key=lambda particle: particle.best_cost)[:target_count]
    init_mode = str(config.get("initialization", "hybrid"))
    while len(state.particles) < target_count:
        mode = init_mode if init_mode != "hybrid" else rng.choice(["sweep", "nearest", "random"])
        position = _initial_order(instance, mode, rng)
        cost, routes = _pso_route_cost(instance, position, state)
        particle = CVRPParticle(position=position, velocity=[], best_position=list(position), best_cost=int(cost))
        state.particles.append(particle)
        state.evaluations += 1
        if cost < state.global_best_cost:
            state.global_best = list(position)
            state.global_best_cost = int(cost)
            state.global_best_routes = [list(route) for route in routes]
            state.best_evaluation = int(state.evaluations)
            state.total_best_improvements += 1
            state.no_improve_evaluations = 0


def _bounded_local_search(
    instance: CVRPInstance,
    order: list[int],
    rng: random.Random,
    *,
    state: CVRPOnlinePSOState | None = None,
) -> tuple[list[int], int]:
    best = list(order)
    best_cost, _routes = _pso_route_cost(instance, best, state)
    initial_cost = best_cost
    n = len(best)
    if n < 3:
        return best, 0
    checks = min(180, max(16, 4 * n))
    for _ in range(checks):
        candidate = list(best)
        move = rng.choice(["swap", "inversion", "relocate"])
        if move == "relocate":
            i, j = rng.sample(range(n), 2)
            item = candidate.pop(i)
            candidate.insert(j, item)
        elif move == "swap":
            i, j = rng.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
            i, j = sorted(rng.sample(range(n), 2))
            candidate[i:j + 1] = reversed(candidate[i:j + 1])
        candidate_cost, _candidate_routes = _pso_route_cost(instance, candidate, state)
        if candidate_cost < best_cost:
            best = candidate
            best_cost = candidate_cost
    return best, int(initial_cost - best_cost)


def _apply_pyvrp_intensifier(
    instance: CVRPInstance,
    state: CVRPOnlinePSOState,
    config: dict[str, Any],
    *,
    max_iterations: int,
    seed: int,
    use_incumbent: bool,
) -> float:
    """Run fixed-budget ILS and archive an improving feasible solution."""
    result = solve_cvrp_ils(
        instance,
        state.global_best_routes,
        config,
        max_iterations=max_iterations,
        seed=seed,
        use_incumbent=use_incumbent,
        max_vehicles=(
            instance.customer_count
            if instance.name.upper().startswith("X-")
            else instance.declared_vehicles
        ),
    )
    state.intensifier_iterations += int(result.iterations)
    state.intensifier_applications += 1
    if result.used_incumbent:
        state.intensifier_incumbent_applications += 1
    else:
        state.intensifier_restart_applications += 1
    if not result.feasible or result.cost is None:
        return float(result.runtime_ms)

    best_cost = int(result.cost)
    if best_cost >= state.global_best_cost:
        return float(result.runtime_ms)

    routes = [list(route) for route in result.routes]
    order = list(result.order)
    if (
        [customer for route in routes for customer in route] != order
        or sorted(order) != [
            node for node in range(instance.dimension) if node != instance.depot_index
        ]
    ):
        raise ValueError("routes must contain the flattened customer order exactly once")
    if any(load > instance.capacity for load in route_loads(instance, routes)):
        raise ValueError("cannot archive a capacity-infeasible route set")
    if not hasattr(state, "injected_route_archive"):
        state.injected_route_archive = {}
    state.injected_route_archive[tuple(order)] = (
        best_cost, [list(route) for route in routes]
    )
    state.global_best = list(order)
    state.global_best_cost = best_cost
    state.global_best_routes = [list(route) for route in routes]
    state.best_evaluation = int(state.evaluations)
    state.total_best_improvements += 1
    state.no_improve_evaluations = 0

    target = max(state.particles, key=lambda particle: particle.best_cost)
    target.position = list(order)
    target.best_position = list(order)
    target.best_cost = int(best_cost)
    target.velocity = []
    return float(result.runtime_ms)


def _personal_best_mean_gap_ratio(state: CVRPOnlinePSOState) -> float:
    if not state.particles:
        return 0.0
    scale = max(1.0, float(state.global_best_cost))
    return float(
        np.mean([
            max(0.0, float(particle.best_cost) - float(state.global_best_cost)) / scale
            for particle in state.particles
        ])
    )


def _sample_state(instance: CVRPInstance, state: CVRPOnlinePSOState) -> None:
    nominal_vehicles = instance.declared_vehicles or len(state.global_best_routes)
    fixed_fleet = not instance.name.upper().startswith("X-")
    state.samples.append({
        "evaluations": int(state.evaluations),
        "iteration": int(state.iterations),
        "best_cost": int(state.global_best_cost),
        "best_route_count": int(len(state.global_best_routes)),
        "excess_routes": int(
            max(0, len(state.global_best_routes) - nominal_vehicles)
            if fixed_fleet else 0
        ),
        "routes_above_nominal_k": int(
            max(0, len(state.global_best_routes) - nominal_vehicles)
        ),
    })


def _as_int(config: dict[str, Any], name: str, default: int, *, low: int) -> int:
    try:
        value = int(round(float(config.get(name, default))))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(low), value)


def _mean(values, default: float = 0.0) -> float:
    if not values:
        return float(default)
    return float(np.mean([float(value) for value in values]))
