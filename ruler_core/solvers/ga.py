"""Online population GA for the TSP benchmark."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .tsp_sa import (
    TSPInstance,
    _initial_tour,
    _nearest_neighbor_tour,
    _random_segment,
    _two_opt_delta,
    tour_length,
)


@dataclass
class TSPOnlineGAState:
    population: list[list[int]]
    objectives: list[int]
    best_tour: list[int]
    best_length: int
    initial_best_length: int
    initial_population_mean: float
    evaluations: int
    best_evaluation: int
    generations: int = 0
    total_best_improvements: int = 0
    no_improve_evaluations: int = 0
    local_search_applications: int = 0
    local_search_improvements: int = 0
    local_search_cost_gain: int = 0
    local_search_input_objective: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)

    def clone(self) -> "TSPOnlineGAState":
        return TSPOnlineGAState(
            population=[list(tour) for tour in self.population],
            objectives=list(self.objectives),
            best_tour=list(self.best_tour),
            best_length=int(self.best_length),
            initial_best_length=int(self.initial_best_length),
            initial_population_mean=float(self.initial_population_mean),
            evaluations=int(self.evaluations),
            best_evaluation=int(self.best_evaluation),
            generations=int(self.generations),
            total_best_improvements=int(self.total_best_improvements),
            no_improve_evaluations=int(self.no_improve_evaluations),
            local_search_applications=int(self.local_search_applications),
            local_search_improvements=int(self.local_search_improvements),
            local_search_cost_gain=int(self.local_search_cost_gain),
            local_search_input_objective=int(self.local_search_input_objective),
            samples=[dict(row) for row in self.samples],
        )


def initialize_tsp_online_ga(instance: TSPInstance, config: dict[str, Any], *, seed: int) -> TSPOnlineGAState:
    rng = random.Random(seed)
    population_size = _as_int(config, "population_size", 32, low=2)
    population = _initial_tsp_population(
        instance,
        population_size,
        rng,
        profile=str(config.get("tsp_initialization_profile", "mixed")),
    )
    objectives = [tour_length(instance.distance_matrix, tour) for tour in population]
    best_idx = int(np.argmin(objectives))
    state = TSPOnlineGAState(
        population=population,
        objectives=objectives,
        best_tour=list(population[best_idx]),
        best_length=int(objectives[best_idx]),
        initial_best_length=int(objectives[best_idx]),
        initial_population_mean=_mean(objectives),
        evaluations=len(objectives),
        best_evaluation=len(objectives),
    )
    _sample_tsp_state(state)
    return state


def run_tsp_online_ga_phase(
    instance: TSPInstance,
    parent: TSPOnlineGAState,
    config: dict[str, Any],
    *,
    phase_evaluations: int,
    seed: int,
) -> tuple[TSPOnlineGAState, dict[str, Any]]:
    state = parent.clone()
    rng = random.Random(seed)
    begin = time.perf_counter()

    phase_evaluations = int(phase_evaluations)
    start_best = state.best_length
    start_mean = _mean(state.objectives)
    start_std = _std(state.objectives)
    start_unique = _unique_ratio(state.population)
    start_evaluations = state.evaluations
    start_improvements = state.total_best_improvements
    start_local_search = state.local_search_applications
    start_local_search_improvements = state.local_search_improvements
    start_local_search_gain = state.local_search_cost_gain
    start_local_search_input = state.local_search_input_objective
    start_generations = state.generations
    crossover_applications = 0
    mutation_applications = 0
    immigrant_applications = 0

    requested_target_size = _as_int(config, "population_size", 32, low=2)
    target_size = min(
        requested_target_size,
        len(state.population) + max(0, phase_evaluations),
    )
    _resize_tsp_population(instance, state, target_size, rng)

    offspring_count = _as_int(config, "offspring_count", target_size, low=1)
    crossover_rate = float(config.get("crossover_rate", 0.9))
    mutation_rate = float(config.get("mutation_rate", 0.2))
    local_search_rate = float(config.get("local_search_rate", 0.35))
    elite_fraction = float(config.get("elite_fraction", 0.12))
    immigrant_fraction = float(config.get("immigrant_fraction", 0.05))
    tournament_size = _as_int(config, "tournament_size", 3, low=2)
    crossover_mode = str(config.get("crossover_mode", "order"))
    mutation_mode = str(config.get("mutation_mode", "inversion"))
    local_search_mode = str(config.get("local_search_mode", "bounded"))

    while state.evaluations - start_evaluations < phase_evaluations:
        remaining = phase_evaluations - (state.evaluations - start_evaluations)
        batch_size = min(offspring_count, remaining)
        if batch_size <= 0:
            break

        offspring: list[list[int]] = []
        offspring_objectives: list[int] = []
        immigrant_count = min(batch_size, int(round(immigrant_fraction * target_size)))
        immigrant_applications += immigrant_count
        for _ in range(immigrant_count):
            tour = list(range(instance.dimension))
            rng.shuffle(tour)
            offspring.append(tour)
            offspring_objectives.append(tour_length(instance.distance_matrix, tour))
            state.evaluations += 1
            _update_tsp_best(state, tour, offspring_objectives[-1])

        for _ in range(batch_size - immigrant_count):
            parent_a = _tournament_select(state.population, state.objectives, tournament_size, rng)
            parent_b = _tournament_select(state.population, state.objectives, tournament_size, rng)
            if rng.random() < crossover_rate:
                child = _permutation_crossover(parent_a, parent_b, crossover_mode, rng)
                crossover_applications += 1
            else:
                child = list(parent_a)
            if rng.random() < mutation_rate:
                _mutate_permutation(child, mutation_mode, rng)
                mutation_applications += 1
            local_search_input = None
            if rng.random() < local_search_rate:
                local_search_input = tour_length(instance.distance_matrix, child)
                if local_search_mode == "full_delta":
                    child = _full_tsp_two_opt_descent(instance, child)
                elif local_search_mode == "full_delta_jit":
                    from .tsp_two_opt_accel import full_two_opt_descent_jit

                    child = full_two_opt_descent_jit(instance.distance_matrix, child)
                else:
                    child = _bounded_tsp_local_search(instance, child, rng)
                state.local_search_applications += 1
            objective = tour_length(instance.distance_matrix, child)
            if local_search_input is not None:
                gain = max(0, int(local_search_input - objective))
                state.local_search_input_objective += int(local_search_input)
                state.local_search_cost_gain += gain
                if gain > 0:
                    state.local_search_improvements += 1
            offspring.append(child)
            offspring_objectives.append(objective)
            state.evaluations += 1
            _update_tsp_best(state, child, objective)

        _select_next_population(state, offspring, offspring_objectives, target_size, elite_fraction)
        state.generations += 1
        _sample_tsp_state(state)

    metrics = _ga_phase_metrics(
        phase_evaluations=phase_evaluations,
        start_best=start_best,
        end_best=state.best_length,
        start_mean=start_mean,
        end_mean=_mean(state.objectives),
        start_std=start_std,
        end_std=_std(state.objectives),
        start_unique=start_unique,
        end_unique=_unique_ratio(state.population),
        start_evaluations=start_evaluations,
        end_evaluations=state.evaluations,
        start_improvements=start_improvements,
        end_improvements=state.total_best_improvements,
        start_local_search=start_local_search,
        end_local_search=state.local_search_applications,
        no_improve_evaluations=state.no_improve_evaluations,
        runtime_ms=(time.perf_counter() - begin) * 1000.0,
        local_search_improvements=state.local_search_improvements - start_local_search_improvements,
        local_search_cost_gain=state.local_search_cost_gain - start_local_search_gain,
        local_search_input_objective=state.local_search_input_objective - start_local_search_input,
    )
    metrics["best_length_delta"] = metrics["best_objective_delta"]
    metrics["best_length_delta_ratio"] = metrics["best_objective_delta_ratio"]
    _attach_ga_operator_metrics(
        metrics,
        generation_count=state.generations - start_generations,
        crossover_applications=crossover_applications,
        mutation_applications=mutation_applications,
        immigrant_applications=immigrant_applications,
    )
    metrics["population_size_requested"] = int(requested_target_size)
    metrics["population_size_effective"] = int(target_size)
    return state, metrics


def summarize_tsp_online_ga_state(
    state: TSPOnlineGAState,
    *,
    reference_length: float | None = None,
) -> dict[str, Any]:
    out = {
        "evaluations": int(state.evaluations),
        "generations": int(state.generations),
        "population_size": int(len(state.population)),
        "initial_best_length": int(state.initial_best_length),
        "best_length": int(state.best_length),
        "population_mean_objective": _mean(state.objectives),
        "population_std_objective": _std(state.objectives),
        "unique_ratio": _unique_ratio(state.population),
        "total_best_improvements": int(state.total_best_improvements),
        "recent_improvement_rate": state.total_best_improvements / max(1, state.evaluations),
        "stagnation_fraction": state.no_improve_evaluations / max(1, state.evaluations),
        "local_search_applications": int(state.local_search_applications),
        "local_search_improvements": int(state.local_search_improvements),
        "local_search_success_rate": float(
            state.local_search_improvements / max(1, state.local_search_applications)
        ),
        "local_search_cost_gain": int(state.local_search_cost_gain),
        "local_search_mean_gain_ratio": float(
            state.local_search_cost_gain / max(1, state.local_search_input_objective)
        ),
        "improvement_ratio": (state.initial_best_length - state.best_length) / max(1.0, float(state.initial_best_length)),
    }
    out.update(_tsp_population_ela_features(state))
    if reference_length is not None:
        scale = max(1.0, float(reference_length))
        out["reference_length"] = float(reference_length)
        out["relative_gap"] = float((state.best_length - reference_length) / scale)
        out["best_fraction_of_reference"] = float(state.best_length / scale)
    return out


def _initial_tsp_population(
    instance: TSPInstance,
    population_size: int,
    rng: random.Random,
    *,
    profile: str = "mixed",
) -> list[list[int]]:
    if profile == "autoep_multistart10":
        start_count = min(instance.dimension, 10, population_size)
        starts = rng.sample(range(instance.dimension), start_count)
        tours = [
            _nearest_neighbor_tour(instance.distance_matrix, start)
            for start in starts
        ]
        return [list(tours[idx % start_count]) for idx in range(population_size)]
    if profile != "mixed":
        raise ValueError(f"unknown TSP initialization profile: {profile}")
    population = [
        _initial_tour(instance, "nearest", rng),
        _initial_tour(instance, "hybrid", rng),
    ]
    while len(population) < population_size:
        tour = list(range(instance.dimension))
        rng.shuffle(tour)
        population.append(tour)
    return population[:population_size]


def _resize_tsp_population(instance: TSPInstance, state: TSPOnlineGAState, target_size: int, rng: random.Random):
    _trim_population(state, target_size)
    while len(state.population) < target_size:
        tour = list(range(instance.dimension))
        rng.shuffle(tour)
        objective = tour_length(instance.distance_matrix, tour)
        state.population.append(tour)
        state.objectives.append(objective)
        state.evaluations += 1
        _update_tsp_best(state, tour, objective)


def _trim_population(state, target_size: int):
    if len(state.population) <= target_size:
        return
    keep = sorted(range(len(state.objectives)), key=lambda idx: state.objectives[idx])[:target_size]
    state.population = [state.population[idx] for idx in keep]
    state.objectives = [state.objectives[idx] for idx in keep]


def _select_next_population(state, offspring, offspring_objectives, target_size: int, elite_fraction: float):
    elite_count = max(1, min(target_size, int(round(elite_fraction * target_size))))
    elite_idx = sorted(range(len(state.objectives)), key=lambda idx: state.objectives[idx])[:elite_count]
    merged_population = [state.population[idx] for idx in elite_idx] + list(offspring)
    merged_objectives = [state.objectives[idx] for idx in elite_idx] + list(offspring_objectives)
    if len(merged_population) < target_size:
        merged_population += list(state.population)
        merged_objectives += list(state.objectives)
    keep = sorted(range(len(merged_objectives)), key=lambda idx: merged_objectives[idx])[:target_size]
    state.population = [list(merged_population[idx]) for idx in keep]
    state.objectives = [int(merged_objectives[idx]) for idx in keep]


def _update_tsp_best(state: TSPOnlineGAState, tour: list[int], objective: int):
    if int(objective) < state.best_length:
        state.best_length = int(objective)
        state.best_tour = list(tour)
        state.best_evaluation = int(state.evaluations)
        state.total_best_improvements += 1
        state.no_improve_evaluations = 0
    else:
        state.no_improve_evaluations += 1


def _tournament_select(population, objectives, tournament_size: int, rng: random.Random) -> list[int]:
    size = min(max(1, tournament_size), len(population))
    candidates = rng.sample(range(len(population)), size)
    best_idx = min(candidates, key=lambda idx: objectives[idx])
    return list(population[best_idx])


def _permutation_crossover(parent_a: list[int], parent_b: list[int], mode: str, rng: random.Random) -> list[int]:
    n = len(parent_a)
    if n <= 2:
        return list(parent_a)
    if mode == "position":
        keep_count = rng.randint(1, n - 1)
        keep_positions = set(rng.sample(range(n), keep_count))
        child: list[int | None] = [None] * n
        used = set()
        for idx in keep_positions:
            child[idx] = parent_a[idx]
            used.add(parent_a[idx])
        fill = [gene for gene in parent_b if gene not in used]
        fill_idx = 0
        for idx in range(n):
            if child[idx] is None:
                child[idx] = fill[fill_idx]
                fill_idx += 1
        return [int(gene) for gene in child]

    left, right = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[left:right + 1] = parent_a[left:right + 1]
    used = set(parent_a[left:right + 1])
    fill = [gene for gene in parent_b if gene not in used]
    pos = (right + 1) % n
    fill_idx = 0
    while fill_idx < len(fill):
        if child[pos] is None:
            child[pos] = fill[fill_idx]
            fill_idx += 1
        pos = (pos + 1) % n
    return [int(gene) for gene in child]


def _mutate_permutation(candidate: list[int], mode: str, rng: random.Random):
    n = len(candidate)
    if n < 2:
        return
    if mode == "swap":
        i, j = rng.sample(range(n), 2)
        candidate[i], candidate[j] = candidate[j], candidate[i]
    elif mode == "scramble":
        i, j = sorted(rng.sample(range(n), 2))
        segment = candidate[i:j + 1]
        rng.shuffle(segment)
        candidate[i:j + 1] = segment
    else:
        i, j = sorted(rng.sample(range(n), 2))
        candidate[i:j + 1] = reversed(candidate[i:j + 1])


def _bounded_tsp_local_search(instance: TSPInstance, tour: list[int], rng: random.Random) -> list[int]:
    candidate = list(tour)
    n = len(candidate)
    if n < 4:
        return candidate
    checks = min(240, max(20, 5 * n))
    for _ in range(checks):
        i, j = _random_segment(n, rng)
        delta = _two_opt_delta(instance.distance_matrix, candidate, i, j)
        if delta < 0:
            candidate[i:j + 1] = reversed(candidate[i:j + 1])
    return candidate


def _full_tsp_two_opt_descent(instance: TSPInstance, tour: list[int]) -> list[int]:
    """Run first-improvement 2-opt to a local optimum using constant-time deltas.

    AutoEP's public GA-2opt code recomputes the complete tour for every tested
    edge exchange. This routine preserves the exhaustive first-improvement
    descent while avoiding that extra O(n) objective recomputation.
    """
    candidate = list(tour)
    n = len(candidate)
    if n < 4:
        return candidate
    while True:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                delta = _two_opt_delta(instance.distance_matrix, candidate, i, j)
                if delta < 0:
                    candidate[i:j + 1] = reversed(candidate[i:j + 1])
                    improved = True
                    break
            if improved:
                break
        if not improved:
            return candidate


def _ga_phase_metrics(
    *,
    phase_evaluations: int,
    start_best: int,
    end_best: int,
    start_mean: float,
    end_mean: float,
    start_std: float,
    end_std: float,
    start_unique: float,
    end_unique: float,
    start_evaluations: int,
    end_evaluations: int,
    start_improvements: int,
    end_improvements: int,
    start_local_search: int,
    end_local_search: int,
    no_improve_evaluations: int,
    runtime_ms: float,
    local_search_improvements: int = 0,
    local_search_cost_gain: int = 0,
    local_search_input_objective: int = 0,
) -> dict[str, Any]:
    actual_evaluations = max(0, int(end_evaluations - start_evaluations))
    best_delta = int(start_best - end_best)
    best_delta_ratio = float(best_delta / max(1.0, abs(float(start_best))))
    population_mean_delta = float(start_mean - end_mean)
    runtime_seconds = max(1e-9, float(runtime_ms) / 1000.0)
    return {
        "phase_iterations": int(phase_evaluations),
        "phase_evaluations": int(phase_evaluations),
        "offspring_evaluations": int(actual_evaluations),
        "best_objective_delta": int(best_delta),
        "best_objective_delta_ratio": best_delta_ratio,
        "normalized_primary_gain_per_second": float(best_delta_ratio / runtime_seconds),
        "population_mean_delta": population_mean_delta,
        "population_mean_delta_ratio": float(
            population_mean_delta / max(1.0, abs(float(start_mean)))
        ),
        "population_std_delta": float(start_std - end_std),
        "unique_ratio_delta": float(end_unique - start_unique),
        "best_improvements": int(end_improvements - start_improvements),
        "recent_improvement_rate": (end_improvements - start_improvements) / max(1, actual_evaluations),
        "stagnation_fraction": min(1.0, max(0.0, no_improve_evaluations / max(1, phase_evaluations))),
        "unique_ratio": float(end_unique),
        "local_search_applications": int(end_local_search - start_local_search),
        "local_search_application_rate": float(
            (end_local_search - start_local_search) / max(1, actual_evaluations)
        ),
        "local_search_improvements": int(local_search_improvements),
        "local_search_success_rate": float(
            local_search_improvements / max(1, end_local_search - start_local_search)
        ),
        "local_search_cost_gain": int(local_search_cost_gain),
        "local_search_mean_gain_ratio": float(
            local_search_cost_gain / max(1, local_search_input_objective)
        ),
        "runtime_ms": float(runtime_ms),
    }


def _attach_ga_operator_metrics(
    metrics: dict[str, Any],
    *,
    generation_count: int,
    crossover_applications: int,
    mutation_applications: int,
    immigrant_applications: int,
) -> None:
    offspring_evaluations = max(1, int(metrics.get("offspring_evaluations", 0)))
    metrics.update({
        "generation_count": int(generation_count),
        "crossover_applications": int(crossover_applications),
        "crossover_application_rate": float(crossover_applications / offspring_evaluations),
        "mutation_applications": int(mutation_applications),
        "mutation_application_rate": float(mutation_applications / offspring_evaluations),
        "immigrant_applications": int(immigrant_applications),
        "immigrant_fraction_observed": float(immigrant_applications / offspring_evaluations),
    })


def _sample_tsp_state(state: TSPOnlineGAState):
    state.samples.append({
        "evaluations": int(state.evaluations),
        "generation": int(state.generations),
        "best_length": int(state.best_length),
        "population_mean_objective": _mean(state.objectives),
        "population_std_objective": _std(state.objectives),
        "unique_ratio": _unique_ratio(state.population),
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


def _std(values) -> float:
    if not values:
        return 0.0
    return float(np.std([float(value) for value in values]))


def _unique_ratio(population: list[list[int]]) -> float:
    if not population:
        return 0.0
    return len({tuple(candidate) for candidate in population}) / max(1, len(population))


def _tsp_population_ela_features(state: TSPOnlineGAState) -> dict[str, Any]:
    """AutoEP-aligned population features that require no benchmark reference."""
    values = np.asarray(state.objectives, dtype=float)
    if values.size == 0:
        skewness = 0.0
        excess_kurtosis = 0.0
    else:
        centered = values - float(values.mean())
        scale = float(np.sqrt(np.mean(centered ** 2)))
        if scale <= 1e-12:
            skewness = 0.0
            excess_kurtosis = 0.0
        else:
            skewness = float(np.mean(centered ** 3) / (scale ** 3))
            excess_kurtosis = float(np.mean(centered ** 4) / (scale ** 4) - 3.0)

    current_mean = max(1e-12, _mean(state.objectives, default=1.0))
    previous_means = [
        float(row["population_mean_objective"])
        for row in state.samples[-6:-1]
        if row.get("population_mean_objective") is not None
    ]
    variability = _mean(previous_means, default=current_mean) / current_mean
    return {
        "fitness_skewness": skewness,
        "fitness_excess_kurtosis": excess_kurtosis,
        "dispersion_ratio": _tsp_dispersion_ratio(state.population, state.objectives),
        "population_mean_variability": float(variability),
        "ela_r2_available": False,
    }


def _tsp_dispersion_ratio(population: list[list[int]], objectives: list[int]) -> float:
    """Ratio of pairwise edge distance in the best and worst fitness deciles."""
    if len(population) < 4 or len(population) != len(objectives):
        return 1.0
    group_size = max(2, int(np.ceil(0.1 * len(population))))
    order = sorted(range(len(objectives)), key=lambda idx: objectives[idx])
    best_distance = _mean_tsp_edge_distance([population[idx] for idx in order[:group_size]])
    worst_distance = _mean_tsp_edge_distance([population[idx] for idx in order[-group_size:]])
    if worst_distance <= 1e-12:
        return 0.0 if best_distance <= 1e-12 else 1.0
    return float(best_distance / worst_distance)


def _mean_tsp_edge_distance(tours: list[list[int]]) -> float:
    if len(tours) < 2:
        return 0.0
    edge_sets = []
    for tour in tours:
        edges = {
            (min(tour[idx - 1], tour[idx]), max(tour[idx - 1], tour[idx]))
            for idx in range(len(tour))
        }
        edge_sets.append(edges)
    distances = []
    for left in range(len(edge_sets) - 1):
        for right in range(left + 1, len(edge_sets)):
            denominator = max(1, len(edge_sets[left] | edge_sets[right]))
            distances.append(1.0 - len(edge_sets[left] & edge_sets[right]) / denominator)
    return _mean(distances)
