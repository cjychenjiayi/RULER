"""Differential-evolution online baseline."""
from __future__ import annotations

import numpy as np

from .shared import _config_space_signature, _config_to_unit_vector, _unit_vector_to_config

class OnlineDifferentialEvolutionController:
    """SciPy Differential Evolution controller over observed online configs."""

    name = "differential_evolution_schedule"

    def __init__(
        self,
        seed: int = 0,
        differential_weight: float = 0.70,
        crossover_rate: float = 0.75,
        min_observations: int = 6,
        strategy: str = "best1bin",
        popsize: int = 5,
    ):
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)
        self.differential_weight = float(differential_weight)
        self.crossover_rate = float(crossover_rate)
        self.min_observations = int(min_observations)
        self.strategy = str(strategy)
        self.popsize = int(popsize)
        self._signature = None
        self._history_synced = 0
        self._observed_configs: list[dict] = []
        self._observed_scores: list[float] = []
        self._solver = None
        self._startup_cursor = 0
        self._candidate_cursor = 0

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        self._reset_if_space_changed(config_space)
        self._sync(history)
        solver = self._ensure_solver(config_space)
        if len(self._observed_configs) < self.min_observations:
            return self._startup_proposals(
                batch_size=batch_size,
                solver=solver,
                config_space=config_space,
                current_config=current_config,
            )

        self._sync_solver_population(solver, config_space)

        proposals = []
        seen = set()
        attempts = 0
        while len(proposals) < batch_size and attempts < max(batch_size * 8, 16):
            attempts += 1
            candidate = self._candidate_cursor % int(solver.num_population_members)
            self._candidate_cursor += 1
            trial_vector = np.array(solver._mutate(candidate), dtype=float)
            solver._ensure_constraint(trial_vector)
            raw = _unit_vector_to_config(trial_vector, config_space)
            repaired, notes = config_space.clip_or_repair(raw, base=current_config)
            key = tuple(sorted(repaired.items()))
            if key in seen and attempts < max(batch_size * 6, 12):
                continue
            seen.add(key)
            proposals.append({
                "config": repaired,
                "purpose": "scipy_differential_evolution",
                "reason": (
                    f"SciPy DifferentialEvolutionSolver {self.strategy} proposal from "
                    f"{len(self._observed_configs)} observed configs "
                    f"(mutation={self.differential_weight:.2f}, recombination={self.crossover_rate:.2f})"
                ),
                "repair_notes": notes,
                "scipy_de_strategy": self.strategy,
                "scipy_de_mutation": self.differential_weight,
                "scipy_de_recombination": self.crossover_rate,
            })
        while len(proposals) < batch_size:
            proposals.append({
                "config": config_space.sample(self.rng),
                "purpose": "de_fill",
                "reason": "filled remaining SciPy DE batch with random candidate",
            })
        return proposals

    def _ensure_solver(self, config_space):
        if self._solver is not None:
            return self._solver
        dims = len(getattr(config_space, "params", []))
        if not dims:
            raise ValueError("DE needs a nonempty configuration space")
        from scipy.optimize._differentialevolution import DifferentialEvolutionSolver

        def objective(_x):
            return 0.0

        self._solver = DifferentialEvolutionSolver(
            objective,
            bounds=[(0.0, 1.0)] * dims,
            strategy=self.strategy,
            popsize=max(1, self.popsize),
            mutation=self.differential_weight,
            recombination=self.crossover_rate,
            polish=False,
            init="latinhypercube",
            rng=np.random.default_rng(self.seed),
        )
        return self._solver

    def _startup_proposals(self, *, batch_size, solver, config_space, current_config):
        proposals = []
        population = np.asarray(solver.population, dtype=float)
        for _ in range(batch_size):
            vector = population[self._startup_cursor % len(population)]
            self._startup_cursor += 1
            raw = _unit_vector_to_config(vector, config_space)
            repaired, notes = config_space.clip_or_repair(raw, base=current_config)
            proposals.append({
                "config": repaired,
                "purpose": "scipy_de_startup",
                "reason": (
                    "SciPy DifferentialEvolutionSolver Latin-hypercube startup before "
                    f"DE population is scored ({len(self._observed_configs)} observations)"
                ),
                "repair_notes": notes,
                "scipy_de_strategy": self.strategy,
            })
        return proposals

    def _sync_solver_population(self, solver, config_space) -> None:
        observed_vectors = np.array(
            [_config_to_unit_vector(config, config_space) for config in self._observed_configs],
            dtype=float,
        )
        observed_scores = np.array(self._observed_scores, dtype=float)
        population_size = int(solver.num_population_members)
        best_order = list(np.argsort(-observed_scores))
        recent_order = list(range(len(observed_scores) - 1, -1, -1))
        preferred = list(dict.fromkeys(best_order[: max(1, population_size // 2)] + recent_order + best_order))
        population = []
        energies = []
        seen = set()
        for idx in preferred:
            vector = np.clip(observed_vectors[int(idx)], 0.0, 1.0)
            key = tuple(np.round(vector, 12))
            if key in seen:
                continue
            seen.add(key)
            population.append(vector)
            energies.append(-float(observed_scores[int(idx)]))
            if len(population) >= population_size:
                break
        initial_population = np.asarray(solver.population, dtype=float)
        fill_cursor = 0
        while len(population) < population_size:
            vector = np.clip(initial_population[fill_cursor % len(initial_population)], 0.0, 1.0)
            fill_cursor += 1
            population.append(vector)
            energies.append(np.inf)

        solver.population = np.asarray(population, dtype=float)
        solver.population_energies = np.asarray(energies, dtype=float)
        solver.feasible = np.ones(population_size, dtype=bool)
        solver.constraint_violation = np.zeros((population_size, 1), dtype=float)
        solver._promote_lowest_energy()

    def _reset_if_space_changed(self, config_space) -> None:
        signature = _config_space_signature(config_space)
        if self._signature == signature:
            return
        self._signature = signature
        self._history_synced = 0
        self._observed_configs = []
        self._observed_scores = []
        self._solver = None
        self._startup_cursor = 0
        self._candidate_cursor = 0

    def _sync(self, history):
        for row in history[self._history_synced:]:
            if not isinstance(row, dict):
                continue
            config = row.get("config")
            if not isinstance(config, dict):
                continue
            try:
                score = float(row.get("candidate_score", -float("inf")))
            except (TypeError, ValueError):
                continue
            self._observed_configs.append(dict(config))
            self._observed_scores.append(score)
        self._history_synced = len(history)

