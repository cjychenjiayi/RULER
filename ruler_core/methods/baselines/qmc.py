"""Scrambled Sobol quasi-Monte Carlo online baseline."""
from __future__ import annotations

import math

import numpy as np

from ...config_space import CategoricalParam, FloatParam
from .shared import _config_space_signature, _unit_to_float


class OnlineQMCController:
    """Consume one deterministic scrambled-Sobol design per config space."""

    name = "qmc"

    def __init__(self, seed: int = 0, pool_size: int = 2048):
        self.seed = int(seed)
        self.pool_size = max(1, int(pool_size))
        self._signature = None
        self._design: np.ndarray | None = None
        self._cursor = 0

    def propose(
        self,
        *,
        history,
        batch_size,
        state,
        current_config,
        config_space,
        budget_state,
        task_description,
    ):
        del history, state, budget_state, task_description
        self._ensure_design(config_space)
        proposals = []
        for _ in range(int(batch_size)):
            vector = self._design[self._cursor % len(self._design)]
            self._cursor += 1
            raw = _sobol_vector_to_config(vector, config_space)
            config, notes = config_space.clip_or_repair(
                raw, base=current_config
            )
            proposals.append({
                "config": config,
                "purpose": "scrambled_sobol_qmc",
                "reason": (
                    "next point from a seeded scrambled-Sobol design; "
                    "objective history is not used"
                ),
                "repair_notes": notes,
                "qmc_index": self._cursor - 1,
            })
        return proposals

    def _ensure_design(self, config_space) -> None:
        signature = _config_space_signature(config_space)
        dimensions = len(getattr(config_space, "params", []))
        if self._design is not None and signature == self._signature:
            return
        self._signature = signature
        self._cursor = 0
        if dimensions <= 0:
            self._design = np.zeros((self.pool_size, 0), dtype=float)
            return

        from scipy.stats import qmc

        sampler = qmc.Sobol(d=dimensions, scramble=True, seed=self.seed)
        exponent = int(math.ceil(math.log2(self.pool_size)))
        self._design = sampler.random_base2(m=exponent)[: self.pool_size]


def _sobol_vector_to_config(vector, config_space) -> dict:
    """Map a unit-cube point with equal-width categorical partitions."""
    vector = np.asarray(vector, dtype=float)
    config = {}
    for index, param in enumerate(getattr(config_space, "params", [])):
        unit = float(vector[index]) if index < len(vector) else 0.0
        unit = min(np.nextafter(1.0, 0.0), max(0.0, unit))
        if isinstance(param, FloatParam):
            config[param.name] = _unit_to_float(unit, param)
        elif isinstance(param, CategoricalParam):
            choices = tuple(param.choices)
            choice_index = min(len(choices) - 1, int(unit * len(choices)))
            config[param.name] = choices[choice_index]
    return config


__all__ = ["OnlineQMCController"]
