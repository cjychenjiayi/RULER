"""Latin-hypercube online baseline."""
from __future__ import annotations

import numpy as np

from .shared import _config_space_signature, _unit_vector_to_config

class OnlineLHSController:
    """SciPy Latin-hypercube design baseline over the typed config space."""

    name = "lhs_schedule"

    def __init__(self, seed: int = 0, pool_size: int = 2048):
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)
        self.pool_size = int(pool_size)
        self._signature = None
        self._design: np.ndarray | None = None
        self._cursor = 0

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        self._ensure_design(config_space)
        if self._design is None or self._design.shape[1] == 0:
            return [
                {
                    "config": config_space.sample(self.rng),
                    "purpose": "lhs_fallback",
                    "reason": "empty configuration space; random fallback",
                }
                for _ in range(batch_size)
            ]

        proposals = []
        for _ in range(batch_size):
            vector = self._design[self._cursor % len(self._design)]
            self._cursor += 1
            raw = _unit_vector_to_config(vector, config_space)
            repaired, notes = config_space.clip_or_repair(raw, base=current_config)
            proposals.append({
                "config": repaired,
                "purpose": "latin_hypercube",
                "reason": "space-filling Latin-hypercube proposal without LLM calls",
                "repair_notes": notes,
            })
        return proposals

    def _ensure_design(self, config_space) -> None:
        signature = _config_space_signature(config_space)
        dims = len(getattr(config_space, "params", []))
        if self._design is not None and signature == self._signature:
            return
        self._signature = signature
        self._cursor = 0
        if dims <= 0:
            self._design = np.zeros((self.pool_size, 0), dtype=float)
            return
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=dims, seed=np.random.default_rng(self.seed))
        self._design = sampler.random(n=self.pool_size)

