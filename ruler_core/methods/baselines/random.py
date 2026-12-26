"""Random-schedule online baseline."""
from __future__ import annotations

import numpy as np

class OnlineRandomController:
    name = "random_schedule"

    def __init__(self, seed: int = 0):
        self.rng = np.random.RandomState(seed)

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        return [
            {
                "config": config_space.sample(self.rng),
                "purpose": "random",
                "reason": "random online schedule proposal",
            }
            for _ in range(batch_size)
        ]

