"""Random-forest SMBO online baseline."""
from __future__ import annotations

import numpy as np

from .shared import _encode_config, _local_jitter_configs

class OnlineSMBOController:
    """Lightweight SMBO baseline using a random-forest surrogate.

    This is a same-protocol classical baseline for online control when SMAC3 is
    not installed. It fits completed sibling evaluations, samples a candidate
    pool from the typed config space, and returns the predicted-best configs.
    """

    name = "smbo_schedule"

    def __init__(self, seed: int = 0, pool_size: int = 160, min_observations: int = 10):
        self.rng = np.random.RandomState(seed)
        self.pool_size = int(pool_size)
        self.min_observations = int(min_observations)

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        rows = [
            row for row in history
            if isinstance(row, dict) and isinstance(row.get("config"), dict)
        ]
        if len(rows) < self.min_observations:
            return [
                {
                    "config": config_space.sample(self.rng),
                    "purpose": "smbo_startup",
                    "reason": f"random startup before surrogate fit ({len(rows)} observations)",
                }
                for _ in range(batch_size)
            ]

        from sklearn.ensemble import RandomForestRegressor

        x = np.array([_encode_config(row["config"], config_space) for row in rows], dtype=float)
        y = np.array([float(row.get("candidate_score", 0.0)) for row in rows], dtype=float)
        model = RandomForestRegressor(
            n_estimators=80,
            min_samples_leaf=2,
            random_state=int(self.rng.randint(0, 2**31 - 1)),
        )
        model.fit(x, y)

        pool = [config_space.sample(self.rng) for _ in range(max(self.pool_size, batch_size * 8))]
        if current_config:
            pool.extend(_local_jitter_configs(current_config, config_space, self.rng, n=batch_size * 8))
        px = np.array([_encode_config(config, config_space) for config in pool], dtype=float)
        pred = model.predict(px)
        order = np.argsort(-pred)

        proposals = []
        seen = set()
        for idx in order:
            config, notes = config_space.clip_or_repair(pool[int(idx)], base=current_config)
            key = tuple(sorted(config.items()))
            if key in seen:
                continue
            seen.add(key)
            proposals.append({
                "config": config,
                "purpose": "smbo_surrogate",
                "reason": f"random-forest SMBO prediction={float(pred[int(idx)]):.4f} from {len(rows)} observations",
                "repair_notes": notes,
            })
            if len(proposals) >= batch_size:
                break
        while len(proposals) < batch_size:
            proposals.append({
                "config": config_space.sample(self.rng),
                "purpose": "smbo_fill",
                "reason": "filled remaining SMBO batch with random candidate",
            })
        return proposals

