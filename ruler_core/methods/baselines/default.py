"""Fixed default online baseline."""
from __future__ import annotations

class OnlineDefaultController:
    name = "default"
    preserve_proposal_identity = True

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        return [
            {
                "config": dict(current_config),
                "purpose": "default",
                "reason": "continue with the fixed default schedule",
            }
            for _ in range(batch_size)
        ]
