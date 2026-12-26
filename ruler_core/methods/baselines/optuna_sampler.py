"""Shared ask/tell loop for the two Optuna baselines."""
from __future__ import annotations

from collections import deque

from .shared import _tell_optuna_trial


class OnlineOptunaSamplerController:
    """Use evaluated sibling scores as feedback for the next round."""

    def __init__(self, seed: int, sampler_name: str):
        import optuna

        self.sampler_name = sampler_name
        if sampler_name == "tpe":
            self.n_startup_trials = 3
            sampler = optuna.samplers.TPESampler(n_startup_trials=3, seed=seed)
        elif sampler_name == "nsgaii":
            # A small population allows evolution within eight rounds.
            self.n_startup_trials = 0
            sampler = optuna.samplers.NSGAIISampler(population_size=6, seed=seed)
        else:
            raise ValueError(f"Unknown Optuna sampler: {sampler_name}")
        self._study = optuna.create_study(
            sampler=sampler,
            direction="maximize",
            study_name=f"online_{self.sampler_name}_seed{seed}",
        )
        self._history_synced = 0
        self._pending_trials = deque()

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        self._sync_completed_trials(history)

        proposals = []
        for _ in range(batch_size):
            trial = self._study.ask()
            config = config_space.to_optuna_trial(trial)
            repaired, notes = config_space.clip_or_repair(config, base=current_config)
            self._pending_trials.append(trial)
            proposals.append({
                "config": repaired,
                "purpose": self.sampler_name,
                "reason": f"Optuna {self.sampler_name} proposal after {len(history)} sibling evaluations",
                "repair_notes": notes,
                "optuna_sampler": self.sampler_name,
                "optuna_startup_trials": self.n_startup_trials,
            })
        return proposals

    def _sync_completed_trials(self, history):
        new_rows = history[self._history_synced:]
        for row in new_rows:
            if not self._pending_trials:
                break
            trial = self._pending_trials.popleft()
            _tell_optuna_trial(self._study, trial, row)
        self._history_synced = len(history)

    def observe_instance(self, *, history, **_):
        """Flush the final proposal batch before the per-instance history resets."""
        self._sync_completed_trials(history)
        if self._pending_trials:
            raise RuntimeError(
                f"{self.sampler_name} pending/history mismatch at instance end: "
                f"{len(self._pending_trials)} trials remain"
            )
        self._history_synced = 0

