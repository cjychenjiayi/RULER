"""SMAC online baseline."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import tempfile

from .shared import _config_space_signature, _configuration_to_dict, _to_smac_configspace


class OnlineSMACController:
    """Official SMAC3 ask/tell baseline over the live online-control space."""

    name = "smac3_schedule"
    # SMAC's tell() must receive the outcome of the configuration returned by ask().
    preserve_proposal_identity = True

    def __init__(self, seed: int = 0, n_initial_configs: int = 10):
        self.seed = int(seed)
        self.n_initial_configs = int(n_initial_configs)
        self._workdir = tempfile.TemporaryDirectory(prefix="ruler-smac-")
        self._history_synced = 0
        self._pending_trials = deque()
        self._smac = None
        self._signature = None

    def propose(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        self._ensure_smac(config_space, budget_state)
        self._sync_completed_trials(history)

        proposals = []
        for _ in range(batch_size):
            trial_info = self._smac.ask()
            raw_config = _configuration_to_dict(trial_info.config)
            repaired, notes = config_space.clip_or_repair(raw_config, base=current_config)
            self._pending_trials.append(trial_info)
            proposals.append({
                "config": repaired,
                "purpose": "smac3",
                "reason": f"official SMAC3 ask/tell proposal after {len(history)} observations",
                "repair_notes": notes,
                "smac3_initial_configs": self.n_initial_configs,
            })
        return proposals

    def _ensure_smac(self, config_space, budget_state) -> bool:
        signature = _config_space_signature(config_space)
        if self._smac is not None and signature == self._signature:
            return
        from smac import HyperparameterOptimizationFacade, Scenario

        smac_space = _to_smac_configspace(config_space, seed=self.seed)
        n_trials = max(
            32,
            int((budget_state or {}).get("remaining", 0) or 0) + 64,
        )
        out_dir = Path(self._workdir.name)
        scenario = Scenario(
            smac_space,
            deterministic=True,
            n_trials=n_trials,
            seed=self.seed,
            output_directory=out_dir,
        )
        initial_design = HyperparameterOptimizationFacade.get_initial_design(
            scenario,
            n_configs=max(1, self.n_initial_configs),
            max_ratio=1.0,
        )

        def _dummy_target(config, seed=0):
            return 0.0

        self._smac = HyperparameterOptimizationFacade(
            scenario,
            _dummy_target,
            initial_design=initial_design,
            overwrite=True,
            logging_level=False,
        )
        self._signature = signature
        self._history_synced = 0
        self._pending_trials.clear()

    def observe_instance(self, *, history, **_):
        """Report the last batch, which has no subsequent ask() to trigger a sync."""
        self._sync_completed_trials(history)
        if self._pending_trials:
            raise RuntimeError("SMAC3 has outstanding trials after the final batch")

    def _sync_completed_trials(self, history):
        if self._smac is None:
            return
        from smac.runhistory.dataclasses import TrialValue
        new_rows = history[self._history_synced:]
        for row in new_rows:
            if row["proposal"].get("purpose") == "parent_anchor":
                continue
            if not self._pending_trials:
                raise RuntimeError("SMAC3 received a score without a corresponding trial")
            trial_info = self._pending_trials.popleft()
            reward = float(row.get("candidate_score", 0.0))
            self._smac.tell(trial_info, TrialValue(cost=-reward, time=0.0))
        self._history_synced = len(history)

