"""Shared lifecycle for algorithm-specific RULER controllers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
import json

from .ruler_role_taxonomy import CANONICAL_RULER_ROLES, empty_role_counts, record_proposal_roles
from .ruler_memory import RulerMemory


class RulerController(ABC):
    """Own the lifecycle; subclasses supply planning and evidence semantics."""

    controller_lanes = 3
    preserve_proposal_identity = True
    roles = CANONICAL_RULER_ROLES
    memory: RulerMemory

    def __init__(self, *, llm_config, seed=0):
        self.llm_config = llm_config
        self.model = llm_config.model
        self.seed = int(seed)
        self.role_counts = empty_role_counts()

    @property
    def rules(self):
        return self.memory.rules

    def clear_transfer_memory(self):
        self.memory.clear()

    def prepare_for_state(self, state):
        self._prepare_context(state)
        return self.snapshot()

    def propose(self, *, history, batch_size, state, current_config,
                config_space, budget_state, task_description):
        if int(batch_size) != self.controller_lanes:
            raise ValueError(f"RULER requires {self.controller_lanes} solver lanes")
        proposals = self._propose_round(
            history=history, batch_size=batch_size, state=state,
            current_config=current_config, config_space=config_space,
            budget_state=budget_state, task_description=task_description,
        )
        if len(proposals) != self.controller_lanes:
            raise RuntimeError("RULER returned an incomplete experiment batch")
        fingerprints = set()
        for proposal in proposals:
            valid, issues = config_space.validate(proposal["config"])
            if not valid:
                raise RuntimeError(f"invalid RULER configuration: {issues}")
            fingerprint = json.dumps(proposal["config"], sort_keys=True, default=str)
            if fingerprint in fingerprints:
                raise RuntimeError("RULER solver lanes must have distinct configurations")
            fingerprints.add(fingerprint)
        return record_proposal_roles(proposals, self.role_counts)

    def observe_instance(self, *, history, state, task_description, config_space):
        return self._observe_instance(
            history=history, state=state, task_description=task_description,
            config_space=config_space,
        )

    @abstractmethod
    def _prepare_context(self, state):
        """Update the target context without discarding cross-instance memory."""

    @abstractmethod
    def _propose_round(self, **kwargs):
        """Use algorithm-specific rules and controls to plan the solver batch."""

    @abstractmethod
    def _observe_instance(self, **kwargs):
        """Attach terminal evidence and summarize transferable hypotheses."""

    @abstractmethod
    def snapshot(self):
        """Return the controller's serializable evidence and decision record."""


class RuleSummaryController(RulerController):
    """Terminal update shared by planners that annotate measured rule cards."""

    def _observe_instance(self, *, history, state, task_description, config_space):
        del task_description
        self._assert_state(state)
        self._assert_space(config_space)
        updates = self.memory.update(history, state)
        hypotheses, call = self.planner.summarize(
            state=state, history=history, cards=self.memory.rules,
        )
        attached = self.memory.attach_hypotheses(hypotheses)
        call.update({
            "context": self.context,
            "hypotheses": deepcopy(hypotheses),
            "attached_rule_ids": attached,
        })
        self.audit["summary_calls"].append(call)
        self.audit["instance_updates"].append({
            "context": self.context,
            "history_rows": len(history),
            "memory_updates": updates,
            "retained_rules": [card["rule_id"] for card in self.memory.rules],
        })
