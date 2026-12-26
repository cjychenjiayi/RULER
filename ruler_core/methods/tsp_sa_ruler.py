"""Dedicated RULER controller for cumulative TSP simulated annealing."""
from __future__ import annotations

from copy import deepcopy

from .ruler_base import RuleSummaryController, RulerController
from .ruler_role_taxonomy import (
    CANONICAL_RULER_ROLES,
)
from .tsp_sa_ruler_memory import TSPSARulerMemory
from .tsp_sa_ruler_planner import (
    TSP_SA_RULER_KEYS, TSP_SA_RULER_METHOD, TSP_SA_SYSTEM_PROMPT,
    TSPSARulerPlanner, tsp_sa_model_config,
)


class TSPSARulerController(RuleSummaryController):
    name = TSP_SA_RULER_METHOD
    preserve_proposal_identity = True
    controller_lanes = 3

    def __init__(self, model=None, seed=0, transfer_enabled=True, llm_config=None):
        """Set up the planner and memory for an ordered TSP-SA experiment."""
        if llm_config is None:
            llm_config = tsp_sa_model_config(model)
        super().__init__(llm_config=llm_config, seed=seed)

        self.transfer_enabled = bool(transfer_enabled)
        self.memory = TSPSARulerMemory()
        self.planner = TSPSARulerPlanner(seed=seed, llm_config=llm_config)
        self.context = ""

        self.audit = {"planner_calls": [], "summary_calls": [], "transfer_events": [], "instance_updates": []}

    @RulerController.rules.setter
    def rules(self, value):
        """Resume a saved memory bank for subsequent experiments."""
        self.memory.rules = deepcopy(list(value or []))

    def _prepare_context(self, state):
        """Keep target evidence associated with the current instance."""
        self._assert_state(state)
        self.context = str(state.get("case_context") or "unknown")

    def _propose_round(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        """Compare improvement, a new hypothesis or transfer, and mechanism contrast."""
        del budget_state, task_description
        self._assert_state(state)
        self._assert_space(config_space)
        if int(batch_size) != 3:
            raise ValueError("TSP-SA RULER requires exactly three lanes")
        self.context = str(state.get("case_context") or self.context or "unknown")
        # Complete earlier evidence before deciding which memory is worth testing.
        self.memory.update(history, state)
        if not history:
            return self.planner.cold_start(config_space)
        transfer = self.memory.best_transfer(state) if self.transfer_enabled else None
        # Give measured target responses a dedicated improvement trial.
        guided_improvement_proposal = self.planner.response_guided(
            config_space,
            current_config,
            history,
            [],
        )
        proposals = [guided_improvement_proposal]
        # Let the LLM propose another hypothesis alongside the improvement trial.
        adaptive, call = self.planner.adaptive(
            state=state,
            current_config=current_config,
            history=history,
            memory_cards=[transfer] if transfer is not None else [],
            config_space=config_space,
            reserved=[guided_improvement_proposal["config"]],
            observed_role_counts=self.role_counts,
        )
        # Compare another search regime rather than relying on one direction.
        contrast = self.planner.mechanism_contrast(
            config_space,
            current_config,
            history,
            [guided_improvement_proposal["config"], adaptive[0]["config"]],
        )
        transfer_blocked = {
            TSPSARulerPlanner._fp(guided_improvement_proposal["config"]),
            TSPSARulerPlanner._fp(contrast["config"]),
        }
        # Early transfer tests take the adaptive slot when the entry is distinct.
        if (
            transfer is not None
            and int(state.get("decision") or 0) < 4
            and TSPSARulerPlanner._fp(transfer["config"]) not in transfer_blocked
        ):
            adaptive[0] = {
                "config": deepcopy(transfer["config"]),
                "purpose": "memory_validation",
                "ruler_lane": "tsp_sa_transfer_validation",
                "rule_id": transfer["rule_id"],
                "source_contexts": deepcopy(transfer["source_contexts"]),
                "match_score": transfer["match_score"],
                "role": "memory_validation",
                "proposal_origin": "retrieved_rule_target_validation",
                "reason": "explicitly validate the best context-matched evidence card",
            }
            self.audit["transfer_events"].append({"target_context": self.context, "rule_id": transfer["rule_id"], "status": "proposed", "decision": state.get("decision")})
        call.update({"context": self.context, "decision": state.get("decision")})
        self.audit["planner_calls"].append(call)
        proposals.extend((adaptive[0], contrast))

        return proposals

    def snapshot(self):
        """Keep decisions and memory inspectable after the experiment."""
        return {
            "name": self.name,
            "model": self.model,
            "current_context": self.context,
            "rules": deepcopy(self.memory.rules),
            "rule_audit": deepcopy(self.audit),
            "observed_role_counts": deepcopy(self.role_counts),
            "fixed_prompt": {"module": "ruler_core.methods.tsp_sa_ruler_planner", "system": TSP_SA_SYSTEM_PROMPT},
            "protocol": {
                "schema_version": 6,
                "summary_rule_assignment": "explicit_rule_id_with_supporting_evidence_refs",
                "lanes": 3,
                "same_parent": True,
                "same_rng": True,
                "summary_budget": "extra_no_solver_lane",
                "benchmark_information": "forbidden",
                "static_solver_guidance": "observable_evidence_only",
                "random_proposal_fallback": True,
                "memory_visible_to_adaptive_prompt": True,
                "lane_ownership": {
                    "response_refinement": "target_evidence",
                    "adaptive_hypothesis": "llm_planner",
                    "mechanism_contrast": "target_evidence",
                },
                "canonical_roles": list(CANONICAL_RULER_ROLES),
                "role_parameter_coupling": "independent_parallel_role_allocation",
            },
        }

    @staticmethod
    def _assert_state(state):
        """Check that this controller is used with its intended optimizer."""
        if state.get("domain") != "tsp" or state.get("solver") != "simulated_annealing":
            raise ValueError("TSP-SA RULER only supports TSP simulated annealing")
        TSPSARulerPlanner.assert_reference_free(state)

    @staticmethod
    def _assert_space(config_space):
        """Keep experiments within the optimizer's declared controls."""
        if tuple(config_space.names) != TSP_SA_RULER_KEYS:
            raise ValueError("unexpected TSP-SA configuration space")


__all__ = ["TSPSARulerController"]
