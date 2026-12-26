"""Dedicated RULER controller for cumulative CVRP simulated annealing."""
from __future__ import annotations

from copy import deepcopy

from .ruler_base import RuleSummaryController, RulerController
from .ruler_role_taxonomy import (
    CANONICAL_RULER_ROLES,
    proposal_role,
)
from .cvrp_sa_ruler_memory import CVRPSARulerMemory
from .cvrp_sa_ruler_planner import (
    CVRP_SA_RULER_KEYS, CVRP_SA_RULER_METHOD, CVRP_SA_SYSTEM_PROMPT,
    CVRPSARulerPlanner, cvrp_sa_model_config,
)


class CVRPSARulerController(RuleSummaryController):
    name = CVRP_SA_RULER_METHOD
    preserve_proposal_identity = True
    controller_lanes = 3

    def __init__(self, model=None, seed=0, transfer_enabled=True, llm_config=None):
        """Initialize the controller's own runtime and cross-instance evidence."""
        if llm_config is None:
            llm_config = cvrp_sa_model_config(model)
        super().__init__(llm_config=llm_config, seed=seed)
        self.transfer_enabled = bool(transfer_enabled)
        self.memory = CVRPSARulerMemory()
        self.planner = CVRPSARulerPlanner(seed=seed, llm_config=llm_config)
        self.context = ""

        self.audit = {
            "rule_selection_calls": [],
            "planner_calls": [],
            "summary_calls": [],
            "transfer_events": [],
            "instance_updates": [],
        }

    @RulerController.rules.setter
    def rules(self, value):
        """Resume stored rules without sharing mutable caller state."""
        self.memory.rules = deepcopy(list(value or []))

    def _prepare_context(self, state):
        """Keep target evidence associated with its instance context."""
        self._assert_state(state)
        self.context = str(state.get("case_context") or "unknown")

    def _propose_round(self, *, history, batch_size, state, current_config, config_space, budget_state, task_description):
        """Balance local progress, transfer assessment, and mechanism comparison."""
        del task_description
        self._assert_state(state)
        self._assert_space(config_space)
        if int(batch_size) != 3:
            raise ValueError("CVRP-SA RULER requires exactly three lanes")
        self.context = str(state.get("case_context") or self.context or "unknown")
        decision = int(state.get("decision", 0))
        remaining_decisions = max(
            1, int((budget_state or {}).get("remaining_decisions", 8 - decision))
        )
        self.memory.update(history, state)
        if not history:
            return self.planner.cold_start(config_space)
        final_round = remaining_decisions == 1
        transfer_candidates = (
            self.memory.transfer_candidates(state)
            if self.transfer_enabled
            else []
        )
        if final_round:
            # Reuse measured target support; do not spend the final lane on an
            # untested transfer when there is no later round to exploit it.
            transfer_candidates = [
                card for card in transfer_candidates
                if self.memory.latest_context_verdict(card, self.context) == "supported"
            ]
        transfer, selection_call = self.planner.choose_transfer_rule(
            state=state,
            history=history,
            candidates=transfer_candidates,
        )
        selection_call.update({
            "context": self.context,
            "decision": state.get("decision"),
        })
        self.audit["rule_selection_calls"].append(selection_call)
        coverage = self.planner.response_guided(
            config_space,
            current_config,
            history,
            [],
            state=state,
        )
        proposals = [coverage]
        reserved = [item["config"] for item in proposals]
        if transfer is not None:
            memory_proposal = self.planner.memory_guided(
                config_space,
                current_config,
                history,
                reserved,
                card=transfer,
            )
            if memory_proposal is not None:
                memory_proposal.update({
                    "rule_id": transfer["rule_id"],
                    "source_contexts": deepcopy(transfer["source_contexts"]),
                    "match_score": transfer["match_score"],
                    "source_rule_key": transfer["rule_key"],
                    "source_rule_edit": deepcopy(transfer["edit"]),
                })
                proposals.append(memory_proposal)
                reserved.append(memory_proposal["config"])
            else:
                # An unchanged hypothesis cannot spend a distinct solver lane.
                # Let the adaptive planner allocate that lane from other evidence.
                transfer_candidates = [
                    card for card in transfer_candidates
                    if card["rule_id"] != transfer["rule_id"]
                ]
            self.audit["transfer_events"].append({
                "target_context": self.context,
                "rule_id": transfer["rule_id"],
                "status": "reinstantiated" if memory_proposal is not None else "no_distinct_instantiation",
                "decision": state.get("decision"),
                "source_rule_key": transfer["rule_key"],
                "source_rule_edit": deepcopy(transfer["edit"]),
                "instantiated_config": deepcopy(memory_proposal["config"]) if memory_proposal is not None else None,
            })
        if len(proposals) < 2:
            adaptive, call = self.planner.adaptive(
                state=state, current_config=current_config, history=history,
                cards=transfer_candidates, config_space=config_space,
                reserved=reserved,
                occupied_roles=(proposal_role(coverage), "mechanism_contrast"),
            )
            call.update({"context": self.context, "decision": decision})
            self.audit["planner_calls"].append(call)
            proposals.append(adaptive[0])
            reserved.append(adaptive[0]["config"])
        contrast = self.planner.mechanism_contrast(
            config_space,
            current_config,
            history,
            reserved,
            state=state,
        )
        proposals.append(contrast)

        return proposals

    def snapshot(self):
        """Retain the decisions and evidence needed to inspect a run."""
        return {
            "name": self.name,
            "model": self.model,
            "current_context": self.context,
            "rules": deepcopy(self.memory.rules),
            "target_transfer_gate": self.memory.transfer_gate(self.context),
            "rule_audit": deepcopy(self.audit),
            "observed_role_counts": deepcopy(self.role_counts),
            "fixed_prompt": {
                "module": "ruler_core.methods.cvrp_sa_ruler_planner",
                "system": CVRP_SA_SYSTEM_PROMPT,
            },
            "protocol": {
                "schema_version": 68,
                "summary_rule_assignment": "explicit_rule_id_with_supporting_evidence_refs",
                "summary_evidence": "post_intensifier_target_response",
                "memory_edit_policy": "complete_bounded_relative_rule",
                "adaptive_role_policy": "llm_choice_with_current_lane_context",
                "proposal_repair": "same_role_with_explicit_validation_errors",
                "lanes": 3,
                "same_parent": True,
                "same_rng": True,
                "summary_budget": "extra_no_solver_lane",
                "benchmark_information": "forbidden",
                "exact_baseline_configurations": False,
                "static_solver_guidance": "observable_evidence_only",
                "random_proposal_fallback": True,
                "memory_visible_to_adaptive_prompt": True,
                "memory_context_visibility": "relative_edit_and_aggregate_evidence",
                "memory_transfer_unit": "mechanism_level_relative_edit",
                "memory_activation_policy": "support_before_state_propagation",
                "contrast_lane": "llm_target_response_contrast",
                "size_conditioned_complete_configs": False,
                "cold_start": "three_declared_domain_wide_mechanism_anchors",
                "context_matching": "continuous_observable_similarity",
                "memory_score": "mean_measured_paired_response",
                "child_selection": "strict_objective",
                "fixed_ils_tie_evidence": "pre_intensifier_objective",
                "transfer_evidence": "post_intensifier_objective_only",
                "canonical_roles": list(CANONICAL_RULER_ROLES),
                "adaptive_role_selection": "prompt_before_configuration",
                "invalid_draft_policy": "same_role_retry_then_local_evidence",
                "json_repair_policy": "stack_proven_redundant_object_close_only",
                "guided_improvement_contract": "target_response_guided_annealing_refinement",
                "adaptive_edit_limits": deepcopy(
                    self.planner.ADAPTIVE_EDIT_LIMITS
                ),
                "adaptive_fallback_edit_contract": True,
                "broad_deterministic_contrast": False,
                "adaptive_role_allocation": "fixed_prompt_then_one_selected_guided_budget",
                "final_round_transfer": "allow_target_supported_rules",
                "productive_intensifier_guard": "positive_observed_cost_gain",
                "late_local_response_model": False,
                "positional_numeric_role_contract": False,
            },
        }

    @staticmethod
    def _assert_state(state):
        """Route this controller only to its supported solver."""
        if state.get("domain") != "cvrp" or state.get("solver") != "simulated_annealing":
            raise ValueError("CVRP-SA RULER only supports CVRP simulated annealing")
        CVRPSARulerPlanner.assert_reference_free(state)

    @staticmethod
    def _assert_space(config_space):
        """Keep proposals compatible with the solver's configuration contract."""
        if tuple(config_space.names) != CVRP_SA_RULER_KEYS:
            raise ValueError("unexpected CVRP-SA configuration space")


__all__ = ["CVRPSARulerController"]
