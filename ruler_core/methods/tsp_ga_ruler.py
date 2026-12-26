"""TSP GA+2opt specialization of the shared RULER lifecycle."""
from __future__ import annotations

from copy import deepcopy

from .ruler_base import RulerController
from .ruler_role_taxonomy import CANONICAL_RULER_ROLES
from .tsp_ga_ruler_memory import MAX_PACKAGES, TSPGARulerMemory
from .tsp_ga_ruler_planner import (
    TSP_RULER_CONFIG_KEYS, TSP_RULER_METHOD, TSP_RULER_PROFILE,
    TSPGARulerPlanner, tsp_ga_ruler_model_config,
)
from .prompts.tsp_ga import TSP_GA_SYSTEM_PROMPT, TSP_GA_MEMORY_SYSTEM_PROMPT


class TSPGARulerController(RulerController):
    """Combine measured configuration memory with model-summarized hypotheses."""

    name = TSP_RULER_METHOD
    required_action_profile = "exhaustive2opt"
    preserve_proposal_identity = True
    controller_lanes = 3
    requires_common_random_numbers = True

    def __init__(self, model=None, seed=0):
        """Set up a controller that can carry memory across TSP instances."""
        llm_config = tsp_ga_ruler_model_config(model)
        super().__init__(llm_config=llm_config, seed=seed)

        self.memory = TSPGARulerMemory()
        self.planner = TSPGARulerPlanner(seed=seed, llm_config=llm_config)
        self.rule_audit = {
            "schema_version": 24,
            "planner_calls": [],
            "summary_calls": [],
            "transfer_events": [],
            "instance_updates": [],
        }
        self._context = ""

    @RulerController.rules.setter
    def rules(self, value):
        """Load saved memory so an experiment can continue from an earlier checkpoint."""
        self.memory.load(value)

    def _prepare_context(self, state):
        """Start target-side assessment of memory on a new instance."""
        self._assert_state(state)
        self.planner.assert_reference_free(state)
        context = self.memory.context_key(state)
        if context != self._context:
            previous = self._context
            self._context = context
            self.memory.begin_context(context)
            package = self.memory.best_for_state(state, context=context)
            self.rule_audit["transfer"] = {
                "source_context": previous or None,
                "target_context": context,
                "status": "pending_explicit_test" if package else "not_applicable",
                "package_id": package.get("package_id") if package else None,
                "config": deepcopy(package.get("config")) if package else None,
                "match_score": package.get("match_score") if package else None,
            }

    def _propose_round(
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
        """Allocate trials to memory reuse, nearby perturbation, and another search option."""
        self._assert_state(state)
        self._assert_config_space(config_space)
        self.planner.assert_reference_free({
            "history": history,
            "state": state,
            "budget": budget_state,
            "task": task_description,
        })
        if int(batch_size) != self.controller_lanes:
            raise ValueError("TSP RULER requires exactly three configuration lanes")
        if self.memory.context_key(state) != self._context:
            self.prepare_for_state(state)
        self.memory.update_from_history(
            history,
            state=state,
            update_existing_entries_only=False,
            audit=self.rule_audit,
        )
        package = self.memory.best_for_state(state, context=self._context)
        if package is None:
            proposals = self.planner.cold_start(config_space)
        else:
            proposals = [self._package_proposal(package)]
            proposals.append(
                self.planner.perturb_memory_config(package, state, config_space)
            )
            global_proposal, call = self.planner.global_exploration(
                state=state,
                current_config=current_config,
                selected_memory_entry=package,
                history=history,
                config_space=config_space,
                reserved_configs=[item["config"] for item in proposals],
                observed_role_counts=self.role_counts,
            )
            call.update({
                "context": self._context,
                "decision": int(state.get("decision", -1)),
            })
            self.rule_audit["planner_calls"].append(call)
            self.rule_audit["planner_calls"] = self.rule_audit["planner_calls"][-16:]
            proposals.append(global_proposal)
        applicability = self.memory.state_summary(state)
        for lane, proposal in enumerate(proposals):
            proposal["lane_index"] = lane
            proposal["applicability"] = deepcopy(applicability)
            proposal["proposal_origin"] = self.name
            proposal["solver_profile"] = TSP_RULER_PROFILE

        return proposals

    def _observe_instance(self, *, history, state, task_description, config_space):
        """Decide which updated memory to carry into the next instance."""
        self._assert_state(state)
        self._assert_config_space(config_space)
        complete_input = {
            "history": history,
            "state": state,
            "task": task_description,
            "config_space": config_space.description(),
        }
        self.planner.assert_reference_free(complete_input)
        updates = self.memory.update_from_history(
            history,
            state=state,
            update_existing_entries_only=False,
            audit=self.rule_audit,
        )
        hypotheses, call = self.planner.summarize(
            state=state, history=history, packages=self.memory.rules,
        )
        attached = self.memory.attach_hypotheses(hypotheses) if hypotheses else []
        if call["prompt"] is not None:
            call.update({"context": self._context, "attached_rule_ids": attached})
            self.rule_audit["summary_calls"].append(call)
        self.rule_audit["instance_updates"].append({
            "context": self._context,
            "history_rows": len(history),
            "history_refs": [self.planner.row_ref(row) for row in history],
            "package_updates": updates,
            "cross_instance_evidence_quarantined": False,
            "target_guard_triggered": self.memory.guard_triggered,
            "retained_package_ids": [
                package["package_id"] for package in self.memory.rules
            ],
        })
        self.rule_audit["last_completed_context"] = self._context

    def snapshot(self):
        """Make controller decisions and memory available for inspection and reproducibility."""
        return {
            "name": self.name,
            "solver_profile": TSP_RULER_PROFILE,
            "required_action_profile": self.required_action_profile,
            "protocol": {
                "lanes": [
                    "best_package_validation",
                    "joint_local_adjustment",
                    "global_exploration",
                ],
                "cold_start": "three_fixed_wide_complete_configs",
                "same_parent_required": True,
                "same_rng_required": True,
                "benchmark_information_visibility": "forbidden",
                "memory_limit": MAX_PACKAGES,
                "canonical_roles": list(CANONICAL_RULER_ROLES),
                "size_conditioned_complete_configs": False,
                "local_refinement_source": "matched_rule_and_target_state",
                "global_history_deduplication": "latest_positive_response_gate",
                "neutral_paired_effect": "unproven",
                "memory_summary_schedule": "post_instance",
                "memory_summary_consumes_solver_lane": False,
            },
            "observed_role_counts": deepcopy(self.role_counts),
            "current_context": self._context,
            "packages": deepcopy(self.memory.rules),
            "package_evidence_archive": self.memory.evidence_archive(),
            "rules": deepcopy(self.memory.rules),
            "rule_audit": deepcopy(self.rule_audit),
            "fixed_prompt": {
                "system": TSP_GA_SYSTEM_PROMPT,
                "memory_system": TSP_GA_MEMORY_SYSTEM_PROMPT,
                "module": __name__,
            },
            "fixed_llm": {
                "base_url": self.planner.llm_config.base_url,
                "model": self.planner.llm_config.model,
                "temperature": self.planner.llm_config.temperature,
                "max_tokens": self.planner.llm_config.max_tokens,
            },
        }

    def _package_proposal(self, package):
        """Give a retrieved configuration a real trial before relying on its transfer."""
        transfer = bool(package.get("needs_transfer_test"))
        return {
            "config": deepcopy(package["config"]),
            "purpose": "memory_validation",
            "role": "memory_validation",
            "ruler_lane": "tsp_ruler_package_validation",
            "package_id": package["package_id"],
            "source_contexts": deepcopy(package.get("source_contexts") or []),
            "target_context": self._context,
            "match_score": package.get("match_score"),
            "explicit_transfer_test": transfer,
            "verification_contract": {
                "occupies_one_lane": True,
                "same_parent": True,
                "same_rng": True,
            },
            "reason": "test the best context-matched complete package",
        }

    @classmethod
    def _assert_state(cls, state):
        """Prevent this controller from being applied to an incompatible solver."""
        if str(state.get("domain") or "").lower() != "tsp":
            raise ValueError("TSP RULER only supports domain=tsp")
        if str(state.get("solver") or "").lower() != "population_ga":
            raise ValueError("TSP RULER only supports solver=population_ga")
        if str(state.get("tsp_action_profile") or "") != cls.required_action_profile:
            raise ValueError("TSP RULER requires tsp_action_profile=exhaustive2opt")

    @staticmethod
    def _assert_config_space(config_space):
        """Keep the controller within the four controls of the fixed TSP optimizer."""
        if tuple(config_space.names) != TSP_RULER_CONFIG_KEYS:
            raise ValueError("TSP RULER requires the exhaustive2opt four-parameter space")


__all__ = ["TSPGARulerController"]
