"""CVRP-PSO RULER: route two experiments and carry measured rules across cases."""
from __future__ import annotations

from copy import deepcopy
from urllib.parse import urlsplit

from ..ruler_runtime import secondary_runtime
from .ruler_base import RulerController
from .ruler_role_taxonomy import CANONICAL_RULER_ROLES, validate_role
from .cvrp_pso_ruler_memory import CVRPPSORulerMemory
from .cvrp_pso_ruler_planner import (
    CVRPPSORulerPlanner, CVRPPSORulerPolicy, cvrp_pso_ruler_model_config,
    CVRP_PSO_RULER_SYSTEM_PROMPT,
    CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT, CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT,
)

class CVRPPSORulerController(RulerController):
    """Compare an incumbent anchor with two hypothesis-guided experiments."""

    name = "ruler_cvrp_pso_fast"
    required_solver_profile = "cvrp_pso_incumbent_ils"
    role_structured_planning_enabled = True
    requires_parent_control = False
    requires_common_random_numbers = True
    uses_paired_policy_config = True

    def __init__(
        self, model=None, seed=0, transfer_enabled=True,
        hypothesis_validation_enabled=True, rule_enabled=True,
        role_assignment_enabled=True, llm_config=None,
        single_stage_planning=False, defer_memory_summaries=True,
    ):
        """Share the common RULER lifecycle while owning PSO evidence and prompts."""
        super().__init__(llm_config=llm_config or cvrp_pso_ruler_model_config(model), seed=seed)
        self.transfer_enabled = bool(transfer_enabled)
        self.hypothesis_validation_enabled = bool(hypothesis_validation_enabled)
        self.rule_enabled = bool(rule_enabled)
        self.role_assignment_enabled = bool(role_assignment_enabled)
        self.single_stage_planning = bool(single_stage_planning)
        self.defer_memory_summaries = bool(defer_memory_summaries)
        self.memory = CVRPPSORulerMemory()
        self.planner = CVRPPSORulerPlanner(
            seed=self.seed, llm_config=self.llm_config,
            secondary_llm_config=secondary_runtime(self.llm_config), max_draft_stages=2,
        )
        self.policy = CVRPPSORulerPolicy(self.llm_config)
        self._current_context = ""
        self._current_state = {}
        self.rule_audit = {
            "planner_calls": [], "policy_calls": [], "memory_summary_calls": [],
            "rule_activations": [],
        }

    def _prepare_context(self, state):
        """Separate each target's validation from the shared source rule bank."""
        self._assert_state(state)
        context = self._context_key(state)
        if context != self._current_context:
            previous = self._current_context
            if previous and not self.transfer_enabled:
                self.memory.clear()
            self._current_context = context
            self.rule_audit["transfer"] = {
                "enabled": self.transfer_enabled, "previous_context": previous or None,
                "current_context": context,
            }
        self._current_state = dict(state)

    def _propose_round(
        self, *, history, batch_size, state, current_config, config_space,
        budget_state, task_description,
    ):
        """Let retrieved hypotheses and local responses guide the two solver trials."""
        if int(batch_size) != 3:
            raise ValueError("CVRP PSO RULER requires exactly three configurations")
        self._prepare_context(state)
        self._ingest_history(history)
        if self.rule_enabled and not self.defer_memory_summaries:
            self._summarize_pending_evidence(config_space)
        cards = self.memory.policy_rules(current_state=state) if self.rule_enabled else []
        recent = self.planner.recent_outcomes(history, config_space)
        prompt_state = self.planner._prompt_state(state)
        if not self.role_assignment_enabled:
            plan = {"selected_rule_ids": [], "lanes": [
                {"lane_id": i, "role": "guided_improvement",
                 "rule_id": None,
                 "intent": "unassigned configuration search"} for i in (1, 2)
            ]}
            policy_call = {"ablation": "no_role_assignment", "internal_llm_calls": 0}
        elif self.single_stage_planning:
            plan, policy_call = self.policy.plan_single_stage(
                candidate_rules=cards, recent_outcomes=recent,
            )
        else:
            plan, policy_call = self.policy.plan(
                state=prompt_state, candidate_rules=cards, recent_outcomes=recent,
                budget_state=budget_state,
                current_config=current_config,
                config_space=config_space,
            )
        selected = set(plan.get("selected_rule_ids") or [])
        active = [card for card in cards if card["rule_id"] in selected]
        policy_call.update(context=self._current_context, decision=state.get("decision"))
        self._append_audit("policy_calls", policy_call)
        historical = [dict(row["config"]) for row in history or [] if row.get("config")]
        chosen, call = self.planner.propose(
            count=2, state=prompt_state, current_config=current_config,
            config_space=config_space, rules=active, recent_outcomes=recent,
            reserved_configs=historical, experiment_plan=plan,
            budget_state=budget_state,
        )
        call.update(context=self._current_context, decision=state.get("decision"),
                    active_rule_ids=[card["rule_id"] for card in active],
                    candidate_rule_ids=[card["rule_id"] for card in cards])
        self._append_audit("planner_calls", call)
        proposals = [{
            "config": dict(current_config), "purpose": "parent_anchor",
            "ruler_lane": "paired_anchor", "test_kind": "paired_control",
            "proposal_origin": "cvrp_pso_ruler",
            "reason": "same-parent same-seed incumbent control",
        }]
        for proposal in chosen:
            ids = proposal.get("applied_rule_ids") or []
            applied = [deepcopy(card) for rid in ids
                       if (card := self.memory.find_rule(rid)) is not None]
            transferred = [card["rule_id"] for card in applied
                           if card.get("source_context") != self._current_context]
            proposals.append({
                **proposal, "ruler_lane": "configuration_search",
                "test_kind": ("transfer_rule_application" if transferred
                              else "rule_guided_search" if applied else "discovery"),
                "applied_rule_cards": applied, "transferred_rule_ids": transferred,
                "source_condition": self.memory._state_condition(state),
                "proposal_origin": "cvrp_pso_ruler",
            })
        return proposals

    def _observe_instance(self, *, history, state, task_description, config_space):
        """Summarize completed trials before the next instance retrieves memory."""
        self._prepare_context(state)
        self._ingest_history(history)
        if self.rule_enabled:
            self._summarize_pending_evidence(config_space)
        self.rule_audit["last_completed_context"] = self._current_context

    def _ingest_history(self, history):
        """Attach each measured activation to its rule once."""
        self.memory.ingest(
            history, current_context=self._current_context,
            current_state=self._current_state, audit=self.rule_audit,
            validate_activations=self.hypothesis_validation_enabled,
        )

    def _summarize_pending_evidence(self, config_space):
        """Induce new rules from search trials; rule activations update existing ones."""
        pending = self.memory.pending_evidence()
        eligible = [item for item in pending if self._is_induction_evidence(item)]
        self.memory.mark_summarized(
            item["ref"] for item in pending if not self._is_induction_evidence(item)
        )
        if not eligible:
            return
        summaries, call = self.planner.summarize_memory(
            evidence=eligible,
            config_space=config_space, current_state=self._current_state,
        )
        call["result"] = self.memory.add_summaries(
            summaries, config_space=config_space, current_context=self._current_context,
        )
        self._append_audit("memory_summary_calls", call)
        completed = call.get("summarized_evidence_refs")
        if completed is None and call.get("error") is None:
            completed = call.get("evidence_refs") or []
        self.memory.mark_summarized(completed or [])

    @staticmethod
    def _is_induction_evidence(item):
        """Keep new hypotheses separate from evidence testing an existing rule."""
        return not item.get("applied_rule_ids") and validate_role(item["role"]) in {
            "guided_improvement", "mechanism_contrast", "coverage_exploration",
        }

    def load_rules(self, rules, *, source=""):
        """Resume rule evidence without depending on a previous live controller."""
        result = self.memory.load(rules, source=source)
        self.rule_audit["preloaded_rule_memory"] = result
        return result

    def checkpoint_state(self):
        """Store the state needed to branch or resume the same cumulative run."""
        random_state = self.planner.rng.get_state()
        return {
            "current_context": self._current_context,
            "current_state": deepcopy(self._current_state),
            "memory": self.memory.checkpoint(), "rule_audit": deepcopy(self.rule_audit),
            "observed_role_counts": dict(self.role_counts),
            "random_repair_state": [random_state[0], random_state[1].tolist(), *random_state[2:]],
        }

    def restore_checkpoint_state(self, checkpoint):
        """Restore evidence and role accounting together."""
        self._current_context = str(checkpoint.get("current_context") or "")
        self._current_state = deepcopy(checkpoint.get("current_state") or {})
        self.memory.restore(checkpoint["memory"])
        self.rule_audit = deepcopy(checkpoint.get("rule_audit") or {})
        counts = checkpoint.get("observed_role_counts") or {}
        self.role_counts = {role: int(counts.get(role, 0)) for role in CANONICAL_RULER_ROLES}
        if "random_repair_state" in checkpoint:
            self.planner.rng.set_state(tuple(checkpoint["random_repair_state"]))

    def snapshot(self):
        """Expose the actual run configuration, evidence, and model decisions."""
        return {
            "name": self.name, "schema_version": 21,
            "solver_profile": self.required_solver_profile,
            "current_context": self._current_context, "rules": deepcopy(self.rules),
            "rulebase_size": len(self.rules), "evidence_count": len(self.memory.evidence),
            "summarized_evidence_count": len(self.memory.summarized_evidence_refs),
            "observed_role_counts": dict(self.role_counts),
            "rule_audit": deepcopy(self.rule_audit),
            "protocol": {
                "fixed_lane_order": ["paired_anchor", "ruler_configuration_1", "ruler_configuration_2"],
                "solver_proposal_lanes": 2,
                "evaluation_state_protocol": "paired_probe_then_selected_state_commit",
                "paired_common_random_numbers_required": True,
                "transfer_enabled": self.transfer_enabled,
                "hypothesis_validation_enabled": self.hypothesis_validation_enabled,
                "rule_enabled": self.rule_enabled,
                "role_assignment_enabled": self.role_assignment_enabled,
                "maximum_draft_stages": self.planner.max_draft_stages,
                "random_proposal_fallback": True,
                "memory_summary_consumes_solver_lane": False,
                "memory_summary_schedule": "post_instance" if self.defer_memory_summaries else "online_per_round",
                "canonical_roles": list(CANONICAL_RULER_ROLES),
                "reserved_coverage_lanes": int(self.role_assignment_enabled and not self.single_stage_planning),
                "proposal_lane_ports": [
                    urlsplit(runtime.base_url).port if runtime else None
                    for runtime in (self.llm_config, self.planner.secondary_llm_config)
                ],
            },
            "fixed_prompts": {
                "proposal_system": CVRP_PSO_RULER_SYSTEM_PROMPT,
                "policy_system": CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT,
                "memory_system": CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT,
            },
            "fixed_llm": {
                key: getattr(self.llm_config, key)
                for key in ("base_url", "model", "temperature", "timeout", "max_tokens", "seed")
            },
        }

    def _append_audit(self, key, item):
        self.rule_audit.setdefault(key, []).append(item)

    @staticmethod
    def _context_key(state):
        return f"cvrp_pso:{state.get('instance') or 'unknown'}"

    @staticmethod
    def _assert_state(state):
        """Keep this controller paired with its declared solver and search space."""
        expected = {"domain": "cvrp_pso", "solver": "pso_2opt",
                    "config_profile": "cvrp_pso_incumbent_ils"}
        if any(state.get(key) != value for key, value in expected.items()):
            raise ValueError("CVRP PSO RULER requires its PSO+ILS solver profile")


__all__ = ["CVRPPSORulerController"]
