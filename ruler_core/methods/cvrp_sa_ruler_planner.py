"""Fixed Qwen planner for cumulative CVRP simulated annealing."""
from __future__ import annotations

from copy import deepcopy
import json
import math

import numpy as np

from ruler_core.client import call_llm_json
from ruler_core.ruler_runtime import ruler_runtime
from ruler_core.config_space import FloatParam
from ruler_core.methods.ruler_role_taxonomy import CANONICAL_RULER_ROLES
from .cvrp_sa_ruler_memory import CVRPSARulerMemory
from .prompts import cvrp_sa as _prompts
from .prompts.cvrp_sa import CVRP_SA_SYSTEM_PROMPT


def cvrp_sa_model_config(model=None):
    """Use the shared runtime configuration for this algorithm."""
    return ruler_runtime("cvrp_sa", model)


CVRP_SA_RULER_METHOD = "ruler_cvrp_sa"
CVRP_SA_RULER_KEYS = (
    "initial_temperature", "cooling_rate", "markov_chain_factor",
    "reheat_threshold", "reheat_factor", "target_fill",
    "split_policy", "move_mix", "acceptance_mode",
)
CVRP_SA_ADAPTIVE_EDIT_LIMITS = {
    "memory_validation": 9,
    "guided_improvement": 3,
    "mechanism_contrast": 5,
    "coverage_exploration": 9,
}
REPORT_ONLY_FIELDS = {
    "instance", "reference", "reference_cost", "reference_objective",
    "relative_gap", "known_optimum", "optimum", "oracle",
}


class CVRPSARulerPlanner:
    ADAPTIVE_EDIT_LIMITS = CVRP_SA_ADAPTIVE_EDIT_LIMITS
    COLD_START = (
        ("long_chain_reverse_intensification", {"initial_temperature": .7, "cooling_rate": .98, "markov_chain_factor": 8.0, "reheat_threshold": .5, "reheat_factor": 3.0, "target_fill": .85, "split_policy": "greedy", "move_mix": "mostly_reverse", "acceptance_mode": "metropolis"}),
        ("balanced_threshold_search", {"initial_temperature": 1.0, "cooling_rate": .99, "markov_chain_factor": 4.0, "reheat_threshold": .5, "reheat_factor": 3.0, "target_fill": .85, "split_policy": "greedy", "move_mix": "balanced", "acceptance_mode": "threshold"}),
        ("target_fill_relocate_decoding", {"initial_temperature": .2, "cooling_rate": .995, "markov_chain_factor": 2.0, "reheat_threshold": .4, "reheat_factor": 2.0, "target_fill": .95, "split_policy": "target_fill", "move_mix": "mostly_relocate", "acceptance_mode": "threshold"}),
    )
    def __init__(self, *, seed=0, llm_config=None):
        """Initialize the controller's own runtime and cross-instance evidence."""
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.llm_config = llm_config or ruler_runtime("cvrp_sa")

    @staticmethod
    def changed_parameters(current, candidate):
        """Measure the scope of an edit against the current configuration."""
        return [
            name
            for name in CVRP_SA_RULER_KEYS
            if candidate.get(name) != current.get(name)
        ]

    @staticmethod
    def _normalized_change(param, before, after):
        """Compare edit magnitudes across different parameter domains."""
        if getattr(param, "choices", None) is not None:
            return 1.0 if before != after else 0.0
        low = float(param.low)
        high = float(param.high)
        if bool(getattr(param, "log", False)):
            before = max(low, float(before))
            after = max(low, float(after))
            return abs(math.log(after / before)) / max(
                1e-12, math.log(high / low)
            )
        return abs(float(after) - float(before)) / max(1e-12, high - low)

    def sparse_role_edit(self, config_space, current, candidate, *, role):
        """Keep memory edits within the allocated role's change budget."""
        changed = self.changed_parameters(current, candidate)
        limit = self.ADAPTIVE_EDIT_LIMITS[role]
        if len(changed) <= limit:
            return candidate, changed, []
        order = {name: index for index, name in enumerate(CVRP_SA_RULER_KEYS)}
        ranked = sorted(
            changed,
            key=lambda name: (
                -self._normalized_change(
                    config_space._by_name[name], current[name], candidate[name]
                ),
                order[name],
            ),
        )
        retained = ranked[:limit]
        sparse = deepcopy(current)
        for name in retained:
            sparse[name] = candidate[name]
        return sparse, retained, [name for name in changed if name not in retained]

    def sparse_memory_edit(self, config_space, current, candidate):
        """Apply the memory-validation edit budget to a transferred rule."""
        return self.sparse_role_edit(
            config_space,
            current,
            candidate,
            role="memory_validation",
        )

    def cold_start(self, config_space):
        """Provide three declared starting mechanisms before local evidence exists."""
        proposals = []
        for hypothesis, config in self.COLD_START:
            proposal = self._proposal(config_space, config, "ruler_mechanism_prior")
            proposal["role"] = "coverage_exploration"
            proposal["purpose"] = "coverage_exploration"
            proposal["mechanism_hypothesis"] = hypothesis
            proposal["proposal_origin"] = "cvrp_sa_ruler_mechanism_prior"
            proposals.append(proposal)
        return proposals

    def mechanism_contrast(self, config_space, current, history, reserved, *, state=None):
        """Build on a measured alternative without prescribing its next edit."""
        mechanism_keys = ("split_policy", "move_mix", "acceptance_mode")
        signature = tuple(current[key] for key in mechanism_keys)
        alternatives = [
            row for row in history
            if isinstance(row.get("config"), dict)
            and tuple(row["config"].get(key) for key in mechanism_keys) != signature
            and math.isfinite(float((row.get("state_after") or {}).get("best_cost", math.inf)))
        ]
        source = min(
            alternatives,
            key=lambda row: float(row["state_after"]["best_cost"]),
            default=None,
        )
        reference = deepcopy(source["config"] if source else current)
        proposal = self._response_proposal(
            config_space, reference, history, [current, *reserved],
            role="mechanism_contrast", state=state,
            reference_trial=source,
        )
        proposal["reference_config"] = reference
        proposal["source_evidence_ref"] = CVRPSARulerMemory.row_ref(source) if source else None
        return proposal

    def choose_transfer_rule(self, *, state, history, candidates):
        """Let the planner choose which retrieved hypothesis to assess."""
        if not candidates:
            return None, {
                "prompt": None,
                "raw_completion": None,
                "error": None,
                "selected_rule_id": None,
                "reason": "no supported cross-case rule",
            }
        """Allocate one complementary experiment from current target evidence."""
        payload = {
            "state": self.public_state(state),
            "recent_trials": self.recent(history),
            "candidate_rules": [self.public_card(card) for card in candidates],
        }
        self.assert_reference_free(payload)
        prompt = _prompts.selection_prompt(json.dumps(payload, sort_keys=True, default=str))
        raw, error = None, None
        try:
            raw = call_llm_json(
                prompt,
                system_prompt=CVRP_SA_SYSTEM_PROMPT,
                runtime=self.llm_config,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        response = raw
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            response = raw[0]
        requested = response.get("rule_id") if isinstance(response, dict) else None
        selected = next(
            (card for card in candidates if card.get("rule_id") == requested),
            None,
        )
        if selected is None and requested is not None:
            error = error or "unknown rule_id returned by planner"
        return selected, {
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "error": error,
            "selected_rule_id": selected.get("rule_id") if selected else None,
            "candidate_rule_ids": [card.get("rule_id") for card in candidates],
        }

    def adaptive(
        self,
        *,
        state,
        current_config,
        history,
        cards,
        config_space,
        reserved,
        occupied_roles=(),
    ):
        payload = {
            "state": self.public_state(state),
            "current_config": current_config,
            "recent_trials": self.recent(history),
            "matched_transfer_memory": [
                self.public_card(card) for card in cards
            ][:1],
            # The local sanitizer checks the complete history.  The model only
            # needs the recent exclusion window to avoid an ever-growing prompt.
            "tested_configurations": [
                row.get("config") for row in (history or [])[-12:]
            ],
            "reserved_configurations": list(reserved),
            "bounds": config_space.description(),
        }
        self.assert_reference_free(payload)
        role, role_call = self._choose_adaptive_role(
            payload,
            occupied_roles=occupied_roles,
        )
        edit_limit = self.ADAPTIVE_EDIT_LIMITS[role]
        payload["allocated_role"] = role
        payload["max_edited_parameters"] = edit_limit
        prompt = _prompts.configuration_prompt(role, edit_limit, json.dumps(payload, sort_keys=True, default=str))
        raw, error = None, None
        try:
            raw = call_llm_json(prompt, system_prompt=CVRP_SA_SYSTEM_PROMPT, runtime=self.llm_config)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        proposals = self._sanitize(
            {"proposals": self.items(raw)[:1]},
            current_config,
            history,
            config_space,
            reserved,
            forced_roles=(role,),
        )
        repair_call = None
        if not proposals:
            repaired, repair_call = self._repair_allocated_draft(
                role=role,
                rejected_draft=(self.items(raw)[:1] or [None])[0],
                payload=payload,
                current_config=current_config,
                history=history,
                config_space=config_space,
                reserved=reserved,
            )
            proposals = repaired
        fallback_used = False
        if not proposals:
            fallback_used = True
            proposals = [self._allocated_role_fallback(
                role=role,
                config_space=config_space,
                current=current_config,
                history=history,
                reserved=reserved,
            )]
        lane_names = ("response_guided_exploitation",)
        for index, proposal in enumerate(proposals):
            proposal.update({"purpose": proposal["role"], "ruler_lane": f"cvrp_sa_{lane_names[index]}"})
        return proposals[:1], {
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "error": error,
            "repair_call": repair_call,
            "repair_used": repair_call is not None,
            "fallback_used": fallback_used,
            "allocated_role": role,
            "role_call": role_call,
        }

    def _repair_allocated_draft(
        self, *, role, rejected_draft, payload, current_config, history,
        config_space, reserved,
    ):
        """Let the model correct a draft using its actual validation errors."""
        draft_config, issues = self._draft_config(rejected_draft, current_config)
        changed = []
        if not issues:
            _config, _notes, changed, issues = self._validate_config(
                draft_config, current_config, history, config_space, reserved,
                role=role,
            )
        repair_payload = {
            "allocated_role": role,
            "rejected_draft": rejected_draft,
            "current_config": current_config,
            "editable_controls": [
                name for name in CVRP_SA_RULER_KEYS
                if role != "guided_improvement"
                or name not in {"move_mix", "acceptance_mode"}
            ],
            # Express exclusions around the same reference as the requested edit.
            "tested_edits": [
                {name: config[name] for name in self.changed_parameters(current_config, config)}
                for config in payload["tested_configurations"]
            ],
            "reserved_edits": [
                {name: config[name] for name in self.changed_parameters(current_config, config)}
                for config in reserved
            ],
            "bounds": payload["bounds"],
            "max_edited_parameters": self.ADAPTIVE_EDIT_LIMITS[role],
            "validation_errors": issues,
            "changed_parameters": changed,
        }
        self.assert_reference_free(repair_payload)
        prompt = _prompts.repair_prompt(role, self.ADAPTIVE_EDIT_LIMITS[role], json.dumps(repair_payload, sort_keys=True, default=str))
        raw, error = None, None
        try:
            raw = call_llm_json(
                prompt,
                system_prompt=CVRP_SA_SYSTEM_PROMPT,
                runtime=self.llm_config,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        proposals = self._sanitize(
            {"proposals": self.items(raw)[:1]},
            current_config,
            history,
            config_space,
            reserved,
            forced_roles=(role,),
        )
        return proposals[:1], {
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "error": error,
            "allocated_role": role,
            "accepted": bool(proposals),
            "validation_errors": issues,
        }

    def _allocated_role_fallback(
        self, *, role, config_space, current, history, reserved,
    ):
        """Replace an unusable draft with a distinct bounded perturbation."""
        proposal = self.perturb_config(config_space, current, history, reserved, role=role)
        edited = self.changed_parameters(current, proposal["config"])
        proposal.update({
            "role": role, "allocated_role": role, "role_reallocation": None,
            "edited_parameters": edited, "reverted_parameters": [],
        })
        return proposal

    def _choose_adaptive_role(self, payload, *, occupied_roles=()):
        """Choose an experiment purpose that complements the other lanes."""
        role_payload = {
            "state": payload["state"],
            "recent_trials": payload["recent_trials"],
            "matched_transfer_memory_available": bool(
                payload["matched_transfer_memory"]
            ),
            "allowed_roles": list(CANONICAL_RULER_ROLES),
            "other_lane_roles": list(occupied_roles),
            "reserved_configurations": payload.get("reserved_configurations", []),
        }
        prompt = _prompts.role_prompt(json.dumps(role_payload, sort_keys=True, default=str))
        raw, error = None, None
        try:
            raw = call_llm_json(
                prompt,
                system_prompt=CVRP_SA_SYSTEM_PROMPT,
                runtime=self.llm_config,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        response = raw[0] if isinstance(raw, list) and raw else raw
        requested = response.get("role") if isinstance(response, dict) else None
        role = (
            requested
            if requested in CANONICAL_RULER_ROLES
            else "guided_improvement"
        )
        availability_repair = None
        if role == "memory_validation" and not role_payload[
            "matched_transfer_memory_available"
        ]:
            availability_repair = {
                "requested_role": role,
                "assigned_role": "guided_improvement",
                "reason": "no matched transfer memory is available",
            }
            role = "guided_improvement"
        return role, {
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "error": error,
            "requested_role": requested,
            "selected_role": role,
            "availability_repair": availability_repair,
            "role_budget_repair": None,
        }

    def response_guided(
        self, config_space, current, history, reserved, *, state=None,
    ):
        """Ask for a local improvement from measured target responses."""
        return self._response_proposal(
            config_space, current, history, reserved, role="guided_improvement", state=state,
        )

    def _response_proposal(self, config_space, current, history, reserved, *, role, state=None, reference_trial=None):
        """Share proposal preparation and repair across complementary roles."""
        payload = {
            "state": self.public_state(state or {}),
            "current_config": current,
            "recent_trials": self.recent(history),
            "tested_configurations": [
                row["config"] for row in history if row.get("config")
            ],
            "reserved_configurations": list(reserved),
            "bounds": config_space.description(),
        }
        if reference_trial is not None:
            payload["selected_reference"] = {
                "evidence_ref": CVRPSARulerMemory.row_ref(reference_trial),
                "measured_cost": reference_trial["state_after"]["best_cost"],
                "purpose": "test an edit of the best measured alternative mechanism",
            }
        self.assert_reference_free(payload)
        prompt = _prompts.configuration_prompt(
            role, self.ADAPTIVE_EDIT_LIMITS[role],
            json.dumps(payload, sort_keys=True, default=str),
        )
        raw, error = None, None
        try:
            raw = call_llm_json(
                prompt, system_prompt=CVRP_SA_SYSTEM_PROMPT, runtime=self.llm_config,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        proposals = self._sanitize(
            raw, current, history, config_space, reserved, forced_roles=(role,),
        )
        repair_call = None
        if not proposals:
            proposals, repair_call = self._repair_allocated_draft(
                role=role, rejected_draft=(self.items(raw)[:1] or [None])[0],
                payload=payload, current_config=current, history=history,
                config_space=config_space, reserved=reserved,
            )
        fallback_used = not proposals
        proposal = proposals[0] if proposals else self._allocated_role_fallback(
            role=role, config_space=config_space, current=current,
            history=history, reserved=reserved,
        )
        proposal.update({
            "role": role, "purpose": role, "ruler_lane": f"cvrp_sa_{role}",
            "proposal_origin": "seeded_random_perturbation" if fallback_used else "target_response_llm",
            "planning_audit": {
                "prompt": prompt, "raw_completion": deepcopy(raw), "error": error,
                "repair_call": repair_call, "fallback_used": fallback_used,
            },
        })
        return proposal

    def memory_guided(self, config_space, current, history, reserved, *, card):
        """Reinstantiate a relative rule around the current target configuration."""
        edit = card.get("edit") or {}
        blocked = {
            self.fp(item)
            for item in [current, *reserved, *[row.get("config") for row in history]]
            if item
        }
        config, notes, strength = None, [], None
        retained, reverted = [], []
        for candidate_strength in (1.0, .75, 1.25, .5, 1.5):
            candidate = deepcopy(current)
            for key, multiplier in (edit.get("multipliers") or {}).items():
                candidate[key] = float(candidate[key]) * (
                    max(1e-12, float(multiplier)) ** candidate_strength
                )
            for key, offset in (edit.get("offsets") or {}).items():
                candidate[key] = float(candidate[key]) + (
                    float(offset) * candidate_strength
                )
            for key, value in (edit.get("categorical") or {}).items():
                candidate[key] = value
            candidate, candidate_notes = config_space.clip_or_repair(
                candidate, base=current
            )
            candidate, candidate_retained, candidate_reverted = (
                self.sparse_memory_edit(config_space, current, candidate)
            )
            if self.fp(candidate) not in blocked:
                config, notes, strength = (
                    candidate,
                    candidate_notes,
                    candidate_strength,
                )
                retained, reverted = candidate_retained, candidate_reverted
                break
        if config is None:
            return None
        return {
            "config": config,
            "purpose": "memory_validation",
            "ruler_lane": "cvrp_sa_memory_guided_reinstantiation",
            "role": "memory_validation",
            "reason": "instantiate a supported relative edit from the current target state",
            "rule_edit_strength": strength,
            "repair_notes": notes,
            "edited_parameters": retained,
            "reverted_parameters": reverted,
        }

    def summarize(self, *, state, history, cards):
        """Attach concise interpretations to measured rule evidence."""
        payload = {"final_state": self.public_state(state), "trials": self.recent(history, 12), "evidence_cards": [self.public_card(card) for card in cards[:5]]}
        self.assert_reference_free(payload)
        prompt = _prompts.memory_prompt(json.dumps(payload, sort_keys=True, default=str))
        try:
            raw = call_llm_json(prompt, system_prompt=CVRP_SA_SYSTEM_PROMPT, runtime=self.llm_config)
            hypotheses = self.hypotheses(raw)
            return [item for item in hypotheses if isinstance(item, dict)][:2], {"prompt": prompt, "raw_completion": deepcopy(raw), "error": None}
        except Exception as exc:
            return [], {"prompt": prompt, "error": f"{type(exc).__name__}: {exc}"}

    def perturb_config(self, config_space, current, history, reserved, *, role=None):
        """Replace a repeated draft with a seeded random single-control change."""
        blocked = {
            self.fp(c) for c in [current, *reserved, *[r.get("config") for r in history]]
            if c
        }
        params = [
            param for param in config_space.params
            if role != "guided_improvement"
            or param.name not in {"move_mix", "acceptance_mode"}
        ]
        for _ in range(128):
            config = deepcopy(current)
            param = params[int(self.rng.randint(len(params)))]
            if isinstance(param, FloatParam):
                low, high, value = param.low, param.high, float(config[param.name])
                if param.log:
                    low, high, value = np.log(low), np.log(high), np.log(value)
                value = np.clip(value + self.rng.normal(0.0, .1 * (high - low)), low, high)
                config[param.name] = float(np.exp(value) if param.log else value)
            else:
                choices = [choice for choice in param.choices if choice != config[param.name]]
                if not choices:
                    continue
                config[param.name] = choices[int(self.rng.randint(len(choices)))]
            config, notes = config_space.clip_or_repair(config, base=current)
            if self.fp(config) not in blocked:
                return {
                    "config": config, "reason": "random perturbation of a repeated candidate",
                    "proposal_origin": "seeded_random_perturbation", "repair_notes": notes,
                }
        raise RuntimeError("CVRP-SA could not generate a distinct random perturbation")

    @staticmethod
    def _draft_config(item, current):
        """Expand explicit current-based edits without guessing their reference."""
        if not isinstance(item, dict):
            return None, []
        if "base" in item and item["base"] != "current_config":
            return None, [{"kind": "sparse_edit_requires_current_config_base"}]
        if "changes" not in item:
            return item.get("config"), []
        if item.get("base") != "current_config":
            return None, [{"kind": "sparse_edit_requires_current_config_base"}]
        unknown_fields = set(item) - {"base", "changes", "reason", "role"}
        if unknown_fields:
            return None, [{"kind": "unknown_sparse_draft_fields",
                           "fields": sorted(unknown_fields)}]
        changes = item["changes"]
        if not isinstance(changes, dict):
            return None, [{"kind": "sparse_changes_object_required"}]
        unknown_keys = set(changes) - set(CVRP_SA_RULER_KEYS)
        if unknown_keys:
            return None, [{"kind": "unknown_sparse_controls",
                           "unknown_keys": sorted(unknown_keys)}]
        config = deepcopy(current)
        config.update(deepcopy(changes))
        return config, []

    def _validate_config(self, config, current, history, config_space, reserved, *, role):
        """Check completeness, edit scope, and uniqueness before evaluation."""
        keys = set(config) if isinstance(config, dict) else set()
        if not isinstance(config, dict) or keys != set(CVRP_SA_RULER_KEYS):
            return None, [], [], [{
                "kind": "complete_configuration_required",
                "missing_keys": sorted(set(CVRP_SA_RULER_KEYS) - keys),
                "unknown_keys": sorted(keys - set(CVRP_SA_RULER_KEYS)),
            }]
        config, notes = config_space.clip_or_repair(config, base=current)
        changed = self.changed_parameters(current, config)
        issues = []
        forbidden = [
            name for name in ("move_mix", "acceptance_mode")
            if name in changed and role == "guided_improvement"
        ]
        if forbidden:
            issues.append({"kind": "role_forbidden_changes", "parameters": forbidden})
        if len(changed) > self.ADAPTIVE_EDIT_LIMITS[role]:
            issues.append({
                "kind": "edit_limit_exceeded", "changed_parameters": changed,
                "limit": self.ADAPTIVE_EDIT_LIMITS[role],
            })
        fingerprint = self.fp(config)
        for source, configs in (
            ("current", [current]), ("reserved", reserved),
            ("history", [row.get("config") for row in history]),
        ):
            if any(item and self.fp(item) == fingerprint for item in configs):
                issues.append({"kind": "duplicate_configuration", "source": source})
                break
        return config, notes, changed, issues

    def _sanitize(
        self, raw, current, history, config_space, reserved,
        *, forced_roles=(),
    ):
        """Admit only proposals that satisfy their allocated role contract."""
        out = []
        for index, item in enumerate(self.items(raw)[:2]):
            config, draft_issues = self._draft_config(item, current)
            if draft_issues:
                continue
            role = item.get("role") if isinstance(item, dict) else None
            if index < len(forced_roles):
                role = forced_roles[index]
            if role not in CANONICAL_RULER_ROLES:
                continue
            config, notes, edited_parameters, issues = self._validate_config(
                config, current, history, config_space,
                [*reserved, *[item["config"] for item in out]], role=role,
            )
            if issues:
                continue
            proposal = {
                "role": role,
                "config": config,
                "reason": str(item.get("reason") or "LLM route-motion hypothesis"),
                "repair_notes": notes,
                "edited_parameters": edited_parameters,
            }
            out.append(proposal)
        return out

    @staticmethod
    def public_state(state):
        """Keep the model input focused on observable solver state."""
        allowed = (
            "dimension", "customer_count", "capacity", "declared_vehicles",
            "decision", "iterations", "best_cost", "current_cost",
            "best_route_count", "current_route_count", "mean_capacity_fill",
            "accepted_rate", "improving_rate", "uphill_acceptance_fraction",
            "stagnation_fraction", "temperature_ratio",
            "mean_uphill_delta", "mean_improving_delta",
            "initial_temperature_to_uphill_delta", "improving_share_accepted",
            "uphill_share_accepted", "current_best_gap_ratio",
            "candidate_guided_improving_rate", "productive_move_family",
            "intensifier_gain_ratio", "intensifier_iterations",
            "intensifier_cost_gain",
            "productive_move_gain_ratio_per_attempt", "reverse_gain_ratio_per_attempt",
            "relocate_gain_ratio_per_attempt", "swap_gain_ratio_per_attempt",
            "reverse_improving_rate", "relocate_improving_rate", "swap_improving_rate",
        )
        output = {key: state.get(key) for key in allowed if key in state}
        customers = int(state.get("customer_count") or 0)
        vehicles = int(state.get("declared_vehicles") or 0)
        if customers > 0 and vehicles > 0:
            output["customers_per_vehicle"] = round(customers / vehicles, 3)
        return output

    @staticmethod
    def recent(history, limit=8):
        """Provide a compact measured history for the next decision."""
        output = []
        for row in (history or [])[-limit:]:
            metrics = row.get("phase_metrics") or {}
            output.append({
                "evidence_ref": CVRPSARulerMemory.row_ref(row),
                "decision": row.get("decision"),
                "parent_config": deepcopy(row.get("parent_config")),
                "config": row.get("config"),
                "role": CVRPSARulerMemory.proposal_role(row.get("proposal") or {}),
                "selected": row.get("selected"),
                "paired_response": metrics.get(
                    "paired_best_objective_delta_ratio", 0.0,
                ),
                "post_intensifier_response": metrics.get(
                    "paired_best_objective_delta_ratio"
                ),
                "pre_intensifier_response": metrics.get(
                    "paired_pre_intensifier_best_cost_delta_ratio"
                ),
                "response_source": "post_intensifier_objective",
                "parent_gain": metrics.get("best_cost_delta_ratio"),
                "accepted_rate": metrics.get("accepted_rate"),
                "improving_rate": metrics.get("improving_rate"),
                "route_count": metrics.get("best_route_count"),
                "capacity_fill": metrics.get("mean_capacity_fill"),
                "candidate_guided_improving_rate": metrics.get(
                    "candidate_guided_improving_rate"
                ),
                "productive_move_family": metrics.get("productive_move_family"),
                "move_gain_ratio_per_attempt": {
                    move: metrics.get(f"{move}_gain_ratio_per_attempt")
                    for move in ("reverse", "relocate", "swap")
                },
                "move_improving_rate": {
                    move: metrics.get(f"{move}_improving_rate")
                    for move in ("reverse", "relocate", "swap")
                },
            })
        return output

    @staticmethod
    def public_card(card):
        """Expose a rule's edit and evidence without its full audit trail."""
        output = {
            key: deepcopy(card.get(key))
            for key in (
                "rule_id", "rule_key", "edit", "applicability", "score",
                "status", "origin_roles", "hypotheses",
            )
        }
        output["support_context_count"] = len(
            set(card.get("source_contexts") or [])
        )
        output["tested_context_count"] = len(
            set(card.get("tested_contexts") or [])
        )
        supports = list(card.get("supports") or [])
        contradictions = list(card.get("contradictions") or [])
        output["supporting_evidence_refs"] = [item["ref"] for item in supports[-6:]]
        output["paired_evidence"] = {
            "support_count": len(supports),
            "best_support": max((item.get("response", 0.0) for item in supports), default=0.0),
            "contradiction_count": len(contradictions),
            "worst_contradiction": min((item.get("response", 0.0) for item in contradictions), default=0.0),
        }
        return output

    @staticmethod
    def items(raw):
        """Accept the supported proposal response containers."""
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict) and (
            isinstance(raw.get("config"), dict) or "changes" in raw
        ):
            return [raw]
        if isinstance(raw, dict) and isinstance(raw.get("proposals"), list):
            return raw["proposals"]
        return []

    @staticmethod
    def hypotheses(raw):
        """Accept the supported rule-summary response containers."""
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict) and isinstance(raw.get("hypotheses"), list):
            return raw["hypotheses"]
        return []

    @staticmethod
    def _proposal(config_space, raw, reason):
        """Keep starting proposals consistent with the configuration domain."""
        config, notes = config_space.clip_or_repair(raw)
        return {"config": config, "purpose": reason, "ruler_lane": reason, "reason": reason, "repair_notes": notes}

    @staticmethod
    def fp(config):
        """Identify equivalent configurations for duplicate checks."""
        return json.dumps(config, sort_keys=True, default=str)

    @classmethod
    def assert_reference_free(cls, payload):
        """Keep reporting-only fields separate from planning inputs."""
        def walk(value, path="root"):
            """Check nested payloads as well as top-level fields."""
            if isinstance(value, dict):
                for key, child in value.items():
                    if str(key).lower() in REPORT_ONLY_FIELDS:
                        raise ValueError(f"Report-only field in planner input at {path}.{key}")
                    walk(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")
        walk(payload)


__all__ = ["CVRP_SA_RULER_KEYS", "CVRP_SA_RULER_METHOD", "CVRP_SA_SYSTEM_PROMPT",
           "CVRPSARulerPlanner", "cvrp_sa_model_config"]
