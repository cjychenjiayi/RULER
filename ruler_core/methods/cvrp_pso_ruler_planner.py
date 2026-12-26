"""CVRP-PSO rule assessment, candidate generation, and measured rule induction."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from numbers import Real
import numpy as np

from ..client import call_llm_json, call_llm_json_batch
from ..config_space import CategoricalParam, FloatParam
from ..ruler_runtime import ruler_runtime
from .ruler_role_taxonomy import CANONICAL_RULER_ROLES, validate_role
from .cvrp_pso_ruler_memory import CVRPPSORulerMemory
from .prompts import cvrp_pso as _prompts
from .prompts.cvrp_pso import (
    CVRP_PSO_RULER_SYSTEM_PROMPT, CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT,
    CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT,
)


def cvrp_pso_ruler_model_config(model=None):
    return ruler_runtime("cvrp_pso", model)


CVRP_PSO_RULER_LLM = cvrp_pso_ruler_model_config()


class CVRPPSORulerPolicy:
    """Choose which hypotheses and roles deserve the two available trials."""

    def __init__(self, llm_config):
        self.llm_config = llm_config

    def plan(self, *, state, candidate_rules, recent_outcomes, budget_state=None,
             current_config=None, config_space=None):
        prompt = self.render_fused_prompt(
            state=state, candidate_rules=candidate_rules, recent_outcomes=recent_outcomes,
            budget_state=budget_state,
            current_config=current_config,
            config_space=config_space,
        )
        raw, error = self._call(
            prompt, CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT,
            allowed_rule_ids=[str(card["rule_id"]) for card in candidate_rules],
        )
        ids, selection_repairs = self._sanitize_selection(raw, candidate_rules)
        lanes, allocation_repairs = self._sanitize_lanes(raw, ids)
        obj = self._object(raw)
        obj = obj if isinstance(obj, dict) else {}
        plan = {
            "selected_rule_ids": ids, "lanes": lanes,
            "selection_reason": str(obj.get("selection_reason") or "joint evidence decision"),
            "allocation_reason": str(obj.get("allocation_reason") or "complementary experiments"),
        }
        return plan, {
            "system_prompt": _prompts.NO_THINK_PREFIX + CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT,
            "prompt": prompt, "raw_completion": deepcopy(raw), "error": error,
            "selected_rule_ids": ids, "lanes": deepcopy(lanes),
            "selection_repairs": selection_repairs, "allocation_repairs": allocation_repairs,
            "internal_llm_calls": 1,
        }

    @staticmethod
    def plan_single_stage(*, candidate_rules, recent_outcomes):
        """Support the ablation that directly reuses the source-ranked hypothesis."""
        ids = [str(candidate_rules[0]["rule_id"])] if candidate_rules else []
        positive = any(float(row.get("paired_response") or 0) > 0
                       for row in (recent_outcomes or {}).get("recent_rows") or [])
        first = "memory_validation" if ids else "guided_improvement"
        second = "guided_improvement" if ids or positive else "mechanism_contrast"
        lanes = [{"lane_id": i + 1, "role": role,
                  "rule_id": ids[0] if i == 0 and ids else None,
                  "intent": "test source hypothesis" if i == 0 and ids else "complementary target experiment"}
                 for i, role in enumerate((first, second))]
        return {"selected_rule_ids": ids, "lanes": lanes}, {
            "mode": "retrieval_ranked_single_stage", "internal_llm_calls": 0,
        }

    def _call(self, prompt, system_prompt, *, allowed_rule_ids=()):
        # Describe the existing decision contract rather than repairing invented roles or IDs.
        roles = [role for role in CANONICAL_RULER_ROLES
                 if role != "coverage_exploration" and (role != "memory_validation" or allowed_rule_ids)]
        lane_schema = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "role": {"type": "string", "enum": roles},
                "rule_id": {"enum": [None, *allowed_rule_ids]},
                "intent": {"type": "string"},
            },
            "required": ["role", "rule_id", "intent"],
        }
        if allowed_rule_ids:
            independent = deepcopy(lane_schema)
            independent["properties"]["role"]["enum"] = [role for role in roles if role != "memory_validation"]
            memory = deepcopy(lane_schema)
            memory["properties"]["role"]["enum"] = ["memory_validation"]
            memory["properties"]["rule_id"]["enum"] = list(allowed_rule_ids)
            lane_schema = {"anyOf": [independent, memory]}
        coverage = {"type": "object", "additionalProperties": False,
            "properties": {"role": {"enum": ["coverage_exploration"]},
                           "rule_id": {"type": "null"}, "intent": {"type": "string"}},
            "required": ["role", "rule_id", "intent"]}
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {"lanes": {"type": "array", "minItems": 2,
                                      "maxItems": 2, "prefixItems": [lane_schema, coverage]}},
            "required": ["lanes"],
        }
        try:
            return call_llm_json(
                prompt, system_prompt=_prompts.NO_THINK_PREFIX + system_prompt,
                runtime=self.llm_config, response_schema=schema,
            ), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _sanitize_selection(raw, candidate_rules):
        """Keep the chosen hypotheses tied to retrieved evidence."""
        raw = CVRPPSORulerPolicy._object(raw)
        valid_ids = {str(card["rule_id"]) for card in candidate_rules}
        supplied = raw.get("selected_rule_ids") if isinstance(raw, dict) else []
        if isinstance(raw, dict) and "selected_rule_ids" not in raw:
            supplied = [lane.get("rule_id") for lane in raw.get("lanes") or []
                        if isinstance(lane, dict) and lane.get("role") != "coverage_exploration"]
        selected, repairs = [], []
        for value in supplied if isinstance(supplied, list) else []:
            if value is None:
                continue
            rule_id = str(value)
            if rule_id in valid_ids and rule_id not in selected:
                selected.append(rule_id)
            elif rule_id not in valid_ids:
                repairs.append(f"unknown_rule_removed:{rule_id}")
        return selected[:2], repairs

    @staticmethod
    def _sanitize_lanes(raw, selected_ids):
        """Accept only the four roles and their selected rule references."""
        raw = CVRPPSORulerPolicy._object(raw)
        supplied = raw.get("lanes") if isinstance(raw, dict) else []
        lanes, repairs = [], []
        for index, item in enumerate(supplied if isinstance(supplied, list) else []):
            if len(lanes) == 2 or not isinstance(item, dict):
                continue
            if set(item) - {"role", "rule_id", "intent", "lane_id"}:
                repairs.append(f"lane_{index}_invalid_fields")
                continue
            role = item.get("role")
            if role not in CANONICAL_RULER_ROLES:
                repairs.append(f"lane_{index}_invalid_role")
                continue
            rule_id = str(item.get("rule_id") or "") or None
            if role == "memory_validation":
                if not selected_ids:
                    repairs.append(f"lane_{index}_memory_validation_unavailable")
                    continue
                if rule_id not in selected_ids:
                    rule_id = selected_ids[0]
                    repairs.append(f"lane_{index}_rule_id_bound_to_selection")
            elif rule_id is not None and (role == "coverage_exploration" or rule_id not in selected_ids):
                rule_id = None
                repairs.append(f"lane_{index}_unused_rule_removed")
            if any((lane["role"], lane["rule_id"]) == (role, rule_id) for lane in lanes):
                repairs.append(f"lane_{index}_duplicate_removed")
                continue
            lanes.append({
                "role": role, "rule_id": rule_id,
                "intent": str(item.get("intent") or "adaptive configuration experiment"),
            })

        if len(lanes) < 2 and selected_ids and not any(
            lane["role"] == "memory_validation" for lane in lanes
        ):
            lanes.insert(0, {
                "role": "memory_validation", "rule_id": selected_ids[0],
                "intent": "test the selected transfer hypothesis on the target",
            })
            repairs.append("selected_rule_test_restored")

        for role in ("guided_improvement", "mechanism_contrast", "coverage_exploration"):
            if len(lanes) == 2:
                break
            if any(lane["role"] == role for lane in lanes):
                continue
            lanes.append({
                "role": role, "rule_id": None,
                "intent": "complete a missing complementary experiment lane",
            })
            repairs.append(f"lane_{len(lanes) - 1}_filled_after_invalid_output")
        for index, lane in enumerate(lanes):
            lane["lane_id"] = index + 1
        return lanes, repairs

    @staticmethod
    def _object(raw):
        # The JSON client unwraps single-key arrays; retain their lane semantics.
        if isinstance(raw, list) and raw and all(
            isinstance(item, dict) and "role" in item for item in raw
        ):
            return {"lanes": raw}
        if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
            return raw[0]
        return raw

    @staticmethod
    def render_fused_prompt(*, state, candidate_rules, recent_outcomes, budget_state=None,
                            current_config=None, config_space=None):
        payload = {
            "current_state": state, "candidate_rule_cards": {
                str(card["rule_id"]): {
                    key: value for key, value in CVRPPSORulerPlanner._prompt_rule(card).items()
                    if key != "rule_id"
                } for card in candidate_rules
            },
            "budget_state": {
                key: budget_state[key] for key in (
                    "phase_evaluations", "planned_intensifier_iterations",
                    "planned_commit_intensifier_iterations", "selected_commit_evaluations",
                ) if key in (budget_state or {})
            },
            "recent_paired_outcomes": CVRPPSORulerPlanner._prompt_outcomes(recent_outcomes),
            "maximum_selected_rules": 1, "solver_experiment_lanes": 2,
            "allowed_roles": [
                role for role in CANONICAL_RULER_ROLES
                if role != "memory_validation" or candidate_rules
            ],
        }
        if current_config is not None:
            payload["current_config"] = dict(current_config)
            for card in payload["candidate_rule_cards"].values():
                edits = card.get("edits") or []
                card["reference_satisfies_edits"] = bool(edits) and all(
                    edit.get("parameter") in current_config and (
                        current_config[edit["parameter"]] == edit.get("value")
                        if edit.get("direction") == "set" else
                        edit.get("target_low", float("inf"))
                        <= current_config[edit["parameter"]]
                        <= edit.get("target_high", float("-inf"))
                    ) for edit in edits
                )
        if config_space is not None:
            # Experiment directions need the same feasible domain as configuration generation.
            payload["parameter_bounds"] = {
                param.name: [param.low, param.high]
                if isinstance(param, FloatParam) else list(param.choices)
                for param in config_space.params
            }
        prompt = _prompts.joint_planning_prompt(json.dumps(payload, separators=(",", ":"), sort_keys=True))
        return prompt

class CVRPPSORulerPlanner:
    """Turn the two planned hypotheses into distinct PSO configurations."""

    def __init__(self, seed=0, llm_config=None, secondary_llm_config=None, max_draft_stages=2):
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.llm_config = llm_config or CVRP_PSO_RULER_LLM
        self.secondary_llm_config = secondary_llm_config
        self.max_draft_stages = max(1, min(2, int(max_draft_stages)))

    def propose(
        self, *, count, state, current_config, config_space, rules, recent_outcomes,
        reserved_configs=(), experiment_plan=None,
        budget_state=None,
    ):
        """Repair rejected drafts in their own roles, then resolve remaining duplicates."""
        lanes = list((experiment_plan or {}).get("lanes") or [])
        if int(count) != 2 or len(lanes) != 2:
            raise ValueError("PSO planning requires two allocated experiments")
        by_id = {str(rule["rule_id"]): rule for rule in rules}
        accepted, calls = [None, None], []
        def exclusions_for(lane):
            # A mechanism may be retested at a new parent; siblings must still differ.
            history = [] if lane["role"] == "mechanism_contrast" else reserved_configs
            return [*history, *(item["config"] for item in accepted if item)]

        pending = [(index, lane, []) for index, lane in enumerate(lanes)]
        stages = 0
        for attempt in range(self.max_draft_stages):
            if not pending:
                break
            prompts = [self.render_lane_prompt(
                lane=lane, state=state, current_config=current_config, config_space=config_space,
                selected_rule=by_id.get(str(lane.get("rule_id") or "")),
                recent_outcomes=recent_outcomes, forbidden_configs=exclusions_for(lane),
                rejection_feedback=feedback,
                budget_state=budget_state,
            ) for _, lane, feedback in pending]
            schemas = [self._candidate_schema(
                config_space, current_config, lane, feedback, recent_outcomes,
                forbidden_configs=exclusions_for(lane),
                selected_rule=by_id.get(str(lane.get("rule_id") or "")),
            ) for _, lane, feedback in pending]
            results = self._call_batch(prompts, [index for index, _, _ in pending],
                                       CVRP_PSO_RULER_SYSTEM_PROMPT, schemas=schemas)
            retry = []
            stages += 1
            for (index, lane, prior_feedback), prompt, (raw, error) in zip(pending, prompts, results):
                item = self._extract_one(raw)
                if isinstance(item, dict) and isinstance(item.get("changes"), dict):
                    # Complete the model's edits from the explicitly supplied reference.
                    base = prior_feedback[0].get("rejected_config", current_config) if prior_feedback else current_config
                    if lane["role"] == "coverage_exploration" and self._untested_boundaries(
                        config_space, current_config, exclusions_for(lane)
                    ):
                        base = current_config
                    if isinstance(base, dict):
                        item = self._apply_changes(item, base, config_space)
                proposal, feedback = self._sanitize_candidate(
                    item, lane=lane, current_config=current_config,
                    config_space=config_space, rules_by_id=by_id,
                    forbidden_configs=exclusions_for(lane),
                )
                calls.append({"lane_id": lane.get("lane_id"), "attempt": attempt + 1,
                              "prompt": prompt, "raw_completion": deepcopy(raw),
                              "accepted": proposal is not None, "rejections": feedback, "error": error})
                accepted[index] = proposal
                if proposal is None:
                    retry.append((index, lane, feedback))
            pending = retry
        repairs = 0
        for index, lane in enumerate(lanes):
            if accepted[index] is None:
                accepted[index] = self.perturb_config(
                    lane=lane, state=state, current_config=current_config,
                    config_space=config_space, rule=by_id.get(str(lane.get("rule_id") or "")),
                    forbidden_configs=exclusions_for(lane),
                )
                repairs += 1
        return accepted, {
            "system_prompt": CVRP_PSO_RULER_SYSTEM_PROMPT,
            "experiment_plan": deepcopy(experiment_plan), "draft_calls": calls,
            "internal_llm_calls": len(calls), "sequential_llm_stages": stages,
            "solver_proposal_count": 2, "accepted_llm_proposal_count": 2 - repairs,
            "random_repair_proposal_count": repairs, "random_fallback_used": repairs > 0,
        }

    def _call(self, prompt, system_prompt):
        return self._call_with_runtime(prompt, system_prompt, self.llm_config)

    @staticmethod
    def _call_with_runtime(prompt, system_prompt, runtime, response_schema=None):
        """Keep model-call failure handling consistent across inference lanes."""
        try:
            return call_llm_json(
                prompt,
                system_prompt=(str(system_prompt) if str(system_prompt).startswith(_prompts.NO_THINK_PREFIX)
                               else _prompts.NO_THINK_PREFIX + str(system_prompt or "")),
                runtime=runtime,
                response_schema=response_schema,
            ), None
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def _call_batch(self, prompts, lane_indexes, system_prompt, *, schemas=None):
        """Draft sibling experiments concurrently using their assigned endpoints."""
        if not prompts:
            return []
        system_prompt = _prompts.NO_THINK_PREFIX + str(system_prompt or "")
        if self.secondary_llm_config is None and schemas is None:
            return call_llm_json_batch(
                prompts,
                system_prompt=system_prompt,
                runtime=self.llm_config,
            )
        runtimes = [
            self.secondary_llm_config
            if self.secondary_llm_config is not None and int(index) == 1
            else self.llm_config
            for index in lane_indexes
        ]
        if len(prompts) == 1:
            return [self._call_with_runtime(prompts[0], system_prompt, runtimes[0],
                                           schemas[0] if schemas else None)]
        with ThreadPoolExecutor(max_workers=len(prompts)) as executor:
            futures = [
                executor.submit(
                    self._call_with_runtime, prompt, system_prompt, runtime, schema
                )
                for prompt, runtime, schema in zip(prompts, runtimes, schemas or [None] * len(prompts))
            ]
            return [future.result() for future in futures]

    @staticmethod
    def _candidate_schema(config_space, current_config, lane, feedback, recent_outcomes,
                          forbidden_configs=(), selected_rule=None):
        """Make the decoder honor the same reference and domain as the prompt."""
        if lane["role"] == "coverage_exploration":
            frontier = CVRPPSORulerPlanner._untested_boundaries(
                config_space, current_config, forbidden_configs)
            if frontier:
                count = min(3, len(frontier))
                return {"type": "object", "additionalProperties": False, "required": ["changes"],
                    "properties": {"changes": {"type": "object", "additionalProperties": False,
                        "minProperties": count, "maxProperties": count,
                        "properties": {name: {"enum": values} for name, values in frontier.items()}}}}
        repairing = bool(feedback) and feedback[0].get("reason") in {
            "configuration_equals_current", "duplicate_historical_configuration",
        }
        cold = not (recent_outcomes or {}).get("recent_rows")
        full = not repairing and (cold or lane["role"] == "coverage_exploration")
        base = feedback[0]["rejected_config"] if repairing else current_config
        properties = {}
        for param in config_space.params:
            if isinstance(param, FloatParam):
                if full:
                    properties[param.name] = {"type": "number", "minimum": param.low, "maximum": param.high}
                    continue
                step = 10.0 ** -param.digits
                value = float(base[param.name])
                intervals = []
                if value - step >= param.low:
                    intervals.append({"type": "number", "minimum": param.low,
                                      "maximum": round(value - step, param.digits)})
                if value + step <= param.high:
                    intervals.append({"type": "number", "minimum": round(value + step, param.digits),
                                      "maximum": param.high})
                if intervals:
                    properties[param.name] = {"anyOf": intervals}
            else:
                choices = [value for value in param.choices if full or value != base[param.name]]
                if choices:
                    properties[param.name] = {"enum": choices}
        values = {"type": "object", "additionalProperties": False, "properties": properties}
        if full:
            values["required"] = list(config_space.names)
        else:
            values["minProperties"] = 1
        if selected_rule:
            required = set(values.get("required", []))
            for edit in selected_rule.get("edits") or selected_rule.get("edit_template") or []:
                name = edit["parameter"]
                param = config_space._by_name[name]
                properties[name] = ({"enum": [edit["value"]]} if edit["direction"] == "set" else
                    {"type": "number", "minimum": max(param.low, edit["target_low"]),
                     "maximum": min(param.high, edit["target_high"])})
                # Partial edits inherit satisfied rule values from the same reference as decoding.
                inherited = (base[name] == edit["value"] if edit["direction"] == "set" else
                             edit["target_low"] <= base[name] <= edit["target_high"])
                if full or not inherited:
                    required.add(name)
            values["required"] = [name for name in config_space.names if name in required]
        key = "config" if full else "changes"
        return {"type": "object", "additionalProperties": False,
                "properties": {key: values}, "required": [key]}

    @staticmethod
    def _untested_boundaries(config_space, reference, tested):
        """Spend coverage trials on domain limits not yet represented by a measured point."""
        frontier = {}
        for param in config_space.params:
            values = (param.low, param.high) if isinstance(param, FloatParam) else param.choices
            seen = {config[param.name] for config in [reference, *tested] if param.name in config}
            remaining = [value for value in values if value not in seen]
            if remaining:
                frontier[param.name] = remaining
        return frontier

    @staticmethod
    def render_lane_prompt(
        *, lane, state, current_config, config_space, selected_rule,
        recent_outcomes, forbidden_configs, rejection_feedback,
        budget_state=None,
    ):
        """Present only the assigned hypothesis, local observations, and tested points."""
        role = validate_role(lane["role"])
        payload = {
            "assigned_direction": lane.get("intent") or lane.get("role"),
            "current_config": current_config,
            "current_state": {
                key: state[key] for key in (
                    "best_cost", "stagnation_fraction", "unique_position_ratio", "personal_best_mean_gap_ratio",
                    "mean_velocity_length", "zero_velocity_fraction",
                    "customer_count",
                ) if key in state
            },
            "configuration_space": CVRPPSORulerPlanner._configuration_bounds(config_space),
        }
        if budget_state:
            payload["phase_budget"] = {
                key: budget_state[key] for key in (
                    "phase_evaluations", "planned_intensifier_iterations",
                    "planned_commit_intensifier_iterations",
                    "selected_commit_evaluations",
                ) if key in budget_state
            }
        # Show a few exclusions as edits, keeping the evaluated reference readable.
        exclusions = {}
        for config in reversed(forbidden_configs):
            changes = {name: config[name] for name in config_space.names
                       if name in config and config[name] != current_config.get(name)}
            if changes:
                exclusions.setdefault(CVRPPSORulerPlanner._fingerprint(config), changes)
            if len(exclusions) == 4:
                break
        if exclusions:
            payload["avoid_recent_edits"] = list(exclusions.values())
        # Explain what recent edits achieved without repeating whole configurations.
        trial_rows = (recent_outcomes or {}).get("recent_rows", [])
        payload["cold_start"] = not trial_rows
        # Start independent proposals from the search domain.
        if payload["cold_start"] and not selected_rule and not rejection_feedback:
            payload.pop("current_config")
        best = (recent_outcomes or {}).get("best_local_trial")
        feedback_rows = ([best] if best else [])
        if trial_rows and trial_rows[0] != best:
            feedback_rows.append(trial_rows[0])
        trials = [
            {key: row[key] for key in (
                "changes", "paired_response", "paired_outcome", "paired_population_response", "selected",
                "intensifier_gain_ratio", "selected_commit",
            ) if key in row}
            for row in feedback_rows
            if row.get("changes")
        ]
        if trials:
            payload["recent_trials"] = trials
        if selected_rule and role != "coverage_exploration":
            payload["required_edits"] = [
                {key: edit[key] for key in (
                    "parameter", "direction", "target_low", "target_high", "value",
                ) if key in edit}
                for edit in selected_rule.get("edits") or []
            ]
        lane_contract = _prompts.lane_contract(role)
        exploration = role == "coverage_exploration"
        if exploration:
            frontier = CVRPPSORulerPlanner._untested_boundaries(
                config_space, current_config, forbidden_configs)
            if frontier:
                payload["current_config"] = current_config
                payload["untested_boundaries"] = frontier
                for key in ("recent_trials", "avoid_recent_edits"):
                    payload.pop(key, None)
                return _prompts.coverage_prompt(
                    json.dumps(payload, separators=(',', ':'), sort_keys=True, default=str),
                    min(3, len(frontier)),
                )
            # Show which parts of the search space remain unexplored.
            observed = [current_config, *forbidden_configs]
            payload["observed_value_ranges"] = {
                param.name: (
                    {"min": min(config[param.name] for config in observed),
                     "max": max(config[param.name] for config in observed)}
                    if isinstance(param, FloatParam) else
                    {"tested": list(dict.fromkeys(config[param.name] for config in observed))}
                ) for param in config_space.params
            }
            for key in ("recent_trials", "avoid_recent_edits"):
                payload.pop(key, None)
            if not rejection_feedback:
                payload.pop("current_config", None)
        if rejection_feedback and rejection_feedback[0].get("reason") in {
            "configuration_equals_current", "duplicate_historical_configuration",
        }:
            payload["rejected_config"] = rejection_feedback[0]["rejected_config"]
            payload["tested_configuration_key_order"] = list(config_space.names)
            payload["tested_configurations"] = list({
                CVRPPSORulerPlanner._fingerprint(config): [config[name] for name in config_space.names]
                for config in forbidden_configs
            }.values())
            return _prompts.repair_prompt(
                lane_contract, json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str),
            )
        return _prompts.configuration_prompt(
            lane_contract,
            json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str),
            cold_start=payload["cold_start"],
            exploration=exploration,
            role=role,
        )

    @staticmethod
    def _prompt_outcomes(recent_outcomes):
        """Keep recent numerical feedback readable while full trials remain in the audit."""
        fields = (
            "decision", "role", "selected", "paired_response", "paired_outcome",
            "paired_population_response", "best_cost", "selected_commit",
            "changes", "intensifier_gain_ratio",
        )
        return {
            "recent_rows": [
                {key: row[key] for key in fields if key in row and row[key] is not None
                 and row[key] != {} and row[key] != []}
                for row in (recent_outcomes.get("recent_rows") or [])[:6]
            ],
            "parameter_test_counts": dict(recent_outcomes.get("parameter_test_counts") or {}),
        }

    @staticmethod
    def _prompt_rule(rule):
        """Present each hypothesis once, with its applicability and measured support."""
        if rule is None:
            return None
        fields = (
            "rule_id", "condition", "edits", "status", "confidence", "rationale",
            "source_evidence_count", "activation_evidence_count", "mean_paired_response",
            "target_validation", "context_relation", "context_distance",
            "response_metrics",
        )
        return {key: rule[key] for key in fields if key in rule}

    @staticmethod
    def _apply_changes(item, base, config_space):
        """Separate model annotations from parameter changes without altering values."""
        item = dict(item)
        changes = dict(item["changes"])
        for name in ("reason", "purpose", "expected_response"):
            if name in changes and name not in config_space.names:
                item.setdefault(name, changes.pop(name))
        return {**item, "config": {**base, **changes}}

    @staticmethod
    def _configuration_bounds(config_space):
        """Describe the feasible domain separately from the evaluated anchor."""
        bounds = {
            param.name: ({"type": "float", "low": param.low, "high": param.high,
                          "log": param.log, "digits": param.digits}
                         if isinstance(param, FloatParam)
                         else {"type": "categorical", "choices": list(param.choices)})
            for param in config_space.params
        }
        descriptions = {
            "inertia_rate": "Probability of retaining each swap from the previous particle velocity.",
            "cognitive_rate": "Probability of adding swaps towards the particle's personal best.",
            "social_rate": "Probability of adding swaps towards the global best.",
            "random_swap_rate": "Random swap count is round(random_swap_rate * max(1, perturbation_strength * customer_count)).",
            "velocity_limit": "Maximum number of swaps retained in a particle velocity.",
            "ils_history_length": "Late-acceptance history window; restart after max(50, 4 * history_length) non-improving ILS iterations.",
            "ils_num_neighbours": "Connectivity of the granular ILS move graph. Smaller values test a sparser graph at the same iteration budget; larger values are not automatically better.",
            "ils_exhaustive_on_best": "Use a more expensive exhaustive search for newly found best solutions.",
        }
        for name, description in descriptions.items():
            if name in bounds:
                bounds[name]["description"] = description
        return bounds

    def _sanitize_candidate(
        self, item, *, lane, current_config, config_space, rules_by_id,
        forbidden_configs,
    ):
        """Admit distinct configurations consistent with their hypothesis."""
        if not isinstance(item, dict) or not isinstance(item.get("config"), dict):
            return None, [{"reason": "missing_config_object"}]
        raw_config = item["config"]
        if set(raw_config) != set(config_space.names):
            return None, [{"reason": "config_keys_do_not_match"}]
        config, notes = config_space.clip_or_repair(raw_config, base=current_config)
        valid, issues = config_space.validate(config)
        if not valid:
            return None, [{"reason": "invalid_parameter_value", "issues": issues}]
        fingerprint = self._fingerprint(config)
        forbidden = {
            self._fingerprint(current_config),
            *(self._fingerprint(value) for value in forbidden_configs),
        }
        if fingerprint == self._fingerprint(current_config):
            return None, [{
                "reason": "configuration_equals_current",
                "rejected_config": config,
                "required_fix": "return different numeric or categorical values",
            }]
        if fingerprint in forbidden:
            return None, [{
                "reason": "duplicate_historical_configuration",
                "rejected_config": config,
                "required_fix": "return a configuration not listed in local history",
            }]

        role = validate_role(lane["role"])
        rule_id = str(lane.get("rule_id") or "") or None
        rule = rules_by_id.get(rule_id or "")
        changed = self._changed_parameters(config, current_config)
        applied_ids = []
        if role == "memory_validation" and rule is None:
            return None, [{"reason": "unknown_selected_rule"}]
        if rule_id:
            if rule is None or role == "coverage_exploration":
                return None, [{"reason": "unknown_or_unavailable_rule_reference"}]
            if not self._follows_rule(config, current_config, rule):
                return None, [{"reason": "configuration_does_not_follow_selected_rule"}]
            applied_ids = [rule_id]
        hypothesis_parameters = (
            sorted(self._rule_parameters(rule).intersection(changed))
            if rule
            else changed
        )
        return {
            "role": role,
            "config": config,
            "purpose": role,
            "hypothesis_parameters": hypothesis_parameters,
            "hypothesis_mode": "intervention",
            "applied_rule_ids": applied_ids,
            "reason": str(item.get("reason") or lane.get("intent") or role),
            "expected_response": str(item.get("expected_response") or ""),
            "repair_notes": notes,
        }, []

    def perturb_config(
        self, *, lane, state, current_config, config_space, rule,
        forbidden_configs,
    ):
        """Keep an invalid draft useful through seeded random changes."""
        # Advance one seeded stream so successive repairs do not restart the same draws.
        rng = self.rng
        role = validate_role(lane["role"])
        rule_lane = bool(lane.get("rule_id"))
        if (rule_lane or role == "memory_validation") and rule is None:
            raise ValueError("A memory-validation lane requires its selected rule")
        for _ in range(128):
            config = dict(current_config)
            # Keep recovery local enough to preserve the reference's other controls.
            count = int(rng.randint(
                min(2, len(config_space.params)), min(3, len(config_space.params)) + 1,
            ))
            for index in rng.choice(len(config_space.params), count, replace=False):
                param = config_space.params[int(index)]
                if isinstance(param, FloatParam):
                    value = float(config[param.name])
                    if param.log:
                        config[param.name] = np.exp(
                            np.log(value) + rng.normal(0, .1) * np.log(param.high / param.low)
                        )
                    else:
                        config[param.name] = value + rng.normal(0, .1) * (param.high - param.low)
                elif isinstance(param, CategoricalParam):
                    choices = [value for value in param.choices if value != config[param.name]]
                    if choices:
                        config[param.name] = choices[int(rng.randint(len(choices)))]
            if rule_lane:
                # Attribute a recovered rule test only to its declared controls.
                # Keep the existing draws so unrelated repairs do not shift its RNG.
                for name in set(config).difference(self._rule_parameters(rule)):
                    config[name] = current_config[name]
                for edit in rule.get("edits") or rule.get("edit_template") or []:
                    name = str(edit.get("parameter") or "")
                    if name in config:
                        config[name] = (
                            edit.get("value") if edit.get("direction") == "set"
                            else rng.uniform(float(edit["target_low"]), float(edit["target_high"]))
                        )
            proposal, _ = self._sanitize_candidate(
                {"config": config, "purpose": lane["role"],
                 "reason": "random perturbation after an invalid draft"},
                lane=lane, current_config=current_config, config_space=config_space,
                rules_by_id={str(rule["rule_id"]): rule} if rule else {},
                forbidden_configs=forbidden_configs,
            )
            if proposal is not None:
                proposal["proposal_recovery"] = "random_perturbation"
                return proposal
        # If a rule leaves no distinct test, spend this trial on coverage instead.
        if rule_lane:
            return self.perturb_config(
                lane={**lane, "role": "coverage_exploration",
                      "rule_id": None},
                state=state, current_config=current_config, config_space=config_space,
                rule=None, forbidden_configs=forbidden_configs,
            )
        raise RuntimeError("Could not construct a distinct configuration")

    def summarize_memory(
        self, *, evidence, config_space, current_state,
    ):
        # Bound input independently of the proposal budget. UTF-8 bytes give a
        # conservative token bound for the local byte-level Qwen tokenizer.
        """Use measured evidence to nominate transferable rule summaries."""
        batches, batch, unproven_refs = [], [], []
        for item in evidence:
            # Retain ties in the audit, without asking the model to infer a response from them.
            if ("comparative_response" in item
                    and CVRPPSORulerMemory.classify(item["comparative_response"]) == "inconclusive"):
                unproven_refs.append(str(item["ref"]))
                continue
            prompt = self.render_memory_prompt(
                evidence=batch + [item],
                config_space=config_space, current_state=self._prompt_state(current_state))
            if len(prompt.encode("utf-8")) > 24000:
                if not batch:
                    raise ValueError("A single memory evidence payload exceeds the input budget")
                batches.append(batch)
                batch = []
                prompt = self.render_memory_prompt(
                    evidence=[item],
                    config_space=config_space, current_state=self._prompt_state(current_state))
                if len(prompt.encode("utf-8")) > 24000:
                    raise ValueError("A single memory evidence payload exceeds the input budget")
            batch.append(item)
        if batch:
            batches.append(batch)
        summaries, calls, completed = [], [], list(unproven_refs)
        for batch in batches:
            result, call = self._summarize_memory_batch(
                evidence=batch,
                config_space=config_space, current_state=current_state)
            calls.append(call)
            if call["error"] is None:
                summaries.extend(result)
                completed.extend(call["evidence_refs"])
        errors = [call["error"] for call in calls if call["error"]]
        return summaries, {
            "batches": calls, "evidence_refs": [str(e["ref"]) for e in evidence],
            "summarized_evidence_refs": completed,
            "unproven_evidence_refs": unproven_refs,
            "max_prompt_bytes": 24000, "max_output_tokens": 2048,
            "extra_llm_budget": True, "consumes_solver_lane": False,
            "error": "; ".join(errors) if errors else None,
        }

    def _call_memory(self, prompt, system_prompt, response_schema=None):
        runtime = replace(self.llm_config, max_tokens=2048, max_retries=2)
        if response_schema is not None:
            return self._call_with_runtime(
                prompt, _prompts.NO_THINK_PREFIX + str(system_prompt or ""), runtime,
                response_schema,
            )
        return self._call_with_runtime(
            prompt, _prompts.NO_THINK_PREFIX + str(system_prompt or ""), runtime
        )

    def _summarize_memory_batch(
        self, *, evidence, config_space, current_state,
    ):
        """Keep rule induction grounded in its supplied evidence batch."""
        refs = [str(item["ref"]) for item in evidence]
        alias_by_ref = {ref: f"E{index + 1}" for index, ref in enumerate(refs)}
        ref_by_alias = {alias: ref for ref, alias in alias_by_ref.items()}
        prompt_evidence = []
        for item in evidence:
            public = deepcopy(item)
            public["ref"] = alias_by_ref[str(item["ref"])]
            public.pop("context", None)
            prompt_evidence.append(public)
        prompt = self.render_memory_prompt(
            evidence=prompt_evidence,
            config_space=config_space,
            current_state=self._prompt_state(current_state),
        )
        # Keep a transferable hypothesis small enough to test independently.
        condition = {
            f"{name}_{bound}": {"type": "number"}
            for name in ("customer_count", "mean_capacity_fraction", "stagnation_fraction", "unique_position_ratio")
            for bound in ("min", "max")
        }
        schema = {"type": "object", "additionalProperties": False, "required": ["rules"],
            "properties": {"rules": {"type": "array", "maxItems": 2, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["parameters", "evidence_refs", "condition", "rationale"],
                "properties": {
                    "parameters": {"type": "array", "minItems": 1, "maxItems": 3,
                                   "items": {"enum": list(config_space.names)}},
                    "evidence_refs": {"type": "array", "minItems": 1,
                                      "items": {"enum": list(ref_by_alias)}},
                    "condition": {"type": "object", "additionalProperties": False,
                                  "properties": condition},
                    "rationale": {"type": "string"},
                }}}}}
        raw, error = self._call_memory(prompt, CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT, schema)
        if (isinstance(raw, list) and len(raw) == 1
                and isinstance(raw[0], dict) and "rules" in raw[0]):
            raw = raw[0]
        summaries = raw.get("rules") if isinstance(raw, dict) else raw
        if error is None and (not isinstance(summaries, list)
                              or any(not isinstance(s, dict) for s in summaries)):
            error = "Invalid memory response: expected a list of rule objects"
        restored = []
        for summary in summaries if isinstance(summaries, list) else []:
            if not isinstance(summary, dict):
                restored.append(summary)
                continue
            item = deepcopy(summary)
            aliases = item.get("evidence_refs") or []
            if any(alias not in ref_by_alias for alias in aliases):
                error = "Invalid memory response: unknown evidence reference"
                continue
            item["evidence_refs"] = [ref_by_alias[alias] for alias in aliases]
            restored.append(item)
        return restored, {
            "system_prompt": CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT,
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "evidence_refs": refs,
            "prompt_evidence_aliases": alias_by_ref,
            "extra_llm_budget": True,
            "consumes_solver_lane": False,
            "error": error,
        }

    @staticmethod
    def render_memory_prompt(*, evidence, config_space, current_state):
        # add_summaries merges grounded action signatures against the full bank.
        # Sending that bank with every evidence page is redundant and unbounded.
        compact_evidence = []
        for item in evidence:
            if "hypothesis_parameters" not in item:
                compact_evidence.append(item)
                continue
            names = item["hypothesis_parameters"]
            public = {key: item[key] for key in (
                "ref", "hypothesis_parameters", "source_condition", "response_metric",
                "paired_response", "paired_population_response", "comparative_response",
            ) if key in item}
            # Show the measured comparison once, restricted to the intervention.
            for key in ("supported_config", "opposed_config"):
                public[key] = {name: item.get(key, {}).get(name) for name in names}
            compact_evidence.append(public)
        payload = {
            "current_context": current_state,
            "new_paired_evidence": compact_evidence,
            "configuration_space": config_space.description(),
            "evidence_refs_by_parameter": {
                name: [item["ref"] for item in compact_evidence
                       if name in item.get("hypothesis_parameters", [])]
                for name in config_space.names
                if any(name in item.get("hypothesis_parameters", []) for item in compact_evidence)
            },
        }
        return _prompts.memory_prompt(json.dumps(payload, separators=(',', ':'), sort_keys=True, default=str))

    def recent_outcomes(self, history, config_space):
        """Give the planner compact local responses and coverage context."""
        rows = []
        coverage = {name: 0 for name in config_space.names}
        for row in reversed(history or []):
            proposal = row.get("proposal") or {}
            if proposal.get("ruler_lane") != "configuration_search":
                continue
            for edit in row.get("param_edits") or []:
                name = str(edit.get("param") or edit.get("parameter") or "")
                if name in coverage:
                    coverage[name] += 1
            metrics = row.get("phase_metrics") or {}
            response = metrics.get("paired_best_cost_delta_ratio")
            if response is None:
                continue
            # Keep the outcome here; the full commit trace remains in history.
            commit = row.get("selected_state_commit") or {}
            selected_commit = {
                key: commit[key]
                for key in ("probe_best_cost", "committed_best_cost", "commit_best_cost_delta")
                if key in commit
            }
            rows.append({
                "decision": int(row.get("decision") or 0),
                "config": deepcopy(row.get("config") or proposal.get("config") or {}),
                "changes": {
                    name: row["config"][name]
                    for name in config_space.names
                    if name in (row.get("config") or {})
                    and name in (row.get("parent_config") or {})
                    and row["config"][name] != row["parent_config"][name]
                },
                "applied_rule_ids": list(proposal.get("applied_rule_ids") or []),
                "role": proposal.get("role"),
                "selected": bool(row.get("selected")),
                "paired_response": float(response),
                # Cost ties still carry measured information about the particle population.
                "paired_population_response": float(
                    metrics.get("paired_personal_best_mean_gap_delta") or 0.0
                ),
                "paired_outcome": metrics.get("paired_outcome"),
                "local_search_success_rate": metrics.get("local_search_success_rate"),
                "intensifier_gain_ratio": metrics.get("intensifier_gain_ratio"),
                "best_cost": (row.get("state_after") or {}).get("best_cost"),
                "selected_commit": selected_commit,
            })
        informative = [row for row in rows if row["changes"]]
        best = max(
            informative,
            key=lambda row: (row["paired_response"], row["paired_population_response"]),
            default=None,
        )
        return {
            "recent_rows": rows[:12],
            "best_local_trial": best,
            "parameter_test_counts": coverage,
            "least_tested_parameters": sorted(coverage, key=lambda name: (coverage[name], name)),
        }

    @staticmethod
    def _extract_one(raw):
        if isinstance(raw, dict) and (
            isinstance(raw.get("config"), dict) or isinstance(raw.get("changes"), dict)
        ):
            return raw
        items = CVRPPSORulerPlanner._extract_many(raw)
        return items[0] if items else None

    @staticmethod
    def _extract_many(raw):
        if (
            isinstance(raw, list) and len(raw) == 1
            and isinstance(raw[0], dict) and "proposals" in raw[0]
        ):
            raw = raw[0]
        if isinstance(raw, dict):
            raw = raw.get("proposals") or []
        return raw if isinstance(raw, list) else []

    @staticmethod
    def _rule_parameters(rule):
        return {
            str(edit.get("parameter") or "")
            for edit in (rule or {}).get("edits") or (rule or {}).get("edit_template") or []
            if edit.get("parameter")
        }

    @staticmethod
    def _follows_rule(config, current_config, rule) -> bool:
        """Check whether a proposed intervention tests the selected rule."""
        changed = False
        for edit in rule.get("edits") or rule.get("edit_template") or []:
            name = str(edit.get("parameter") or "")
            if name not in config or name not in current_config:
                return False
            value = config[name]
            changed = changed or value != current_config[name]
            direction = str(edit.get("direction") or "")
            if direction == "set" and value != edit.get("value"):
                return False
            if direction in {"increase", "decrease", "target_range"}:
                try:
                    numeric = float(value)
                    low = float(edit["target_low"])
                    high = float(edit["target_high"])
                except (KeyError, TypeError, ValueError):
                    return False
                if not low <= numeric <= high:
                    return False
                current = float(current_config[name])
                already_matches = low <= current <= high
                if direction == "increase" and not already_matches and numeric <= current:
                    return False
                if direction == "decrease" and not already_matches and numeric >= current:
                    return False
        return changed

    @staticmethod
    def _fingerprint(config):
        values = {name: float(value) if isinstance(value, Real) and not isinstance(value, bool)
                  else value for name, value in config.items()}
        return json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)

    @staticmethod
    def _changed_parameters(config, current_config):
        return sorted(name for name, value in config.items() if value != current_config.get(name))

    @staticmethod
    def _prompt_state(state: dict[str, Any]):
        keys = (
            "dimension", "customer_count", "capacity", "declared_vehicles",
            "minimum_capacity_routes", "mean_capacity_fraction", "decision",
            "best_cost", "stagnation_fraction", "unique_position_ratio",
            "personal_best_mean_gap_ratio", "mean_velocity_length", "zero_velocity_fraction",
        )
        return {key: state.get(key) for key in keys if key in state}


__all__ = ["CVRPPSORulerPlanner", "CVRPPSORulerPolicy", "CANONICAL_RULER_ROLES",
           "CVRP_PSO_RULER_LLM",
           "CVRP_PSO_RULER_SYSTEM_PROMPT", "CVRP_PSO_RULER_POLICY_SYSTEM_PROMPT",
           "CVRP_PSO_RULER_MEMORY_SYSTEM_PROMPT"]
