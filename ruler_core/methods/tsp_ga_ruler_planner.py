"""Fixed three-lane planner for the exhaustive-2opt TSP RULER."""
from __future__ import annotations

from .prompts.tsp_ga import (
    TSP_GA_SYSTEM_PROMPT, TSP_GA_ROLE_SYSTEM_PROMPT, TSP_GA_MEMORY_SYSTEM_PROMPT,
)
from .ruler_role_taxonomy import CANONICAL_RULER_ROLES
from .tsp_ga_ruler_memory import MIN_EFFECT, trial_ref

from copy import deepcopy
import json
import math
from typing import Any

import numpy as np

from ruler_core.client import call_llm_json
from ruler_core.ruler_runtime import ruler_runtime
from .prompts import tsp_ga as _prompts


TSP_GA_RULER_LLM = ruler_runtime("tsp_ga")


def tsp_ga_ruler_model_config(model=None):
    """Use shared model settings for a consistent inference setup."""
    return ruler_runtime("tsp_ga", model)


TSP_RULER_METHOD = "rulebase_unified_tsp_ga_exhaustive_profile_llm"
TSP_RULER_PROFILE = "tsp_ga_exhaustive_2opt_control"
TSP_RULER_CONFIG_KEYS = (
    "crossover_rate",
    "mutation_rate",
    "immigrant_fraction",
    "elite_fraction",
)
REPORT_ONLY_FIELDS = {
    "baseline",
    "baseline_config",
    "best_known",
    "best_known_solution",
    "bks",
    "paper_gap",
    "paper_result",
    "reference",
    "reference_length",
    "reference_cost",
    "reference_objective",
    "relative_gap",
    "known_optimum",
    "optimum",
    "oracle",
    "target",
    "target_objective",
}
CASE_METADATA_FIELDS = {
    "case",
    "case_name",
    "data_file",
    "dataset",
    "file",
    "instance",
    "instance_name",
    "path",
}


class TSPGARulerPlanner:
    """Plan starting trials, memory perturbations, and alternative experiments."""

    COLD_START_CONFIGS = (
        {
            "crossover_rate": 0.95,
            "mutation_rate": 0.20,
            "immigrant_fraction": 0.05,
            "elite_fraction": 0.08,
        },
        {
            "crossover_rate": 0.40,
            "mutation_rate": 0.60,
            "immigrant_fraction": 0.20,
            "elite_fraction": 0.08,
        },
        {
            "crossover_rate": 0.78,
            "mutation_rate": 0.36,
            "immigrant_fraction": 0.00,
            "elite_fraction": 0.20,
        },
    )

    def __init__(self, seed: int = 0, llm_config=None):
        """Make fallback sampling reproducible and use the configured inference service."""
        self.rng = np.random.RandomState(int(seed))
        self.llm_config = llm_config or TSP_GA_RULER_LLM

    def cold_start(self, config_space):
        """Provide starting trials when memory offers no usable configuration."""
        proposals = []
        for index, raw in enumerate(self.COLD_START_CONFIGS):
            config, notes = config_space.clip_or_repair(raw)
            proposals.append({
                "config": config,
                "purpose": "coverage_exploration",
                "role": "coverage_exploration",
                "ruler_lane": f"tsp_ruler_cold_start_{index}",
                "reason": "fixed wide-span exhaustive-2opt package",
                "repair_notes": notes,
            })
        return proposals

    def perturb_memory_config(self, package, state, config_space):
        """Explore alternatives near a memory configuration using cyclic fixed perturbations."""
        base = dict(package["config"])
        offset_pattern = (
            {"crossover_rate": -0.08, "mutation_rate": 0.12,
             "immigrant_fraction": 0.06},
            {"crossover_rate": 0.08, "mutation_rate": -0.12,
             "elite_fraction": -0.06},
            {"mutation_rate": 0.10, "immigrant_fraction": -0.08,
             "elite_fraction": 0.08},
        )
        start = int(state.get("decision", 0)) % len(offset_pattern)
        for offset in range(len(offset_pattern)):
            pattern_index = (start + offset) % len(offset_pattern)
            pattern = offset_pattern[pattern_index]
            raw = dict(base)
            for name, delta in pattern.items():
                param = config_space._by_name[name]
                raw[name] += delta * (param.high - param.low)
            config, notes = config_space.clip_or_repair(raw, base=base)
            if self._fingerprint(config) != self._fingerprint(base):
                return {
                    "config": config,
                    "purpose": "guided_improvement",
                    "role": "guided_improvement",
                    "ruler_lane": "tsp_ruler_local_adjustment",
                    "parent_package_id": package["package_id"],
                    "local_policy": "rotating_relative_edits",
                    "pattern_index": pattern_index,
                    "normalized_edit": dict(pattern),
                    "reason": "joint local adjustment around the best matched package",
                    "proposal_origin": "observed_rule_local_refinement",
                    "repair_notes": notes,
                }
        raise RuntimeError("no distinct local adjustment is available")

    @staticmethod
    def config_keys():
        """Keep proposals restricted to the controls this fixed solver exposes."""
        return TSP_RULER_CONFIG_KEYS

    def global_exploration(
        self,
        *,
        state,
        current_config,
        selected_memory_entry,
        history,
        config_space,
        reserved_configs,
        observed_role_counts=None,
    ):
        """Ask the LLM for an alternative not already supplied by memory or its perturbation."""
        tested_configs, supported_revisits = self.global_history_partition(
            history
        )
        unavailable = {
            self._fingerprint(config)
            for config in [current_config, *reserved_configs]
        }
        supported_revisits = [
            config for config in supported_revisits
            if self._fingerprint(config) not in unavailable
        ]
        recent_outcomes = self.recent_outcomes(history)
        shown = unavailable | {
            self._fingerprint(row["config"]) for row in recent_outcomes
        }
        payload = {
            "solver_profile": TSP_RULER_PROFILE,
            "state": self.observable_planner_state(state),
            "current_config": deepcopy(current_config),
            "best_package": {
                "package_id": selected_memory_entry["package_id"],
                "config": deepcopy(selected_memory_entry["config"]),
                "score": selected_memory_entry.get("score", 0.0),
                "target_score": selected_memory_entry.get("target_score", 0.0),
                "needs_transfer_test": selected_memory_entry.get("needs_transfer_test", True),
            },
            "recent_paired_outcomes": recent_outcomes,
            "configuration_space": config_space.description(),
            "reserved_configs": deepcopy(list(reserved_configs)),
            "tested_configurations": [
                deepcopy(config) for config in tested_configs
                if self._fingerprint(config) not in shown
            ],
            "supported_revisit_configurations": deepcopy(supported_revisits),
            "observed_role_counts": {
                role: int((observed_role_counts or {}).get(role, 0))
                for role in CANONICAL_RULER_ROLES
            },
        }
        hypotheses = [
            {key: item[key] for key in ("condition", "guidance", "expected_response")
             if key in item}
            for item in selected_memory_entry.get("hypotheses") or []
        ]
        if hypotheses:
            payload["best_package"]["hypotheses"] = hypotheses
        self.assert_reference_free(payload)
        self.assert_identity_free(payload)
        role_prompt = _prompts.role_prompt(json.dumps(payload, sort_keys=True, default=str))
        role_raw = None
        role_error = None
        try:
            role_raw = call_llm_json(
                role_prompt,
                system_prompt=TSP_GA_ROLE_SYSTEM_PROMPT,
                runtime=self.llm_config,
            )
        except Exception as exc:
            role_error = f"{type(exc).__name__}: {exc}"
        if isinstance(role_raw, list) and len(role_raw) == 1:
            role_raw = role_raw[0]
        role = (
            str(role_raw.get("role"))
            if isinstance(role_raw, dict)
            and role_raw.get("role") in CANONICAL_RULER_ROLES
            else "mechanism_contrast"
        )
        role_coverage_repair = None
        role_counts = observed_role_counts or {}
        if (
            int(role_counts.get("mechanism_contrast", 0)) == 0
            and int(role_counts.get("memory_validation", 0)) > 0
            and int(role_counts.get("guided_improvement", 0)) > 0
        ):
            role_coverage_repair = {
                "requested_role": role,
                "assigned_role": "mechanism_contrast",
                "reason": "exercise the only unobserved canonical role",
            }
            role = "mechanism_contrast"
        payload["allocated_role"] = role
        prompt = _prompts.configuration_prompt(json.dumps(payload, sort_keys=True, default=str))
        raw = None
        proposal = None
        attempts = []
        feedback = ""
        for _ in range(2):
            raw, error = None, None
            try:
                raw = call_llm_json(
                    prompt + feedback,
                    system_prompt=TSP_GA_SYSTEM_PROMPT,
                    runtime=self.llm_config,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            issues = []
            proposal = self._sanitize_global(
                raw, current_config=current_config, config_space=config_space,
                reserved_configs=reserved_configs, tested_configs=tested_configs,
                rejection_issues=issues,
            )
            attempts.append({"raw_completion": deepcopy(raw), "error": error,
                             "rejection_issues": issues, "retry_feedback": feedback})
            if proposal is not None:
                break
            parsed = raw[0] if isinstance(raw, list) and len(raw) == 1 else raw
            rejected = parsed.get("config") if isinstance(parsed, dict) else parsed
            feedback = _prompts.configuration_retry_feedback(json.dumps({
                "rejected_config": rejected, "issues": issues,
            }, sort_keys=True, default=str))
        fallback_used = proposal is None
        if fallback_used:
            proposal = self._fallback_global(
                current_config=current_config,
                config_space=config_space,
                reserved_configs=[*reserved_configs, *tested_configs],
            )
        proposal.update({
            "role": role,
            "purpose": role,
            "ruler_lane": "tsp_ruler_global_exploration",
        })
        return proposal, {
            "kind": "global_exploration",
            "system_prompt": TSP_GA_SYSTEM_PROMPT,
            "role_system_prompt": TSP_GA_ROLE_SYSTEM_PROMPT,
            "role_prompt": role_prompt,
            "role_raw_completion": deepcopy(role_raw),
            "role_error": role_error,
            "role_coverage_repair": role_coverage_repair,
            "prompt": prompt,
            "raw_completion": deepcopy(raw),
            "raw_completions": [a["raw_completion"] for a in attempts],
            "attempts": len(attempts),
            "configuration_attempts": attempts,
            "fallback_used": fallback_used,
            "error": next((a["error"] for a in reversed(attempts) if a["error"]), None),
        }

    def summarize(self, *, state, history, packages):
        """Let the model identify transferable interactions in measured evidence."""
        by_ref = {self.row_ref(row): row for row in history}
        aliases, trials, cards = {}, [], []
        for package in packages:
            support = [item for item in package.get("support_refs") or []
                       if item["ref"] in by_ref]
            if not support:
                continue
            contra = [item for item in package.get("contra_refs") or []
                      if item["ref"] in by_ref]
            support = sorted(support, key=lambda item: item["paired_response"], reverse=True)[:2]
            contra = sorted(contra, key=lambda item: item["paired_response"])[:1]
            for item in support + contra:
                ref = item["ref"]
                if ref in aliases:
                    continue
                aliases[ref] = f"E{len(aliases) + 1}"
                row = by_ref[ref]
                trials.append({
                    "ref": aliases[ref],
                    "config": deepcopy(row["config"]),
                    "parent_config": deepcopy(row.get("parent_config") or {}),
                    "state": self.observable_planner_state(row.get("state_before") or state),
                    "paired_response": item["paired_response"],
                })
            cards.append({
                "rule_id": package["package_id"],
                "config": deepcopy(package["config"]),
                "supporting_evidence_refs": [aliases[item["ref"]] for item in support],
                "contradicting_evidence_refs": [aliases[item["ref"]] for item in contra],
            })
        if not cards:
            return [], {"prompt": None, "error": None, "reason": "no supporting target trials"}
        payload = {"evidence_cards": cards, "trials": trials}
        self.assert_reference_free(payload)
        self.assert_identity_free(payload)
        prompt = _prompts.memory_prompt(json.dumps(payload, sort_keys=True, default=str))
        raw, error, format_retry_error = None, None, None
        try:
            try:
                raw = call_llm_json(
                    prompt, system_prompt=TSP_GA_MEMORY_SYSTEM_PROMPT, runtime=self.llm_config,
                )
            except json.JSONDecodeError as exc:
                # Regenerate malformed syntax without changing the evidence or instructions.
                format_retry_error = f"{type(exc).__name__}: {exc}"
                raw = call_llm_json(
                    prompt, system_prompt=TSP_GA_MEMORY_SYSTEM_PROMPT, runtime=self.llm_config,
                    response_schema=_prompts.TSP_GA_MEMORY_RESPONSE_SCHEMA,
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if (isinstance(raw, list) and len(raw) == 1
                and isinstance(raw[0], dict) and "hypotheses" in raw[0]):
            raw = raw[0]
        response = raw.get("hypotheses") if isinstance(raw, dict) else raw
        support_by_id = {card["rule_id"]: set(card["supporting_evidence_refs"]) for card in cards}
        ref_by_alias = {alias: ref for ref, alias in aliases.items()}
        hypotheses, rejected = [], []
        for item in response[:2] if isinstance(response, list) else []:
            refs = item.get("evidence_refs") if isinstance(item, dict) else None
            allowed = support_by_id.get(item.get("rule_id"), set()) if isinstance(item, dict) else set()
            if (not isinstance(refs, list) or not refs
                    or not all(isinstance(ref, str) for ref in refs)
                    or not set(refs) <= allowed):
                rejected.append({"reason": "summary must cite its own supporting trials"})
                continue
            if not all(isinstance(item.get(key), str) and item[key].strip()
                       for key in ("condition", "guidance", "expected_response")):
                rejected.append({"reason": "summary is missing its condition or response"})
                continue
            hypothesis = {key: item[key] for key in (
                "rule_id", "condition", "guidance", "expected_response",
            )}
            try:
                self.assert_reference_free(hypothesis)
            except ValueError as exc:
                rejected.append({"reason": str(exc)})
                continue
            hypothesis["evidence_refs"] = [ref_by_alias[ref] for ref in refs]
            hypotheses.append(hypothesis)
        return hypotheses, {
            "prompt": prompt, "raw_completion": deepcopy(raw), "error": error,
            "format_retry_error": format_retry_error,
            "evidence_aliases": {alias: ref for ref, alias in aliases.items()},
            "rejected_hypotheses": rejected,
        }

    @staticmethod
    def recent_outcomes(history):
        """Give the planner recent measured results for choosing its next experiment."""
        output = []
        for row in reversed(history or []):
            proposal = row.get("proposal") or {}
            if not str(proposal.get("ruler_lane") or "").startswith("tsp_ruler"):
                continue
            metrics = row.get("phase_metrics") or {}
            output.append({
                "config": deepcopy(row.get("config") or {}),
                "selected": bool(row.get("selected")),
                "paired_response": metrics.get("paired_best_length_delta_ratio"),
                "paired_outcome": metrics.get("paired_outcome"),
            })
            if len(output) == 6:
                break
        return output

    @classmethod
    def tested_configs(cls, history):
        """Identify previous trials so unnecessary duplicate proposals can be avoided."""
        configs = []
        seen = set()
        for row in history or []:
            config = row.get("config") or {}
            if set(config) != set(TSP_RULER_CONFIG_KEYS):
                continue
            fingerprint = cls._fingerprint(config)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            configs.append(deepcopy(config))
        return configs

    @staticmethod
    def parameter_coverage(history, config_space):
        """Show which parameter ranges have already received trial coverage."""
        coverage = {}
        for name in TSP_RULER_CONFIG_KEYS:
            values = [
                float((row.get("config") or {})[name])
                for row in history or []
                if name in (row.get("config") or {})
            ]
            param = config_space._by_name[name]
            coverage[name] = {
                "tested_min": min(values) if values else None,
                "tested_max": max(values) if values else None,
                "allowed_min": float(param.low),
                "allowed_max": float(param.high),
            }
        return coverage

    @staticmethod
    def observable_planner_state(state):
        """Prepare the observable search state for experiment planning."""
        return {
            key: deepcopy(value)
            for key, value in state.items()
            if str(key).lower() not in CASE_METADATA_FIELDS
        }

    @staticmethod
    def row_ref(row):
        """Link decisions to the measured trial that supports their audit record."""
        return trial_ref(row)

    @classmethod
    def assert_reference_free(cls, payload):
        """Keep reporting-only fields separate from planning inputs."""
        def walk(value, path="root"):
            """Check nested fields against the planning input contract."""
            if isinstance(value, dict):
                for key, child in value.items():
                    if str(key).lower() in REPORT_ONLY_FIELDS:
                        raise ValueError(f"Report-only field in planner input at {path}.{key}")
                    walk(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")
            elif isinstance(value, str):
                lowered = value.lower()
                phrases = (
                    "relative_gap",
                    "known optimum",
                    "known_optimum",
                    "reference objective",
                    "reference length",
                    "reference cost",
                )
                if any(phrase in lowered for phrase in phrases):
                    raise ValueError(f"Reference data in planner input at {path}")
        walk(payload)

    @classmethod
    def assert_identity_free(cls, payload):
        """Check that planning input describes search state rather than the case name."""
        def walk(value, path="root"):
            """Check nested fields against the planning input contract."""
            if isinstance(value, dict):
                for key, child in value.items():
                    if str(key).lower() in CASE_METADATA_FIELDS:
                        raise ValueError(f"Case identifier in planner input at {path}.{key}")
                    walk(child, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, child in enumerate(value):
                    walk(child, f"{path}[{index}]")

        walk(payload)

    @classmethod
    def assert_configuration_scope(cls, payload):
        """Prevent proposals from changing controls outside the declared tuning task."""
        configs = [
            payload["current_config"],
            payload["best_package"]["config"],
            *(item["config"] for item in payload["recent_paired_outcomes"]),
            *payload["reserved_configs"],
        ]
        expected = set(TSP_RULER_CONFIG_KEYS)
        for index, config in enumerate(configs):
            if not isinstance(config, dict) or set(config) != expected:
                raise ValueError(
                    f"planner config {index} must contain only {TSP_RULER_CONFIG_KEYS}"
                )

    def _fallback_global(self, *, current_config, config_space, reserved_configs):
        """Preserve a trial slot when the LLM supplies no usable configuration."""
        excluded_config_keys = {self._fingerprint(item) for item in reserved_configs}
        excluded_config_keys.add(self._fingerprint(current_config))
        while True:
            config = config_space.sample(self.rng)
            if self._fingerprint(config) not in excluded_config_keys:
                return {
                    "config": config,
                    "reason": "seeded global fallback",
                    "repair_notes": [],
                }

    def distinct_fallback(self, *, current_config, config_space, reserved_configs):
        """Offer a non-duplicate replacement configuration to the caller."""
        return self._fallback_global(
            current_config=current_config,
            config_space=config_space,
            reserved_configs=reserved_configs,
        )["config"]

    @staticmethod
    def _fingerprint(config):
        """Give equivalent configurations the same key for lookup and duplicate checks."""
        return json.dumps(config, sort_keys=True, default=str)

    def _sanitize_global(
        self,
        raw,
        *,
        current_config,
        config_space,
        reserved_configs,
        tested_configs=(),
        rejection_issues=None,
    ):
        """Ensure a proposed trial is valid and worth a distinct solver evaluation."""
        issues = rejection_issues if rejection_issues is not None else []
        if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
            raw = raw[0]
        config = raw.get("config") if isinstance(raw, dict) else None
        if not isinstance(config, dict):
            issues.append("schema: expected an object containing a config object")
            return None
        expected = set(TSP_RULER_CONFIG_KEYS)
        issues.extend(f"unknown parameter {key!r}" for key in sorted(set(config) - expected))
        issues.extend(f"missing parameter {key!r}" for key in TSP_RULER_CONFIG_KEYS
                      if key not in config)
        for key in TSP_RULER_CONFIG_KEYS:
            if key in config and (isinstance(config[key], bool) or
                                  not isinstance(config[key], (int, float)) or
                                  not math.isfinite(config[key])):
                issues.append(f"{key}: expected a finite JSON number")
        if issues:
            return None
        repaired, notes = config_space.clip_or_repair(config, base=current_config)
        valid, validation_issues = config_space.validate(repaired)
        issues.extend(validation_issues)
        if not valid:
            return None
        fingerprint = self._fingerprint(repaired)
        for label, configs in (("current", [current_config]), ("reserved", reserved_configs),
                               ("historically blocked", tested_configs)):
            if fingerprint in {self._fingerprint(item) for item in configs}:
                issues.append(f"duplicate: matches a {label} configuration after numeric normalization")
        if issues:
            return None
        return {
            "config": repaired,
            "reason": str(raw.get("reason") or "LLM global interaction exploration"),
            "repair_notes": notes,
        }

    @classmethod
    def global_history_partition(cls, history):
        """Permit another trial of a configuration only while its latest evidence is positive."""
        latest = {}
        expected = set(TSP_RULER_CONFIG_KEYS)
        for row in history or []:
            config = row.get("config") or {}
            if set(config) != expected:
                continue
            metrics = row.get("phase_metrics") or {}
            try:
                response = float(metrics["paired_best_length_delta_ratio"])
            except (KeyError, TypeError, ValueError):
                response = 0.0
            latest[cls._fingerprint(config)] = (deepcopy(config), response)
        excluded_configs, supported = [], []
        for config, response in latest.values():
            (supported if response > MIN_EFFECT else excluded_configs).append(config)
        return excluded_configs, supported


__all__ = [
    "TSP_GA_RULER_LLM",
    "TSP_GA_SYSTEM_PROMPT",
    "TSP_RULER_CONFIG_KEYS",
    "TSP_RULER_METHOD",
    "TSP_RULER_PROFILE",
    "TSPGARulerPlanner",
    "tsp_ga_ruler_model_config",
]
