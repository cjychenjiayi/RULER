"""Measured rule memory for cumulative CVRP-PSO experiments."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re

from ..config_space import CategoricalParam, FloatParam
from .ruler_memory import RulerMemory

MIN_PRACTICAL_RESPONSE = 5e-4
MAX_RULES = 12
MAX_PROMPT_RULES = 6
ACTIVE_STATUSES = {"hypothesis", "local_validated", "transfer_validated"}
CONTEXT_FIELDS = ("customer_count", "mean_capacity_fraction",
                  "stagnation_fraction", "unique_position_ratio")


class CVRPPSORulerMemory(RulerMemory):
    """Use one rule bank for source induction, target validation, and retrieval."""

    support_field = "support"

    def __init__(self):
        super().__init__()
        self.evidence = []
        self.next_rule_number = 1
        self.seen_evidence_refs = set()
        self.summarized_evidence_refs = set()

    @property
    def next_rule_id(self):
        return f"R-{self.next_rule_number:06d}"

    def clear(self):
        """Begin an independent curriculum with no inherited trials."""
        self.rules.clear()
        self.evidence.clear()
        self.next_rule_number = 1
        self.seen_evidence_refs.clear()
        self.summarized_evidence_refs.clear()

    def checkpoint(self):
        """Keep every evidence reference needed for an exact continuation."""
        return deepcopy({
            "rules": self.rules, "evidence": self.evidence,
            "next_rule_number": self.next_rule_number,
            "seen_evidence_refs": sorted(self.seen_evidence_refs),
            "summarized_evidence_refs": sorted(self.summarized_evidence_refs),
        })

    def restore(self, checkpoint):
        """Restore the rule bank and its deduplication state together."""
        self.rules = deepcopy(checkpoint["rules"])
        self.evidence = deepcopy(checkpoint["evidence"])
        self.next_rule_number = int(checkpoint["next_rule_number"])
        self.seen_evidence_refs = set(checkpoint["seen_evidence_refs"])
        self.summarized_evidence_refs = set(checkpoint["summarized_evidence_refs"])

    def ingest(self, history, *, current_context, current_state, audit,
               validate_activations=True):
        """Let measured trials, rather than proposal text, determine evidence."""
        added = []
        for row in history or []:
            proposal = row.get("proposal") or {}
            if proposal.get("ruler_lane") != "configuration_search":
                continue
            ref = self._evidence_ref(row, current_state)
            if ref in self.seen_evidence_refs:
                continue
            metrics = row.get("phase_metrics") or {}
            if not metrics.get("paired_common_random_numbers"):
                audit.setdefault("rejected_evidence", []).append(
                    {"ref": ref, "reason": "missing_common_random_numbers"})
                self.seen_evidence_refs.add(ref)
                continue
            if metrics.get("paired_best_cost_delta_ratio") is None:
                continue
            best = float(metrics["paired_best_cost_delta_ratio"])
            population = float(metrics.get("paired_personal_best_mean_gap_delta") or 0.)
            # Population progress breaks cost ties; it must not reverse a cost change.
            cost_informative = best != 0.0
            response = best if cost_informative else population
            parent = deepcopy(row.get("parent_config") or {})
            config = deepcopy(row.get("config") or proposal.get("config") or {})
            evidence = {
                "ref": ref, "context": self._row_context(row, current_state),
                "decision": int(row.get("decision", -1)),
                "candidate_id": int(row.get("candidate_id", -1)),
                "parent_config": parent, "config": config,
                "parameter_edits": deepcopy(row.get("param_edits") or []),
                "paired_response": best, "paired_population_response": population,
                "comparative_response": response, "oriented_response": abs(response),
                "response_metric": ("paired_best_cost_delta_ratio" if cost_informative
                                    else "paired_personal_best_mean_gap_delta"),
                "supported_config": deepcopy(config if response >= 0 else parent),
                "opposed_config": deepcopy(parent if response >= 0 else config),
                "paired_outcome": str(metrics.get("paired_outcome") or ""),
                "source_condition": deepcopy(proposal.get("source_condition")
                                             or self._state_condition(current_state)),
                "applied_rule_ids": list(proposal.get("applied_rule_ids") or []),
                "role": proposal["role"],
                "hypothesis_parameters": list(proposal.get("hypothesis_parameters") or []),
                "hypothesis_mode": str(proposal.get("hypothesis_mode") or "intervention"),
            }
            self.evidence.append(evidence)
            self.seen_evidence_refs.add(ref)
            added.append(evidence)
            if validate_activations:
                self._update_activated_rules(evidence, audit, current_context)
            elif evidence["applied_rule_ids"]:
                audit.setdefault("unvalidated_rule_uses", []).append({
                    "rule_ids": evidence["applied_rule_ids"], "evidence_ref": ref,
                    "target_context": current_context,
                })
        return added

    def pending_evidence(self):
        return [deepcopy(item) for item in self.evidence
                if item["ref"] not in self.summarized_evidence_refs]

    def mark_summarized(self, refs):
        self.summarized_evidence_refs.update(str(ref) for ref in refs)

    def add_summaries(self, summaries, *, config_space, current_context):
        """Ground each model-selected hypothesis in its cited trial parameters."""
        by_ref = {item["ref"]: item for item in self.evidence}
        accepted, rejected = [], []
        for index, raw in enumerate(summaries or []):
            if not isinstance(raw, dict):
                rejected.append({"index": index, "reason": "not_an_object"})
                continue
            refs = list(dict.fromkeys(str(ref) for ref in raw.get("evidence_refs") or []))
            source = [by_ref[ref] for ref in refs if ref in by_ref]
            names = self._summary_parameters(raw)
            if not source:
                rejected.append({"index": index, "reason": "no_valid_evidence_refs"})
                continue
            if len(source) != len(refs):
                rejected.append({"index": index, "reason": "unknown_evidence_refs"})
                continue
            if not any(self.classify(item["oriented_response"]) == "support" for item in source):
                rejected.append({"index": index, "reason": "no_positive_source_evidence"})
                continue
            shared = set.intersection(*(set(item.get("hypothesis_parameters") or [])
                                        for item in source))
            if any(name not in shared for name in names):
                rejected.append({"index": index, "reason": "rule_parameters_not_identified_by_focused_trial"})
                continue
            edits = [edit for name in names
                     if (edit := self._derive_grounded_edit(name, source, config_space))]
            if not edits:
                rejected.append({"index": index, "reason": "no_grounded_compact_parameters"})
                continue
            if len(edits) != len(names):
                rejected.append({"index": index, "reason": "partially_grounded_parameters"})
                continue
            signature = self._signature(edits)
            rule = next((card for card in self.rules
                         if card["action_signature"] == signature), None)
            if rule is None:
                rule = {
                    "rule_id": self.next_rule_id, "action_signature": signature,
                    "parameter_group": "+".join(edit["parameter"] for edit in edits),
                    "condition": self._sanitize_condition(raw.get("condition"), source),
                    "edit_template": edits, "rationale": str(raw.get("rationale") or "")[:800],
                    "source_context": str(source[0].get("context") or current_context),
                    "source_evidence_refs": [], "activation_evidence_refs": [],
                    "support": [], "contra": [], "inconclusive": [],
                }
                self.next_rule_number += 1
                self.rules.append(rule)
            self._merge_source_evidence(rule, source)
            accepted.append(rule["rule_id"])
        self._prune()
        return {"accepted_rule_ids": accepted, "rejected": rejected}

    def load(self, rules, *, source=""):
        """Resume previously measured rules without sharing mutable inputs."""
        accepted, rejected = [], []
        for index, raw in enumerate(rules or []):
            if not isinstance(raw, dict) or not raw.get("edit_template"):
                rejected.append({"index": index, "reason": "missing_edit_template"})
                continue
            rid = str(raw.get("rule_id") or "")
            if not rid or self.find_rule(rid) is not None:
                rejected.append({"index": index, "reason": "invalid_or_duplicate_rule_id"})
                continue
            rule = deepcopy(raw)
            rule.setdefault("action_signature", self._signature(rule["edit_template"]))
            for key in ("support", "contra", "inconclusive",
                        "source_evidence_refs", "activation_evidence_refs"):
                rule.setdefault(key, [])
            self._refresh(rule)
            self.rules.append(rule)
            accepted.append(rid)
            match = re.fullmatch(r"R-(\d+)", rid)
            if match:
                self.next_rule_number = max(self.next_rule_number, int(match.group(1)) + 1)
        self._prune()
        return {"source": source, "accepted": accepted, "rejected": rejected}

    def positive_rules(self, *, current_state=None):
        rules = [rule for rule in self.rules if rule.get("status") in ACTIVE_STATUSES
                 and float(rule.get("mean_oriented_response") or 0) > MIN_PRACTICAL_RESPONSE]
        if current_state is not None:
            rules = [rule for rule in rules if self._condition_matches(rule, current_state)]
        return sorted(rules, key=self._priority, reverse=True)

    def policy_rules(self, *, current_state, limit=MAX_PROMPT_RULES):
        """Offer relevant source hypotheses that have not failed the target guard."""
        context = self._state_context(current_state)
        observed = self._state_condition(current_state)
        candidates = [rule for rule in self.rules
                      if rule.get("status") not in {"rejected", "inconclusive"}
                      and (float(rule.get("mean_oriented_response") or 0) > MIN_PRACTICAL_RESPONSE
                           or any(item.get("evidence_kind") == "source_summary"
                                  for item in rule.get("support") or []))
                      and not self._rejected_in_context(rule, context)]
        candidates.sort(key=lambda rule: (
            self._supported_in_context(rule, context),
            self._condition_matches(rule, current_state),
            -self._context_distance(rule, observed), self._priority(rule),
        ), reverse=True)
        return [self._prompt_card(
            rule, context_relation=("exact" if self._condition_matches(rule, current_state)
                                    else "nearest_extrapolation"),
            context_distance=self._context_distance(rule, observed),
            target_validation=self._target_validation(rule, context),
        ) for rule in candidates[:max(0, int(limit))]]

    @staticmethod
    def _prompt_card(rule, *, context_relation, context_distance, target_validation=None):
        """Expose the hypothesis and evidence needed to assess transfer."""
        return {
            "rule_id": rule["rule_id"], "status": rule["status"],
            "condition": deepcopy(rule["condition"]),
            "context_relation": context_relation,
            "context_distance": round(float(context_distance), 6),
            "parameter_group": rule["parameter_group"],
            "edits": deepcopy(rule["edit_template"]), "rationale": rule.get("rationale", ""),
            "source_evidence_count": len(rule.get("source_evidence_refs") or []),
            "activation_evidence_count": len(rule.get("activation_evidence_refs") or []),
            "mean_paired_response": rule.get("mean_oriented_response", 0),
            "response_metrics": sorted({
                item["response_metric"]
                for bucket in ("support", "contra", "inconclusive")
                for item in rule.get(bucket) or [] if item.get("response_metric")
            }),
            "confidence": rule.get("confidence", 0),
            "target_validation": deepcopy(target_validation or
                                          {"support": 0, "contra": 0, "status": "untested"}),
        }

    @staticmethod
    def _target_validation(rule, current_context):
        """Distinguish current-target support from historical source support."""
        counts = {bucket: sum(item.get("evidence_kind") == "activation"
                              and item.get("context") == current_context
                              for item in rule.get(bucket) or [])
                  for bucket in ("support", "contra")}
        support, contra = counts["support"], counts["contra"]
        status = "rejected" if contra and contra >= support else "supported" if support else "untested"
        return {**counts, "status": status}

    @classmethod
    def _rejected_in_context(cls, rule, context):
        return cls._target_validation(rule, context)["status"] == "rejected"

    @classmethod
    def _supported_in_context(cls, rule, context):
        return cls._target_validation(rule, context)["status"] == "supported"

    @staticmethod
    def classify(response):
        if response > MIN_PRACTICAL_RESPONSE:
            return "support"
        if response < -MIN_PRACTICAL_RESPONSE:
            return "contra"
        return "inconclusive"

    def _update_activated_rules(self, evidence, audit, current_context):
        """Record failed as well as successful uses against their actual rule."""
        for rid in evidence.get("applied_rule_ids") or []:
            rule = self.find_rule(rid)
            if rule is None:
                audit.setdefault("rejected_rule_activations", []).append({
                    "rule_id": rid, "evidence_ref": evidence["ref"], "reason": "unknown_rule_id",
                })
                continue
            self._append_rule_evidence(rule, evidence, kind="activation")
            audit.setdefault("rule_activations", []).append({
                "rule_id": rid, "source_context": rule.get("source_context"),
                "target_context": current_context, "evidence_ref": evidence["ref"],
                "paired_response": evidence["paired_response"],
                "comparative_response": evidence["comparative_response"],
                "oriented_response": evidence["oriented_response"],
                "outcome": self.classify(evidence["comparative_response"]),
                "status_after": rule["status"],
            })

    def _merge_source_evidence(self, rule, evidence_rows):
        for evidence in evidence_rows:
            self._append_rule_evidence(rule, evidence, kind="source_summary")

    def _append_rule_evidence(self, rule, evidence, *, kind):
        """Count a measurement once while preserving its signed activation response."""
        if any(item["ref"] == evidence["ref"] for bucket in ("support", "contra", "inconclusive")
               for item in rule.get(bucket) or []):
            return
        response = (evidence["comparative_response"] if kind == "activation"
                    else evidence["oriented_response"])
        item = {key: evidence[key] for key in ("ref", "context", "decision", "candidate_id")}
        item.update(oriented_response=float(response), role=evidence["role"], evidence_kind=kind,
                    response_metric=evidence.get("response_metric", ""))
        rule.setdefault(self.classify(response), []).append(item)
        field = "activation_evidence_refs" if kind == "activation" else "source_evidence_refs"
        rule.setdefault(field, []).append(evidence["ref"])
        self._refresh(rule)

    def _refresh(self, rule):
        """Derive status and ranking statistics from accumulated evidence."""
        support, contra = rule.get("support") or [], rule.get("contra") or []
        evidence = support + contra + (rule.get("inconclusive") or [])
        positives = [item for item in support if item.get("evidence_kind") == "activation"]
        negatives = [item for item in contra if item.get("evidence_kind") == "activation"]
        if negatives and len(negatives) >= len(positives):
            # A failed target challenges transfer, not the measured source relation.
            status = "contested" if support else "rejected"
        elif any(item.get("context") != rule.get("source_context") for item in positives):
            status = "transfer_validated"
        elif positives:
            status = "local_validated"
        elif support:
            status = "hypothesis"
        elif contra:
            status = "rejected"
        else:
            status = "inconclusive"
        rule.update(
            status=status,
            tested_contexts=sorted({str(item.get("context") or "") for item in positives + negatives}),
            confidence=round((len(support) + 1) / (len(evidence) + 2), 6) if evidence else 0.,
            mean_oriented_response=round(
                sum(float(item["oriented_response"]) for item in evidence) / len(evidence), 9
            ) if evidence else 0.,
        )

    @staticmethod
    def _summary_parameters(raw):
        values = raw.get("parameters")
        if not isinstance(values, list):
            values = [item.get("parameter") for item in raw.get("edits") or [] if isinstance(item, dict)]
        return list(dict.fromkeys(str(name) for name in values if name))[:10]

    @staticmethod
    def _derive_grounded_edit(name, evidence_rows, config_space):
        """Use observed winners to bound a transferable edit, not a static configuration."""
        param = config_space._by_name.get(name)
        if param is None:
            return None
        pairs = []
        for evidence in evidence_rows:
            winner = (evidence.get("supported_config") or {}).get(name)
            other = (evidence.get("opposed_config") or {}).get(name)
            if winner is None or other is None:
                won = float(evidence.get("comparative_response", evidence.get("paired_response", 0))) >= 0
                winner = (evidence.get("config" if won else "parent_config") or {}).get(name)
                other = (evidence.get("parent_config" if won else "config") or {}).get(name)
            if winner is None or other is None or winner == other:
                return None
            pairs.append((winner, other))
        if isinstance(param, CategoricalParam):
            values = {winner for winner, _ in pairs}
            return ({"parameter": name, "direction": "set", "value": next(iter(values)),
                     "grounding": "paired_winner"} if len(values) == 1 else None)
        if isinstance(param, FloatParam):
            try:
                winners, others = zip(*[(float(a), float(b)) for a, b in pairs])
            except (TypeError, ValueError):
                return None
            margin = max(10 ** (-param.digits), .03 * (param.high - param.low))
            if all(a > b for a, b in zip(winners, others)):
                direction = "increase"
            elif all(a < b for a, b in zip(winners, others)):
                direction = "decrease"
            else:
                direction = "mixed"
            return {
                "parameter": name, "direction": "target_range", "source_direction": direction,
                "target_low": round(max(param.low, min(winners) - margin), param.digits),
                "target_high": round(min(param.high, max(winners) + margin), param.digits),
                "grounding": "paired_winner",
            }
        return None

    @classmethod
    def _sanitize_condition(cls, raw_condition, evidence_rows):
        """Keep model-suggested applicability near the observed source contexts."""
        raw = raw_condition if isinstance(raw_condition, dict) else {}
        observed = [item.get("source_condition") or {} for item in evidence_rows]
        result = {"domain": "cvrp_pso", "solver": "pso_2opt", "profile": "cvrp_pso_incumbent_ils"}
        for name in CONTEXT_FIELDS:
            values = [float(item[name]) for item in observed if item.get(name) is not None]
            upper = 10000. if name == "customer_count" else 1.
            if values:
                if name == "customer_count":
                    margin = max(10., .35 * max(values))
                else:
                    margin = .05 if name == "mean_capacity_fraction" else .25
                low, high = max(0., min(values) - margin), min(upper, max(values) + margin)
                low = max(low, min(cls._number(raw.get(name + "_min"), low), min(values)))
                high = min(high, max(cls._number(raw.get(name + "_max"), high), max(values)))
                low, high = sorted((low, high))
            else:
                low, high = 0., upper
            result[name + "_min"] = max(0, int(low)) if name == "customer_count" else round(max(0., low), 4)
            result[name + "_max"] = min(10000, math.ceil(high)) if name == "customer_count" else round(min(1., high), 4)
        return result

    @classmethod
    def _condition_matches(cls, rule, state):
        condition = rule.get("condition") or {}
        if any(condition.get(key) != value for key, value in (
            ("domain", "cvrp_pso"), ("solver", "pso_2opt"), ("profile", "cvrp_pso_incumbent_ils"),
        )):
            return False
        observed = cls._state_condition(state)
        return all(float(condition.get(name + "_min", -math.inf)) <= observed[name]
                   <= float(condition.get(name + "_max", math.inf)) for name in CONTEXT_FIELDS)

    @staticmethod
    def _context_distance(rule, observed):
        condition = rule.get("condition") or {}
        total = 0.
        for name in CONTEXT_FIELDS:
            value = float(observed.get(name) or 0.)
            low, high = (float(condition.get(name + suffix, value)) for suffix in ("_min", "_max"))
            outside = max(0., low - value, value - high)
            scale = max(1., value, low, high) if name == "customer_count" else 1.
            total += outside / scale
        return total

    @staticmethod
    def _state_condition(state):
        return {
            "customer_count": int(state.get("customer_count") or max(0, int(state.get("dimension") or 1) - 1)),
            **{name: float(state.get(name) or 0.) for name in CONTEXT_FIELDS[1:]},
        }

    @staticmethod
    def _number(value, default):
        try:
            numeric = float(value)
            return numeric if math.isfinite(numeric) else float(default)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _signature(edits):
        return json.dumps(sorted(edits, key=lambda item: item.get("parameter", "")),
                          sort_keys=True, separators=(",", ":"), default=str)

    def _prune(self):
        self.rules = sorted(self.rules, key=self._priority, reverse=True)[:MAX_RULES]

    @staticmethod
    def _priority(rule):
        ranks = {"transfer_validated": 5, "local_validated": 4, "hypothesis": 3,
                 "contested": 1, "inconclusive": 0, "rejected": -1}
        return (ranks.get(rule.get("status"), 0), float(rule.get("mean_oriented_response") or 0),
                float(rule.get("confidence") or 0), str(rule.get("rule_id") or ""))

    @staticmethod
    def _state_context(state):
        return f"cvrp_pso:{state.get('instance') or 'unknown'}"

    @classmethod
    def _evidence_ref(cls, row, current_state):
        return f"{cls._row_context(row, current_state)}:d{int(row.get('decision', -1))}:c{int(row.get('candidate_id', -1))}"

    @staticmethod
    def _row_context(row, current_state):
        return "cvrp_pso:" + str((row.get("context") or {}).get("instance")
                                 or current_state.get("instance") or "unknown")
