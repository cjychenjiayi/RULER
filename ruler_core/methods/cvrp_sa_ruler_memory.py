"""Evidence-backed mechanism memory for cumulative CVRP-SA."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from statistics import median

from .ruler_role_taxonomy import proposal_role
from .ruler_memory import RulerMemory


MIN_TRANSFER_RESPONSE = 5e-4

RATIO_PARAMS = (
    "initial_temperature",
    "markov_chain_factor",
    "reheat_factor",
)
DELTA_PARAMS = (
    "cooling_rate",
    "reheat_threshold",
    "target_fill",
)
CATEGORICAL_PARAMS = (
    "split_policy",
    "move_mix",
    "acceptance_mode",
)
DELTA_DIRECTION_EPS = {
    "cooling_rate": 5e-4,
    "reheat_threshold": 0.025,
    "target_fill": 0.015,
}


class CVRPSARulerMemory(RulerMemory):
    """Stores falsifiable relative edits rather than source configurations."""

    def __init__(self):
        """Initialize the controller's own runtime and cross-instance evidence."""
        super().__init__()
        self.seen, self.next_id = set(), 1
        self.transfer_trials_by_context = {}

    def clear(self):
        """Start a fresh memory bank for an independent experiment."""
        self.rules, self.seen, self.next_id = [], set(), 1
        self.transfer_trials_by_context = {}

    def update(self, history, state):
        """Associate completed trials with relative rules and target evidence."""
        context = str(state.get("case_context") or "unknown")
        updates = []
        for row in history or []:
            ref = self.row_ref(row)
            if ref in self.seen:
                continue
            metrics = row.get("phase_metrics") or {}
            if metrics.get("paired_common_random_numbers") is not True:
                continue

            config = deepcopy(row.get("config") or {})
            parent = deepcopy(row.get("parent_config") or config)
            if not config:
                continue
            proposal = row.get("proposal") or {}
            linked_rule_id = (
                proposal.get("rule_id")
                if proposal.get("role") == "memory_validation"
                else None
            )
            edit_sample = self.edit_from(parent, config)
            rule_key = self.rule_key(edit_sample)
            role = self.proposal_role(proposal)
            card = self.find_rule(linked_rule_id) if linked_rule_id else None
            if card is None:
                card = self.find_rule_key(rule_key)
            if card is None:
                card = {
                    "rule_id": f"CVRP-SA-R-{self.next_id:04d}",
                    "rule_key": rule_key,
                    "edit": edit_sample,
                    "applicability": self.row_summary(row, state),
                    "origin_roles": [role] if role else [],
                    "supports": [],
                    "contradictions": [],
                    "trials": [],
                    "source_contexts": [],
                    "tested_contexts": [],
                    "hypotheses": [],
                    "score": 0.0,
                    "status": "unproven",
                }
                self.next_id += 1
                self.rules.append(card)

            # Score transfers after ILS. Pre-ILS progress breaks local ties.
            response = float(
                metrics.get("paired_best_objective_delta_ratio") or 0.0
            )
            evidence = {
                "ref": ref,
                "context": context,
                "response": response,
                "post_intensifier_response": float(
                    metrics.get("paired_best_objective_delta_ratio") or 0.0
                ),
                "pre_intensifier_response": float(
                    metrics.get("paired_pre_intensifier_best_cost_delta_ratio")
                    or 0.0
                ),
                "local_controller_response": float(
                    metrics.get("controller_evidence_delta_ratio") or response
                ),
                "response_source": "post_intensifier_objective",
                "parent_gain": float(metrics.get("best_cost_delta_ratio") or 0.0),
                "selected": bool(row.get("selected")),
                "decision": row.get("decision"),
                "role": role,
                "edit_sample": edit_sample,
                "context_features": self.row_summary(row, state),
                # Keep the measured configuration alongside its relative edit.
                "evaluated_config": config,
                "evidence_mode": (
                    "memory_reinstantiation" if linked_rule_id
                    else "direct_mechanism_test"
                ),
            }
            card.setdefault("trials", []).append(evidence)
            if role:
                card["origin_roles"] = sorted(
                    set(card.get("origin_roles") or []) | {role}
                )
            if linked_rule_id:
                self.transfer_trials_by_context.setdefault(context, []).append({
                    **deepcopy(evidence),
                    "rule_id": linked_rule_id,
                })

            # Parent gain shows that a lane was usable. Only its paired sibling
            # response can support or contradict a transferable edit.
            if response >= MIN_TRANSFER_RESPONSE:
                card["supports"].append(evidence)
            elif response <= -MIN_TRANSFER_RESPONSE:
                card["contradictions"].append(evidence)
            card["tested_contexts"] = sorted(
                set(card.get("tested_contexts") or []) | {context}
            )
            self.refresh(card)
            self.seen.add(ref)
            updates.append({
                "ref": ref,
                "rule_id": card["rule_id"],
                "status": card["status"],
            })

        self.rules = sorted(
            (card for card in self.rules if card["status"] != "rejected"),
            key=lambda card: card["score"],
            reverse=True,
        )[:12]
        return updates

    def transfer_candidates(self, state, *, limit=4):
        """Retrieve supported rules eligible for target-side assessment."""
        context = str(state.get("case_context") or "unknown")
        target = self.summary(state)
        candidates = []
        for card in self.rules:
            if card["status"] not in {"supported", "validated"}:
                continue
            if not any(source != context for source in card["source_contexts"]):
                continue
            if (
                context in card["tested_contexts"]
                and self.latest_context_verdict(card, context) != "supported"
            ):
                continue
            item = deepcopy(card)
            item["match_score"] = self.match(card["applicability"], target)
            if item["match_score"] > 0.0:
                candidates.append(item)
        candidates.sort(
            key=lambda card: (card["match_score"], card["score"]),
            reverse=True,
        )
        return candidates[:max(0, int(limit))]

    def transfer_gate(self, context):
        """Use accumulated transfer evidence to decide whether reuse remains useful."""
        trials = deepcopy(self.transfer_trials_by_context.get(str(context), []))
        if not trials:
            return {"verdict": "untested", "trials": trials}

        by_rule = {}
        for index, item in enumerate(trials):
            rule_id = str(item.get("rule_id") or f"unknown-{index}")
            by_rule.setdefault(rule_id, []).append(
                float(item.get("response") or 0.0)
            )
        aggregate = [sum(values) / len(values) for values in by_rule.values()]
        if any(value >= MIN_TRANSFER_RESPONSE for value in aggregate):
            verdict = "supported"
        elif any(abs(value) < MIN_TRANSFER_RESPONSE for value in aggregate):
            verdict = "unproven"
        else:
            verdict = "suspended"
        return {"verdict": verdict, "trials": trials}

    @staticmethod
    def latest_context_verdict(card, context):
        """Assess a rule from its aggregate evidence on this target."""
        evidence = [
            item
            for item in card.get(
                "trials",
                [*card.get("supports", []), *card.get("contradictions", [])],
            )
            if item.get("context") == context
        ]
        if not evidence:
            return "untested"
        response = sum(float(item.get("response") or 0.0) for item in evidence)
        response /= len(evidence)
        if response >= MIN_TRANSFER_RESPONSE:
            return "supported"
        if response <= -MIN_TRANSFER_RESPONSE:
            return "contradicted"
        return "unproven"

    @classmethod
    def edit_from(cls, parent, config):
        """Represent a trial as a transferable change from its parent."""
        multipliers = {}
        offsets = {}
        for key in RATIO_PARAMS:
            before = max(1e-12, float(parent.get(key, config[key])))
            multipliers[key] = float(config[key]) / before
        for key in DELTA_PARAMS:
            before = float(parent.get(key, config[key]))
            offsets[key] = float(config[key]) - before
        categorical = {key: config.get(key) for key in CATEGORICAL_PARAMS}
        return {
            "multipliers": multipliers,
            "offsets": offsets,
            "categorical": categorical,
        }

    @classmethod
    def rule_key(cls, edit):
        """Group edits by mechanism and direction rather than exact source values."""
        directions = {}
        for key, value in edit.get("multipliers", {}).items():
            directions[key] = cls.direction(float(value) - 1.0, 0.10)
        for key, value in edit.get("offsets", {}).items():
            directions[key] = cls.direction(
                float(value), DELTA_DIRECTION_EPS[key]
            )
        return cls.fp({
            "mechanism": edit.get("categorical") or {},
            "directions": directions,
        })

    @staticmethod
    def direction(value, epsilon):
        """Avoid treating small numeric variation as a new edit direction."""
        if value > epsilon:
            return "increase"
        if value < -epsilon:
            return "decrease"
        return "hold"

    @classmethod
    def aggregate_edits(cls, evidence):
        """Summarize measured edit magnitudes within one rule."""
        samples = [
            item.get("edit_sample") or {}
            for item in evidence
            if item.get("edit_sample")
        ]
        if not samples:
            return {"multipliers": {}, "offsets": {}, "categorical": {}}
        multipliers = {
            key: median(
                float(sample.get("multipliers", {}).get(key, 1.0))
                for sample in samples
            )
            for key in RATIO_PARAMS
        }
        offsets = {
            key: median(
                float(sample.get("offsets", {}).get(key, 0.0))
                for sample in samples
            )
            for key in DELTA_PARAMS
        }
        categorical = {}
        for key in CATEGORICAL_PARAMS:
            values = [
                sample.get("categorical", {}).get(key)
                for sample in samples
                if sample.get("categorical", {}).get(key) is not None
            ]
            if values:
                counts = Counter(values)
                categorical[key] = sorted(
                    counts,
                    key=lambda value: (-counts[value], str(value)),
                )[0]
        return {
            "multipliers": multipliers,
            "offsets": offsets,
            "categorical": categorical,
        }

    @classmethod
    def refresh(cls, card):
        """Keep the rule's edit, applicability, and status aligned with its evidence."""
        support = card["supports"]
        contra = card["contradictions"]
        classified = support + contra
        mean = sum(item["response"] for item in classified) / max(
            1, len(classified)
        )
        card["score"] = round(mean, 9)
        card["source_contexts"] = sorted(
            {item["context"] for item in support}
        )
        edit_evidence = support or card.get("trials") or []
        card["edit"] = cls.aggregate_edits(edit_evidence)
        context_evidence = support or card.get("trials") or []
        card["applicability"] = cls.aggregate_contexts(context_evidence)
        contexts = set(card["source_contexts"])
        if not support:
            card["status"] = "rejected" if contra else "unproven"
        elif mean <= 0.0:
            card["status"] = "contested"
        else:
            card["status"] = "validated" if len(contexts) > 1 else "supported"

    @classmethod
    def aggregate_contexts(cls, evidence):
        """Describe the observed search conditions supporting a rule."""
        summaries = [
            item.get("context_features") or {}
            for item in evidence
            if item.get("context_features")
        ]
        if not summaries:
            return {}
        output = {}
        for key in (
            "customer_count",
            "customers_per_vehicle",
            "stagnation_fraction",
            "mean_capacity_fill",
        ):
            values = [
                float(item[key]) for item in summaries if item.get(key) is not None
            ]
            output[key] = median(values) if values else None
        return output

    @staticmethod
    def summary(state):
        """Provide comparable context features across instances."""
        n = max(1, int(state.get("customer_count") or 1))
        vehicles = max(1, int(state.get("declared_vehicles") or 1))
        return {
            "customer_count": n,
            "customers_per_vehicle": round(n / vehicles, 6),
            "stagnation_fraction": CVRPSARulerMemory.optional_ratio(
                state.get("stagnation_fraction")
            ),
            "mean_capacity_fill": CVRPSARulerMemory.optional_ratio(
                state.get("mean_capacity_fill")
            ),
        }

    @classmethod
    def row_summary(cls, row, state):
        """Associate evidence with the conditions under which it was measured."""
        if row.get("state_before"):
            return cls.summary(row["state_before"])
        context = row.get("context") or {}
        metrics = row.get("phase_metrics") or {}
        merged = dict(state)
        if context.get("customer_count") is not None:
            merged["customer_count"] = context["customer_count"]
        for key in ("stagnation_fraction", "mean_capacity_fill"):
            if metrics.get(key) is not None:
                merged[key] = metrics[key]
        return cls.summary(merged)

    @staticmethod
    def row_ref(row):
        """Identify each trial so repeated histories do not duplicate evidence."""
        context = (row.get("context") or {}).get("case_context") or "unknown"
        return f"{context}:d{row.get('decision')}c{row.get('candidate_id')}"

    @staticmethod
    def proposal_role(proposal):
        """Associate evidence with its canonical experiment purpose."""
        try:
            return proposal_role(proposal)
        except KeyError:
            return None

    def find_rule_key(self, rule_key):
        """Accumulate evidence for an existing edit pattern."""
        return next(
            (card for card in self.rules if card.get("rule_key") == rule_key),
            None,
        )

    @staticmethod
    def match(source, target):
        """Prioritize rules learned under similar observable conditions."""
        similarities = []
        if source.get("customer_count") and target.get("customer_count"):
            similarities.append(CVRPSARulerMemory.log_similarity(
                source["customer_count"], target["customer_count"]
            ))
        if source.get("customers_per_vehicle") and target.get(
            "customers_per_vehicle"
        ):
            similarities.append(CVRPSARulerMemory.log_similarity(
                source["customers_per_vehicle"], target["customers_per_vehicle"]
            ))
        for key in ("stagnation_fraction", "mean_capacity_fill"):
            left, right = source.get(key), target.get(key)
            if left is not None and right is not None:
                similarities.append(max(0.0, 1.0 - abs(left - right)))
        return sum(similarities) / len(similarities) if similarities else 0.0

    @staticmethod
    def optional_ratio(value):
        """Keep optional trajectory ratios comparable and bounded."""
        if value is None:
            return None
        return min(1.0, max(0.0, float(value)))

    @staticmethod
    def log_similarity(left, right):
        """Compare scale features through relative rather than absolute distance."""
        ratio = max(1e-12, float(right)) / max(1e-12, float(left))
        return max(0.0, 1.0 - abs(math.log(ratio)) / math.log(10.0))

    @staticmethod
    def fp(value):
        """Identify equivalent configurations for duplicate checks."""
        return json.dumps(value, sort_keys=True, default=str)


__all__ = [
    "CATEGORICAL_PARAMS",
    "CVRPSARulerMemory",
    "DELTA_PARAMS",
    "MIN_TRANSFER_RESPONSE",
    "RATIO_PARAMS",
]
