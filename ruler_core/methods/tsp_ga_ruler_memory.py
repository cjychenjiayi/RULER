"""Small complete-configuration memory for the exhaustive-2opt TSP RULER."""
from __future__ import annotations

import math

from copy import deepcopy
import json
from typing import Any

from .ruler_memory import RulerMemory

# Keep small measured integer-tour gains available for target-side learning.
MIN_EFFECT = 0.0
MAX_PACKAGES = 6

# Add evidence-count adjustments on the same score scale as mean response.
SELECTED_SUPPORT_WEIGHT = 0.001
SUPPORT_COUNT_WEIGHT = 0.0002
CONTRADICTION_COUNT_WEIGHT = 0.0002
SCORE_DECIMAL_PLACES = 9


def trial_ref(row):
    """Link memory evidence to one identifiable solver trial."""
    context = row.get("context") or {}
    instance = context.get("instance") or "unknown"
    return (
        f"tsp:{instance}:d{int(row.get('decision', -1))}:"
        f"c{int(row.get('candidate_id', -1))}"
    )


class TSPGARulerMemory(RulerMemory):
    """Keep only top full configurations supported by paired three-lane tests."""

    rule_id_field = "package_id"
    support_field = "support_refs"

    def __init__(self):
        """Keep transferable configurations and the evidence needed to assess them."""
        super().__init__()
        self.next_number = 1
        self.seen_refs = set()
        self.current_context = ""
        self.guard_triggered = False
        self._evidence_by_config = {}

    def load(self, packages, *, evidence_archive=None) -> None:
        """Resume an archived memory bank without reusing its configuration identifiers."""
        self.rules = deepcopy(list(packages or []))
        self._evidence_by_config = {
            self._fingerprint(package["config"]): deepcopy(package)
            for package in evidence_archive or []
        }
        self._evidence_by_config.update({
            self._fingerprint(package["config"]): package for package in self.rules
        })
        numbers = []
        for package in self._evidence_by_config.values():
            try:
                numbers.append(int(str(package.get("package_id", "")).rsplit("-", 1)[-1]))
            except ValueError:
                continue
        self.next_number = max(numbers, default=0) + 1

    def evidence_archive(self):
        """Expose retained trial evidence so a checkpoint can resume the same memory state."""
        return deepcopy(list(self._evidence_by_config.values()))

    def clear(self) -> None:
        """Allow a fresh curriculum or a no-memory experiment to start without transfer."""
        self.__init__()

    def begin_context(self, context: str) -> None:
        """Assess a new target while preserving accumulated rule evidence."""
        self.guard_triggered = False
        self.current_context = str(context)
        self.seen_refs.clear()

    def update_from_history(self, history, *, state, update_existing_entries_only: bool, audit):
        """Ground memory updates in actual comparable solver trials."""
        context = self.context_key(state)
        valid_refs = self._valid_batch_refs(history, audit)
        updates = []
        for row in history or []:
            proposal = row.get("proposal") or {}
            if not str(proposal.get("ruler_lane") or "").startswith("tsp_ruler"):
                continue
            ref = trial_ref(row)
            if ref in self.seen_refs or ref not in valid_refs:
                continue
            config = deepcopy(row.get("config") or {})
            package = self._by_config(config)
            if package is None and update_existing_entries_only:
                continue
            if package is None:
                package = self._create_package(
                    config=config,
                    applicability=(
                        proposal.get("applicability")
                        or self.state_summary(row.get("state_before") or state)
                    ),
                )
                self._evidence_by_config[self._fingerprint(config)] = package
            if not any(item is package for item in self.rules):
                self.rules.append(package)
            evidence = self._paired_evidence(row, context)
            bucket = self._classify_response(evidence)
            if bucket == "support_refs" and not package["support_refs"]:
                # Learn the condition from the first supporting trial, not an earlier inconclusive attempt.
                package["applicability"] = deepcopy(
                    proposal.get("applicability")
                    or self.state_summary(row.get("state_before") or state)
                )
            if bucket is not None:
                package[bucket].append(evidence)
            package["tested_contexts"] = sorted(
                set(package.get("tested_contexts") or []) | {context}
            )
            if (
                proposal.get("ruler_lane") == "tsp_ruler_package_validation"
                and proposal.get("explicit_transfer_test") is True
            ):
                package.setdefault("transfer_test_refs", []).append(ref)
                audit.setdefault("transfer_events", []).append({
                    "package_id": package["package_id"],
                    "source_contexts": deepcopy(package["source_contexts"]),
                    "target_context": context,
                    "config": deepcopy(config),
                    "outcome": bucket or "neutral",
                    "paired_response": evidence["paired_response"],
                    "evidence_ref": ref,
                })
            self._refresh(package)
            self.seen_refs.add(ref)
            updates.append({
                "ref": ref,
                "package_id": package["package_id"],
                "bucket": bucket,
            })
        self._retain_supported_packages()
        return updates

    def best_for_state(self, state, *, context: str):
        """Choose a configuration to test or reuse using historical and target evidence."""
        candidates = []
        target = self.state_summary(state)
        for package in self.rules:
            if package.get("status") not in {"supported", "validated"}:
                continue
            match = self._context_match(package["applicability"], target)
            tested_here = context in set(package.get("tested_contexts") or [])
            if tested_here:
                match = max(match, 0.7)
            item = deepcopy(package)
            item["match_score"] = round(match, 6)
            item["needs_transfer_test"] = not tested_here
            item["target_score"] = round(
                self._context_score(package, context),
                9,
            )
            candidates.append(item)
        tested = [item for item in candidates if not item["needs_transfer_test"]]
        if tested:
            # Reuse a transfer once its target response clears the effect threshold.
            target_supported = [
                item for item in tested
                if item["target_score"] > MIN_EFFECT
            ]
            if target_supported:
                return max(
                    target_supported,
                    key=lambda item: (
                        item["target_score"],
                        item.get("score", 0.0),
                        item["match_score"],
                    ),
                )
            if any(item["target_score"] < -MIN_EFFECT for item in tested):
                self.guard_triggered = True
            untested = [item for item in candidates if item["needs_transfer_test"]]
            if untested:
                return max(
                    untested,
                    key=lambda item: (
                        item.get("score", 0.0),
                        item["match_score"],
                    ),
                )
            return None
        return max(
            candidates,
            key=lambda item: (
                item.get("score", 0.0),
                item["match_score"],
            ),
            default=None,
        )

    @staticmethod
    def state_summary(state):
        """Describe the observable search conditions used to compare memory contexts."""
        dimension = max(1, int(state.get("dimension") or 1))
        return {
            "dimension": dimension,
            "size": (
                "small" if dimension < 100
                else "medium" if dimension < 300
                else "large"
            ),
            "stagnation": TSPGARulerMemory._band(
                state.get("stagnation_fraction"), 0.25, 0.65
            ),
            "diversity": TSPGARulerMemory._band(
                state.get("unique_ratio"), 0.35, 0.75
            ),
            "improvement": TSPGARulerMemory._band(
                state.get("recent_improvement_rate"), 0.002, 0.02
            ),
        }

    @staticmethod
    def _refresh(package):
        """Rank configurations by their accumulated evidence for reuse."""
        support = package["support_refs"]
        contra = package["contra_refs"]
        evidence = support + contra
        selected_support = sum(item["selected"] for item in support)
        mean_response = (
            sum(item["paired_response"] for item in evidence) / len(evidence)
            if evidence else 0.0
        )
        package["score"] = round(
            mean_response
            + SELECTED_SUPPORT_WEIGHT * selected_support
            + SUPPORT_COUNT_WEIGHT * len(support)
            - CONTRADICTION_COUNT_WEIGHT * len(contra),
            SCORE_DECIMAL_PLACES,
        )
        source_contexts = {item["context"] for item in support}
        package["source_contexts"] = sorted(source_contexts)
        if support and not contra:
            package["status"] = "validated" if len(source_contexts) > 1 else "supported"
        elif len(support) > len(contra):
            package["status"] = "supported"
        elif support:
            package["status"] = "contested"
        else:
            package["status"] = "rejected"

    def _valid_batch_refs(self, history, audit):
        """Ensure evidence comparisons come from complete, matched solver trials."""
        decisions: dict[int, list[dict[str, Any]]] = {}
        for row in history or []:
            decisions.setdefault(int(row.get("decision", -1)), []).append(row)
        valid = set()
        for decision, rows in decisions.items():
            parents = {
                (
                    (row.get("evaluation_parent") or {}).get("protocol"),
                    (row.get("evaluation_parent") or {}).get("evaluations"),
                    (row.get("evaluation_parent") or {}).get("best_objective"),
                    (row.get("evaluation_parent") or {}).get("phase_seed"),
                )
                for row in rows
            }
            metrics_valid = all(
                (row.get("phase_metrics") or {}).get("paired_common_random_numbers") is True
                and (row.get("phase_metrics") or {}).get("paired_randomization_protocol") == "matched_phase_seed"
                and (row.get("phase_metrics") or {}).get("paired_best_length_delta_ratio") is not None
                for row in rows
            )
            if len(rows) == 3 and len(parents) == 1 and metrics_valid:
                valid.update(trial_ref(row) for row in rows)
            elif any(str((row.get("proposal") or {}).get("ruler_lane") or "").startswith("tsp_ruler") for row in rows):
                rejected = {
                    "decision": decision,
                    "row_count": len(rows),
                    "same_parent": len(parents) == 1,
                    "paired_metrics_valid": metrics_valid,
                }
                if rejected not in audit.setdefault("rejected_batches", []):
                    audit["rejected_batches"].append(rejected)
        return valid

    def _by_config(self, config):
        """Keep evidence for the same configuration together instead of duplicating cards."""
        fingerprint = self._fingerprint(config)
        active = next(
            (package for package in self.rules if self._fingerprint(package["config"]) == fingerprint),
            None,
        )
        return active if active is not None else self._evidence_by_config.get(fingerprint)

    @staticmethod
    def _context_score(package, context: str) -> float:
        """Assess a configuration's accumulated evidence on the current target."""
        support = [
            item for item in package.get("support_refs") or []
            if item.get("context") == context
        ]
        contra = [
            item for item in package.get("contra_refs") or []
            if item.get("context") == context
        ]
        evidence = support + contra
        if not evidence:
            return 0.0
        return (
            sum(float(item["paired_response"]) for item in evidence) / len(evidence)
            + SELECTED_SUPPORT_WEIGHT * sum(bool(item.get("selected")) for item in support)
            + SUPPORT_COUNT_WEIGHT * len(support)
            - CONTRADICTION_COUNT_WEIGHT * len(contra)
        )

    @staticmethod
    def _band(value, low, high):
        """Provide a compact description of an observable state for context matching."""
        if value is None:
            return "unknown"
        value = float(value)
        return "low" if value < low else "high" if value > high else "medium"

    @staticmethod
    def _fingerprint(config):
        """Give equivalent configurations the same key for lookup and duplicate checks."""
        return json.dumps(config, sort_keys=True, default=str)

    @staticmethod
    def context_key(state):
        """Keep evidence from different instances distinguishable in memory."""
        return f"tsp:{state.get('instance') or 'unknown'}"

    def _create_package(self, *, config, applicability):
        """Provide a record in which a configuration can accumulate testable evidence."""
        package = {
            "schema_version": 1,
            "package_id": f"TSP-P-{self.next_number:04d}",
            "config": deepcopy(config),
            "applicability": deepcopy(applicability),
            "support_refs": [],
            "contra_refs": [],
            "source_contexts": [],
            "tested_contexts": [],
            "transfer_test_refs": [],
            "score": 0.0,
            "status": "unproven",
        }
        self.next_number += 1
        return package

    @staticmethod
    def _paired_evidence(row, context):
        """Retain the measured response and trial reference needed to assess a configuration."""
        metrics = row.get("phase_metrics") or {}
        return {
            "ref": trial_ref(row),
            "context": context,
            "decision": int(row.get("decision", -1)),
            "candidate_id": int(row.get("candidate_id", -1)),
            "selected": bool(row.get("selected")),
            "paired_response": float(metrics["paired_best_length_delta_ratio"]),
            "paired_outcome": str(metrics.get("paired_outcome") or "unknown"),
            "protocol": "same_parent_same_rng_three_lane",
        }

    @staticmethod
    def _classify_response(evidence):
        """Distinguish support, contradiction, and inconclusive responses for memory updates."""
        response = evidence["paired_response"]
        if response > MIN_EFFECT:
            return "support_refs"
        if response < -MIN_EFFECT:
            return "contra_refs"
        return None

    @staticmethod
    def _context_match(source, target):
        """Prioritize memory whose source conditions resemble the current search."""
        source_dimension = max(1, int(source.get("dimension") or 1))
        target_dimension = max(1, int(target.get("dimension") or 1))
        scale = max(
            0.0,
            1.0
            - abs(math.log(target_dimension / source_dimension)) / math.log(3.0),
        )
        keys = ("stagnation", "diversity", "improvement")
        state = sum(source.get(key) == target.get(key) for key in keys) / len(keys)
        return 0.7 * scale + 0.3 * state

    def _retain_supported_packages(self):
        """Bound memory size while retaining configurations with supporting evidence."""
        viable = [
            package
            for package in self.rules
            if package.get("status") in {"supported", "validated"}
        ]
        self.rules = sorted(
            viable,
            key=lambda package: (
                package.get("score", 0.0),
                len(package.get("support_refs") or []),
            ),
            reverse=True,
        )[:MAX_PACKAGES]


__all__ = [
    "MAX_PACKAGES",
    "MIN_EFFECT",
    "TSPGARulerMemory",
    "trial_ref",
]
