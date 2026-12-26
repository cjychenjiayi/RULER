"""Evidence-backed cross-case memory for cumulative TSP-SA."""
from __future__ import annotations

from copy import deepcopy
import json
import math

from .ruler_memory import RulerMemory


MIN_TRANSFER_RESPONSE = 5e-4

# Add evidence-count adjustments on the same score scale as mean response.
SUPPORT_COUNT_WEIGHT = 0.0002
CONTRADICTION_COUNT_WEIGHT = 0.0003
SCORE_DECIMAL_PLACES = 9


class TSPSARulerMemory(RulerMemory):
    def __init__(self):
        """Keep configurations and their measured evidence available across instances."""
        super().__init__()
        self.seen = set()
        self.next_id = 1

    def clear(self):
        """Start a fresh experiment without earlier transfer evidence."""
        self.rules, self.seen, self.next_id = [], set(), 1

    def update(self, history, state):
        """Use completed comparable trials to assess future reuse."""
        context = str(state.get("case_context") or "unknown")
        updates = []
        for row in history or []:
            ref = self.row_ref(row)
            if ref in self.seen:
                # Count each measured trial once, even when history is supplied again.
                continue
            metrics = row.get("phase_metrics") or {}
            if metrics.get("paired_common_random_numbers") is not True:
                continue
            config = deepcopy(row.get("config") or {})
            card = self._find(config)
            if card is None:
                card = {"rule_id": f"TSP-SA-R-{self.next_id:04d}", "config": config, "applicability": self.summary(row.get("state_before") or state), "supports": [], "contradictions": [], "source_contexts": [], "tested_contexts": [], "hypotheses": [], "score": 0.0, "status": "unproven"}
                self.next_id += 1
                self.rules.append(card)
            response = float(metrics.get("paired_best_objective_delta_ratio") or 0.0)
            gain = float(metrics.get("best_length_delta_ratio") or 0.0)
            evidence = {"ref": ref, "context": context, "response": response, "parent_gain": gain, "selected": bool(row.get("selected")), "decision": row.get("decision")}
            # Use comparative response to distinguish reusable evidence from a tie.
            if response >= MIN_TRANSFER_RESPONSE:
                card["supports"].append(evidence)
            elif response <= -MIN_TRANSFER_RESPONSE:
                card["contradictions"].append(evidence)
            card["tested_contexts"] = sorted(set(card["tested_contexts"]) | {context})
            if card["supports"]:
                card["source_contexts"] = sorted(set(card["source_contexts"]) | {item["context"] for item in card["supports"]})
            self._refresh(card)
            self.seen.add(ref)
            updates.append({"ref": ref, "rule_id": card["rule_id"], "status": card["status"]})
        self.rules = sorted((card for card in self.rules if card["status"] != "rejected"), key=lambda card: card["score"], reverse=True)[:10]
        return updates

    def best_transfer(self, state):
        """Choose a historically supported entry for its first test on this target."""
        context, target = str(state.get("case_context") or "unknown"), self.summary(state)
        candidates = []
        for card in self.rules:
            # Propose a first target test rather than repeating a tested transfer entry.
            if card["status"] not in {"supported", "validated"} or context in card["tested_contexts"]:
                continue
            candidate = deepcopy(card)
            candidate["match_score"] = self._match(card["applicability"], target)
            if candidate["match_score"] >= 0.50:
                candidates.append(candidate)
        return max(
            candidates,
            key=lambda card: (card["match_score"], card["score"]),
            default=None,
        )

    @staticmethod
    def summary(state):
        """Describe source and target conditions in a compact comparable form."""
        dimension = max(1, int(state.get("dimension") or 1))
        return {"dimension": dimension, "size": "small" if dimension < 120 else "medium" if dimension < 400 else "large", "stagnation": TSPSARulerMemory._band(state.get("stagnation_fraction"), .3, .75), "motion": TSPSARulerMemory._band(state.get("accepted_rate"), .005, .05)}

    @staticmethod
    def row_ref(row):
        """Link each memory update to its measured solver trial."""
        context = (row.get("context") or {}).get("case_context") or "unknown"
        return f"{context}:d{row.get('decision')}c{row.get('candidate_id')}"

    def _find(self, config):
        """Keep evidence for the same configuration in one entry."""
        fp = self._fp(config)
        return next((card for card in self.rules if self._fp(card["config"]) == fp), None)

    @staticmethod
    def _refresh(card):
        """Use accumulated support and contradiction to assess reuse."""
        support, contra = card["supports"], card["contradictions"]
        mean = sum(item["response"] for item in support + contra) / max(1, len(support) + len(contra))
        # Rank by measured response with small support and contradiction count adjustments.
        card["score"] = round(
            mean + SUPPORT_COUNT_WEIGHT * len(support)
            - CONTRADICTION_COUNT_WEIGHT * len(contra),
            SCORE_DECIMAL_PLACES,
        )
        contexts = {item["context"] for item in support}
        # Distinguish evidence from one source from support across multiple contexts.
        if not support:
            card["status"] = "rejected" if contra else "unproven"
        elif len(contra) >= len(support):
            card["status"] = "contested"
        else:
            card["status"] = "validated" if len(contexts) > 1 else "supported"

    @staticmethod
    def _match(source, target):
        """Prefer entries whose source search conditions resemble the target."""
        scale = max(0.0, 1.0 - abs(math.log(target["dimension"] / source["dimension"])) / math.log(5.0))
        bands = 0.5 * (source["stagnation"] == target["stagnation"]) + 0.5 * (source["motion"] == target["motion"])
        return 0.75 * scale + 0.25 * bands

    @staticmethod
    def _band(value, low, high):
        """Keep state descriptions compact for context comparison."""
        if value is None:
            return "unknown"
        return "low" if float(value) < low else "high" if float(value) > high else "medium"

    @staticmethod
    def _fp(config):
        """Give equivalent configurations the same key for memory lookup."""
        return json.dumps(config, sort_keys=True, default=str)


__all__ = ["MIN_TRANSFER_RESPONSE", "TSPSARulerMemory"]
