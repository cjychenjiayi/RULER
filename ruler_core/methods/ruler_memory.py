"""Shared rule storage and evidence-grounded annotations for RULER."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy


class RulerMemory(ABC):
    """Own common storage operations; subclasses own evidence and transfer policy."""

    rule_id_field = "rule_id"
    support_field = "supports"

    def __init__(self):
        self.rules = []

    def find_rule(self, rule_id):
        return next(
            (rule for rule in self.rules if rule.get(self.rule_id_field) == rule_id),
            None,
        )

    def attach_hypotheses(self, hypotheses):
        """Attach summaries only to rules whose own supporting trials are cited."""
        attached = []
        for hypothesis in list(hypotheses or [])[:2]:
            card = self.find_rule(hypothesis.get("rule_id"))
            if card is None:
                continue
            supported_refs = {item["ref"] for item in card.get(self.support_field, [])}
            refs = hypothesis.get("evidence_refs")
            if (not isinstance(refs, list) or not refs
                    or not all(isinstance(ref, str) for ref in refs)
                    or not set(refs) <= supported_refs):
                continue
            if card[self.rule_id_field] not in attached:
                card["hypotheses"] = []
                attached.append(card[self.rule_id_field])
            card["hypotheses"].append(deepcopy(hypothesis))
        return attached

    @abstractmethod
    def clear(self):
        """Clear rules and all algorithm-specific evidence and context state."""
