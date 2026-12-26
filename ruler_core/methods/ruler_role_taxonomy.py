"""The four experimental roles shared by all RULER controllers."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


CANONICAL_RULER_ROLES = (
    "memory_validation",
    "guided_improvement",
    "mechanism_contrast",
    "coverage_exploration",
)

# Anchors and commits are protocol operations, not experimental roles.
CONTROL_LANES = frozenset({
    "parent_anchor", "paired_anchor", "incumbent_anchor",
    "parent_anchor_contrast", "reserved_parent_anchor",
    "selected_state_commit", "incumbent_continuation", "budget_commit",
})


def validate_role(value: Any) -> str:
    """Check a role name without inferring it from action descriptions."""
    name = str(value or "")
    if name not in CANONICAL_RULER_ROLES:
        raise KeyError(f"unknown RULER role: {value!r}")
    return name


def proposal_role(proposal: Mapping[str, Any]) -> str | None:
    """Require each experimental candidate to state its role explicitly."""
    role = proposal.get("role")
    if role not in (None, ""):
        if role not in CANONICAL_RULER_ROLES:
            raise KeyError(f"invalid explicit RULER role: {role!r}")
        return role
    if any(proposal.get(key) in CONTROL_LANES
           for key in ("purpose", "ruler_lane", "allocation_role")):
        return None
    raise KeyError("proposal contains no explicit RULER role")


def empty_role_counts() -> dict[str, int]:
    """Include all four roles even when some have not yet been allocated."""
    return dict.fromkeys(CANONICAL_RULER_ROLES, 0)


def record_proposal_roles(
    proposals: list[dict[str, Any]], counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Count experimental allocations separately from protocol operations."""
    for proposal in proposals:
        role = proposal_role(proposal)
        if role is not None:
            counts[role] = int(counts.get(role, 0)) + 1
    return proposals


__all__ = [
    "CANONICAL_RULER_ROLES", "CONTROL_LANES", "validate_role",
    "empty_role_counts", "proposal_role", "record_proposal_roles",
]
