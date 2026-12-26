"""Fixed cumulative-incumbent contract for the ordered TSP transfer panel."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TSPGACumulativeProtocol:
    decisions: int = 8
    phase_evaluations: int = 120
    branch_width: int = 3
    paired_branch_rng: bool = True
    controller_scope: str = "domain"
    carry_solver_state: bool = True
    instance_order: str = "given"
    reference_blind_planning: bool = True
    tsp_local_search_backend: str = "full_delta_jit"
    tsp_action_profile: str = "exhaustive2opt"
    tsp_initialization_profile: str = "autoep_multistart10"
    protocol_label: str = "tsp_ga_exhaustive2opt_cumulative_crn_r8_p3_20260911"

    @property
    def purchased_evaluations(self) -> int:
        return 80 + self.decisions * self.branch_width * self.phase_evaluations

    @property
    def selected_evaluations(self) -> int:
        phases = self.decisions if self.carry_solver_state else 1
        return 80 + phases * self.phase_evaluations

    @property
    def evaluation_state_protocol(self) -> str:
        return (
            "cumulative_selected_child"
            if self.carry_solver_state
            else "independent_round_root_best_observed"
        )

    @property
    def phase_iterations(self) -> int:
        return self.phase_evaluations
