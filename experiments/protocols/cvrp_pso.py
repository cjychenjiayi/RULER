"""Probe and continuation budgets for CVRP PSO with ILS."""
from __future__ import annotations

from dataclasses import dataclass

from experiments.cvrp_panel import cvrp_pso_main11_panel


@dataclass(frozen=True, slots=True)
class CVRPPSOProtocol:
    instances: tuple[str, ...] = tuple(case.name for case in cvrp_pso_main11_panel())
    decisions: int = 8
    probe_evaluations: int = 60
    selected_commit_evaluations: int = 180
    branch_width: int = 3
    pso_common_random_numbers: bool = True
    pso_include_parent_anchor: bool = True
    pso_intensifier: str = "pyvrp_ils"
    pso_intensifier_ratio: float = 0.5
    pso_intensifier_bootstrap_iterations: int = 0
    controller_scope: str = "domain"
    carry_solver_state: bool = True
    protocol_label: str = "cvrp_pso2opt_main11_r8_p3_probe60_commit180_seed0_20260918"

    @property
    def phase_iterations(self) -> int:
        return self.probe_evaluations

    def metadata(self) -> dict[str, object]:
        return {
            "protocol_label": self.protocol_label,
            "instances": list(self.instances),
            "decisions": self.decisions,
            "phase_evaluations": self.probe_evaluations,
            "probe_evaluations": self.probe_evaluations,
            "selected_commit_evaluations": self.selected_commit_evaluations,
            "requested_branch_width": self.branch_width,
            "evaluation_state_protocol": self.evaluation_state_protocol,
            "probe_tie_break": (
                "best_cost_then_population_progress_then_seeded_tie"
            ),
            "route_decoder": "capacity_greedy_with_branch_local_injected_routes",
            "fleet_semantics": "fixed_k_for_classic_sets_minimum_k_for_uchoa_x",
            "pso_common_random_numbers": self.pso_common_random_numbers,
            "pso_randomization_protocol": (
                "matched_phase_seed"
                if self.pso_common_random_numbers
                else "candidate_specific_phase_seed"
            ),
            "pso_include_parent_anchor": self.pso_include_parent_anchor,
            "pso_intensifier": self.pso_intensifier,
            "pso_intensifier_ratio": self.pso_intensifier_ratio,
            "pso_intensifier_bootstrap_iterations": (
                self.pso_intensifier_bootstrap_iterations
            ),
            "reference_blind_planning": True,
            "planner_reference_visibility": "hidden_posthoc_only",
            "posthoc_reference_required": True,
            "controller_scope": self.controller_scope,
            "rule_memory_protocol": (
                "domain_transfer_with_extra_llm_summary_for_ruler"
                if self.controller_scope == "domain" else "instance_scope"
            ),
        }

    @property
    def evaluation_state_protocol(self) -> str:
        return (
            "paired_probe_then_selected_state_commit"
            if self.carry_solver_state
            else "independent_round_root_probe_commit_best_observed"
        )


MAIN11_R8_PROTOCOL = CVRPPSOProtocol()
