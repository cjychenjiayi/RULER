"""Code-owned cumulative protocol for CVRP simulated annealing."""
from __future__ import annotations

from dataclasses import dataclass

from experiments.cvrp_panel import cvrp_sa_main11_panel
from ruler_core.config_space import CategoricalParam, ConfigSpace, FloatParam


CVRP_SA_INSTANCES = tuple(case.name for case in cvrp_sa_main11_panel())
CVRP_SA_INSTANCE_INDEX = {
    name: index for index, name in enumerate(CVRP_SA_INSTANCES)
}

def cvrp_sa_control_space() -> ConfigSpace:
    """Parameters that affect an already initialized CVRP-SA trajectory."""
    return ConfigSpace([
        FloatParam("initial_temperature", 0.1, 100.0, 3.0, log=True, digits=4),
        FloatParam("cooling_rate", 0.95, 0.9995, 0.995, digits=5),
        FloatParam("markov_chain_factor", 0.5, 8.0, 1.0, digits=3),
        FloatParam("reheat_threshold", 0.10, 0.80, 0.40, digits=3),
        FloatParam("reheat_factor", 1.0, 5.0, 2.0, digits=3),
        FloatParam("target_fill", 0.75, 1.0, 0.98, digits=3),
        CategoricalParam("split_policy", ("greedy", "target_fill"), "greedy"),
        CategoricalParam(
            "move_mix",
            ("mostly_reverse", "balanced", "mostly_relocate", "mostly_swap"),
            "mostly_relocate",
        ),
        CategoricalParam("acceptance_mode", ("metropolis", "threshold"), "metropolis"),
    ], profile_name="cvrp_sa_cumulative")


@dataclass(frozen=True, slots=True)
class CVRPSAProtocol:
    decisions: int = 8
    branch_width: int = 3
    moves_per_customer_per_round: int = 20
    initial_solution: str = "sweep"
    schedule_mode: str = "global"
    candidate_neighbor_count: int = 20
    candidate_move_probability: float = 0.80
    intensifier: str = "pyvrp_ils"
    intensifier_iterations_per_lane: int = 300
    intensifier_bootstrap_iterations: int = 0
    carry_solver_state: bool = True
    protocol_label: str = "cvrp_sa_ils300_main11_r8_p3_seed0_ruler_schema31"

    @property
    def evaluation_state_protocol(self) -> str:
        return (
            "cumulative_selected_child"
            if self.carry_solver_state
            else "independent_round_root_best_observed"
        )

    def phase_iterations(self, customer_count: int) -> int:
        return self.moves_per_customer_per_round * int(customer_count)


CVRP_SA_PROTOCOL = CVRPSAProtocol()
