"""Code-owned cumulative protocol for TSP simulated annealing."""
from __future__ import annotations

from dataclasses import dataclass

from ruler_core.config_space import CategoricalParam, ConfigSpace, FloatParam


TSP_SA_MAIN_KNOWN_OPTIMA = {
    "eil51": 426,
    "berlin52": 7542,
    "pr76": 108159,
    "rd100": 7910,
    "kroA150": 26524,
    "pr226": 80369,
    "a280": 2579,
    "lin318": 42029,
    "rd400": 15281,
    "pcb442": 50778,
    "att532": 27686,
    "rat575": 6773,
    "u724": 41910,
    "dsj1000": 18659688,
    "pr1002": 259045,
}
TSP_SA_MAIN_INSTANCES = tuple(TSP_SA_MAIN_KNOWN_OPTIMA)
TSP_SA_INSTANCE_INDEX = {name: i for i, name in enumerate(TSP_SA_MAIN_INSTANCES)}


def tsp_sa_control_space() -> ConfigSpace:
    """Parameters that can change after the fixed nearest-neighbour start."""
    return ConfigSpace([
        FloatParam("initial_temperature", 0.05, 100.0, 3.0, log=True, digits=4),
        FloatParam("cooling_rate", 0.95, 0.9995, 0.995, digits=5),
        FloatParam("markov_chain_factor", 0.25, 4.0, 1.0, digits=3),
        FloatParam("reheat_threshold", 0.10, 0.80, 0.40, digits=3),
        FloatParam("reheat_factor", 1.0, 5.0, 3.0, digits=3),
        FloatParam("two_opt_bias", 0.70, 1.0, 1.0, digits=3),
        CategoricalParam("secondary_move", ("relocate", "swap"), "relocate"),
        CategoricalParam("acceptance_mode", ("metropolis", "threshold"), "metropolis"),
    ], profile_name="tsp_sa_cumulative")


@dataclass(frozen=True, slots=True)
class TSPSAProtocol:
    decisions: int = 8
    branch_width: int = 3
    moves_per_node_per_round: int = 50
    initial_solution: str = "nearest"
    schedule_mode: str = "global"
    candidate_neighbor_limit: int = 20
    carry_solver_state: bool = True
    protocol_label: str = "tsp_sa_candidate20_crn_r8_p3_seed0_20260913"

    @property
    def evaluation_state_protocol(self) -> str:
        return (
            "cumulative_selected_child"
            if self.carry_solver_state
            else "independent_round_root_best_observed"
        )

    def phase_iterations(self, dimension: int) -> int:
        return self.moves_per_node_per_round * int(dimension)

    def candidate_neighbor_count(self, dimension: int) -> int:
        return min(self.candidate_neighbor_limit, max(10, round(dimension ** 0.5)))

    def candidate_move_probability(self, dimension: int) -> float:
        return 0.60 + 0.20 * int(dimension) / (int(dimension) + 300.0)


TSP_SA_MAIN_PROTOCOL = TSPSAProtocol(
    protocol_label="tsp_sa_candidate20_main15_r8_p3_seed0_20260918"
)
