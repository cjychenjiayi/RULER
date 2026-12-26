"""Fixed full-coverage TSPLIB protocol for cumulative TSP-GA control."""
from __future__ import annotations

from types import MappingProxyType

from experiments.protocols.tsp_ga_transfer_cumulative import TSPGACumulativeProtocol


# All locally available symmetric TSPLIB cases with proven optima. The order is
# fixed by dimension, then name, so transfer proceeds from small to large cases.
TSP_FULL_KNOWN_OPTIMA = MappingProxyType({
    "burma14": 3323,
    "ulysses16": 6859,
    "ulysses22": 7013,
    "att48": 10628,
    "eil51": 426,
    "berlin52": 7542,
    "st70": 675,
    "eil76": 538,
    "pr76": 108159,
    "gr96": 55209,
    "rat99": 1211,
    "kroA100": 21282,
    "kroB100": 22141,
    "kroC100": 20749,
    "kroD100": 21294,
    "kroE100": 22068,
    "rd100": 7910,
    "eil101": 629,
    "lin105": 14379,
    "pr107": 44303,
    "pr124": 59030,
    "bier127": 118282,
    "ch130": 6110,
    "pr136": 96772,
    "gr137": 69853,
    "pr144": 58537,
    "ch150": 6528,
    "kroA150": 26524,
    "kroB150": 26130,
    "pr152": 73682,
    "u159": 42080,
    "rat195": 2323,
    "d198": 15780,
    "kroA200": 29368,
    "kroB200": 29437,
    "gr202": 40160,
    "ts225": 126643,
    "tsp225": 3916,
    "pr226": 80369,
    "gr229": 134602,
    "gil262": 2378,
    "pr264": 49135,
    "a280": 2579,
    "pr299": 48191,
    "lin318": 42029,
    "linhp318": 41345,
    "rd400": 15281,
    "fl417": 11861,
    "gr431": 171414,
    "pr439": 107217,
    "pcb442": 50778,
    "d493": 35002,
    "att532": 27686,
    "ali535": 202339,
    "u574": 36905,
    "rat575": 6773,
    "p654": 34643,
    "d657": 48912,
    "gr666": 294358,
    "u724": 41910,
    "rat783": 8806,
    "dsj1000": 18659688,
    "pr1002": 259045,
})

TSP_FULL_INSTANCES = tuple(TSP_FULL_KNOWN_OPTIMA)
TSP_GA_FULL_PROTOCOL = TSPGACumulativeProtocol(
    protocol_label="tsp_ga_exhaustive2opt_cumulative_crn_full63_seed0_final_20260912"
)
