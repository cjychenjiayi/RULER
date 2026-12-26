"""Ordered problem instances and the configuration space shared by all methods."""
from pathlib import Path

import numpy as np

from ..solvers.cvrp_sa import load_cvrplib
from ..solvers.tsp_sa import load_tsplib


def tsp_path(name):
    return Path(__file__).resolve().parents[2] / "data" / "tsplib_pool" / f"{name}.tsp"


class Benchmark:
    def __init__(self, instances, config_space):
        self.instances = instances
        self.config_space = config_space
        self.default_config = config_space.default_config()
        self.rng = np.random.RandomState(0)

    def sample_config(self):
        return self.config_space.sample(self.rng)

    @classmethod
    def tsp(cls, names, config_space):
        return cls({name: load_tsplib(tsp_path(name)) for name in names}, config_space)

    @classmethod
    def cvrp(cls, cases, config_space):
        return cls({case.name: load_cvrplib(case.path) for case in cases}, config_space)
