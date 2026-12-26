"""Ordered CVRPLIB cases for the two main experiments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CVRPCase:
    name: str
    path: Path
    bks: int
    paper_scale: int
    cvrplib_id: int
    proven_optimal: bool

    @property
    def official_instance_url(self) -> str:
        return f"https://galgos.inf.puc-rio.br/cvrplib/en/download/instance/{self.cvrplib_id}"

    @property
    def official_bks_url(self) -> str:
        return f"https://galgos.inf.puc-rio.br/cvrplib/en/download/bks/{self.cvrplib_id}"


_ROOT = Path(__file__).resolve().parents[1]
_SCALES = _ROOT / "data" / "cvrplib_autoep_scales"
_STANDARD = _ROOT / "data" / "cvrplib_official_standard"
_X = _ROOT / "data" / "cvrplib_official_x"


def cvrp_pso_main11_panel() -> tuple[CVRPCase, ...]:
    """Keep the original scale order for cross-instance transfer."""
    return (
        CVRPCase("P-n21-k2", _SCALES / "P-n21-k2.vrp", 211, 20, 78, True),
        CVRPCase("E-n22-k4", _STANDARD / "E-n22-k4.vrp", 375, 20, 55, True),
        CVRPCase("B-n50-k7", _SCALES / "B-n50-k7.vrp", 741, 50, 41, True),
        CVRPCase("E-n51-k5", _STANDARD / "E-n51-k5.vrp", 521, 50, 60, True),
        CVRPCase("M-n101-k10", _SCALES / "M-n101-k10.vrp", 820, 100, 70, True),
        CVRPCase("X-n101-k25", _X / "X-n101-k25.vrp", 27591, 100, 158, True),
        CVRPCase("M-n200-k17", _SCALES / "M-n200-k17.vrp", 1275, 200, 74, True),
        CVRPCase("X-n200-k36", _X / "X-n200-k36.vrp", 58578, 200, 179, True),
        CVRPCase("X-n491-k59", _X / "X-n491-k59.vrp", 66483, 500, 225, False),
        CVRPCase("X-n502-k39", _X / "X-n502-k39.vrp", 69226, 500, 226, False),
        CVRPCase("X-n513-k21", _X / "X-n513-k21.vrp", 24201, 500, 227, False),
    )


def cvrp_sa_main11_panel() -> tuple[CVRPCase, ...]:
    """SA uses X-n303-k21 in the ninth position instead of X-n491-k59."""
    extra = CVRPCase("X-n303-k21", _X / "X-n303-k21.vrp", 21736, 200, 201, False)
    return tuple(extra if case.name == "X-n491-k59" else case for case in cvrp_pso_main11_panel())
