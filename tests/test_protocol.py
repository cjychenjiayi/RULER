"""Unit tests for trial selection, configuration validation and response scoring."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from experiments.protocols.cvrp_pso import MAIN11_R8_PROTOCOL
from experiments.routing_online_core import _budget_state, _propose, median_responses, phase_seed
from ruler_core.config_space import ConfigSpace, FloatParam
from ruler_core.methods.baselines.smac import OnlineSMACController
from verify import check_budget, check_rounds, win_tie_loss


class TrialTests(unittest.TestCase):
    def test_pso_reports_the_probe_budget_to_the_planner(self):
        protocol = MAIN11_R8_PROTOCOL
        self.assertEqual(_budget_state(protocol, 0, 32)["phase_iterations"], 60)
        self.assertEqual(protocol.metadata()["phase_evaluations"], 60)

    def test_pso_checks_trial_budgets_even_when_totals_match(self):
        history = [
            dict(decision=i // 3, candidate_id=i % 3, selected=i % 3 == 0,
                 state_before={}, evaluation_parent={"evaluations": 32},
                 phase_metrics=dict(phase_evaluations=60, intensifier_iterations=30))
            for i in range(24)
        ]
        for winner in history[::3]:
            winner["selected_state_commit"] = dict(
                probe_evaluations=60, commit_evaluations=180,
                commit_phase_metrics=dict(phase_evaluations=180, intensifier_iterations=90),
            )
        row = dict(instance="test", history=history, branch_width=3,
                   purchased_iterations=2912, selected_iterations=1952,
                   purchased_intensifier_iterations=1440)
        check_budget(row, "cvrp_pso", 3)
        history[1]["phase_metrics"]["phase_evaluations"] = 59
        with self.assertRaisesRegex(ValueError, "candidate 1"):
            check_budget(row, "cvrp_pso", 3)
        history[1]["phase_metrics"]["phase_evaluations"] = 60
        history[-3]["selected_state_commit"]["commit_phase_metrics"]["intensifier_iterations"] = 89
        with self.assertRaisesRegex(ValueError, "continuation budget"):
            check_budget(row, "cvrp_pso", 3)

    def test_paired_costs_require_matching_panels(self):
        run = ("tsp_sa", "ruler", {"a": 9, "b": 10, "c": 11})
        baseline = ("tsp_sa", "qmc", {"a": 10, "b": 10, "c": 10})
        self.assertEqual(win_tie_loss(run, baseline), (1, 1, 1))
        with self.assertRaises(ValueError):
            win_tie_loss(run, ("tsp_sa", "qmc", {"a": 10, "c": 10}))
        with self.assertRaises(ValueError):
            win_tie_loss(run, ("tsp_ga", "qmc", baseline[2]))

    def test_smac_repeated_trial_keeps_its_configuration(self):
        space = ConfigSpace([FloatParam("x", 0, 1, 0.5)])
        controller = Mock(spec=OnlineSMACController)
        controller.preserve_proposal_identity = OnlineSMACController.preserve_proposal_identity
        controller.propose.return_value = [{"config": {"x": 0.8}}] * 2
        trials = _propose(
            controller=controller, history=[], batch_size=3, state={},
            current_config=space.default_config(), config_space=space,
            budget_state={}, task_description="",
            benchmark=SimpleNamespace(config_space=space),
            parent_config=space.default_config(), include_parent_anchor=True,
        )
        self.assertEqual([t["config"]["x"] for t in trials], [0.8, 0.8, 0.5])
        self.assertEqual(trials[-1]["purpose"], "parent_anchor")

    def test_pso_continues_from_commit_not_probe(self):
        trials = []
        for decision, start in enumerate((100, 90)):
            seed = phase_seed(0, decision)
            trials.append({
                "evaluation_parent": {"phase_seed": seed, "best_objective": start},
                "selected": True, "candidate_id": 0, "state_after": {"best_cost": start - 5},
                "selected_state_commit": {
                    "commit_seed": seed + 97, "probe_candidate_id": 0,
                    "probe_best_cost": start - 5, "committed_best_cost": start - 10,
                },
            })
        row = dict(instance="test", initial_objective=100, best_objective=80, seed=0, history=trials)
        check_rounds(row, "cvrp_pso", 1)
        trials[1]["evaluation_parent"]["best_objective"] = 95
        with self.assertRaisesRegex(ValueError, "parent objective"):
            check_rounds(row, "cvrp_pso", 1)

    def test_median_response_preserves_candidate_order(self):
        self.assertEqual(list(median_responses([110, 90, 100])), [(-10, -0.1), (10, 0.1), (0, 0)])

    def test_nonfinite_parameter_cannot_reach_solver(self):
        param = FloatParam("x", 0, 1, 0.5)
        for value in ("nan", float("inf"), float("-inf")):
            self.assertTrue(param.validate(value))
            repaired, notes = param.repair(value)
            self.assertEqual(repaired, param.default)
            self.assertTrue(notes)
