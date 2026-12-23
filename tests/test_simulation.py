"""Focused checks for the BanditLabs simulation engine."""

import math
import unittest

import numpy as np

from banditlabs.simulation import (
    ArenaSession,
    ArenaStore,
    BanditAlgorithm,
    ConfigError,
    normalize_params,
    run_benchmark,
    run_drift_experiment,
)


def make_algorithm(name, params, runs=1, arms=3, seed=1):
    return BanditAlgorithm(name, normalize_params(name, params), name, runs, arms, np.random.default_rng(seed))


class AlgorithmRuleTests(unittest.TestCase):
    def test_epsilon_greedy_sample_and_constant_updates(self):
        sample = make_algorithm("epsilon_greedy", {"epsilon": 0.0, "step_size": "sample"})
        actions = np.array([0])
        sample.update(actions, np.array([2.0]), step=1)
        sample.update(actions, np.array([4.0]), step=2)
        self.assertAlmostEqual(float(sample.values[0, 0]), 3.0)
        self.assertEqual(int(sample.counts[0, 0]), 2)
        self.assertAlmostEqual(float(sample.values[0, 1]), 0.0)

        constant = make_algorithm("epsilon_greedy", {"epsilon": 0.0, "step_size": "constant", "alpha": 0.25})
        constant.update(actions, np.array([2.0]), step=1)
        constant.update(actions, np.array([4.0]), step=2)
        # 0 + 0.25 * (2 - 0) = 0.5, then 0.5 + 0.25 * (4 - 0.5) = 1.375
        self.assertAlmostEqual(float(constant.values[0, 0]), 1.375)

    def test_gradient_update_matches_softmax_gradient(self):
        algo = make_algorithm("gradient", {"alpha": 0.1, "baseline": False}, arms=3)
        before = algo.policy.copy()
        algo.update(np.array([0]), np.array([1.0]), step=1)
        expected_arm0 = 0.1 * (1.0 - before[0, 0])
        expected_other = 0.1 * (0.0 - before[0, 1])
        self.assertAlmostEqual(float(algo.preferences[0, 0]), expected_arm0)
        self.assertAlmostEqual(float(algo.preferences[0, 1]), expected_other)
        self.assertAlmostEqual(float(np.sum(algo.policy[0])), 1.0)
        self.assertGreater(float(algo.policy[0, 0]), float(before[0, 0]))

    def test_optimistic_first_pulls_cover_every_arm_once(self):
        arms = 6
        runs = 12
        algo = make_algorithm("optimistic", {"initial_value": 5.0, "alpha": 0.1}, runs=runs, arms=arms)
        seen = [set() for _ in range(runs)]
        for step in range(1, arms + 1):
            actions = algo.select(step)
            for run, action in enumerate(actions):
                seen[run].add(int(action))
            algo.update(actions, np.full(runs, -1.0), step)
        for run in range(runs):
            self.assertEqual(seen[run], set(range(arms)))

    def test_ucb_pulls_each_untried_arm_first(self):
        arms = 5
        runs = 8
        algo = make_algorithm("ucb", {"c": 2.0, "step_size": "sample"}, runs=runs, arms=arms)
        seen = [set() for _ in range(runs)]
        for step in range(1, arms + 1):
            actions = algo.select(step)
            for run, action in enumerate(actions):
                seen[run].add(int(action))
            algo.update(actions, np.zeros(runs), step)
        for run in range(runs):
            self.assertEqual(seen[run], set(range(arms)))
        # With every arm tried once, the next selection must be a valid arm index.
        next_actions = algo.select(arms + 1)
        self.assertTrue(np.all((next_actions >= 0) & (next_actions < arms)))


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "environment": "normal",
            "arms": 4,
            "steps": 60,
            "runs": 5,
            "seed": 12,
            "drift": False,
            "drift_std": 0.01,
            "algorithms": [
                {"name": "epsilon_greedy", "params": {"epsilon": 0.1}},
                {"name": "optimistic", "params": {"initial_value": 5.0, "alpha": 0.1}},
                {"name": "ucb", "params": {"c": 2.0}},
                {"name": "gradient", "params": {"alpha": 0.1, "baseline": True}},
            ],
        }

    def test_benchmark_is_deterministic_and_well_formed(self):
        first = run_benchmark(self.base)
        second = run_benchmark(self.base)
        self.assertEqual(len(first["results"]), 4)
        self.assertEqual(len(first["x"]), 60)
        self.assertEqual(first["regret_x"][0], 0)
        self.assertEqual(first["regret_x"][-1], 60)
        self.assertEqual(first["config"]["window"], 6)
        self.assertEqual([row["label"] for row in first["results"]], [row["label"] for row in second["results"]])
        for a, b in zip(first["results"], second["results"]):
            self.assertEqual(a["avg_reward"], b["avg_reward"])
            self.assertEqual(a["cumulative_regret"], b["cumulative_regret"])
            self.assertGreaterEqual(a["cumulative_regret"], 0.0)
            self.assertRegex(a["label"], r"ε-greedy|Optimistic|UCB|Gradient")
            self.assertEqual(len(a["series"]["avg_reward"]), 60)
            self.assertEqual(len(a["arm_snapshot"]["values"]), 4)
        self.assertIn("cumulative regret", first["insight"])

    def test_bernoulli_rewards_are_bounded(self):
        cfg = dict(self.base, environment="bernoulli", algorithms=[{"name": "epsilon_greedy", "params": {"epsilon": 0.2}}])
        result = run_benchmark(cfg)
        row = result["results"][0]
        # Average reward must stay within the [0, 1] reward support.
        self.assertGreaterEqual(row["avg_reward"], 0.0)
        self.assertLessEqual(row["avg_reward"], 1.0)
        self.assertEqual(result["config"]["environment"], "bernoulli")

    def test_drift_experiment_returns_all_rules_and_a_path(self):
        result = run_drift_experiment({"environment": "normal", "steps": 120, "runs": 4, "seed": 7, "drift_std": 0.01})
        labels = [row["label"] for row in result["results"]]
        self.assertEqual(len(labels), 5)
        self.assertIn("ε-greedy · sample average", labels)
        self.assertIn("ε-greedy · constant α", labels)
        self.assertEqual(len(result["path"]["arms"]), 10)
        self.assertEqual(result["path"]["x"][0], 1)
        finals = [arm["final"] for arm in result["path"]["arms"]]
        self.assertGreater(max(finals) - min(finals), 0.01)
        self.assertEqual(result["path"]["final_best_arm"], int(np.argmax(finals)))
        self.assertIn("tracking", result)
        self.assertEqual(result["config"]["drift"], True)

    def test_drift_changes_arenas_true_means(self):
        session = ArenaSession({
            "algorithm": "ucb",
            "params": {"c": 2.0, "step_size": "constant", "alpha": 0.1},
            "environment": "normal",
            "arms": 6,
            "drift": True,
            "drift_std": 0.05,
            "seed": 5,
        })
        initial = session.snapshot()["true_means"]
        self.assertEqual(initial, [0.0] * 6)
        snap = session.step(12)
        self.assertEqual(snap["t"], 12)
        self.assertEqual(sum(snap["counts"]), 12)
        self.assertNotEqual(snap["true_means"], [0.0] * 6)
        self.assertEqual(len(snap["curve"]["step"]), 12)

    def test_arena_store_expires_old_sessions(self):
        store = ArenaStore(max_sessions=2)
        first = store.create({"algorithm": "epsilon_greedy", "params": {}, "seed": 1})
        store.create({"algorithm": "optimistic", "params": {}, "seed": 2})
        store.create({"algorithm": "ucb", "params": {}, "seed": 3})
        with self.assertRaises(KeyError):
            store.get(first.id)

    def test_arena_snapshot_is_json_serializable(self):
        import json
        session = ArenaSession({"algorithm": "gradient", "params": {"alpha": 0.1}, "arms": 5, "seed": 3})
        snap = session.step(4)
        encoded = json.dumps(snap)
        self.assertIn("signal_values", encoded)
        self.assertEqual(snap["signal"], "policy")
        self.assertAlmostEqual(sum(snap["signal_values"]), 1.0, places=3)


class ValidationTests(unittest.TestCase):
    def test_rejects_bad_settings(self):
        bad_configs = [
            {"algorithm": "nope"},
            {"algorithm": "epsilon_greedy", "arms": 1},
            {"algorithm": "epsilon_greedy", "params": {"epsilon": 2}},
            {"algorithm": "ucb", "params": {"c": -1}},
            {"algorithm": "gradient", "params": {"alpha": 0}},
            {"algorithm": "epsilon_greedy", "seed": -5},
        ]
        for config in bad_configs:
            with self.assertRaises(ConfigError, msg=str(config)):
                ArenaSession(config)

    def test_benchmark_requires_at_least_one_algorithm(self):
        with self.assertRaises(ConfigError):
            run_benchmark({"algorithms": [], "steps": 100})

    def test_benchmark_rejects_excessive_horizon(self):
        with self.assertRaises(ConfigError):
            run_benchmark({"algorithms": [{"name": "ucb", "params": {}}], "steps": 20001})


if __name__ == "__main__":
    unittest.main()
