"""BanditLabs simulation engine.

The module implements the four classic multi-armed bandit strategies from
Sutton & Barto, Chapter 2, on stationary and drifting testbeds.

Vectorised functions run many independent bandit problems at once. The same
update rules are used by the live arena (one problem per episode), the Monte
Carlo benchmark, and the drift experiment.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

ALGORITHM_LABELS: dict[str, str] = {
    "epsilon_greedy": "ε-greedy",
    "optimistic": "Optimistic initial values",
    "ucb": "UCB",
    "gradient": "Gradient bandit",
}

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "epsilon_greedy": {"epsilon": 0.1, "step_size": "sample", "alpha": 0.1},
    "optimistic": {"initial_value": 5.0, "alpha": 0.1},
    "ucb": {"c": 2.0, "step_size": "sample", "alpha": 0.1},
    "gradient": {"alpha": 0.1, "baseline": True},
}

ALGORITHM_NAMES = tuple(ALGORITHM_LABELS)
ENVIRONMENTS = ("normal", "bernoulli")
STEP_SIZES = ("sample", "constant")

MAX_SESSIONS = 64


class ConfigError(ValueError):
    """Raised when an API request contains an invalid simulation setting."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _pick(value: Any, allowed: tuple[str, ...], label: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ConfigError(f"{label} must be one of: {', '.join(allowed)}.")
    return value


def _int_in(value: Any, label: str, lo: int, hi: int, default: int | None = None) -> int:
    if value is None and default is not None:
        value = default
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"{label} must be a whole number between {lo} and {hi}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a whole number between {lo} and {hi}.") from exc
    if not math.isfinite(number) or abs(number - round(number)) > 1e-9:
        raise ConfigError(f"{label} must be a whole number between {lo} and {hi}.")
    number = int(round(number))
    if number < lo or number > hi:
        raise ConfigError(f"{label} must be between {lo} and {hi}.")
    return number


def _float_in(value: Any, label: str, lo: float, hi: float, default: float | None = None) -> float:
    if value is None and default is not None:
        value = default
    if isinstance(value, bool) or value is None:
        raise ConfigError(f"{label} must be a number between {lo:g} and {hi:g}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a number between {lo:g} and {hi:g}.") from exc
    if not math.isfinite(number) or number < lo or number > hi:
        raise ConfigError(f"{label} must be between {lo:g} and {hi:g}.")
    return number


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ConfigError("A switch value must be true or false.")


def _seed(value: Any, default: int = 42) -> int:
    return _int_in(value, "Seed", 0, 4_294_967_295, default=default)


def _list(value: Any, label: str, lo: int, hi: int) -> list[Any]:
    if not isinstance(value, list) or not lo <= len(value) <= hi:
        raise ConfigError(f"{label} must contain between {lo} and {hi} items.")
    return value


# ---------------------------------------------------------------------------
# Algorithm parameters
# ---------------------------------------------------------------------------


def normalize_params(name: str, raw: Any) -> dict[str, Any]:
    """Merge user parameters with defaults and validate every value."""
    if name not in DEFAULT_PARAMS:
        raise ConfigError(f"Unknown strategy: {name!r}.")
    raw = raw if isinstance(raw, dict) else {}
    defaults = DEFAULT_PARAMS[name]

    if name == "epsilon_greedy":
        return {
            "epsilon": _float_in(raw.get("epsilon"), "ε", 0.0, 1.0, defaults["epsilon"]),
            "step_size": _pick(raw.get("step_size", defaults["step_size"]), STEP_SIZES, "Step-size rule"),
            "alpha": _float_in(raw.get("alpha"), "α", 0.001, 2.0, defaults["alpha"]),
        }
    if name == "optimistic":
        return {
            "initial_value": _float_in(
                raw.get("initial_value"), "Initial value Q₀", -100.0, 100.0, defaults["initial_value"]
            ),
            "alpha": _float_in(raw.get("alpha"), "α", 0.001, 2.0, defaults["alpha"]),
        }
    if name == "ucb":
        return {
            "c": _float_in(raw.get("c"), "Exploration coefficient c", 0.0, 20.0, defaults["c"]),
            "step_size": _pick(raw.get("step_size", defaults["step_size"]), STEP_SIZES, "Step-size rule"),
            "alpha": _float_in(raw.get("alpha"), "α", 0.001, 2.0, defaults["alpha"]),
        }
    # Gradient bandit
    return {
        "alpha": _float_in(raw.get("alpha"), "α", 0.001, 2.0, defaults["alpha"]),
        "baseline": _bool(raw.get("baseline"), defaults["baseline"]),
    }


def normalize_algorithm(spec: Any, *, custom_label: bool = False) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ConfigError("Each strategy must be an object with a name and parameters.")
    name = _pick(spec.get("name"), ALGORITHM_NAMES, "Strategy")
    label = ALGORITHM_LABELS[name]
    if custom_label and spec.get("label"):
        label = str(spec["label"])[:60]
    return {
        "name": name,
        "label": label,
        "params": normalize_params(name, spec.get("params")),
    }


# ---------------------------------------------------------------------------
# Environment and vectorised algorithms
# ---------------------------------------------------------------------------


def make_initial_means(environment: str, runs: int, arms: int, rng: np.random.Generator, drift: bool) -> np.ndarray:
    """Return true arm values with shape (runs, arms).

    Stationary testbed: normal means ~ N(0, 1); Bernoulli means ~ U(0.1, 0.9).
    Drifting testbed: all means start equal (0 for normal, 0.5 for Bernoulli).
    """
    if drift:
        fill = 0.0 if environment == "normal" else 0.5
        return np.full((runs, arms), fill, dtype=float)
    if environment == "normal":
        return rng.normal(0.0, 1.0, size=(runs, arms))
    return rng.uniform(0.1, 0.9, size=(runs, arms))


def _next_means(
    means: np.ndarray, noise: np.ndarray | None, environment: str
) -> np.ndarray:
    if noise is None:
        return means
    moved = means + noise
    if environment == "bernoulli":
        moved = np.clip(moved, 0.02, 0.98)
    return moved


def _draw_rewards(
    chosen_means: np.ndarray,
    environment: str,
    rng: np.random.Generator,
    reward_std: float,
) -> np.ndarray:
    if environment == "normal":
        return chosen_means + rng.normal(0.0, reward_std, size=chosen_means.shape)
    return (rng.random(chosen_means.shape) < chosen_means).astype(float)


def _argmax_random_ties(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick the highest value per row, breaking exact ties uniformly at random."""
    best = values.max(axis=1, keepdims=True)
    random_scores = np.where(values == best, rng.random(values.shape), -np.inf)
    return random_scores.argmax(axis=1)


def _categorical(probabilities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cdf = np.cumsum(probabilities, axis=1)
    cdf[:, -1] = 1.0
    draws = rng.random(probabilities.shape[0])[:, None]
    return np.minimum((draws > cdf).sum(axis=1), probabilities.shape[1] - 1)


def _softmax(preferences: np.ndarray) -> np.ndarray:
    shifted = preferences - np.max(preferences, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


class BanditAlgorithm:
    """Vectorised state for one strategy across many independent runs."""

    def __init__(
        self,
        name: str,
        params: dict[str, Any],
        label: str,
        runs: int,
        arms: int,
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.params = params
        self.label = label
        self.runs = runs
        self.arms = arms
        self.rng = rng
        self.rows = np.arange(runs)
        self.counts = np.zeros((runs, arms), dtype=np.int64)
        self.reward_sum = np.zeros(runs, dtype=float)

        if name == "gradient":
            self.preferences = np.zeros((runs, arms), dtype=float)
            self.policy = np.full((runs, arms), 1.0 / arms, dtype=float)
            self.values = self.policy  # diagnostic alias
        else:
            initial = float(params["initial_value"]) if name == "optimistic" else 0.0
            self.values = np.full((runs, arms), initial, dtype=float)

    # -- selection ---------------------------------------------------------

    def select(self, step: int) -> np.ndarray:
        """Choose one arm per run for the 1-based pull number ``step``."""
        if self.name == "gradient":
            return _categorical(self.policy, self.rng)

        if self.name == "optimistic":
            return _argmax_random_ties(self.values, self.rng)

        if self.name == "epsilon_greedy":
            greedy = _argmax_random_ties(self.values, self.rng)
            explore = self.rng.random(self.runs) < float(self.params["epsilon"])
            random_arms = self.rng.integers(0, self.arms, size=self.runs)
            return np.where(explore, random_arms, greedy)

        # UCB tries every arm once. After that every count is positive.
        if step <= self.arms:
            untried = self.counts == 0
            return _argmax_random_ties(
                np.where(untried, 1.0, -np.inf), self.rng
            )
        bonus = float(self.params["c"]) * np.sqrt(math.log(step) / self.counts)
        return _argmax_random_ties(self.values + bonus, self.rng)

    # -- learning ----------------------------------------------------------

    def update(self, actions: np.ndarray, rewards: np.ndarray, step: int) -> None:
        """Apply the strategy update after observing ``rewards``."""
        selected_counts = self.counts[self.rows, actions] + 1
        self.counts[self.rows, actions] = selected_counts

        if self.name == "gradient":
            if self.params["baseline"] and step > 1:
                baseline = self.reward_sum / float(step - 1)
            else:
                baseline = np.zeros(self.runs, dtype=float)
            advantage = rewards - baseline
            indicator = np.zeros_like(self.preferences)
            indicator[self.rows, actions] = 1.0
            self.preferences += (
                float(self.params["alpha"]) * advantage[:, None] * (indicator - self.policy)
            )
            self.policy = _softmax(self.preferences)
            self.values = self.policy
            self.reward_sum += rewards
            return

        if self.name == "optimistic":
            step_size = np.full(self.runs, float(self.params["alpha"]))
        elif self.params["step_size"] == "sample":
            step_size = 1.0 / selected_counts
        else:
            step_size = np.full(self.runs, float(self.params["alpha"]))

        current = self.values[self.rows, actions]
        self.values[self.rows, actions] = current + step_size * (rewards - current)

    # -- diagnostics -------------------------------------------------------

    def signal_name(self) -> str:
        return "policy" if self.name == "gradient" else "estimate"

    def greedy_action(self) -> np.ndarray:
        """The arm each run would select if it stopped exploring now."""
        if self.name == "gradient":
            return np.argmax(self.policy, axis=1)
        return np.argmax(self.values, axis=1)

    def arm_snapshot(self) -> dict[str, Any]:
        return {
            "signal": self.signal_name(),
            "values": [round(float(v), 6) for v in np.mean(self.values, axis=0)],
            "counts": [round(float(v), 3) for v in np.mean(self.counts, axis=0)],
        }


# ---------------------------------------------------------------------------
# Monte Carlo benchmark
# ---------------------------------------------------------------------------


def _setup_rngs(seed: int, algorithm_count: int) -> tuple[np.random.Generator, np.random.Generator, list[np.random.Generator], list[np.random.Generator]]:
    streams = np.random.SeedSequence(seed).spawn(2 + 2 * algorithm_count)
    init_rng = np.random.default_rng(streams[0])
    drift_rng = np.random.default_rng(streams[1])
    reward_rngs = [np.random.default_rng(streams[2 + i]) for i in range(algorithm_count)]
    algo_rngs = [np.random.default_rng(streams[2 + algorithm_count + i]) for i in range(algorithm_count)]
    return init_rng, drift_rng, reward_rngs, algo_rngs


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    cumulative = np.cumsum(values)
    padded = np.concatenate(([0.0], cumulative))
    indices = np.arange(1, values.shape[0] + 1)
    starts = np.maximum(indices - window, 0)
    counts = indices - starts
    return (padded[indices] - padded[starts]) / counts


def _sample_indices(length: int, max_points: int = 260) -> np.ndarray:
    if length <= max_points:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, max_points).round().astype(int))


def _round_list(values: Any, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def _build_insight(result: dict[str, Any]) -> str:
    rows = result["results"]
    cfg = result["config"]
    if len(rows) == 1:
        row = rows[0]
        return (
            f"Only {row['label']} is active. It earns {row['avg_reward']:.3f} reward per pull on average "
            f"and selects the optimal arm {row['final_optimal_pct']:.1f}% of the time near the end of the run."
        )

    best_avg = max(rows, key=lambda row: row["avg_reward"])
    best_late = max(rows, key=lambda row: row["final_avg_reward"])
    lowest_regret = min(rows, key=lambda row: row["cumulative_regret"])

    if cfg["drift"]:
        opening = (
            f"With drifting arms, {best_late['label']} leads late in the run: "
            f"{best_late['final_avg_reward']:.3f} average reward and "
            f"{best_late['final_optimal_pct']:.1f}% optimal pulls over the last {cfg['window']} steps."
        )
    else:
        opening = (
            f"{best_avg['label']} earns the most reward per pull on average "
            f"({best_avg['avg_reward']:.3f}). {best_late['label']} has the strongest finish: "
            f"{best_late['final_avg_reward']:.3f} reward over the last {cfg['window']} steps."
        )

    regret_line = (
        f"{lowest_regret['label']} keeps the lowest cumulative regret "
        f"({lowest_regret['cumulative_regret']:.2f} reward units over {cfg['steps']:,} pulls)."
    )
    return f"{opening} {regret_line}"


def run_benchmark(config: Any, *, capture_path: bool = False) -> dict[str, Any]:
    """Simulate one comparison experiment over many independent bandit runs."""
    started = time.perf_counter()
    if not isinstance(config, dict):
        raise ConfigError("The experiment configuration must be an object.")

    environment = _pick(config.get("environment", "normal"), ENVIRONMENTS, "Reward type")
    arms = _int_in(config.get("arms"), "Arms", 2, 20, default=10)
    steps = _int_in(config.get("steps"), "Steps per run", 10, 20_000, default=1000)
    runs = _int_in(config.get("runs"), "Independent runs", 1, 3000, default=300)
    seed = _seed(config.get("seed"), default=42)
    drift = _bool(config.get("drift"), False)
    drift_std = _float_in(config.get("drift_std"), "Drift σ", 0.0, 0.25, default=0.01)
    reward_std = _float_in(config.get("reward_std"), "Reward noise σ", 0.05, 5.0, default=1.0)
    custom_labels = _bool(config.get("custom_labels"), False)

    specs_raw = _list(config.get("algorithms"), "Strategies", 1, 6)
    specs = [normalize_algorithm(spec, custom_label=custom_labels) for spec in specs_raw]

    init_rng, drift_rng, reward_rngs, algo_rngs = _setup_rngs(seed, len(specs))
    means = make_initial_means(environment, runs, arms, init_rng, drift)
    algorithms = [
        BanditAlgorithm(spec["name"], spec["params"], spec["label"], runs, arms, algo_rngs[i])
        for i, spec in enumerate(specs)
    ]

    algorithm_count = len(algorithms)
    step_reward = np.zeros((algorithm_count, steps), dtype=float)
    step_optimal = np.zeros((algorithm_count, steps), dtype=float)
    step_regret = np.zeros((algorithm_count, steps), dtype=float)
    rows = np.arange(runs)
    path_full: list[np.ndarray] = []

    for step in range(1, steps + 1):
        optimal_means = np.max(means, axis=1)
        if capture_path:
            path_full.append(means[0].copy())
        drift_noise = (
            drift_rng.normal(0.0, drift_std, size=means.shape) if drift else None
        )
        for i, algorithm in enumerate(algorithms):
            actions = algorithm.select(step)
            chosen_means = means[rows, actions]
            rewards = _draw_rewards(chosen_means, environment, reward_rngs[i], reward_std)
            algorithm.update(actions, rewards, step)

            is_optimal = chosen_means == optimal_means
            step_reward[i, step - 1] = float(rewards.mean())
            step_optimal[i, step - 1] = float(is_optimal.mean()) * 100.0
            step_regret[i, step - 1] = float((optimal_means - chosen_means).mean())

        if drift:
            means = _next_means(means, drift_noise, environment)

    # The final-window metrics use the last 10% of pulls (at least one pull).
    window = max(1, steps // 10)
    indices = _sample_indices(steps)
    x_values = (indices + 1).tolist()
    reward_window = max(1, steps // 80)
    optimal_means = np.max(means, axis=1)
    optimal_arms = np.argmax(means, axis=1)

    results: list[dict[str, Any]] = []
    for i, (spec, algorithm) in enumerate(zip(specs, algorithms)):
        smoothed_reward = _moving_average(step_reward[i], reward_window)
        smoothed_optimal = _moving_average(step_optimal[i], reward_window)
        cumulative_regret = np.cumsum(step_regret[i])
        late_slice = slice(steps - window, steps)
        results.append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "params": spec["params"],
                "avg_reward": round(float(step_reward[i].mean()), 4),
                "final_avg_reward": round(float(step_reward[i, late_slice].mean()), 4),
                "final_optimal_pct": round(float(step_optimal[i, late_slice].mean()), 2),
                "cumulative_regret": round(float(cumulative_regret[-1]), 3),
                "best_arm_accuracy": round(
                    float((algorithm.greedy_action() == optimal_arms).mean()) * 100.0, 2
                ),
                "series": {
                    "avg_reward": _round_list(smoothed_reward[indices], 4),
                    "optimal_pct": _round_list(smoothed_optimal[indices], 2),
                    "regret": _round_list(cumulative_regret[indices], 3),
                },
                "arm_snapshot": algorithm.arm_snapshot(),
            }
        )

    result: dict[str, Any] = {
        "config": {
            "environment": environment,
            "arms": arms,
            "steps": steps,
            "runs": runs,
            "seed": seed,
            "drift": drift,
            "drift_std": drift_std,
            "reward_std": reward_std,
            "window": window,
            "smoothing_window": reward_window,
        },
        "x": x_values,
        "regret_x": [0] + x_values,
        "results": results,
    }
    result["insight"] = _build_insight(result)

    if capture_path and path_full:
        path_array = np.asarray(path_full)  # (steps, arms)
        path_indices = _sample_indices(steps, max_points=180)
        sampled = path_array[path_indices]
        final_best_arm = int(np.argmax(path_array[-1]))
        result["path"] = {
            "x": (path_indices + 1).tolist(),
            "arms": [
                {
                    "index": arm_index,
                    "label": f"A{arm_index + 1:02d}",
                    "values": _round_list(sampled[:, arm_index], 4),
                    "final": round(float(path_array[-1, arm_index]), 4),
                    "is_final_best": arm_index == final_best_arm,
                }
                for arm_index in range(arms)
            ],
            "final_best_arm": final_best_arm,
        }

    result["runtime_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
    return result


def run_drift_experiment(config: Any) -> dict[str, Any]:
    """Run the textbook-inspired drifting-arm experiment.

    Compares sample-average and constant-step-size ε-greedy, plus constant-step
    UCB, optimistic initial values, and the gradient bandit.
    """
    if not isinstance(config, dict):
        raise ConfigError("The experiment configuration must be an object.")
    steps = _int_in(config.get("steps"), "Horizon", 100, 20_000, default=5000)
    epsilon = _float_in(config.get("epsilon"), "ε", 0.0, 1.0, default=0.1)
    alpha = _float_in(config.get("alpha"), "α", 0.001, 2.0, default=0.1)
    environment = _pick(config.get("environment", "normal"), ENVIRONMENTS, "Reward type")

    specs = [
        {
            "name": "epsilon_greedy",
            "label": "ε-greedy · sample average",
            "params": {"epsilon": epsilon, "step_size": "sample", "alpha": alpha},
        },
        {
            "name": "epsilon_greedy",
            "label": "ε-greedy · constant α",
            "params": {"epsilon": epsilon, "step_size": "constant", "alpha": alpha},
        },
        {
            "name": "ucb",
            "label": "UCB · constant α",
            "params": {"c": 2.0, "step_size": "constant", "alpha": alpha},
        },
        {
            "name": "optimistic",
            "label": "Optimistic · constant α",
            "params": {
                "initial_value": 5.0 if environment == "normal" else 0.95,
                "alpha": alpha,
            },
        },
        {
            "name": "gradient",
            "label": "Gradient bandit",
            "params": {"alpha": alpha, "baseline": True},
        },
    ]

    benchmark_config = {
        "environment": environment,
        "arms": 10,
        "steps": steps,
        "runs": _int_in(config.get("runs"), "Independent runs", 1, 3000, default=300),
        "seed": _seed(config.get("seed"), default=7),
        "drift": True,
        "drift_std": _float_in(config.get("drift_std"), "Drift σ", 0.001, 0.1, default=0.01),
        "reward_std": 1.0,
        "algorithms": specs,
        "custom_labels": True,
    }
    result = run_benchmark(benchmark_config, capture_path=True)

    by_label = {row["label"]: row for row in result["results"]}
    sample_row = by_label["ε-greedy · sample average"]
    constant_row = by_label["ε-greedy · constant α"]
    best_late = max(result["results"], key=lambda row: row["final_avg_reward"])
    delta_opt = round(constant_row["final_optimal_pct"] - sample_row["final_optimal_pct"], 2)
    delta_reward = round(constant_row["final_avg_reward"] - sample_row["final_avg_reward"], 4)

    if delta_opt > 0:
        comparison = (
            f"Constant step size raises ε-greedy's late optimal-arm rate from "
            f"{sample_row['final_optimal_pct']:.1f}% to {constant_row['final_optimal_pct']:.1f}% "
            f"(+{delta_opt:.1f} points) and adds {delta_reward:+.3f} reward per pull in the final window."
        )
    elif delta_opt < 0:
        comparison = (
            f"With this seed and drift, sample averaging holds ε-greedy's late optimal-arm rate at "
            f"{sample_row['final_optimal_pct']:.1f}%, above the constant-step version at "
            f"{constant_row['final_optimal_pct']:.1f}% ({delta_opt:+.1f} points)."
        )
    else:
        comparison = (
            f"Both ε-greedy rules finish at {constant_row['final_optimal_pct']:.1f}% optimal pulls "
            f"in the final window; the constant-step rule changes average reward by {delta_reward:+.3f}."
        )

    result["insight"] = (
        f"{comparison} {best_late['label']} has the highest late-run average reward "
        f"({best_late['final_avg_reward']:.3f})."
    )
    result["tracking"] = {
        "sample_final_optimal": sample_row["final_optimal_pct"],
        "constant_final_optimal": constant_row["final_optimal_pct"],
        "delta_optimal": delta_opt,
        "delta_reward": delta_reward,
    }
    result["config"].update({"epsilon": epsilon, "alpha": alpha})
    return result


# ---------------------------------------------------------------------------
# Live arena (one bandit problem, stepped one pull at a time)
# ---------------------------------------------------------------------------


def normalize_arena_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ConfigError("The arena configuration must be an object.")
    name = _pick(config.get("algorithm"), ALGORITHM_NAMES, "Strategy")
    params = normalize_params(name, config.get("params"))
    return {
        "algorithm": name,
        "params": params,
        "environment": _pick(config.get("environment", "normal"), ENVIRONMENTS, "Reward type"),
        "arms": _int_in(config.get("arms"), "Arms", 2, 20, default=10),
        "drift": _bool(config.get("drift"), False),
        "drift_std": _float_in(config.get("drift_std"), "Drift σ", 0.0, 0.25, default=0.01),
        "seed": _seed(config.get("seed"), default=11),
        "reward_std": 1.0,
    }


class ArenaSession:
    """State for one live, single-run bandit episode."""

    def __init__(self, config: Any) -> None:
        self.config = normalize_arena_config(config)
        self.id = uuid.uuid4().hex
        algorithm_count = 1
        init_rng, drift_rng, reward_rngs, algo_rngs = _setup_rngs(
            self.config["seed"], algorithm_count
        )
        self.drift_rng = drift_rng
        self.reward_rng = reward_rngs[0]
        self.arms = self.config["arms"]
        self.environment = self.config["environment"]
        self.drift = self.config["drift"]
        self.drift_std = self.config["drift_std"]
        self.algorithm = BanditAlgorithm(
            self.config["algorithm"],
            self.config["params"],
            ALGORITHM_LABELS[self.config["algorithm"]],
            1,
            self.arms,
            algo_rngs[0],
        )
        self.means = make_initial_means(
            self.environment, 1, self.arms, init_rng, self.drift
        )[0]
        self.step_count = 0
        self.total_reward = 0.0
        self.optimal_pulls = 0
        self.cumulative_regret = 0.0
        self.curve: list[list[float]] = []
        self.recent: list[dict[str, Any]] = []
        self.last_event: dict[str, Any] | None = None
        self.means_before = self.means.copy()

    def _signal_values(self) -> np.ndarray:
        return self.algorithm.values[0]

    def _event(self, action: int, reward: float, chosen_mean: float, before: float, after: float) -> dict[str, Any]:
        step = self.step_count
        is_optimal = abs(chosen_mean - float(np.max(self.means_before))) <= 1e-12
        return {
            "step": step,
            "arm": action,
            "reward": round(reward, 5),
            "true_mean_before": round(chosen_mean, 5),
            "signal_before": round(before, 5),
            "signal_after": round(after, 5),
            "was_optimal": bool(is_optimal),
            "regret": round(float(np.max(self.means_before)) - chosen_mean, 5),
            "avg_reward": round(self.total_reward / step, 5),
        }

    def step(self, count: int = 1) -> dict[str, Any]:
        count = _int_in(count, "Steps", 1, 500, default=1)
        new_events: list[dict[str, Any]] = []
        for _ in range(count):
            step = self.step_count + 1
            self.means_before = self.means.copy()
            action = int(self.algorithm.select(step)[0])
            before = float(self._signal_values()[action])
            chosen_mean = float(self.means[action])
            reward = float(
                _draw_rewards(
                    np.array([chosen_mean]), self.environment, self.reward_rng, 1.0
                )[0]
            )
            self.algorithm.update(np.array([action]), np.array([reward]), step)
            after = float(self._signal_values()[action])

            self.step_count = step
            self.total_reward += reward
            optimal_mean = float(np.max(self.means_before))
            was_optimal = abs(chosen_mean - optimal_mean) <= 1e-12
            if was_optimal:
                self.optimal_pulls += 1
            self.cumulative_regret += optimal_mean - chosen_mean
            self.curve.append(
                [
                    step,
                    self.total_reward / step,
                    self.optimal_pulls / step * 100.0,
                    self.cumulative_regret,
                ]
            )
            event = self._event(action, reward, chosen_mean, before, after)
            self.last_event = event
            self.recent.append(event)
            if len(self.recent) > 14:
                self.recent = self.recent[-14:]
            new_events.append(event)

            if self.drift:
                noise = self.drift_rng.normal(0.0, self.drift_std, size=self.arms)
                self.means = _next_means(self.means, noise, self.environment)
        return self.snapshot(new_events[-14:])

    def snapshot(self, new_events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        t = self.step_count
        indices = _sample_indices(t, max_points=260) if t else np.array([], dtype=int)
        curve = [self.curve[i] for i in indices] if t else []
        return {
            "session_id": self.id,
            "config": self.config,
            "label": ALGORITHM_LABELS[self.config["algorithm"]],
            "signal": self.algorithm.signal_name(),
            "t": t,
            "total_reward": round(self.total_reward, 5),
            "avg_reward": round(self.total_reward / t, 5) if t else None,
            "optimal_rate": round(self.optimal_pulls / t * 100.0, 2) if t else None,
            "cumulative_regret": round(self.cumulative_regret, 5),
            "true_means": _round_list(self.means, 5),
            "signal_values": _round_list(self._signal_values(), 5),
            "counts": [int(c) for c in self.algorithm.counts[0]],
            "best_arm": int(np.argmax(self.means)),
            "curve": {
                "step": [row[0] for row in curve],
                "avg_reward": [round(row[1], 5) for row in curve],
                "optimal_pct": [round(row[2], 2) for row in curve],
                "regret": [round(row[3], 5) for row in curve],
            },
            "recent": list(self.recent),
            "last_event": self.last_event,
            "new_events": new_events or [],
        }


# ---------------------------------------------------------------------------
# In-memory session store
# ---------------------------------------------------------------------------


class ArenaStore:
    """Small bounded store of live arena sessions, keyed by session id."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        self.max_sessions = max_sessions
        self._sessions: dict[str, ArenaSession] = {}
        self._order: list[str] = []

    def create(self, config: Any) -> ArenaSession:
        session = ArenaSession(config)
        self._sessions[session.id] = session
        self._order.append(session.id)
        while len(self._order) > self.max_sessions:
            oldest = self._order.pop(0)
            self._sessions.pop(oldest, None)
        return session

    def get(self, session_id: Any) -> ArenaSession:
        if not isinstance(session_id, str) or session_id not in self._sessions:
            raise KeyError("This episode has expired. Start a new episode.")
        return self._sessions[session_id]
