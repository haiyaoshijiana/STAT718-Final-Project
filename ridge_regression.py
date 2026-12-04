"""Reproduce the ridge regression SGD-to-SVRG experiment.

See ridge_regression.md for the experiment methods and results.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import argparse
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _outputs import OutputWriter

pd.set_option("display.max_rows", 120)
pd.set_option("display.max_columns", 20)

# Mini-batch size, diagnostic sample size, and smoothing window are fixed across scenarios.
b, q, window = 64, 256, 3
lam, target, delta = 1e-3, 1e-4, 1e-12
budget_passes = 50
# Use disjoint seeds for rate tuning, switch calibration, and final evaluation.
learning_seeds = [901, 902]
train_seeds = list(range(401, 406))
test_seeds = list(range(601, 609))
sgd_candidates = [(a, g) for a in [0.05, 0.1, 0.2] for g in [0.0, 0.1]]
svrg_candidates = [0.05, 0.1, 0.2, 0.4]
thresholds = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


# The regularizer is included in both the objective and every gradient estimator.
def objective(p, w):
    residual = p["X"] @ w - p["y"]
    return residual @ residual / (2 * p["n"]) + lam * (w @ w) / 2


def gap(p, w):
    error = w - p["wstar"]
    return error @ (p["H"] @ error) / 2


def full_grad(p, w):
    return p["X"].T @ (p["X"] @ w - p["y"]) / p["n"] + lam * w


def rows_grad(p, w, indices):
    features = p["X"][indices]
    return (features @ w - p["y"][indices])[:, None] * features + lam * w


def batch_grad(p, w, indices):
    features = p["X"][indices]
    return features.T @ (features @ w - p["y"][indices]) / len(indices) + lam * w


# Full-data NSR is an offline diagnostic; it is never used by the online trigger.
def exact_nsr(p, w):
    rows = rows_grad(p, w, np.arange(p["n"]))
    mean = rows.mean(axis=0)
    variance = np.sum((rows - mean) ** 2) / p["n"]
    return variance / b / (mean @ mean + delta)


# Unsuccessful runs have infinite first-hit cost until the reporting stage truncates it.
def first_hit(history):
    return next((cost for cost, value in history if value <= target), np.inf)


# Each snapshot costs n gradients; paired mini-batch differences cost 2b per update.
def svrg(p, w, cost, eta, seed, stop=True, limit=None):
    budget = p["budget"] if limit is None else limit
    rng = np.random.default_rng(seed)
    w = w.copy()
    history = [(cost, gap(p, w))]
    if stop and history[-1][1] <= target:
        return history
    while cost + p["n"] + 2 * b <= budget:
        snapshot = w.copy()
        mu = full_grad(p, snapshot)
        cost += p["n"]
        for _ in range(int(np.ceil(p["n"] / b))):
            if cost + 2 * b > budget:
                break
            indices = rng.choice(p["n"], size=b, replace=True)
            w -= eta * (batch_grad(p, w, indices) - batch_grad(p, snapshot, indices) + mu)
            cost += 2 * b
            value = gap(p, w)
            history.append((cost, value))
            if not np.isfinite(value) or value > 1e50 or (stop and value <= target):
                return history
    return history


# Subtract the sampling variance from the squared mean to estimate the true signal.
def diagnostic(rows):
    mean = rows.mean(axis=0)
    variance = np.sum((rows - mean) ** 2) / (len(rows) - 1)
    noise = variance / b
    return noise, mean @ mean - variance / len(rows)


# Keep the corrected signal signed: positive noise with nonpositive signal triggers a switch.
def trigger(check, r):
    return check["noise"] > r * check["signal"]


def sgd(p, alpha, gamma, eta, seed, r=None, stop=True, limit=None):
    budget = p["budget"] if limit is None else limit
    rng = np.random.default_rng(seed)
    # Separate diagnostic sampling from update sampling to preserve shared SGD trajectories.
    drng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
    w = np.zeros(p["d"])
    history = [(0, gap(p, w))]
    states, checks = {}, []
    recent = deque(maxlen=window)
    step, paid = 0, 0
    switched = None
    while (step + 1) * b + paid <= budget:
        indices = rng.choice(p["n"], size=b, replace=True)
        w -= alpha / (1 + gamma * step * b / p["n"]) * batch_grad(p, w, indices)
        step += 1
        cost = step * b + paid
        value = gap(p, w)
        history.append((cost, value))
        if not np.isfinite(value) or value > 1e50 or (stop and value <= target):
            break
        if step in p["steps"] or step % p["interval"] == 0:
            states[step] = w.copy()
        # Only check when the budget also covers a snapshot and at least one SVRG update.
        if stop and step % p["interval"] == 0 and cost + q + p["n"] + 2 * b <= budget:
            indices = drng.choice(p["n"], size=q, replace=True)
            recent.append(diagnostic(rows_grad(p, w, indices)))
            # Average noise and signal separately; the trigger waits until the window is full.
            averages = np.mean(recent, axis=0) if len(recent) == window else [np.nan] * 2
            check = dict(step=step, noise=averages[0], signal=averages[1])
            checks.append(check)
            # Offline checks are free; the online policy pays q for every check, including nontriggers.
            if r is not None:
                paid += q
                if trigger(check, r):
                    switched = step
                    history.extend(svrg(p, w, cost + q, eta, seed + 1)[1:])
                    break
    return dict(history=history, states=states, checks=checks, paid=paid, step=switched)


# Reuse the same SGD prefix for every candidate so comparisons share the optimization path.
def branches(p, pure, eta, seed):
    paths = {}
    for step in p["steps"]:
        if first_hit(pure["history"]) <= step * b or step not in pure["states"]:
            paths[step] = pure["history"]
        else:
            paths[step] = (
                pure["history"][: step + 1]
                + svrg(p, pure["states"][step], step * b, eta, seed + 1)[1:]
            )
    return paths


def make_problem(n, d, sigma, label):
    rng = np.random.default_rng(42)
    beta = rng.normal(size=d)
    beta /= np.linalg.norm(beta)
    X = rng.multivariate_normal(np.zeros(d), np.eye(d), size=n)
    z = rng.normal(size=n)
    y = X @ beta + sigma * z
    H = X.T @ X / n + lam * np.eye(d)
    h = X.T @ y / n
    # Ridge has a closed-form minimizer; solve the normal equations without forming an inverse.
    wstar = np.linalg.solve(H, h)
    eigenvalues = np.linalg.eigvalsh(H)
    interval = max(1, round(0.25 * n / b))
    steps = sorted(
        set(range(interval, round(3 * n / b) + 1, interval))
        | {round(t * n / b) for t in [1, 5, 10]}
    )
    return dict(
        n=n,
        d=d,
        sigma=sigma,
        label=label,
        X=X,
        y=y,
        beta=beta,
        z=z,
        H=H,
        h=h,
        wstar=wstar,
        budget=budget_passes * n,
        interval=interval,
        steps=steps,
        condition=eigenvalues[-1] / eigenvalues[0],
    )


def final_gap(history):
    value = history[-1][1]
    return value if np.isfinite(value) and value <= 1e50 else np.inf


# Prefer more target hits, then lower mean cost among successful calibration runs.
def rank_cost(costs):
    finite = np.asarray(costs)[np.isfinite(costs)]
    return -len(finite), np.mean(finite) if len(finite) else np.inf


# Tune learning rates by the final gap after five passes, before calibrating switches.
def tune_rates(p):
    sgd_scores = {
        (a, g): np.mean(
            [
                final_gap(sgd(p, a, g, 0, seed, stop=False, limit=5 * p["n"])["history"])
                for seed in learning_seeds
            ]
        )
        for a, g in sgd_candidates
    }
    svrg_scores = {
        eta: np.mean(
            [
                final_gap(svrg(p, np.zeros(p["d"]), 0, eta, seed, stop=False, limit=5 * p["n"]))
                for seed in learning_seeds
            ]
        )
        for eta in svrg_candidates
    }
    a, g = min(sgd_scores, key=sgd_scores.get)
    eta = min(svrg_scores, key=svrg_scores.get)
    assert np.isfinite(sgd_scores[a, g]) and np.isfinite(svrg_scores[eta])
    return a, g, eta


# Score thresholds on shared SGD diagnostics and cache identical SVRG continuations.
def online_scores(p, pure, eta, seed):
    hit = first_hit(pure["history"])
    valid = []
    for check in pure["checks"]:
        j = len(valid) + 1
        if check["step"] * b < hit and check["step"] * b + j * q + p["n"] + 2 * b <= p["budget"]:
            valid.append(check)
    cache, scores = {}, {}
    for r in thresholds:
        chosen = next(((check, j) for j, check in enumerate(valid, 1) if trigger(check, r)), None)
        if chosen is None:
            cost = hit + len(valid) * q
            scores[r] = cost / p["n"] if cost <= p["budget"] else np.inf
        else:
            check, j = chosen
            step = check["step"]
            if step not in cache:
                cache[step] = first_hit(
                    svrg(p, pure["states"][step], step * b + j * q, eta, seed + 1)
                )
            scores[r] = cache[step] / p["n"]
    return scores

def run_experiment(output_dir=None):
    """Run simulation, calibration, evaluation, and export the experiment results."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results" / "ridge"
    output = OutputWriter(output_dir, "ridge")
    display = output.display
    output.stage(1, "Generate data and scenario characteristics")

    # Generate all eight scenarios in the original scenario order, retaining the original data seeds.
    problems = {}
    for n in [2000, 10000]:
        for d in [50, 200]:
            for label, sigma in [("Lower", 0.1), ("Higher", 2.0)]:
                key = f"n{n}_d{d}_{label}"
                problems[key] = make_problem(n, d, sigma, label)


    # Check gradients and reference solutions before any parameter selection.
    settings = []
    for key, p in problems.items():
        rng = np.random.default_rng(100)
        w = rng.normal(size=p["d"]) / np.sqrt(p["d"])
        direction = rng.normal(size=p["d"])
        direction /= np.linalg.norm(direction)
        numerical = (objective(p, w + 1e-5 * direction) - objective(p, w - 1e-5 * direction)) / 2e-5
        assert np.isclose(numerical, full_grad(p, w) @ direction, rtol=1e-6, atol=1e-8)
        assert np.linalg.norm(full_grad(p, p["wstar"])) < 1e-9
        assert np.isclose(gap(p, w), objective(p, w) - objective(p, p["wstar"]), atol=1e-10)
        indices = rng.choice(p["n"], size=b, replace=True)
        assert np.allclose(batch_grad(p, w, indices), rows_grad(p, w, indices).mean(axis=0))
        assert np.allclose(batch_grad(p, w, np.arange(p["n"])), full_grad(p, w))
        settings.append(
            dict(
                scenario=key,
                n=p["n"],
                d=p["d"],
                sigma=p["sigma"],
                initial_nsr=exact_nsr(p, np.zeros(p["d"])),
                initial_gap=gap(p, np.zeros(p["d"])),
                condition=p["condition"],
            )
        )
    settings = pd.DataFrame(settings)
    for _, pair in settings.groupby(["n", "d"]):
        values = pair.set_index("sigma").initial_nsr
        assert values.loc[0.1] < values.loc[2.0]

    preview_rows = []
    for sigma, key in [(0.1, "n2000_d50_Lower"), (2.0, "n2000_d50_Higher")]:
        problem = problems[key]
        for i in range(5):
            preview_rows.append(
                {
                    "Sigma": sigma,
                    "Observation": i + 1,
                    "x1": problem["X"][i, 0],
                    "x2": problem["X"][i, 1],
                    "x3": problem["X"][i, 2],
                    "Linear mean": problem["X"][i] @ problem["beta"],
                    "Added error": sigma * problem["z"][i],
                    "y": problem["y"][i],
                }
            )
    data_preview = pd.DataFrame(preview_rows)
    display(data_preview.round(4), name="data_preview")

    display(
        settings.rename(
            columns={
                "initial_nsr": "Initial NSR",
                "initial_gap": "Initial gap",
                "condition": "Condition number",
            }
        ).round(4),
        name="settings",
    )

    sample = rows_grad(next(iter(problems.values())), np.zeros(50), np.arange(q))
    noise, signal = diagnostic(sample)
    mean_sq = sample.mean(axis=0) @ sample.mean(axis=0)
    individual_sq = np.mean(np.sum(sample**2, axis=1))
    assert np.isclose(signal, (q * mean_sq - individual_sq) / (q - 1))
    assert np.isclose(noise * b, (individual_sq - mean_sq) / (1 - 1 / q))
    assert trigger(dict(noise=1, signal=-1), 1)
    assert not trigger(dict(noise=1, signal=1), 1)


    output.stage(2, "Calibrate learning rates and switching policies")
    tuning, tuning_rows, calibration_rows = {}, [], []
    for key, p in problems.items():
        # Stage 1 selects learning rates; stage 2 calibrates fixed times and NSR thresholds.
        a, g, eta = tune_rates(p)
        fixed_scores = {step: [] for step in p["steps"]}
        threshold_scores = {r: [] for r in thresholds}
        for seed in train_seeds:
            pure = sgd(p, a, g, eta, seed)
            for step, path in branches(p, pure, eta, seed).items():
                fixed_scores[step].append(first_hit(path) / p["n"])
            for r, cost in online_scores(p, pure, eta, seed).items():
                threshold_scores[r].append(cost)
        step = min(fixed_scores, key=lambda k: rank_cost(fixed_scores[k]))
        r = min(threshold_scores, key=lambda k: rank_cost(threshold_scores[k]))
        # Check cached calibration scores against direct online runs before locking parameters.
        for seed, expected in zip(train_seeds, threshold_scores[r]):
            actual = sgd(p, a, g, eta, seed, r=r)
            assert first_hit(actual["history"]) / p["n"] == expected
        tuning[key] = dict(alpha=a, gamma=g, eta=eta, step=step, r=r)
        tuning_rows.append(
            dict(
                scenario=key,
                alpha=a,
                gamma=g,
                eta=eta,
                fixed_tau=step * b / p["n"],
                threshold=r,
                calibration_hits=-rank_cost(threshold_scores[r])[0],
                calibration_mean=rank_cost(threshold_scores[r])[1],
            )
        )
        for r, costs in threshold_scores.items():
            calibration_rows.append(
                dict(scenario=key, r=r, hits=-rank_cost(costs)[0], mean=rank_cost(costs)[1])
            )
        output.progress("Calibration", key)
    tuning_table = pd.DataFrame(tuning_rows)
    calibration_table = pd.DataFrame(calibration_rows)

    display(
        tuning_table.rename(
            columns={
                "alpha": "SGD initial step",
                "gamma": "SGD decay",
                "eta": "SVRG step",
                "fixed_tau": "Fixed switch (SGD passes)",
                "threshold": "NSR threshold",
                "calibration_hits": "NSR calibration hits",
                "calibration_mean": "NSR calibration mean (passes)",
            }
        ).round(4),
        name="tuning",
    )

    threshold_costs = calibration_table.pivot(index="scenario", columns="r", values="mean")
    display(threshold_costs.round(4), name="threshold_costs")

    output.stage(3, "Evaluate the five policies on held-out seeds")
    # Evaluate the five policies with locked parameters on seeds unused for calibration.
    methods = ["SGD", "SVRG", "Tuned fixed", "Grid oracle", "Corrected NSR"]
    records, examples = [], {}
    for key, p in problems.items():
        config = tuning[key]
        a, g, eta = config["alpha"], config["gamma"], config["eta"]
        for seed in test_seeds:
            pure = sgd(p, a, g, eta, seed)
            paths = branches(p, pure, eta, seed)
            # The oracle selects retrospectively by first-hit cost, breaking ties at the earliest step.
            best = min(paths, key=lambda k: (first_hit(paths[k]), k))
            fixed = config["step"]
            assert first_hit(paths[best]) <= first_hit(paths[fixed])
            runs = [
                ("SGD", pure["history"], 0, None),
                ("SVRG", svrg(p, np.zeros(p["d"]), 0, eta, seed + 1), 0, None),
                ("Tuned fixed", paths[fixed], 0, fixed),
                ("Grid oracle", paths[best], 0, best),
            ]
            actual = None
            run = sgd(p, a, g, eta, seed, r=config["r"])
            if run["step"] is not None:
                step = run["step"]
                for j, (_, value) in enumerate(run["history"][: step + 1]):
                    assert np.isclose(value, pure["history"][j][1])
            assert run["paid"] == len(run["checks"]) * q
            runs.append(("Corrected NSR", run["history"], run["paid"], run["step"]))
            actual = run["step"]
            for method, history, paid, step in runs:
                costs = np.array([c for c, _ in history])
                values = np.array([v for _, v in history])
                assert np.all(np.diff(costs) > 0)
                assert costs[0] == 0 and costs[-1] <= p["budget"]
                assert np.all(np.isfinite(values)) and np.min(values) >= 0
                assert paid <= costs[-1]
                hit = first_hit(history)
                if method in ["Tuned fixed", "Grid oracle"] and hit <= step * b:
                    step = None
                records.append(
                    dict(
                        scenario=key,
                        seed=seed,
                        method=method,
                        hit=np.isfinite(hit),
                        passes=hit / p["n"] if np.isfinite(hit) else np.nan,
                        restricted=min(hit / p["n"], budget_passes),
                        diagnostic=paid / p["n"],
                        tau=step * b / p["n"] if step is not None else np.nan,
                    )
                )
            if seed == test_seeds[0]:
                examples[key] = dict(pure=pure, paths=paths, best=best, actual=actual, runs=runs)
    # Retain failed-run hit costs as missing; restricted cost charges failures the full budget.
        output.progress("Evaluation", key)
    results = pd.DataFrame(records)
    results["hit_diagnostic"] = results.diagnostic.where(results.hit)
    summary = (
        results.groupby(["scenario", "method"], sort=False)
        .agg(
            hits=("hit", "sum"),
            mean=("passes", "mean"),
            median=("passes", "median"),
            sd=("passes", "std"),
            diagnostic=("hit_diagnostic", "mean"),
            restricted_mean=("restricted", "mean"),
            switches=("tau", "count"),
        )
        .reset_index()
    )
    # Paired differences use only seeds where both compared methods reach the target.
    paired_rows = []
    for key, frame in results.groupby("scenario", sort=False):
        wide = frame.pivot(index="seed", columns="method", values="passes")
        for reference in ["Tuned fixed", "Grid oracle", "SVRG"]:
            for method in ["Corrected NSR"]:
                difference = (wide[method] - wide[reference]).dropna()
                paired_rows.append(
                    dict(
                        scenario=key,
                        method=method,
                        reference=reference,
                        paired_hits=len(difference),
                        wins=int((difference < -1e-10).sum()),
                        mean_difference=difference.mean(),
                    )
                )
    paired = pd.DataFrame(paired_rows)

    cost_table = summary.pivot(index="scenario", columns="method", values="restricted_mean")
    cost_table = cost_table.reindex(columns=methods)
    display(cost_table.round(4), name="cost")

    hit_table = summary.pivot(index="scenario", columns="method", values="hits").reindex(
        columns=methods
    )
    display(
        hit_table.map(lambda value: f"{int(value)}/8")
        if hasattr(hit_table, "map")
        else hit_table.applymap(lambda value: f"{int(value)}/8"),
        name="hits",
    )

    output.stage(4, "Generate figures and export results")
    plt.style.use("seaborn-v0_8-whitegrid")
    palette = {
        "SGD": "#222222",
        "SVRG": "#0072B2",
        "Tuned fixed": "#D55E00",
        "Grid oracle": "#882255",
        "Corrected NSR": "#009E73",
    }
    line_styles = {
        "SGD": "-",
        "SVRG": "--",
        "Tuned fixed": "-.",
        "Grid oracle": ":",
        "Corrected NSR": "-",
    }
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), layout="constrained", sharey=True)
    for ax, key in zip(axes.flat, problems):
        wide = results.query("scenario == @key").pivot(index="seed", columns="method", values="passes")
        difference = wide["Corrected NSR"] - wide["Tuned fixed"]
        ax.plot(wide.index, difference, color="#AA3377", marker="o", linewidth=2)
        ax.axhline(0, color="#111111", linestyle="--", linewidth=1.2)
        ax.set(title=key, xlabel="Evaluation seed", xticks=[601, 604, 608])
    for ax in axes[:, 0]:
        ax.set_ylabel("NSR cost minus fixed cost (passes)")
    output.save_figure()

    # Plot offline NSR diagnostics along the shared SGD path for the example seed 601.
    profile_rows = []
    fig, axes = plt.subplots(4, 2, figsize=(12, 14), layout="constrained")
    for ax, (key, problem) in zip(axes.flat, problems.items()):
        example = examples[key]
        values = []
        for check in example["pure"]["checks"]:
            tau = check["step"] * b / problem["n"]
            if tau > 3:
                continue
            ratio = check["noise"] / check["signal"] if check["signal"] > 0 else np.nan
            exact = exact_nsr(problem, example["pure"]["states"][check["step"]])
            values.append((tau, ratio, exact))
            profile_rows.append(dict(scenario=key, tau=tau, corrected=ratio, exact=exact))
        if values:
            values = np.asarray(values)
            ax.plot(
                values[:, 0],
                values[:, 1],
                color="#009E73",
                marker="s",
                markersize=4,
                linewidth=2,
                label="Corrected ratio of averages",
            )
            ax.plot(
                values[:, 0],
                values[:, 2],
                color="#0072B2",
                marker="o",
                markersize=3,
                linestyle="--",
                linewidth=1.8,
                label="Full-data NSR",
            )
        ax.axhline(
            tuning[key]["r"],
            color="#CC3311",
            linestyle=":",
            linewidth=1.8,
            label="Calibrated threshold",
        )
        oracle_step = example["best"]
        if first_hit(example["paths"][oracle_step]) > oracle_step * b:
            ax.axvline(
                oracle_step * b / problem["n"],
                color="#882255",
                linestyle="--",
                linewidth=1.8,
                label="Oracle switch",
            )
        if example["actual"] is not None:
            ax.axvline(
                example["actual"] * b / problem["n"],
                color="#EE9900",
                linestyle="-.",
                linewidth=1.8,
                label="NSR switch",
            )
        ax.set(
            title=key + " · seed 601", yscale="log", xlabel="SGD gradient passes", ylabel="Gradient NSR"
        )
    axes.flat[0].legend(fontsize=8, ncol=2)
    output.save_figure()
    profile_table = pd.DataFrame(profile_rows)

    fig, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained", sharey=True)
    for ax, (key, problem) in zip(axes.flat, problems.items()):
        for method, history, _, _ in examples[key]["runs"]:
            costs = np.asarray([cost / problem["n"] for cost, _ in history])
            values = np.asarray([value for _, value in history])
            ax.plot(
                costs,
                np.maximum(values, 1e-15),
                label=method,
                color=palette[method],
                linestyle=line_styles[method],
                linewidth=1.8,
            )
        ax.axhline(target, color="#777777", linestyle=":", linewidth=1)
        ax.set(title=key + " · seed 601", yscale="log", xlabel="Total gradient passes")
    for ax in axes[:, 0]:
        ax.set_ylabel("Objective gap")
    axes.flat[0].legend(fontsize=8)
    output.save_figure()

    # Check evaluation coverage, first-hit accounting, and oracle ordering before exporting.
    assert len(results) == 8 * 8 * 5
    assert len(summary) == 8 * 5
    assert results.groupby(["scenario", "method"]).size().eq(8).all()
    assert (results.loc[results.hit, "passes"] <= budget_passes).all()
    assert results.loc[~results.hit, "passes"].isna().all()
    assert np.allclose(results.loc[results.hit, "passes"], results.loc[results.hit, "restricted"])
    assert np.allclose(results.loc[~results.hit, "restricted"], budget_passes)
    for key, frame in results.groupby("scenario"):
        n = int(settings.set_index("scenario").loc[key, "n"])
        checks_paid = frame.diagnostic * n / q
        assert np.allclose(checks_paid, np.round(checks_paid))
        hits = frame.loc[frame.hit]
        assert (hits.diagnostic <= hits.passes).all()
        wide = frame.pivot(index="seed", columns="method", values="passes")
        common = wide[["Grid oracle", "Tuned fixed"]].dropna()
        assert (common["Grid oracle"] <= common["Tuned fixed"] + 1e-10).all()

    frames = {
        "settings": settings,
        "tuning_table": tuning_table,
        "calibration_table": calibration_table,
        "results": results,
        "summary": summary,
        "paired": paired,
        "cost_table": cost_table,
        "hit_table": hit_table,
        "profile_table": profile_table,
        "data_preview": data_preview,
        "threshold_costs": threshold_costs,
    }
    output.finish(frames)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Directory for CSV tables and PNG figures; existing figures are overwritten")
    args = parser.parse_args()
    run_experiment(args.output_dir)


if __name__ == "__main__":
    main()
