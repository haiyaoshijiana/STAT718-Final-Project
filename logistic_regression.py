"""Reproduce the logistic regression SGD-to-SVRG experiment.

See logistic_regression.md for the experiment methods and results.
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
from scipy.optimize import minimize
from scipy.special import expit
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
sgd_candidates = [
    (a, g) for a in [0.05, 0.1, 0.2]
    for g in [0.0, 0.1]
]
svrg_candidates = [0.05, 0.1, 0.2, 0.4]
thresholds = [
    0.25, 0.5, 1, 2, 4, 8,
    16, 32, 64, 128, 256, 512
]


# The regularizer is included in both the objective and every gradient estimator.
def objective(p, w):
    margins = p["y"] * (p["X"] @ w)
    loss = np.mean(np.logaddexp(0, -margins))
    penalty = lam * (w @ w) / 2
    return loss + penalty


def gap(p, w):
    return objective(p, w) - p["f_ref"]


def full_grad(p, w):
    margins = p["y"] * (p["X"] @ w)
    weights = -p["y"] * expit(-margins)
    return p["X"].T @ weights / p["n"] + lam * w


def rows_grad(p, w, indices):
    features = p["X"][indices]
    labels = p["y"][indices]
    weights = -labels * expit(-labels * (features @ w))
    return weights[:, None] * features + lam * w


def batch_grad(p, w, indices):
    features = p["X"][indices]
    labels = p["y"][indices]
    weights = -labels * expit(-labels * (features @ w))
    return features.T @ weights / len(indices) + lam * w


# Full-data NSR is an offline diagnostic; it is never used by the online trigger.
def exact_nsr(p, w):
    rows = rows_grad(p, w, np.arange(p["n"]))
    mean = rows.mean(axis=0)
    variance = np.sum((rows - mean)**2) / p["n"]
    return (variance / b) / (mean @ mean + delta)


# Unsuccessful runs have infinite first-hit cost until the reporting stage truncates it.
def first_hit(history):
    return next(
        (cost for cost, value in history if value <= target),
        np.inf
    )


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
            direction = (
                batch_grad(p, w, indices)
                - batch_grad(p, snapshot, indices)
                + mu
            )
            w -= eta * direction
            cost += 2 * b
            value = gap(p, w)
            history.append((cost, value))
            if not np.isfinite(value) or value > 1e50:
                return history
            if stop and value <= target:
                return history
    return history


# Subtract the sampling variance from the squared mean to estimate the true signal.
def diagnostic(rows):
    mean = rows.mean(axis=0)
    variance = np.sum((rows - mean)**2) / (len(rows) - 1)
    noise = variance / b
    signal = mean @ mean - variance / len(rows)
    return noise, signal


# Keep the corrected signal signed: positive noise with nonpositive signal triggers a switch.
def trigger(check, r):
    return check["noise"] > r * check["signal"]


def sgd(p, alpha, gamma, eta, seed, r=None,
        stop=True, limit=None):
    budget = p["budget"] if limit is None else limit
    rng = np.random.default_rng(seed)
    # Separate diagnostic sampling from update sampling to preserve shared SGD trajectories.
    drng = np.random.default_rng(
        np.random.SeedSequence([seed, 17])
    )
    w = np.zeros(p["d"])
    history = [(0, gap(p, w))]
    states, checks = {}, []
    recent = deque(maxlen=window)
    step, paid = 0, 0
    switched = None
    while (step + 1) * b + paid <= budget:
        indices = rng.choice(p["n"], size=b, replace=True)
        lr = alpha / (1 + gamma * step * b / p["n"])
        w -= lr * batch_grad(p, w, indices)
        step += 1
        cost = step * b + paid
        value = gap(p, w)
        history.append((cost, value))
        if not np.isfinite(value) or value > 1e50:
            break
        if stop and value <= target:
            break
        if step in p["steps"] or step % p["interval"] == 0:
            states[step] = w.copy()

        # Only check when the budget also covers a snapshot and at least one SVRG update.
        if (stop and step % p["interval"] == 0
                and cost + q + p["n"] + 2 * b <= budget):
            indices = drng.choice(
                p["n"], size=q, replace=True
            )
            recent.append(
                diagnostic(rows_grad(p, w, indices))
            )

            # Average noise and signal separately; the trigger waits until the window is full.
            averages = (
                np.mean(recent, axis=0)
                if len(recent) == window
                else [np.nan] * 2
            )
            check = dict(
                step=step,
                noise=averages[0],
                signal=averages[1]
            )
            checks.append(check)

            # Offline checks are free; the online policy pays q for every check, including nontriggers.
            if r is not None:
                paid += q
                if trigger(check, r):
                    switched = step
                    history.extend(
                        svrg(
                            p, w, cost + q, eta, seed + 1
                        )[1:]
                    )
                    break
    return dict(
        history=history,
        states=states,
        checks=checks,
        paid=paid,
        step=switched
    )


# Reuse the same SGD prefix for every candidate so comparisons share the optimization path.
def branches(p, pure, eta, seed):
    paths = {}
    for step in p["steps"]:
        if (first_hit(pure["history"]) <= step * b
                or step not in pure["states"]):
            paths[step] = pure["history"]
        else:
            paths[step] = (
                pure["history"][:step + 1]
                + svrg(
                    p,
                    pure["states"][step],
                    step * b,
                    eta,
                    seed + 1
                )[1:]
            )
    return paths


def make_problem(n, d, beta_norm, label):
    rng = np.random.default_rng(42)
    beta = rng.normal(size=d)
    beta = beta_norm * beta / np.linalg.norm(beta)
    X = rng.multivariate_normal(
        np.zeros(d), np.eye(d), size=n
    )
    prob = expit(X @ beta)
    y = 2 * rng.binomial(1, prob, size=n) - 1
    p = dict(
        n=n, d=d, beta_norm=beta_norm,
        label=label, X=X, y=y
    )

    # Logistic has no closed-form minimizer; obtain a high-accuracy numerical reference.
    ref = minimize(
        fun=lambda w: objective(p, w),
        x0=np.zeros(d),
        jac=lambda w: full_grad(p, w),
        method="L-BFGS-B",
        options={
            "gtol": 1e-12,
            "ftol": 1e-15,
            "maxiter": 1000
        }
    )
    ref_grad = full_grad(p, ref.x)
    # Strong convexity bounds reference objective error by ||gradient||^2 / (2 lambda).
    ref_bound = (ref_grad @ ref_grad) / (2 * lam)
    assert ref.success
    assert ref_bound < 1e-8 * target
    margins = y * (X @ ref.x)
    weights = expit(margins) * expit(-margins)
    H = X.T @ (weights[:, None] * X) / n + lam * np.eye(d)
    eigenvalues = np.linalg.eigvalsh(H)
    condition = eigenvalues[-1] / eigenvalues[0]
    interval = max(1, round(0.25 * n / b))
    steps = sorted(
        set(range(interval, round(3 * n / b) + 1, interval))
        | {round(t * n / b) for t in [1, 5, 10]}
    )
    p.update(
        w_ref=ref.x,
        f_ref=ref.fun,
        ref_bound=ref_bound,
        budget=budget_passes * n,
        interval=interval,
        steps=steps,
        condition=condition
    )
    return p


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
        (a, g): np.mean([
            final_gap(
                sgd(p, a, g, 0, seed, stop=False,
                    limit=5 * p["n"])["history"]
            )
            for seed in learning_seeds
        ])
        for a, g in sgd_candidates
    }
    svrg_scores = {
        eta: np.mean([
            final_gap(
                svrg(p, np.zeros(p["d"]), 0, eta, seed,
                     stop=False, limit=5 * p["n"])
            )
            for seed in learning_seeds
        ])
        for eta in svrg_candidates
    }
    a, g = min(sgd_scores, key=sgd_scores.get)
    eta = min(svrg_scores, key=svrg_scores.get)
    assert np.isfinite(sgd_scores[a, g])
    assert np.isfinite(svrg_scores[eta])
    return a, g, eta


# Score thresholds on shared SGD diagnostics and cache identical SVRG continuations.
def online_scores(p, pure, eta, seed):
    hit = first_hit(pure["history"])
    valid = []
    for check in pure["checks"]:
        j = len(valid) + 1
        if (check["step"] * b < hit
                and check["step"] * b + j * q
                + p["n"] + 2 * b <= p["budget"]):
            valid.append(check)
    cache, scores = {}, {}
    for r in thresholds:
        chosen = next(
            ((check, j) for j, check in enumerate(valid, 1)
             if trigger(check, r)),
            None
        )
        if chosen is None:
            cost = hit + len(valid) * q
            scores[r] = (
                cost / p["n"]
                if cost <= p["budget"] else np.inf
            )
        else:
            check, j = chosen
            step = check["step"]
            if step not in cache:
                cache[step] = first_hit(
                    svrg(
                        p, pure["states"][step],
                        step * b + j * q,
                        eta, seed + 1
                    )
                )
            scores[r] = cache[step] / p["n"]
    return scores

def run_experiment(output_dir=None):
    """Run simulation, calibration, evaluation, and export the experiment results."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results" / "logistic"
    output = OutputWriter(output_dir, "logistic")
    display = output.display
    output.stage(1, "Generate data and scenario characteristics")

    # Generate all eight scenarios in the original scenario order, retaining the original data seeds.
    problems = {}
    for n in [2000, 10000]:
        for d in [50, 200]:
            for label, beta_norm in [
                ("LowSignal", 1.0),
                ("HighSignal", 3.0)
            ]:
                key = f"n{n}_d{d}_{label}"
                problems[key] = make_problem(n, d, beta_norm, label)

    # Check gradients and reference solutions before any parameter selection.
    settings = []
    for key, p in problems.items():
        rng = np.random.default_rng(100)
        w = rng.normal(size=p["d"]) / np.sqrt(p["d"])
        direction = rng.normal(size=p["d"])
        direction /= np.linalg.norm(direction)
        h = 1e-5
        numerical = (
            objective(p, w + h * direction)
            - objective(p, w - h * direction)
        ) / (2 * h)
        assert np.isclose(
            numerical,
            full_grad(p, w) @ direction,
            rtol=1e-6,
            atol=1e-8
        )
        indices = rng.choice(p["n"], size=b, replace=True)
        assert np.allclose(
            batch_grad(p, w, indices),
            rows_grad(p, w, indices).mean(axis=0)
        )
        assert np.allclose(
            batch_grad(p, w, np.arange(p["n"])),
            full_grad(p, w)
        )
        settings.append(dict(
            scenario=key,
            n=p["n"],
            d=p["d"],
            beta_norm=p["beta_norm"],
            initial_nsr=exact_nsr(p, np.zeros(p["d"])),
            initial_gap=gap(p, np.zeros(p["d"])),
            condition=p["condition"],
            ref_bound=p["ref_bound"]
        ))
    settings = pd.DataFrame(settings)
    for _, pair in settings.groupby(["n", "d"]):
        values = pair.set_index("beta_norm").initial_nsr
        assert values.loc[1.0] > values.loc[3.0]
    display(settings.round(5), name="settings")
    p0 = next(iter(problems.values()))
    sample = rows_grad(p0, np.zeros(p0["d"]), np.arange(q))
    noise, signal = diagnostic(sample)
    mean_sq = sample.mean(axis=0) @ sample.mean(axis=0)
    individual_sq = np.mean(np.sum(sample**2, axis=1))
    assert np.isclose(
        signal, (q * mean_sq - individual_sq) / (q - 1)
    )
    assert np.isclose(
        noise * b, (individual_sq - mean_sq) / (1 - 1/q)
    )
    assert trigger(dict(noise=1, signal=-1), 1)
    assert not trigger(dict(noise=1, signal=1), 1)
    output.stage(2, "Calibrate learning rates and switching policies")
    tuning = {}
    tuning_rows, calibration_rows = [], []
    for key, p in problems.items():
        # Stage 1 selects learning rates; stage 2 calibrates fixed times and NSR thresholds.
        a, g, eta = tune_rates(p)
        fixed_scores = {step: [] for step in p["steps"]}
        threshold_scores = {r: [] for r in thresholds}
        for seed in train_seeds:
            pure = sgd(p, a, g, eta, seed)
            for step, path in branches(p, pure, eta, seed).items():
                fixed_scores[step].append(
                    first_hit(path) / p["n"]
                )
            for r, cost in online_scores(p, pure, eta, seed).items():
                threshold_scores[r].append(cost)
        step = min(
            fixed_scores,
            key=lambda k: rank_cost(fixed_scores[k])
        )
        r = min(
            threshold_scores,
            key=lambda k: rank_cost(threshold_scores[k])
        )

        # Check cached calibration scores against direct online runs before locking parameters.
        for seed, expected in zip(train_seeds, threshold_scores[r]):
            actual = sgd(p, a, g, eta, seed, r=r)
            assert first_hit(actual["history"]) / p["n"] == expected
        tuning[key] = dict(
            alpha=a, gamma=g, eta=eta, step=step, r=r
        )
        tuning_rows.append(dict(
            scenario=key,
            alpha=a,
            gamma=g,
            eta=eta,
            fixed_tau=step * b / p["n"],
            threshold=r,
            calibration_hits=-rank_cost(threshold_scores[r])[0],
            calibration_mean=rank_cost(threshold_scores[r])[1]
        ))
        for r, costs in threshold_scores.items():
            calibration_rows.append(dict(
                scenario=key,
                r=r,
                hits=-rank_cost(costs)[0],
                mean=rank_cost(costs)[1]
            ))
        output.progress("Calibration", key)
    tuning_table = pd.DataFrame(tuning_rows)
    calibration_table = pd.DataFrame(calibration_rows)
    display(tuning_table.round(5), name="tuning")
    display(calibration_table.round(5), name="calibration")

    output.stage(3, "Evaluate the five policies on held-out seeds")
    # Evaluate the five policies with locked parameters on seeds unused for calibration.
    methods = [
        "SGD", "SVRG", "Tuned fixed",
        "Grid oracle", "Corrected NSR"
    ]
    records, examples = [], {}
    for key, p in problems.items():
        config = tuning[key]
        a, g, eta = config["alpha"], config["gamma"], config["eta"]
        for seed in test_seeds:
            pure = sgd(p, a, g, eta, seed)
            paths = branches(p, pure, eta, seed)
            fixed = config["step"]

            # The oracle selects retrospectively by first-hit cost, breaking ties at the earliest step.
            best = min(
                paths,
                key=lambda k: (first_hit(paths[k]), k)
            )
            assert first_hit(paths[best]) <= first_hit(paths[fixed])
            runs = [
                ("SGD", pure["history"], 0, None),
                ("SVRG",
                 svrg(p, np.zeros(p["d"]), 0, eta, seed + 1),
                 0, None),
                ("Tuned fixed", paths[fixed], 0, fixed),
                ("Grid oracle", paths[best], 0, best)
            ]
            run = sgd(
                p, a, g, eta, seed, r=config["r"]
            )
            actual = run["step"]
            if actual is not None:
                for j, (_, value) in enumerate(
                    run["history"][:actual + 1]
                ):
                    assert np.isclose(
                        value, pure["history"][j][1]
                    )
            assert run["paid"] == len(run["checks"]) * q
            runs.append((
                "Corrected NSR",
                run["history"],
                run["paid"],
                run["step"]
            ))
            for method, history, paid, step in runs:
                costs = np.array([c for c, _ in history])
                values = np.array([v for _, v in history])
                assert np.all(np.diff(costs) > 0)
                assert costs[0] == 0
                assert costs[-1] <= p["budget"]
                assert np.all(np.isfinite(values))
                assert np.min(values) >= -p["ref_bound"] - 1e-12
                assert paid <= costs[-1]
                hit = first_hit(history)
                if method in ["Tuned fixed", "Grid oracle"]:
                    if hit <= step * b or step not in pure["states"]:
                        step = None
                records.append(dict(
                    scenario=key,
                    seed=seed,
                    method=method,
                    hit=np.isfinite(hit),
                    passes=hit / p["n"] if np.isfinite(hit) else np.nan,
                    restricted=min(hit / p["n"], budget_passes),
                    diagnostic=paid / p["n"],
                    tau=step * b / p["n"] if step is not None else np.nan
                ))
            if seed == test_seeds[0]:
                examples[key] = dict(
                    pure=pure,
                    paths=paths,
                    best=best,
                    actual=actual,
                    runs=runs
                )
        output.progress("Evaluation", key)

    # Retain failed-run hit costs as missing; restricted cost charges failures the full budget.
    results = pd.DataFrame(records)
    results["hit_diagnostic"] = results.diagnostic.where(results.hit)
    summary = results.groupby(
        ["scenario", "method"], sort=False
    ).agg(
        hits=("hit", "sum"),
        mean=("passes", "mean"),
        median=("passes", "median"),
        sd=("passes", "std"),
        diagnostic=("hit_diagnostic", "mean"),
        restricted_mean=("restricted", "mean"),
        switches=("tau", "count"),
        mean_tau=("tau", "mean")
    ).reset_index()

    # Paired differences use only seeds where both compared methods reach the target.
    paired_rows = []
    for key, frame in results.groupby("scenario", sort=False):
        wide = frame.pivot(
            index="seed",
            columns="method",
            values="passes"
        )
        for reference in ["Tuned fixed", "Grid oracle", "SVRG"]:
            difference = (
                wide["Corrected NSR"] - wide[reference]
            ).dropna()
            paired_rows.append(dict(
                scenario=key,
                method="Corrected NSR",
                reference=reference,
                paired_hits=len(difference),
                wins=int((difference < -1e-10).sum()),
                mean_difference=difference.mean()
            ))
    paired = pd.DataFrame(paired_rows)
    assert len(results) == len(problems) * len(test_seeds) * len(methods)
    cost_table = summary.pivot(
        index="scenario",
        columns="method",
        values="restricted_mean"
    )
    cost_table = cost_table.reindex(columns=methods)
    display(cost_table.round(4), name="cost")
    hit_table = summary.pivot(
        index="scenario",
        columns="method",
        values="hits"
    ).reindex(columns=methods)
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
    fig, axes = plt.subplots(
        2, 4, figsize=(17, 7),
        layout="constrained", sharey=True
    )
    for ax, key in zip(axes.flat, problems):
        wide = results.query("scenario == @key").pivot(
            index="seed",
            columns="method",
            values="passes"
        )
        difference = wide["Corrected NSR"] - wide["Tuned fixed"]
        ax.plot(
            wide.index, difference,
            color="#AA3377",
            marker="o",
            linewidth=2
        )
        ax.axhline(
            0, color="#111111",
            linestyle="--", linewidth=1.2
        )
        ax.set(
            title=key,
            xlabel="Evaluation seed",
            xticks=[601, 604, 608]
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("NSR cost minus fixed cost (passes)")
    output.save_figure()

    # Plot offline NSR diagnostics along the shared SGD path for the example seed 601.
    profile_rows = []
    fig, axes = plt.subplots(
        4, 2, figsize=(12, 14),
        layout="constrained"
    )
    for ax, (key, problem) in zip(axes.flat, problems.items()):
        example = examples[key]
        values = []
        oracle_step = example["best"]
        if (
            first_hit(example["paths"][oracle_step]) <= oracle_step * b
            or oracle_step not in example["pure"]["states"]
        ):
            oracle_step = None
        nsr_step = example["actual"]
        plot_limit = max(
            3.0,
            oracle_step * b / problem["n"]
            if oracle_step is not None else 0,
            nsr_step * b / problem["n"]
            if nsr_step is not None else 0
        )
        for check in example["pure"]["checks"]:
            tau = check["step"] * b / problem["n"]
            if tau > plot_limit + 1e-10:
                continue
            ratio = (
                check["noise"] / check["signal"]
                if check["signal"] > 0 else np.nan
            )
            exact = exact_nsr(
                problem,
                example["pure"]["states"][check["step"]]
            )
            values.append((tau, ratio, exact))
            profile_rows.append(dict(
                scenario=key,
                tau=tau,
                corrected=ratio,
                exact=exact
            ))
        if values:
            values = np.asarray(values)
            ax.plot(
                values[:, 0],
                values[:, 1],
                color="#009E73",
                marker="s",
                markersize=4,
                linewidth=2,
                label="Corrected ratio of averages"
            )
            ax.plot(
                values[:, 0],
                values[:, 2],
                color="#0072B2",
                marker="o",
                markersize=3,
                linestyle="--",
                linewidth=1.8,
                label="Full-data NSR"
            )
        ax.axhline(
            tuning[key]["r"],
            color="#CC3311",
            linestyle=":",
            linewidth=1.8,
            label="Calibrated threshold"
        )
        if oracle_step is not None:
            ax.axvline(
                oracle_step * b / problem["n"],
                color="#882255",
                linestyle="--",
                linewidth=1.8,
                label="Oracle switch"
            )
        if nsr_step is not None:
            ax.axvline(
                nsr_step * b / problem["n"],
                color="#EE9900",
                linestyle="-.",
                linewidth=1.8,
                label="NSR switch"
            )
        ax.set(
            title=key + " · seed 601",
            yscale="log",
            xlabel="SGD gradient passes",
            ylabel="Gradient NSR"
        )
    axes.flat[0].legend(fontsize=8, ncol=2)
    output.save_figure()
    profile_table = pd.DataFrame(profile_rows)
    fig, axes = plt.subplots(
        2, 4, figsize=(17, 8),
        layout="constrained", sharey=True
    )
    for ax, (key, problem) in zip(axes.flat, problems.items()):
        for method, history, _, _ in examples[key]["runs"]:
            costs = np.asarray([
                cost / problem["n"] for cost, _ in history
            ])
            values = np.asarray([
                value for _, value in history
            ])
            ax.plot(
                costs,
                np.maximum(values, 1e-15),
                label=method,
                color=palette[method],
                linestyle=line_styles[method],
                linewidth=1.8
            )
        ax.axhline(
            target,
            color="#777777",
            linestyle=":",
            linewidth=1
        )
        ax.set(
            title=key + " · seed 601",
            yscale="log",
            xlabel="Total gradient passes"
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Objective gap")
    axes.flat[0].legend(fontsize=8)
    output.save_figure()

    # Check evaluation coverage, first-hit accounting, and oracle ordering before exporting.
    assert len(results) == 8 * 8 * 5
    assert len(summary) == 8 * 5
    assert results.groupby(
        ["scenario", "method"]
    ).size().eq(8).all()
    assert (results.loc[results.hit, "passes"] <= budget_passes).all()
    assert results.loc[~results.hit, "passes"].isna().all()
    assert np.allclose(
        results.loc[results.hit, "passes"],
        results.loc[results.hit, "restricted"]
    )
    assert np.allclose(
        results.loc[~results.hit, "restricted"],
        budget_passes
    )
    for key, frame in results.groupby("scenario"):
        n = int(settings.set_index("scenario").loc[key, "n"])
        checks_paid = frame.diagnostic * n / q
        assert np.allclose(checks_paid, np.round(checks_paid))
        hits = frame.loc[frame.hit]
        assert (hits.diagnostic <= hits.passes).all()
        wide = frame.pivot(
            index="seed",
            columns="method",
            values="passes"
        )
        common = wide[["Grid oracle", "Tuned fixed"]].dropna()
        assert (
            common["Grid oracle"] <= common["Tuned fixed"] + 1e-10
        ).all()

    # Summarize switch timing and separate diagnostic overhead from the observed cost difference.
    nsr_summary = summary.loc[summary["method"] == "Corrected NSR"].set_index("scenario")
    fixed_summary = summary.loc[summary["method"] == "Tuned fixed"].set_index("scenario")
    oracle_summary = summary.loc[summary["method"] == "Grid oracle"].set_index("scenario")
    paired_fixed = paired.loc[paired["reference"] == "Tuned fixed"].set_index("scenario")
    support_table = pd.DataFrame({
        "paired_hits": paired_fixed["paired_hits"],
        "NSR_wins": paired_fixed["wins"],
        "mean_cost_difference": paired_fixed["mean_difference"],
        "mean_diagnostic_cost": nsr_summary["diagnostic"],
        "mean_tau_fixed": fixed_summary["mean_tau"],
        "mean_tau_oracle": oracle_summary["mean_tau"],
        "mean_tau_NSR": nsr_summary["mean_tau"],
    })

    # All paired runs hit the target, so these terms use the same seeds.
    if (paired_fixed["paired_hits"] == len(test_seeds)).all():
        support_table["mean_path_cost_difference"] = (
            support_table["mean_cost_difference"] - support_table["mean_diagnostic_cost"]
        )
    display(support_table.round(4), name="support")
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
        "support_table": support_table,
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
