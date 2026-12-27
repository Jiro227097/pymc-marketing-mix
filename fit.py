"""Synthetic marketing mix experiment. Run python fit.py --backtest for all folds."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

# Each NUTS worker needs one BLAS thread. Set this before NumPy or PyMC loads.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

N, TRAIN, TEST, LAGS = 156, 130, 26, 10
SEED, DRAWS, WARMUP, CHAINS = 1907, 1000, 1000, 4
TRUE_PARAMETERS = tuple(np.array([v], dtype=float) for v in (
    [0.18, 0.65, 0.28], [18, 43, 38], [41, 46, 35]
))
CHANNELS = ("search", "video", "social")
DRAW_NAMES = [
    f"{p}_{c}" for p in ("decay", "half", "scale") for c in CHANNELS
] + ["baseline", "trend", "cos", "sin", "noise"]


def controls(t):
    angle = t * 2 * np.pi / 52
    return np.stack([t / 52 - 1, np.cos(angle), np.sin(angle)], axis=-1)


def lagged(x):
    """Index k is the spend k weeks ago. Pre-series exposure is zero."""
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected nonnegative finite spend of shape (weeks, 3)")
    return np.stack([np.pad(x, ((k, 0), (0, 0)))[:len(x)] for k in range(LAGS)], axis=2)


def response(x, decay, half, scale):
    weights = decay[:, :, None] ** np.arange(LAGS)
    weights /= weights.sum(axis=2, keepdims=True)
    stock = np.einsum("dck,tck->dtc", weights, lagged(x))
    return (stock / (half[:, None, :] + stock) * scale[:, None, :]).sum(axis=2)


def generate():
    """Generate correlated video and social spending, then continuous order volume."""
    r = np.random.default_rng(SEED)
    shared = np.clip(40 + r.normal(0, 14, N), 14, 79)
    spend = np.column_stack([
        np.clip(r.normal(20, 8, N), 2, 42),
        np.clip(shared + r.normal(0, 2, N), 4, 85),
        np.clip(shared + r.normal(0, 2, N), 4, 85),
    ])
    baseline = 105 + controls(np.arange(N)) @ np.array([5, -6, 12])
    y = baseline + response(spend, *TRUE_PARAMETERS)[0] + r.normal(0, 4.8, N)
    return spend, y


def baselines(spend, y, cut):
    """OLS with and without current spend, fitted on the training prefix only."""
    if not 7 < cut < len(y) or len(spend) != len(y):
        raise ValueError("Invalid training boundary")
    x = np.column_stack([np.ones(len(y)), controls(np.arange(len(y)))])

    def predict(features):
        return features @ np.linalg.lstsq(features[:cut], y[:cut], rcond=None)[0]

    return predict(x), predict(np.column_stack([x, spend]))


def sample(train_x, train_y, prior, cores, original=False):
    """Only training arrays cross the sampler boundary."""
    import pymc as pm

    with pm.Model():
        intercept = pm.Normal("baseline", 100, 50)
        ctrl = pm.Normal("trend_season", 0, 20, shape=3)
        scale = pm.HalfNormal("scale", prior, shape=3)
        decay = pm.Beta("decay", 2, 3, shape=3)
        half = pm.LogNormal("half", np.log([20., 40., 40.]), 0.55, shape=3)
        noise = pm.HalfNormal("noise", 10)
        w = decay[:, None] ** np.arange(LAGS)
        stock = (lagged(train_x) * (w / w.sum(axis=1, keepdims=True))[None, :, :]).sum(axis=2)
        mu = intercept + pm.math.dot(controls(np.arange(len(train_y))), ctrl)
        mu += (scale * stock / (stock + half)).sum(axis=1)
        pm.Normal("orders", mu=mu, sigma=noise, observed=train_y)
        return pm.sample(
            draws=DRAWS, tune=WARMUP, chains=CHAINS, cores=cores, random_seed=SEED,
            progressbar=False, return_inferencedata=True,
            target_accept=0.96 if original else 0.99,
            nuts={"step_scale": 0.25 if original else 0.05},
        )


def diagnostics(idata):
    import arviz as az

    for values in idata.posterior.data_vars.values():
        if not np.isfinite(values.values).all():
            raise ValueError("Non-finite posterior")
    stats = az.summary(idata, kind="diagnostics", round_to="none")
    if not np.isfinite(stats[["r_hat", "ess_bulk", "ess_tail"]].to_numpy()).all():
        raise ValueError("Non-finite diagnostics")
    result = dict(rhat=float(stats.r_hat.max()), ess=float(stats.ess_bulk.min()),
                  tail=float(stats.ess_tail.min()), divergences=int(idata.sample_stats.diverging.sum()))
    if ((stats.r_hat <= 0).any() or result["rhat"] >= 1.01
            or min(result["ess"], result["tail"]) < 400 or result["divergences"]):
        raise RuntimeError(f"Sampler failed diagnostics: {result}")
    return result


def deltas(spend, params):
    """Paired changes in expected eight-week orders after the last observed week."""
    grid = list(range(15, 66))

    def plan(video):
        new = np.tile([20., video, 80. - video], (8, 1))
        path = np.vstack([spend[-(LAGS - 1):], new])
        return response(path, *params)[:, -8:].sum(axis=1)

    reference = plan(40)
    return grid, np.column_stack([plan(v) - reference for v in grid])


def plan_support(train_spend, grid):
    """A two-channel extrapolation screen, conditional on the training prefix."""
    from scipy.spatial import ConvexHull

    points = train_spend[:, 1:3]
    observed = points[:, 0] - points[:, 1]
    plans = np.column_stack([grid, 80-np.asarray(grid)])
    gap = plans[:, 0] - plans[:, 1]
    in_range = (gap >= observed.min()) & (gap <= observed.max())
    faces = ConvexHull(points).equations
    inside = (plans @ faces[:, :2].T + faces[:, 2] <= 1e-9).all(axis=1)
    return np.column_stack([plans, gap, in_range, inside])


def indexed_draws(idata, posterior, draws):
    """Align sampler flags with chain-major parameter rows using xarray coordinates."""
    flags = idata.sample_stats.diverging.stack(sample_id=("chain", "draw"))
    if not flags.indexes["sample_id"].equals(posterior.indexes["sample_id"]):
        raise ValueError("Sampler and posterior chain/draw coordinates differ")
    if not np.isin(flags.values, (0, 1)).all():
        raise ValueError("Invalid divergence flag")
    return np.column_stack([flags.chain.values, flags.draw.values, flags.values, draws])


def train_fold(spend, y, cut, prior, cores, original=False):
    print(f"Training weeks [0,{cut}), scale {prior}", flush=True)
    idata = sample(spend[:cut], y[:cut], prior, cores, original)
    stats = diagnostics(idata)
    p = idata.posterior.stack(sample_id=("chain", "draw"))
    params = tuple(p[k].values.T for k in ("decay", "half", "scale"))
    trend = p.trend_season.values.T
    noise = p.noise.values
    draws = np.column_stack([*params, p.baseline.values, trend, noise])
    if draws.shape != (CHAINS * DRAWS, len(DRAW_NAMES)):
        raise ValueError("Unexpected posterior shape")
    # Use contemporaneous spend but never a subsequent week's spend.
    path = spend[:cut + TEST]
    mean = p.baseline.values[:, None] + trend @ controls(np.arange(len(path))).T
    mean += response(path, *params)
    prediction = np.median(mean, axis=0)
    rng = np.random.default_rng([SEED, prior, cut])
    predictive = mean[:, cut:] + noise[:, None] * rng.normal(size=(len(draws), TEST))
    low, high = np.quantile(predictive, [0.05, 0.95], axis=0)
    target = y[cut:cut + TEST]
    seasonal, linear = baselines(spend, y, cut)

    def mae(series):
        return float(np.mean(np.abs(series[cut:cut + TEST] - target)))

    report = dict(cut=cut, prior=prior, **stats, mae=mae(prediction),
                  baselineMAE=mae(seasonal), spendMAE=mae(linear),
                  covered=int(np.count_nonzero((low <= target) & (target <= high))),
                  width=float(np.mean(high - low)),
                  wins=int(np.count_nonzero(
                      np.abs(prediction[cut:] - target) < np.abs(linear[cut:cut + TEST] - target)
                  )))
    print(json.dumps(report, allow_nan=False), flush=True)
    return report, prediction, indexed_draws(idata, p, draws), params, low, high


def save_csv(path, data, names):
    np.savetxt(path, data, fmt="%.15g", delimiter=",", header=",".join(names), comments="")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(out, backtest=False, cores=2, generate_only=False, original=False):
    from verify import verify

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty. Use --out with a fresh directory.")
    out.mkdir(parents=True, exist_ok=True)
    spend, y = generate()
    t = np.arange(N)
    save_csv(out / "inputs.csv", np.column_stack([t, spend, y]), ["week0", *CHANNELS, "orders"])
    if generate_only:
        return
    seasonal, _ = baselines(spend, y, TRAIN)
    grid, truth = deltas(spend, TRUE_PARAMETERS)
    save_csv(out / "support.csv", plan_support(spend[:TRAIN], grid),
             ["video", "social", "gap", "in_gap_range", "in_hull"])
    report = dict(schema=2, train=TRAIN, test=TEST, allocation=grid, trueDelta=truth[0].round(5).tolist(),
                  corr=float(np.corrcoef(spend[:TRAIN, 1:].T)[0, 1]), fits=[])
    plan_values = [grid, 80 - np.array(grid), report["trueDelta"]]
    plan_names = ["video", "social", "truth"]
    predictions, folds, intervals = [], [], []
    spec = [(TRAIN, 50), (TRAIN, 25)]
    if backtest:
        spec += [(78, 50), (104, 50)]
    for cut, prior in spec:
        result, pred, draws, params, lo, hi = train_fold(spend, y, cut, prior, cores, original)
        folds.append(result)
        tag = str(prior) if cut == TRAIN else f"{prior}-cut{cut}"
        save_csv(out / f"draws-{tag}.csv", draws, ["chain", "draw", "diverging", *DRAW_NAMES])
        intervals.extend(zip([cut] * TEST, [prior] * TEST, range(cut, cut + TEST),
                             pred[cut:], lo, hi, y[cut:cut + TEST]))
        if cut != TRAIN:
            continue
        predictions.append(pred)
        report.update(baselineMAE=result["baselineMAE"], spendMAE=result["spendMAE"])
        _, change = deltas(spend, params)
        quantiles = np.quantile(change, [0.05, 0.5, 0.95], axis=0).T
        table = np.column_stack([quantiles, (change > 0).mean(axis=0)]).round(6)
        report["fits"].append(dict(result, delta=table.tolist()))
        plan_values.extend(table.T)
        plan_names.extend(f"{name}_{prior}" for name in ("q05", "median", "q95", "p_positive"))
    save_csv(out / "allocation.csv", np.column_stack(plan_values), plan_names)
    save_csv(out / "weeks.csv", np.column_stack([t, spend, y, seasonal, *predictions]),
             ["week0", *CHANNELS, "orders", "seasonal_trend", "prior50", "prior25"])
    save_csv(out / "intervals.csv", intervals, ["cut", "prior", "week0", "estimate", "q05", "q95", "actual"])
    save_json(out / "mmm.json", report)
    save_json(out / "run.json", dict(
        schema=2, seed=SEED, chains=CHAINS, draws=DRAWS, tune=WARMUP, folds=folds,
        target_accept=0.96 if original else 0.99, step_scale=0.25 if original else 0.05,
        python=platform.python_version(), platform=platform.system(), architecture=platform.machine(),
        versions={k: version(k) for k in ["pymc", "pytensor", "arviz", "numpy", "scipy"]},
    ))
    verify(out, require_backtest=backtest, require_draw_flags=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="New or empty directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Add two earlier holdouts for scale 50")
    mode.add_argument("--generate-only", action="store_true", help="Write inputs.csv without training")
    mode.add_argument("--original", action="store_true", help="Repeat the original 130-week sampler settings")
    parser.add_argument("--cores", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    run(args.out, args.backtest, args.cores, args.generate_only, args.original)
