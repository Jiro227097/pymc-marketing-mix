"""Audit a saved MMM run with NumPy alone. Run: python verify.py [DIR]"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


TRAIN, TEST, N = 130, 26, 156
GRID = np.arange(15, 66)
PRIMARY = [(130, 50), (130, 25)]
BACKTEST = PRIMARY + [(78, 50), (104, 50)]
TRUTH = np.array([[0.18, 0.65, 0.28, 18, 43, 38, 41, 46, 35]])
INPUT_HEADER = "week0,search,video,social,orders"
WEEK_HEADER = INPUT_HEADER + ",seasonal_trend,prior50,prior25"
INTERVAL_HEADER = "cut,prior,week0,estimate,q05,q95,actual"
SUPPORT_HEADER = "video,social,gap,in_gap_range,in_hull"
SAMPLER_HEADER = "chain,draw,diverging,"
DRAW_HEADER = (
    "decay_search,decay_video,decay_social,half_search,half_video,half_social,"
    "scale_search,scale_video,scale_social,baseline,trend,cos,sin,noise"
)
PLAN_HEADER = (
    "video,social,truth,q05_50,median_50,q95_50,p_positive_50,"
    "q05_25,median_25,q95_25,p_positive_25"
)


def require(ok, label):
    if not ok:
        raise ValueError(f"Verification failed: {label}")


def read_record(path):
    """Reject duplicate fields at any depth, including escaped spellings."""
    def unique(items):
        obj = {}
        for key, value in items:
            require(key not in obj, f"{path.name} duplicate field {key!r}")
            obj[key] = value
        return obj

    def number(text):
        value = float(text)
        require(math.isfinite(value), f"{path.name} non-finite number")
        return value

    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                     parse_constant=number, parse_float=number)
    require(isinstance(doc, dict), f"{path.name} must contain an object")
    if "schema" in doc:
        require(type(doc["schema"]) is int and doc["schema"] == 2, "unknown schema")
    return doc


def match(label, actual, expected, atol=1.5e-5):
    """Allow for the precision of the exported CSVs. Never broadcast a scalar."""
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f"{label} shape")
    for x in (a, b):
        require(x.dtype.kind in "fiu" and np.isfinite(x).all(), f"{label} values")
    error = np.abs(a - b).max()
    require(error <= atol, f"{label} (max error {error:.6g})")


def read_csv(path, header, rows):
    require(path.is_file(), f"missing {path.name}")
    with path.open(encoding="utf-8") as stream:
        require(stream.readline().strip() == header, f"{path.name} columns")
        values = np.loadtxt(stream, delimiter=",", comments=None)
    require(values.shape == (rows, len(header.split(","))), f"{path.name} shape")
    require(np.isfinite(values).all(), f"{path.name} non-finite value")
    return values


def contributions(spend, parameters):
    """Ten-week adstock by recurrence, independent of the model's lag matrix."""
    decay, half, scale = np.split(parameters[:, :9], 3, axis=1)
    stock = np.zeros_like(decay)
    denominator = sum(decay**i for i in range(10))
    expired = decay**10
    for k, row in enumerate(spend):
        stock = decay * stock + row
        if k >= 10:
            stock -= expired * spend[k - 10]
        x = stock / denominator
        yield (scale * x / (x + half)).sum(axis=1)


def allocation_deltas(spend, parameters):
    """Pair each proposed plan with the same draw under the 20/40/40 plan."""
    totals = []
    for video in GRID:
        plan = np.tile([20, video, 80 - video], (8, 1))
        history = np.vstack((spend[-9:], plan))
        totals.append(sum(y for k, y in enumerate(contributions(history, parameters)) if k >= 9))
    totals = np.stack(totals)
    return totals - totals[GRID == 40]


def check_diagnostics(fit):
    for key in ("rhat", "ess", "tail", "divergences"):
        value = fit[key]
        require(type(value) in (int, float) and np.isfinite(value), key)
    require(0 < fit["rhat"] < 1.01, "R-hat")
    require(min(fit["ess"], fit["tail"]) >= 400, "bulk/tail ESS")
    require(type(fit["divergences"]) is int and fit["divergences"] == 0, "divergences")


def check_draw_index(index, count):
    """Chain-major order, one flag per retained draw. No warmup rows."""
    match("chain order", index[:, 0], np.repeat(np.arange(4), 1000), 0)
    match("draw order", index[:, 1], np.tile(np.arange(1000), 4), 0)
    flags = index[:, 2]
    require(np.isin(flags, (0, 1)).all(), "invalid divergence flag")
    require(int(flags.sum()) == count, "divergence count disagrees with flags")


def support(spend):
    """Convex hull via monotone chains. The fitter uses SciPy half-spaces."""
    points = sorted(set(map(tuple, spend[:TRAIN, 1:3])))

    def turn(a, b, c):
        return (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])

    def half(seq):
        stack = []
        for point in seq:
            while len(stack) > 1 and turn(stack[-2], stack[-1], point) <= 0:
                stack.pop()
            stack.append(point)
        return stack[:-1]

    polygon = half(points) + half(reversed(points))
    require(len(polygon) >= 3, "insufficient two-dimensional variation")
    plans = np.column_stack([GRID, 80-GRID])
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    inside = [all(turn(a, b, c) >= -1e-9 for a, b in edges) for c in plans]
    observed = np.array([v - s for v, s in points])
    gap = plans[:, 0] - plans[:, 1]
    in_range = (gap >= observed.min()) & (gap <= observed.max())
    return np.column_stack([plans, gap, in_range, inside])


def paired_block_summary(deltas):
    """Resample within each 26-week holdout. Positive values favor PyMC."""
    errors = np.asarray(deltas, dtype=float)
    require(errors.shape == (3, TEST) and np.isfinite(errors).all(), "paired errors")
    rng = np.random.default_rng(1907)
    means = np.zeros(20000)
    for fold in errors:
        starts = rng.integers(0, TEST, size=(len(means), (TEST+3)//4))
        weeks = (starts[:, :, None] + np.arange(4)).reshape(len(means), -1)[:, :TEST] % TEST
        means += fold[weeks].mean(axis=1) / len(errors)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return errors.mean(), lo, hi, int((errors > 0).sum())


def regenerate():
    """Recreate the synthetic observations without using any saved estimates."""
    rng = np.random.default_rng(1907)
    shared = np.clip(rng.normal(40, 14, N), 14, 79)
    spend = np.column_stack([
        np.clip(rng.normal(20, 8, N), 2, 42),
        np.clip(shared + rng.normal(0, 2, N), 4, 85),
        np.clip(shared + rng.normal(0, 2, N), 4, 85),
    ])
    t = np.arange(N) / 52
    controls = np.column_stack((np.ones(N), t - 1, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)))
    orders = controls @ [105, 5, -6, 12] + rng.normal(0, 4.8, N)
    orders += np.concatenate(list(contributions(spend, TRUTH)))
    return spend, orders, controls


def read_run(root, report, inputs, require_backtest):
    """The original portfolio snapshot predates the run manifest and intervals."""
    manifest = root / "run.json"
    modern = "spendMAE" in report or "schema" in report or any(
        (root / name).exists() for name in ("run.json", "inputs.csv", "intervals.csv", "support.csv")
    )
    if not modern:
        require(not require_backtest, "backtest required, found legacy snapshot")
        return PRIMARY, report["fits"], None
    require(manifest.is_file() and "spendMAE" in report, "incomplete training export")
    run = read_record(manifest)
    require(run.get("schema") == report.get("schema"), "manifest schema mismatch")
    for key, expected in dict(seed=1907, chains=4, draws=1000, tune=1000).items():
        require(run.get(key) == expected, f"run.json {key}")
    settings = (run.get("target_accept"), run.get("step_scale"))
    require(settings in [(0.99, 0.05), (0.96, 0.25)], "sampler settings")
    for key in ("python", "platform", "architecture"):
        require(isinstance(run.get(key), str) and run[key].strip(), key)
    for pkg in ("numpy", "scipy", "pymc", "pytensor", "arviz"):
        version = run["versions"].get(pkg)
        require(isinstance(version, str) and version.strip(), f"{pkg} version")
    folds = run["folds"]
    schedule = BACKTEST if require_backtest or len(folds) > 2 else PRIMARY
    if schedule == BACKTEST:
        require(settings == (0.99, 0.05), "backtest sampler settings")
    require([(r["cut"], r["prior"]) for r in folds] == schedule, "fold order or count")
    for fit, row in zip(report["fits"], folds):
        require({k: v for k, v in fit.items() if k != "delta"} == row, "fold reports differ")
    raw = read_csv(root / "inputs.csv", INPUT_HEADER, N)
    match("input week order", raw[:, 0], np.arange(N), 0)
    match("inputs", raw, inputs, 1e-9)
    intervals = read_csv(root / "intervals.csv", INTERVAL_HEADER, TEST * len(folds))
    return schedule, folds, intervals.reshape(len(folds), TEST, -1)


def recheck_chains(draws, fit):
    """Rebuild rank diagnostics from chain-major CSV rows. Requires ArviZ."""
    import arviz as az

    chains = draws.reshape(4, 1000, -1)
    data = az.from_dict(posterior={"parameters": chains})
    summary = az.summary(data, kind="diagnostics", round_to="none")
    require(np.isfinite(summary[["r_hat", "ess_bulk", "ess_tail"]].values).all(), "chains")
    match("rank R-hat", summary.r_hat.max(), fit["rhat"])
    match("bulk ESS", summary.ess_bulk.min(), fit["ess"])
    match("tail ESS", summary.ess_tail.min(), fit["tail"])


def fixed_features(spend):
    """Use the decay prior mean and half-saturation prior medians. No fitted lags."""
    weights = 0.4 ** np.arange(10)
    stock = np.column_stack([
        np.convolve(col, weights / weights.sum())[:len(spend)] for col in spend.T
    ])
    return stock / (stock + [20, 40, 40])


def compare_plans(spend, design, orders, cut, draws):
    """Vary only the training prefix. Hold the planning date fixed after week 156."""
    beta = np.linalg.pinv(design[:cut]) @ orders[:cut]

    def simulate(video):
        path = np.vstack([spend, np.tile([20, video, 80 - video], (8, 1))])
        ols = fixed_features(path)[-8:].sum(axis=0) @ beta[-3:]
        effects = contributions(path[-17:], draws)
        return ols, sum(v for i, v in enumerate(effects) if i >= 9)

    a, x = simulate(50)
    b, y = simulate(40)
    lo, mid, hi = np.percentile(x - y, [5, 50, 95])
    print(f"  Shift 10 to video | fixed OLS {a-b:+.2f}, MMM {mid:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}]")


def audit_fold(root, spec, fit, spend, orders, controls, intervals, diagnostics, flags):
    cut, prior = spec
    tag = str(prior) if cut == TRAIN else f"{prior}-cut{cut}"
    check_diagnostics(fit)
    require(fit["prior"] == prior, "prior order")
    header = (SAMPLER_HEADER if flags else "") + DRAW_HEADER
    draws = read_csv(root / f"draws-{tag}.csv", header, 4000)
    if flags:
        check_draw_index(draws[:, :3], fit["divergences"])
        draws = draws[:, 3:]
    if diagnostics:
        recheck_chains(draws, fit)
    require(((draws[:, :3] > 0) & (draws[:, :3] < 1)).all(), "decay")
    require((draws[:, 3:9] > 0).all() and (draws[:, 13] > 0).all(), "scale and noise")
    window = slice(cut, cut + TEST)
    target = orders[window]
    means = np.stack([
        draws[:, 9:13] @ controls[k] + effect
        for k, effect in enumerate(contributions(spend[:window.stop], draws))
    ], axis=1)
    medians = np.median(means, axis=0)

    def linear(design):
        return design @ (np.linalg.pinv(design[:cut]) @ orders[:cut])

    def mae(prediction):
        return float(np.abs(prediction[window] - target).mean())

    seasonal = linear(controls)
    current = linear(np.column_stack((controls, spend)))
    design = np.column_stack((controls, fixed_features(spend)))
    fixed = linear(design)
    match("MMM MAE", fit["mae"], mae(medians))
    if intervals is not None:
        # These intervals include observation noise. Allocation deltas exclude it.
        rng = np.random.default_rng([1907, prior, cut])
        noise = rng.normal(size=(len(draws), TEST)) * draws[:, 13:14]
        low, high = np.percentile(means[:, window] + noise, [5, 95], axis=0)
        keys = np.column_stack((np.tile(spec, (TEST, 1)), np.arange(cut, window.stop)))
        match("interval keys", intervals[:, :3], keys, 0)
        expected = np.column_stack((medians[window], low, high, target))
        match("interval rows", intervals[:, 3:], expected, 1e-8)
        covered = (low <= target) & (target <= high)
        wins = np.abs(medians[window] - target) < np.abs(current[window] - target)
        match("coverage", fit["covered"], covered.sum(), 0)
        match("wins", fit["wins"], wins.sum(), 0)
        match("mean interval width", fit["width"], (high - low).mean())
        match("fold seasonal MAE", fit["baselineMAE"], mae(seasonal))
        match("fold spend MAE", fit["spendMAE"], mae(current))
    print(f"Cut {cut}, prior {prior} | MAE: seasonal {mae(seasonal):.4f}, "
          f"current-spend OLS {mae(current):.4f}, fixed-response OLS {mae(fixed):.4f}, "
          f"MMM {mae(medians):.4f}")
    compare_plans(spend, design, orders, cut, draws)
    errors = np.abs(fixed[window] - target) - np.abs(medians[window] - target)
    return draws, medians, seasonal, mae(seasonal), mae(current), errors


def verify(directory="outputs", require_backtest=False, diagnostics=False, require_draw_flags=False):
    root = Path(directory)
    report = read_record(root / "mmm.json")
    flags = report.get("schema") == 2
    require(flags or not require_draw_flags, "per-draw divergence flags required")
    weeks = read_csv(root / "weeks.csv", WEEK_HEADER, N)
    plans = read_csv(root / "allocation.csv", PLAN_HEADER, len(GRID))
    require((report["train"], report["test"]) == (TRAIN, TEST), "holdout")
    require(len(report["fits"]) == len(PRIMARY), "number of fits")
    match("week order", weeks[:, 0], np.arange(N), 0)
    match("allocation order", report["allocation"], GRID, 0)
    match("budget grid", plans[:, :2], np.column_stack((GRID, 80 - GRID)), 0)
    spend, orders, controls = regenerate()
    inputs = np.column_stack((np.arange(N), spend, orders))
    match("observations", weeks[:, :5], inputs)
    match("training correlation", report["corr"], np.corrcoef(spend[:TRAIN, 1:].T)[0, 1])
    truth = allocation_deltas(spend, TRUTH)[:, 0]
    match("allocation truth", plans[:, 2], truth)
    match("reported truth", report["trueDelta"], truth)
    schedule, folds, intervals = read_run(root, report, inputs, require_backtest)
    geometry = support(spend)
    if flags:
        saved = read_csv(root / "support.csv", SUPPORT_HEADER, len(GRID))
        match("plan support", saved, geometry, 0)
    else:
        require(not (root / "support.csv").exists(), "support without schema")
        print("Legacy export | no draw flags, checking reported divergences only.")
    print(f"130 training weeks | {geometry[:, 3].sum()}/51 inside spend-gap range, "
          f"{geometry[:, 4].sum()}/51 inside video/social convex hull.")
    paired = {}
    for i, spec in enumerate(schedule):
        rows = None if intervals is None else intervals[i]
        draws, medians, seasonal, base_mae, spend_mae, errors = audit_fold(
            root, spec, folds[i], spend, orders, controls, rows, diagnostics, flags
        )
        if spec[1] == 50:
            paired[spec[0]] = errors
        if spec not in PRIMARY:
            continue
        match("seasonal predictions", weeks[:, 5], seasonal)
        match("seasonal MAE", report["baselineMAE"], base_mae)
        if intervals is not None:
            match("current-spend MAE", report["spendMAE"], spend_mae)
        match("weekly medians", weeks[:, 6 + i], medians)
        delta = allocation_deltas(spend, draws)
        quantiles = np.percentile(delta, [5, 50, 95], axis=1).T
        stats = np.column_stack((quantiles, (delta > 0).mean(axis=1)))
        match("scenario JSON", report["fits"][i]["delta"], stats)
        match("scenario CSV", plans[:, 3 + 4 * i : 7 + 4 * i], stats)
    if schedule == BACKTEST:
        mean, lo, hi, wins = paired_block_summary([paired[k] for k in sorted(paired)])
        print(f"Fixed MAE minus MMM MAE {mean:+.5f}, {wins}/78 weekly wins for MMM. "
              f"Descriptive 4-week block bootstrap 95% range [{lo:+.3f}, {hi:+.3f}].")
    if flags:
        print(f"Verified {4000*len(folds):,} ordered chain/draw divergence flags.")
    print("Verified 156 weeks, 51 allocations under both priors and reported diagnostic gates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="outputs")
    parser.add_argument("--require-backtest", action="store_true", help="Require all four fits")
    parser.add_argument("--diagnostics", action="store_true", help="Recompute R-hat and ESS with ArviZ")
    parser.add_argument("--require-draw-flags", action="store_true", help="Reject legacy exports")
    args = parser.parse_args()
    verify(args.directory, require_backtest=args.require_backtest, diagnostics=args.diagnostics,
           require_draw_flags=args.require_draw_flags)
