# Would you move 10% of the budget from social to video?

[Try the allocation slider](https://jiro227097.github.io/Jiro227097/?lang=en#mmm) · [日本語デモ](https://jiro227097.github.io/Jiro227097/?lang=ja#mmm) · [CI runs](https://github.com/Jiro227097/pymc-marketing-mix/actions/workflows/reproduce.yml)

**I’d keep the current split.** The proposed plan spends 50 on video and 30 on social each week. The gap is 20. In 130 training weeks the largest gap was 8.04. A model can predict weekly order volume well and still have little evidence for this change.

The [original synthetic study](reference/) estimated an eight-week change of −6.58 expected orders, with a 90% credible interval from −35.85 to +24.54. Video and social spend moved together (training correlation 0.980). I’d use a small randomized regional test before moving the full budget.

**予算は据え置き。** 週予算100のうち、検索を20に固定し、動画を40から50に増やす。SNSは40から30に減らす。8週間の期待注文数はどう変わるか。合成データなら答え合わせができます。公開デモの推定は中央値 −6.58件、90%信用区間 −35.85〜＋24.54件。生成式から求めた答えは −2.25件です。私なら地域間の影響を確認し、地域を無作為に割り付けてこの予算変更を小さく試します。

**過去に似た配分があったか。** 学習期間の動画費とSNS費を散布図にして、点全体を囲う最小の凸多角形を描くと、候補51案のうち内側または辺上に入るのは6案です。公開例の動画50・SNS30は範囲外です。予測の精度と予算変更を裏付ける証拠を分けて評価しました。

## Run it

The simulator creates all 156 weeks locally. No customer records, credentials, paid APIs or GPU. Tested with CPython 3.12 on Linux x86-64. Use a fresh virtual environment.

```bash
git clone https://github.com/Jiro227097/pymc-marketing-mix.git
cd pymc-marketing-mix
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python fit.py --backtest
python verify.py outputs --require-backtest --diagnostics --require-draw-flags
```

In PowerShell use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the environment steps. The full run fits four models. Allow several minutes on CPU. Use `--cores 1` for sequential chains and `--out another-run` to keep earlier outputs. A nonempty destination stops the run.

| To inspect | Command |
| --- | --- |
| Published results without fitting | `python verify.py reference` (only NumPy 2.3.5 needed) |
| Published rank diagnostics with ArviZ | `python verify.py reference --diagnostics` |
| Synthetic inputs only | `python fit.py --generate-only --out input-only` |
| Original demo sampler and split | `python fit.py --original --out original` |
| Two priors on the final split with revised sampler | `python fit.py --out final-split` |

[fit.py](fit.py) generates spend and continuous order volume, fits only training prefixes, exports the draws and audits the output. [verify.py](verify.py) independently reconstructs the lagged effects by recurrence, rebuilds the observations, recomputes errors and checks all 51 allocations under both priors. [Tests](test_mmm.py) include corrupted exports, future inputs and a check on exactly which rows cross the sampler boundary.

## Does the result survive an earlier cut?

Each row trains on weeks 1 through *n*, then predicts the next 26 weeks **conditional on spend through each week**. This is a way to compare response models when spend is known. The splits share training history. Their holdouts do not overlap.

| Train | Test | Trend + year | + current spend | Fixed response | PyMC | Inside 90% PI |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 78 | 79–104 | 5.07 | 4.58 | 4.11 | 4.02 | 26/26 |
| 104 | 105–130 | 7.91 | 6.18 | 5.00 | 4.80 | 23/26 |
| 130 | 131–156 | 5.12 | 4.01 | 3.32 | 3.36 | 23/26 |

All errors are MAE in weekly orders. The last column counts observations inside PyMC's predictive intervals, including observation noise. Across the 78 held-out weeks PyMC averaged 4.06 versus 4.92 for current spend and 4.14 for the fixed response. Its intervals covered 72 of 78 observations, with a mean width of 17.57. One series and three windows give limited evidence about calibration.

PyMC had the smaller absolute error in **48 of 78 weeks**. The mean paired improvement over fixed response was 0.08454 orders per week. The descriptive 95% bootstrap range was **−0.102 to +0.263**. I would not claim a stable advantage. To reproduce this check, the verifier resamples paired errors in four-week circular blocks within each holdout, truncates to 26 weeks and averages all three holdouts. It uses 20,000 replicates with seed 1907. The models stay fixed, so this omits uncertainty from fitting them on other histories.

- All models have an intercept, linear trend and annual sine and cosine. The two spend regressions use ordinary least squares. The fixed model transforms each channel's spend using decay 0.4 and half-saturation 20, 40, 40, taken from the prior mean for decay and prior medians for half-saturation.
- PyMC estimates each channel's decay, half-saturation and ceiling. Adstock is a normalized geometric average over the current week and nine lags, with zero spend before the series. Each channel contributes `ceiling * stock / (half + stock)`. The priors are Beta(2, 3), log-normal with log SD 0.55, and half-normal with scale 50. The noise is Gaussian.
- The simulator uses the same response family as the model, a favorable setup. The fixed regression was added after inspecting the original results. The comparison is exploratory. No real marketing return or causal identification is claimed.

## Same budget, different answers

The weekly baseline is 20 search, 40 video, 40 social. The simulator's known change for 20 / 50 / 30 is −2.25 orders. The table uses refitted models. The slider preserves the original results for comparison.

For all rows, freeze the decision date after week 156, keep the last nine weeks of ad history, then repeat each plan for eight weeks. Only the training cutoff changes. The values are changes in **expected** orders. Each PyMC draw sees both plans. The resulting 90% credible intervals omit observation noise.

| Train | Fixed response | PyMC median | 90% credible interval |
| ---: | ---: | ---: | ---: |
| 78 | +50.26 | +1.62 | [-28.38, +28.32] |
| 104 | +42.67 | +4.66 | [-27.57, +29.02] |
| 130 | -2.21 | -7.20 | [-35.61, +25.28] |

The [interactive snapshot](reference/) retains the original two fits. With ceiling scale 50, 38.0% of the draws favor the switch. Tightening it to 25 gives a median of −5.55 and a 90% interval of [−26.86, +17.01], with 34.7% in favor. Both leave room for a loss or a gain. A useful next observation would be a randomized regional test of the two splits, with spillovers checked and a decision threshold set in advance.

### Where the model extrapolates

For the final 130-week fit, `support.csv` screens all 51 plans using the training prefix alone. Search is held at 20 and video plus social equals 80.

| Screen | Video budgets passing | Count |
| --- | ---: | ---: |
| Video minus social in the observed range, −4.63 to +8.04 | 38–44 | 7 |
| Video and social inside or on their joint convex hull | 38–43 | 6 |

At 44 video and 36 social the gap looks familiar, but the pair is outside the hull. The fitter uses SciPy half-spaces. The verifier independently reconstructs the boundary with a monotone chain algorithm. Both screens ignore search, carryover and local data density. Being inside cannot establish a causal effect. The eight-week simulation still uses the last nine observed weeks of exposure.

<details>
<summary>Try a counterexample with identical histories and opposite decisions</summary>

Make the two channels move in perfect lockstep and exchange their effect ceilings. The two models give identical contributions for every historical week. Moving 10 to video then adds 14.64 expected orders in one world and loses 23.65 in the other. This limiting case is separate from the study above.

```python
import numpy as np
from fit import generate, response, deltas

x, _ = generate()
x[:, 1:] = x[:, 1:].mean(axis=1, keepdims=True)
params = (np.array([[.2, .4, .4]] * 2), np.array([[20, 40, 40]] * 2),
          np.array([[40, 60, 20], [40, 20, 60]]))
a, b = response(x, *params)
np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
grid, change = deltas(x, params)
print(change[:, grid.index(50)].round(2))
```

</details>

## What failed on the first run?

PyTensor warned that it could not link to optimized BLAS on this machine. The original sampler used target acceptance 0.96 and initial step scale 0.25. The tighter prior logged an overflow warning in a dot product. Its exported samples were finite. Extending that sampler to the 104-week cut produced one post-warmup divergence and stopped the run. I kept that failure criterion and reran **every** fold with 0.99 and 0.05. These revised fits supply both tables above.

Seed 1907, four NUTS chains per fit, 1,000 warmup steps and 1,000 retained draws per chain. Each run must have finite samples, zero divergences, maximum rank-normalized R-hat below 1.01 and minimum bulk and tail ESS of at least 400. Across the four revised fits the highest R-hat was 1.00313, the lowest bulk and tail ESS were 1061.3 and 1085.4, and there were no divergences.

### Can a contradictory record pass?

During review a deliberately duplicated divergence count of 1 followed by 0 passed because the JSON reader kept the last value. Both orders now fail in `mmm.json` and `run.json`. The reader checks nested fields and non-finite values too. The original study files were unchanged.

New exports use schema 2. Each posterior CSV row begins with zero-based `chain,draw,diverging`. The verifier checks row order, binary flags and their sum against the report for every fit. A full backtest has 16,000 retained rows. `--diagnostics` recomputes R-hat and ESS. Older files including `reference/` have no draw-level flags and explicitly report that limitation. Use `--require-draw-flags` to reject those files.

`run.json` records settings, versions and fold metrics. `intervals.csv` contains held-out predictions by zero-based week. Library builds and floating-point differences can change a new NUTS run. The replay checks saved results against their own draws, with up to 0.000015 absolute tolerance for rounded exports.

[CI](.github/workflows/reproduce.yml) runs tests and snapshot checks on pull requests. Changes to code, data, pins or the workflow on main trigger full training. A successful full run retains synthetic outputs for 30 days. The original snapshot remains available in Git.

I chose the commercial question and asked for a reproducible experiment. AI agents helped design the comparisons, implement the model and verifier, run the tests and write the documentation.
