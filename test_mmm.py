"""Fast checks for the simulator, evaluation boundary and saved results. No sampling."""

import csv
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import fit
import verify


REFERENCE = Path(__file__).resolve().parent / "reference"
PARAMS = (
    np.array([[0.18, 0.65, 0.28], [0.72, 0.15, 0.44]]),
    np.array([[18, 43, 38], [25, 20, 55]]),
    np.array([[41, 46, 35], [30, 25, 40]]),
)


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y = fit.generate()

    def test_regenerate_public_study(self):
        self.assertEqual(self.x.shape, (156, 3))
        self.assertEqual(self.y.shape, (156,))
        self.assertTrue(np.isfinite(self.x).all() and (self.x >= 0).all())
        self.assertTrue(np.isfinite(self.y).all())
        saved = np.loadtxt(REFERENCE / "weeks.csv", delimiter=",", skiprows=1)
        assert_allclose(np.column_stack((self.x, self.y)), saved[:, 1:5], atol=1e-7, rtol=0)

    def test_held_out_mae_against_independent_ols_targets(self):
        seasonal, spend = fit.baselines(self.x, self.y, 130)
        for prediction, target in [(seasonal, 5.12446348), (spend, 4.01022000)]:
            self.assertEqual(prediction.shape, self.y.shape)
            mae = np.mean(np.abs(prediction[130:] - self.y[130:]))
            self.assertAlmostEqual(mae, target, places=6)

    def test_holdout_orders_cannot_affect_either_fit(self):
        for cut in (78, 104, 130):
            changed = self.y.copy()
            changed[cut:] += 1000
            original = fit.baselines(self.x, self.y, cut)
            assert_allclose(fit.baselines(self.x, changed, cut), original)

    def test_sampler_only_receives_training_prefix(self):
        for cut, prior in verify.BACKTEST:
            with self.subTest(cut=cut, prior=prior), patch.object(
                fit, "sample", side_effect=RuntimeError("stop before sampling")
            ) as sample:
                with self.assertRaisesRegex(RuntimeError, "stop before sampling"):
                    fit.train_fold(self.x, self.y, cut, prior, 1)
                x, y, used_prior, *_ = sample.call_args.args
                assert_array_equal(x, self.x[:cut])
                assert_array_equal(y, self.y[:cut])
                self.assertEqual(used_prior, prior)

    def test_fixed_response_baseline(self):
        features = verify.fixed_features(self.x)
        _, _, controls = verify.regenerate()
        design = np.column_stack([controls, features])
        for cut, expected in [(78, 4.10533), (104, 5.00335), (130, 3.32318)]:
            beta = np.linalg.lstsq(design[:cut], self.y[:cut], rcond=None)[0]
            error = (design @ beta - self.y)[cut:cut + 26]
            self.assertAlmostEqual(np.abs(error).mean(), expected, places=5)
        changed = self.x.copy()
        changed[104:] = 0
        assert_allclose(verify.fixed_features(changed)[:104], features[:104])

    def test_future_spend_cannot_affect_past_weeks(self):
        changed = self.x.copy()
        changed[130:] *= 5
        effect = fit.response(self.x, *PARAMS)
        self.assertEqual(effect.shape, (2, 156))
        assert_allclose(fit.response(changed, *PARAMS)[:, :130], effect[:, :130])
        original = np.asarray(fit.baselines(self.x, self.y, 130))
        other = np.asarray(fit.baselines(changed, self.y, 130))
        assert_allclose(other[:, :130], original[:, :130])
        self.assertFalse(np.allclose(other[1, 130:], original[1, 130:]))

    def test_impulse_expires_after_ten_weeks(self):
        x = np.zeros((12, 3))
        x[0, 0] = 20
        weights = 0.18 ** np.arange(10)
        stock = 20 * weights / weights.sum()
        expected = np.r_[41 * stock / (18 + stock), 0, 0]
        assert_allclose(fit.response(x, *PARAMS)[0], expected, atol=1e-12)

    def test_allocation_preserves_history_and_pairs_draws(self):
        grid, delta = fit.deltas(self.x, PARAMS)
        assert_array_equal(grid, np.arange(15, 66))
        self.assertEqual(delta.shape, (2, 51))
        assert_array_equal(delta[:, 25], 0)

        def full_history_total(video):
            plan = np.tile([20, video, 80 - video], (8, 1))
            effect = fit.response(np.vstack((self.x, plan)), *PARAMS)
            return effect[:, -8:].sum(axis=1)

        baseline = full_history_total(40)
        for i, video in enumerate(grid):
            assert_allclose(delta[:, i], full_history_total(video) - baseline, atol=1e-10)
        self.assertAlmostEqual(delta[0, 35], -2.25489286, places=6)


class ExportTests(unittest.TestCase):
    def test_snapshot_is_not_a_backtest(self):
        with self.assertRaisesRegex(ValueError, "backtest required"):
            verify.verify(REFERENCE, require_backtest=True)

    def test_diagnostic_gates(self):
        base = dict(rhat=1.005, ess=400, tail=400, divergences=0)
        verify.check_diagnostics(base)
        for key, bad in [("rhat", 1.01), ("ess", 399), ("tail", 399),
                         ("divergences", 1), ("rhat", float("nan")), ("divergences", False)]:
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                verify.check_diagnostics({**base, key: bad})

    def test_original_passes(self):
        verify.verify(REFERENCE)

    def test_corrupted_exports_fail(self):
        for name, column, value in [
            ("weeks.csv", "prior50", "9999"),
            ("draws-25.csv", "noise", "nan"),
            ("allocation.csv", "video", "16"),
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                folder = shutil.copytree(REFERENCE, Path(tmp) / "copy")
                path = folder / name
                with path.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                row = rows[-1] if name == "weeks.csv" else rows[1]
                row[rows[0].index(column)] = value
                with path.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(rows)
                with self.assertRaises(ValueError):
                    verify.verify(folder)


if __name__ == "__main__":
    unittest.main()
