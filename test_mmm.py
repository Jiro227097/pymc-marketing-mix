"""Fast checks for the simulator, evaluation boundary and saved results. No sampling."""

import csv
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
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
    def test_duplicate_keys_fail_in_both_files_and_both_orders(self):
        for left, right in [(1, 0), (0, 1)]:
            pair = f'"divergences":{left},"divergences":{right}'
            with self.subTest(order=pair), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "mmm.json").write_text('{"fits":[{' + pair + '}]}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "mmm.json duplicate field"):
                    verify.verify(root)
                (root / "run.json").write_text('{"folds":[{' + pair + '}]}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "run.json duplicate field"):
                    verify.read_run(root, {"spendMAE": 1}, None, True)

    def test_reject_invalid_metadata_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            for body in ['{"a":1,"a":2}', r'{"a":0,"\u0061":1}', '{"schema":2.0}',
                         '[]', '{"unknown":[NaN]}', '{"n":Infinity}', '{"x":-Infinity}',
                         '{"p":1e500}', '{"cut":', '{"schema":9}']:
                with self.subTest(body=body), self.assertRaises(ValueError):
                    path.write_text(body, encoding="utf-8")
                    verify.read_record(path)

    def test_legacy_export_cannot_claim_per_draw_audit(self):
        with self.assertRaisesRegex(ValueError, "per-draw divergence flags required"):
            verify.verify(REFERENCE, require_draw_flags=True)

    def test_flags_and_chain_order(self):
        import xarray as xr

        # The single flagged draw is deliberately off the chain boundary.
        flags = np.zeros((4, 1000), dtype=bool)
        flags[2, 17] = True
        stats = xr.Dataset({"diverging": (("chain", "draw"), flags)},
                           coords={"chain": np.arange(4), "draw": np.arange(1000)})
        posterior = stats.stack(sample_id=("chain", "draw"))
        values = np.arange(4000)[:, None]
        data = SimpleNamespace(sample_stats=stats)
        rows = fit.indexed_draws(data, posterior, values)
        assert_array_equal(rows[2017], [2, 17, 1, 2017])
        verify.check_draw_index(rows[:, :3], 1)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            verify.check_draw_index(rows[:, :3], 0)
        for column, value in [(0, 3), (1, 16), (2, .5), (2, np.nan)]:
            broken = rows[:, :3].astype(float)
            broken[2017, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                verify.check_draw_index(broken, 1)
        with self.assertRaisesRegex(ValueError, "coordinates differ"):
            fit.indexed_draws(data, posterior.isel(sample_id=slice(None, None, -1)), values)

    def test_spend_hull_and_marginal_gap_are_different_checks(self):
        spend, _ = fit.generate()
        audited = verify.support(spend)
        assert_array_equal(audited, fit.plan_support(spend[:130], verify.GRID))
        assert_array_equal(audited[audited[:, 3] == 1, 0], np.arange(38, 45))
        assert_array_equal(audited[audited[:, 4] == 1, 0], np.arange(38, 44))
        spend[130:, 1:] = [50, 30]
        assert_array_equal(audited, verify.support(spend))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            verify.support(np.ones_like(spend))

    def test_paired_bootstrap_respects_fold_boundaries(self):
        constant_folds = np.tile([[-1.0], [1.0], [3.0]], (1, 26))
        # Resampling within constant folds cannot change the overall mean.
        assert_allclose(verify.paired_block_summary(constant_folds), [1, 1, 1, 52])
        with self.assertRaisesRegex(ValueError, "paired errors"):
            verify.paired_block_summary(constant_folds[:2])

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
