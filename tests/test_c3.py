"""c3-r1 pure logic: linear probe, feature building, arm tables, ST2 variants, VLM plan, MIN_EFFECT, c2-r3 changes."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from artemotion import c2, c3, data, frozen, ft, st2, vlm


class MinEffectTest(unittest.TestCase):
    def test_gain_must_exceed_sd_and_min_effect(self):
        self.assertFalse(ft.verdict(0.5554, 0.0005, 0.5514)["beats_floor"])   # +0.004 > 1 SD but < 0.005
        v = ft.verdict(0.5570, 0.0005, 0.5514)
        self.assertTrue(v["beats_floor"] and v["meets_min_effect"] and v["exceeds_1sd"])
        self.assertFalse(ft.verdict(0.5570, 0.008, 0.5514)["beats_floor"])    # +0.0056 inside 1 SD
        self.assertEqual(ft.MIN_EFFECT, 0.005)


class FrozenTest(unittest.TestCase):
    def test_arm_tables(self):
        s3, s4 = frozen.lp_arms_s3(), frozen.lp_arms_s4()
        self.assertEqual(len(s3), 16)
        self.assertEqual(len(s4), 10)
        self.assertFalse(set(s3) & set(s4))
        for a, spec in {**s3, **s4}.items():
            self.assertEqual(a, a.lower())
            self.assertEqual(spec["family"] == "mm", spec["img"] is not None)
            if spec["family"] == "mm":
                self.assertIn(frozen.paired_text_arm(a), {**s3, **s4})

    def test_lang_segments(self):
        order, segs = frozen.lang_segments([2, 0, 2, 1, 0])
        self.assertEqual(np.asarray([2, 0, 2, 1, 0])[order].tolist(), [0, 0, 1, 2, 2])
        self.assertEqual(segs, [(0, 0, 2), (1, 2, 3), (2, 3, 5)])

    def test_build_features(self):
        t, i = np.ones((3, 4)), np.full((3, 2), 2.0)
        self.assertEqual(frozen.build_features({"img": None}, t, None).shape, (3, 4))
        self.assertEqual(frozen.build_features({"img": "b32"}, t, i).shape, (3, 6))
        x = frozen.build_features({"img": "s", "inter": True}, t, i)
        self.assertEqual(x.shape, (3, 8))
        np.testing.assert_allclose(x[:, 6:], 2.0 * np.sqrt(2))

    def test_dev_checks_one_file_per_worker_merged(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertIsNone(frozen.merge_dev_checks(t))
            (Path(t) / "dev_check_gpu0.json").write_text(json.dumps({"a+b": {"f1_mm": 0.5}}))
            (Path(t) / "dev_check_gpu1.json").write_text(json.dumps({"c+d": {"f1_mm": 0.6}}))
            self.assertEqual(sorted(frozen.merge_dev_checks(t)), ["a+b", "c+d"])

    def test_labse_uses_trained_pooler_with_logged_fallback(self):
        spec = frozen.TEXT_ENCODERS["labse"]
        self.assertEqual(spec["pool"], "pooler")
        self.assertEqual(spec["fallback"][1], "cls")

    def test_texts_digest_order_sensitive(self):
        self.assertNotEqual(frozen.texts_digest(["a", "b"]), frozen.texts_digest(["b", "a"]))
        self.assertEqual(frozen.texts_digest(["a", "b"]), frozen.texts_digest(["a", "b"]))

    def test_linear_probe_cpu(self):
        import torch
        rng = np.random.default_rng(0)
        y = rng.integers(0, 8, 400)
        X = rng.normal(size=(400, 12)).astype("float32")
        X[np.arange(400), y] += 3
        lang = rng.integers(0, 3, 400)
        T = torch.as_tensor
        for mode in ("perlang", "pooled"):
            p = frozen.lp_fit(T(X), T(y), T(lang), 3, mode, 1e-3, "cpu", iters=40)
            lp = frozen.lp_logp(p, T(X), T(lang))
            self.assertEqual(lp.shape, (400, 8))
            np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-5)
            self.assertGreater((lp.argmax(1) == y).mean(), 0.8)
        # stronger L2 -> smaller weights
        a = frozen.lp_fit(T(X), T(y), T(lang), 3, "pooled", 1e-4, "cpu", iters=40)["W"].norm()
        b = frozen.lp_fit(T(X), T(y), T(lang), 3, "pooled", 1e-1, "cpu", iters=40)["W"].norm()
        self.assertGreater(float(a), float(b))


class ST2VariantTest(unittest.TestCase):
    def test_infer_n(self):
        p = np.round(np.array([2 / 3, 3 / 7, 0.5, 5 / 11, 1.0, 0.0]), 6)
        self.assertEqual(st2.infer_n(p).tolist(), [6, 7, 6, 11, 5, 5])

    def _shares(self):
        rng = np.random.default_rng(1)
        rows = []
        for i in range(60):
            base = rng.normal()
            for lg in ("A", "B", "C", "D"):
                n = int(rng.integers(5, 12))
                p = 1 / (1 + np.exp(-(base + {"A": 0, "B": 0.5, "C": -0.5, "D": 0}[lg])))
                k = int(rng.binomial(n, p))
                rows.append({"painting": f"p{i}", "language": lg, "k": k, "n": n, "p": k / n})
        return pd.DataFrame(rows)

    def test_anomaly_corr_symmetric_unit_diag(self):
        sh = self._shares()
        prior, _ = st2.prior_of(sh)
        langs, R = st2.anomaly_corr(sh, prior)
        self.assertEqual(langs, ["A", "B", "C", "D"])
        np.testing.assert_allclose(R, R.T)
        np.testing.assert_allclose(np.diag(R), 1)
        self.assertGreater(R[0, 1], 0.2)   # shared painting effect -> positive anomaly correlation

    def test_rich_models_fit_and_predict_probabilities(self):
        sh = self._shares()
        tri = pd.concat([st2.make_triples(sh, s, tag="t") for s in range(2)], ignore_index=True)
        for m in (st2.ShrinkRich(sim=False), st2.ShrinkRich(sim=True), st2.GBMShrink(max_iter=20)):
            q = m.fit(tri, sh).predict(tri)
            self.assertEqual(len(q), len(tri))
            self.assertTrue(((q > 0) & (q < 1)).all())
        X = st2.rich_features(tri, *st2.prior_of(sh), ["A", "B", "C", "D"])
        self.assertEqual(X.shape, (len(tri), 4 + 6))


class VLMPlanTest(unittest.TestCase):
    def test_plan_steps_fits_budget(self):
        steps, eval_s = vlm.plan_steps(left_s=6 * 3600, step_s=0.5, n_eval_rows=20000, row_s=0.05, accum=2, bs=8)
        train_s = steps * 2 * 0.5 * 1.3
        self.assertLessEqual(train_s + eval_s + 1800, 6 * 3600 + 1)
        self.assertLessEqual(steps * 16, vlm.MAX_TRAIN_ROWS)
        self.assertEqual(vlm.plan_steps(1000, 0.5, 20000, 0.05, 2, 8)[0], 0)

    def test_stratified_caps_per_language(self):
        f = pd.DataFrame({"language": ["a"] * 50 + ["b"] * 5, "x": range(55)})
        s = vlm.stratified(f, 10, 0)
        self.assertEqual(s["language"].value_counts().to_dict(), {"a": 10, "b": 5})
        self.assertTrue(s.index.is_monotonic_increasing)

    def test_prompt_lists_all_emotions(self):
        p = vlm.prompt("Igbo", "cap")
        self.assertTrue(all(e in p for e in data.EMOTIONS))


class OrchestrationTest(unittest.TestCase):
    def test_split_arms_and_best_arm(self):
        parts = c3.split_arms(["a", "b", "c"], 2)
        self.assertEqual(parts, [["a", "c"], ["b"]])
        rep = {"x": {"family": "mm", "f1_tau0.5": {"mean": 0.55}, "complete_seeds": [42, 123, 2024]},
               "y": {"family": "mm", "f1_tau0.5": {"mean": 0.56}, "complete_seeds": [42, 123, 2024]},
               "z": {"family": "mm", "f1_tau0.5": {"mean": 0.60}, "complete_seeds": [42]},
               "t": {"family": "text", "f1_tau0.5": {"mean": 0.50}, "complete_seeds": [42, 123, 2024]}}
        self.assertEqual(c3.best_arm(rep, "mm"), "y")
        self.assertEqual(c3.best_arm(rep, "text"), "t")
        self.assertIsNone(c3.best_arm({}, "text"))

    def test_c2_r3_constants(self):
        self.assertEqual(c2.ALL_SEEDS, (42, 123, 2024, 7, 99))
        self.assertEqual(c2.job_kind("mm_lr1e-5"), "ft_mm")
        self.assertGreater(c2.PRIOR_SECS["ft_mm"], c2.PRIOR_SECS["ft_text"])

    def test_text_agreement(self):
        lp = np.log(np.full((4, 8), 1 / 8)) + np.eye(8)[[0, 1, 2, 3]]
        pri = np.zeros((4, 8))
        self.assertEqual(c2.text_agreement(lp, lp, pri), 1.0)
        self.assertEqual(c2.text_agreement(lp, lp[[1, 0, 2, 3]], pri), 0.5)

    def test_floor_oof_respects_fold_subset_and_deadline(self):
        """No floor fold may start when the job clock says it would cross HARD_STOP."""
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.dict(os.environ, {"HARD_STOP": "1"}):   # deadline long past
                class W:  # minimal stand-in; nothing should be fitted
                    rows1 = pd.DataFrame({"language": ["a"]})
                tr = pd.DataFrame({"painting": [f"p{i}" for i in range(10)]})
                ok = c2.floor_oof(t, W(), tr, [("text", 3.0, 0.0, None)], (42,), fold_ids={0})
            self.assertFalse(ok)
            self.assertFalse((Path(t) / "floor").exists())


if __name__ == "__main__":
    unittest.main()
