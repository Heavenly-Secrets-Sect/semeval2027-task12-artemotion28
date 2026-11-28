import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from artemotion import cv, experiments, metrics, st1, st2, st3, submission


class MetricsTest(unittest.TestCase):
    def test_macro_f1_only_present_classes(self):
        self.assertAlmostEqual(metrics.macro_f1(["a", "a", "b"], ["a", "a", "b"]), 1.0)
        # class c never in gold: predicting it only hurts through the other classes
        self.assertAlmostEqual(metrics.macro_f1(["a", "b"], ["c", "b"]), 0.5)

    def test_log_loss_clips(self):
        v = metrics.log_loss_bits([0.0], [1], [1])[0]
        self.assertAlmostEqual(v, -np.log2(0.01))
        self.assertAlmostEqual(metrics.log_loss_bits([0.5], [2], [5])[0], 1.0)

    def test_st3_contrast_constant_prediction_is_zero(self):
        f = pd.DataFrame({"painting": ["x"] * 4 + ["y"] * 3, "p": [0.1, 0.5, 0.9, 0.3, 0.2, 0.4, 0.9]})
        self.assertEqual(metrics.st3_contrast(f, np.ones(7)), 0.0)
        self.assertAlmostEqual(metrics.st3_contrast(f, f["p"]), 1.0)

    def test_st3_skips_constant_gold_and_short_paintings(self):
        f = pd.DataFrame({"painting": ["x"] * 3 + ["y"] * 2, "p": [0.5, 0.5, 0.5, 0.1, 0.9]})
        self.assertTrue(np.isnan(metrics.st3_contrast(f, [0.1, 0.2, 0.3, 0.1, 0.9])))

    def test_mcnemar(self):
        a, b, p = metrics.mcnemar_one_sided([1] * 10 + [0] * 2, [0] * 10 + [1] * 2)
        self.assertEqual((a, b), (10, 2))
        self.assertAlmostEqual(p, sum(__import__("math").comb(12, i) for i in range(10, 13)) / 2 ** 12)
        self.assertEqual(metrics.mcnemar_one_sided([1], [1])[2], 1.0)


class FoldsTest(unittest.TestCase):
    def test_disjoint_by_painting_and_deterministic(self):
        paintings = [f"p{i}" for i in range(23)] * 3
        folds = list(cv.painting_folds(paintings, 1))
        tests = [t for _, t in folds]
        self.assertEqual(sum(len(t) for t in tests), 23)
        for tr, te in folds:
            self.assertFalse(tr & te)
        self.assertEqual(folds, list(cv.painting_folds(paintings, 1)))
        self.assertNotEqual(tests, [t for _, t in cv.painting_folds(paintings, 2)])


class St2Test(unittest.TestCase):
    def test_triples_never_use_a_language_as_source_and_target(self):
        sh = pd.DataFrame({"painting": ["a"] * 6, "language": list("ABCDEF"), "k": 3, "n": 5, "p": 0.6})
        t = st2.make_triples(sh, 0)
        self.assertFalse((t["source_language"] == t["target_language"]).any())
        self.assertTrue(len(t) > 0)


class ModelsTest(unittest.TestCase):
    def test_logit_adjustment_shifts_towards_rare_class(self):
        logp = np.log(np.array([[0.6, 0.4]]))
        prior = np.log(np.array([0.9, 0.1]))
        self.assertEqual(st1.adjust(logp, prior, 0.0).tolist(), [0])
        self.assertEqual(st1.adjust(logp, prior, 1.0).tolist(), [1])

    def test_wrong_images_never_own_painting(self):
        t = pd.DataFrame({"painting": list("abcabcd")})
        img = pd.Series({p: p.upper() for p in "abcd"})
        for seed in range(5):
            w = experiments.wrong_images(t, img, seed)
            self.assertTrue(all(x != p.upper() for x, p in zip(w, t["painting"])))

    def test_ridge2_learns_a_language_specific_signal(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 4))
        langs = np.array(["A", "B"] * 200)
        y = 0.5 + 0.1 * np.where(langs == "A", X[:, 0], -X[:, 0])
        m = st3.Ridge2(0.1, 0.1).fit(X, langs, y, np.full(400, 5))
        self.assertLess(np.abs(m.predict(X, langs.tolist()) - np.clip(y, 0.02, 0.98)).max(), 0.05)


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.exp = pd.DataFrame({"id": ["a", "b"]})

    def test_valid_and_invalid_st1(self):
        ok = pd.DataFrame({"id": ["a", "b"], "label": ["awe", "fear"]})
        p = self.dir / "ok.zip"
        submission.write_zip(p, {"predictions_text.csv": ok, "predictions_multimodal.csv": ok})
        self.assertEqual(submission.validate_zip(p, "st1", expected=self.exp), [])
        p2 = self.dir / "missing.zip"
        submission.write_zip(p2, {"predictions_text.csv": ok})
        self.assertTrue(submission.validate_zip(p2, "st1", expected=self.exp))
        bad = ok.assign(label=["awe", "joy"])
        p3 = self.dir / "bad.zip"
        submission.write_zip(p3, {"predictions_text.csv": ok, "predictions_multimodal.csv": bad})
        self.assertTrue(any("outside" in m for m in submission.validate_zip(p3, "st1", expected=self.exp)))

    def test_st3_range(self):
        exp = pd.DataFrame({"painting": ["a"], "language": ["Hausa"]})
        p = self.dir / "s3.zip"
        submission.write_zip(p, {"predictions.csv": exp.assign(p_positive=1.5)})
        self.assertTrue(submission.validate_zip(p, "st3", expected=exp))


if __name__ == "__main__":
    unittest.main()
