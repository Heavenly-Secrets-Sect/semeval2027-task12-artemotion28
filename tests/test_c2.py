import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from artemotion import blend, c2, data, ft, metrics

E = len(data.EMOTIONS)


def synth(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"language": rng.choice(["A", "B"], n), "painting": [f"p{i % 40}" for i in range(n)],
                         "emotion": rng.choice(data.EMOTIONS, n)})


def write_oof(d, frame, seed, noise, rng, with_ep=False, wrong=False):
    """Per-fold files whose log-probs are the gold one-hot plus noise (higher noise = worse model)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    folds = np.arange(len(frame)) % 5
    y = frame["emotion"].map(data.EMOTIONS.index).to_numpy()
    for f in range(5):
        m = folds == f
        z = np.eye(E)[y[m]] * 2.0 + rng.normal(0, noise, (m.sum(), E))
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        arr = dict(idx=np.where(m)[0], lang_idx=frame["language"][m].map({"A": 0, "B": 1}).to_numpy(),
                   log_prior=np.log(np.full((2, E), 1 / E)), logp=lp)
        if with_ep:
            arr["logp_ep"] = np.stack([lp, lp])
        if wrong:
            arr["logp_wrong"] = rng.normal(0, 1, lp.shape)
        np.savez(d / f"s{seed}_f{f}.npz", **arr)


class BlendTest(unittest.TestCase):
    def test_blend_is_normalised_and_endpoints(self):
        rng = np.random.default_rng(0)
        a = np.log(np.full((3, E), 1 / E))
        b = rng.normal(size=(3, E))
        b = b - np.log(np.exp(b).sum(1, keepdims=True))
        np.testing.assert_allclose(np.exp(blend.blend_logp(a, b, 0.3)).sum(1), 1.0)
        np.testing.assert_allclose(blend.blend_logp(a, b, 1.0), a, atol=1e-9)
        np.testing.assert_allclose(blend.blend_logp(a, b, 0.0), b, atol=1e-9)

    def test_nested_blend_prefers_the_better_model(self):
        rng = np.random.default_rng(1)
        gold = synth(1000)
        y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
        good = np.eye(E)[y] * 3 + rng.normal(0, 1, (1000, E))
        bad = rng.normal(0, 1, (1000, E))
        r = blend.nested_blend(gold, good, bad, np.zeros((1000, E)), np.arange(1000) % 5)
        self.assertGreater(r["f1_ft"], r["f1_floor"] + 0.2)
        self.assertGreaterEqual(min(r["chosen_w"].values()), 0.7)
        self.assertGreater(r["nested_f1"], r["f1_floor"] + 0.2)

    def test_load_seed_roundtrip(self):
        rng = np.random.default_rng(2)
        fr = synth(100)
        with tempfile.TemporaryDirectory() as t:
            write_oof(t, fr, 42, 1.0, rng, with_ep=True, wrong=True)
            o = blend.load_seed(t, 42)
            self.assertEqual(o["idx"].tolist(), list(range(100)))
            self.assertEqual(o["logp"].shape, (100, E))
            self.assertEqual(o["logp_ep"].shape, (2, 100, E))
            self.assertEqual(o["prior"].shape, (100, E))
            self.assertIsNone(blend.load_seed(t, 123))

    def test_per_painting_contrast_matches_metric(self):
        rng = np.random.default_rng(3)
        fr = pd.DataFrame({"painting": np.repeat([f"p{i}" for i in range(30)], 5), "p": rng.random(150)})
        q = rng.random(150)
        d = blend.per_painting_contrast(fr, q)
        self.assertAlmostEqual(float(np.mean(list(d.values()))), metrics.st3_contrast(fr, q))

    def test_paired_bootstrap(self):
        r = blend.paired_bootstrap(np.full(50, 0.01) + np.random.default_rng(0).normal(0, 0.001, 50), 500)
        self.assertGreater(r["ci_lo"], 0)
        self.assertLess(r["p_le_0"], 0.01)
        z = blend.paired_bootstrap(np.random.default_rng(1).normal(0, 1, 200), 500)
        self.assertLess(z["ci_lo"], 0)
        self.assertGreater(z["ci_hi"], 0)


class C2LogicTest(unittest.TestCase):
    def test_inner_split_disjoint_deterministic(self):
        ps = [f"p{i}" for i in range(100)]
        a, v = c2.inner_split(ps, 42, 0)
        self.assertEqual(len(v), 10)
        self.assertFalse(a & v)
        self.assertEqual((a, v), c2.inner_split(ps, 42, 0))
        self.assertNotEqual(v, c2.inner_split(ps, 42, 1)[1])

    def test_early_stopping(self):
        self.assertEqual(c2.best_epoch([1.1, 1.0]), 1)
        self.assertEqual(c2.best_epoch([1.0, 1.1]), 0)
        self.assertFalse(c2.stop_early([1.0]))
        self.assertFalse(c2.stop_early([1.1, 1.0]))
        self.assertTrue(c2.stop_early([1.0, 1.1]))

    def test_balance_covers_jobs_and_evens_load(self):
        jobs = [("mm_lr1e-5", 42, f) for f in range(5)] + [("text_lr1e-5", 42, f) for f in range(5)]
        parts = c2.balance(jobs, 2, cost=lambda j: c2.COST[c2.C2_ARMS[j[0]]["family"]])
        self.assertEqual(sorted(parts[0] + parts[1]), sorted(jobs))
        self.assertEqual(len(parts[0]), 5)

    def test_pending_jobs_skips_done_and_failed(self):
        with tempfile.TemporaryDirectory() as t:
            d = c2.cvdir(t, "mm_lr1e-5")
            d.mkdir(parents=True)
            (d / "s42_f0.npz").write_bytes(b"x")
            (d / "s42_f1.failed").write_text("x")
            jobs = c2.pending_jobs(t, ("mm_lr1e-5", "text_lr1e-5"), (42,))
            self.assertEqual(len(jobs), 8)
            self.assertNotIn(("mm_lr1e-5", 42, 0), jobs)
            self.assertIn(("text_lr1e-5", 42, 0), jobs)

    def test_pilot_decision(self):
        self.assertTrue(c2.pilot_decision(0.545, 0.5532)["continue"])
        self.assertFalse(c2.pilot_decision(0.52, 0.5514)["continue"])
        self.assertTrue(c2.pilot_decision(0.52, 0.5514, blend_gain=0.004)["continue"])
        self.assertFalse(c2.pilot_decision(0.52, 0.5514, blend_gain=0.0005)["continue"])
        self.assertFalse(c2.pilot_decision(None, 0.5514)["continue"])

    def test_overall_verdict(self):
        no, yes = {"beats_floor": False}, {"beats_floor": True}
        self.assertTrue(c2.overall_verdict({"a": no}, {"b": no})["kill"])
        self.assertFalse(c2.overall_verdict({"a": no}, {"b": yes})["kill"])
        self.assertFalse(c2.overall_verdict({"a": yes}, {})["kill"])
        self.assertIsNone(c2.overall_verdict({}, {})["kill"])

    def test_arm_configs_are_the_planned_ones(self):
        for a, c in c2.C2_ARMS.items():
            self.assertLessEqual(c["epochs"], 2)
            self.assertIn(c["lr"], (1e-5, 2e-5))
            self.assertEqual(c["seeds"], data.SEEDS)
            self.assertEqual(ft.ARMS[a]["lr"], c["lr"])


class ReportTest(unittest.TestCase):
    def test_build_report_end_to_end_on_synthetic_oof(self):
        rng = np.random.default_rng(5)
        fr = synth(400)
        with tempfile.TemporaryDirectory() as t:
            for s in data.SEEDS:
                write_oof(c2.cvdir(t, "text_lr1e-5"), fr, s, 1.5, rng, with_ep=True)
                write_oof(c2.floordir(t, "text"), fr, s, 3.0, rng)
            for f in range(5):
                m = {"best_epoch": 2, "secs": 10.0, "epochs": [
                    {"epoch": e, "train_loss": 1.0, "val_loss": 1.0, "test_loss_diagnostic": 1.1, "test_f1_diagnostic": 0.5}
                    for e in (1, 2)]}
                (c2.cvdir(t, "text_lr1e-5") / f"s42_f{f}.json").write_text(json.dumps(m))
            rep = c2.build_report(t, fr)
            a = rep["arms"]["text_lr1e-5"]
            self.assertEqual(a["complete_seeds"], [42, 123, 2024])
            self.assertEqual(a["floor_source"], "in-session OOF (w=0)")
            self.assertEqual(len(a["per_epoch_mean_over_jobs"]), 2)
            self.assertIn("vs_floor", rep["blend"]["text_lr1e-5"])
            self.assertIn(rep["verdict"]["kill"], (True, False))
            json.dumps(rep, default=float)


if __name__ == "__main__":
    unittest.main()


def test_wrong_images_needs_two_paintings_and_never_returns_the_own_image():
    import pandas as pd
    from artemotion import experiments as ex
    one = pd.DataFrame({"painting": ["a"] * 4})
    try:
        ex.wrong_images(one, lambda p: p, 42)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "at least 2" in str(e)
    two = pd.DataFrame({"painting": ["a"] * 3 + ["b"] * 3})
    out = ex.wrong_images(two, lambda p: p, 42)
    assert all(o != p for o, p in zip(out, two["painting"]))
