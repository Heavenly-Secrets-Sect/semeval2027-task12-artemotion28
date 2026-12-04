"""c4-r1 pure logic: simplex blends, fast scorer, sanity rules, session plan, end-to-end report on synthetic files."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from artemotion import blend, c4, data, ft, metrics, st2

LANGS = ["A", "B", "C"]


def synth(n=600, seed=0):
    rng = np.random.default_rng(seed)
    gold = pd.DataFrame({"language": rng.choice(LANGS, n), "emotion": rng.choice(data.EMOTIONS, n),
                         "painting": rng.integers(0, 60, n).astype(str)})
    y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
    def lp(noise):
        z = rng.normal(size=(n, 8)) * noise
        z[np.arange(n), y] += 1.0
        return z - np.log(np.exp(z).sum(1, keepdims=True))
    return gold, y, lp


class SimplexTest(unittest.TestCase):
    def test_grid(self):
        g = c4.simplex(3)
        self.assertEqual(len(g), 66)
        np.testing.assert_allclose(g.sum(1), 1.0)
        self.assertEqual(len(c4.simplex(5)), 1001)

    def test_tie_prefers_equal_weights(self):
        g = c4.simplex(2)
        i = c4.pick([0.5] * len(g), g)
        np.testing.assert_allclose(g[i], [0.5, 0.5])


class FastF1Test(unittest.TestCase):
    def test_equals_official_style_scorer(self):
        gold, y, _ = synth()
        rng = np.random.default_rng(1)
        for _ in range(5):
            p = rng.integers(0, 8, len(gold))
            self.assertAlmostEqual(blend.FastF1(gold)(p), metrics.st1_score(gold, [data.EMOTIONS[i] for i in p]), places=12)
        m = rng.random(len(gold)) < 0.6
        self.assertAlmostEqual(blend.FastF1(gold)(p, mask=m),
                               metrics.st1_score(gold[m], [data.EMOTIONS[i] for i in p[m]]), places=12)

    def test_weights_equal_duplication(self):
        gold, y, _ = synth(200)
        p = np.random.default_rng(2).integers(0, 8, 200)
        w = np.random.default_rng(3).integers(0, 3, 200)
        rep = np.repeat(np.arange(200), w)
        self.assertAlmostEqual(blend.FastF1(gold)(p, w),
                               metrics.st1_score(gold.iloc[rep], [data.EMOTIONS[i] for i in p[rep]]), places=12)


class MultiBlendTest(unittest.TestCase):
    def test_two_components_match_c2_nested_blend(self):
        gold, y, lp = synth()
        a, b = lp(1.5), lp(1.5)
        prior = np.zeros_like(a)
        fold = np.arange(len(gold)) % 5
        r = c4.multi_blend(gold, [a, b], prior, fold)
        ref = blend.nested_blend(gold, b, a, prior, fold)     # c2: weight on the second ("ft") component
        self.assertAlmostEqual(r["nested_f1"], ref["nested_f1"], places=10)
        self.assertAlmostEqual(r["only_0"], ref["f1_floor"], places=10)

    def test_complementary_components_beat_each(self):
        gold, y, lp = synth(900)
        lps = [lp(2.0) for _ in range(3)]
        r = c4.multi_blend(gold, lps, np.zeros_like(lps[0]), np.arange(900) % 5, lps_wrong=lps)
        self.assertGreater(r["nested_f1"], max(r["only_0"], r["only_1"], r["only_2"]))
        self.assertTrue((r["nested_pred"] == r["nested_pred_wrong"]).all())
        self.assertAlmostEqual(sum(r["w_all_rows"]), 1.0)

    def test_bootstrap(self):
        gold, y, lp = synth()
        b = c4.bootstrap_diff(gold, y, np.zeros(len(y), int), n_boot=100)
        self.assertGreater(b["ci_lo"], 0)


class SanityTest(unittest.TestCase):
    def test_train_ok(self):
        self.assertTrue(c4.train_ok({"epoch_loss": [1.2, 0.9], "first_loss": 2.0}, "full", False)[0])
        self.assertFalse(c4.train_ok({"epoch_loss": [1.7, 1.6], "first_loss": 2.0}, "full", False)[0])
        self.assertFalse(c4.train_ok({"epoch_loss": [np.nan], "first_loss": 2.0}, "full", False)[0])
        self.assertFalse(c4.train_ok({"epoch_loss": [0.9], "first_loss": 2.0, "enc_grad_ok": False}, "full", True)[0])
        self.assertTrue(c4.train_ok({"epoch_loss": [2.1], "first_loss": 2.1, "enc_grad_ok": True}, "smoke", True)[0])

    def test_pred_ok_collapse(self):
        lp = np.zeros((100, 8))
        lp[:, 3] = 1
        self.assertFalse(c4.pred_ok(lp, "full")[0])
        self.assertTrue(c4.pred_ok(lp, "smoke")[0])
        self.assertFalse(c4.pred_ok(np.full((4, 8), np.nan), "smoke")[0])


class PlanTest(unittest.TestCase):
    def test_large_slices_cover_every_job_once(self):
        allj = [j for k in range(6) for j in c4.large_jobs(k, 6)]
        self.assertEqual(len(allj), 18)
        self.assertEqual(len({(j["kind"], j["seed"], j["fold"]) for j in allj}), 18)
        self.assertTrue(all(len(c4.large_jobs(k, 6)) == 3 for k in range(6)))

    def test_family_sessions_cover_five_seeds(self):
        for fam in ("text", "mm"):
            seeds = [s for k, v in c4.GPU_SESSIONS.items() if v.get("fam") == fam for s in v["seeds"]]
            self.assertEqual(sorted(seeds), sorted(c4.SEEDS5))
        self.assertEqual(len(c4.session_jobs(1, "full")), 12)
        self.assertEqual(len(c4.session_jobs(4, "full")), 18)
        self.assertEqual(len(c4.session_jobs(3, "smoke")), 6)
        self.assertEqual(len(c4.session_jobs(7, "smoke")), 2)

    def test_priors_for_every_job_kind(self):
        for k in c4.GPU_SESSIONS:
            for j in c4.session_jobs(k, "full"):
                self.assertIn(c4.kind_of(j), c4.PRIOR_SECS)

    def test_large_arm_is_c1_config(self):
        self.assertEqual(ft.ARMS["text_large"]["lr"], 1.2e-5)
        self.assertTrue(ft.ARMS["text_large"]["ckpt"])


class DecideTest(unittest.TestCase):
    def _e(self, mean, sd, floor=0.55, devgain=0.01, boot=True, gate=True):
        return {"seeds": list(c4.SEEDS5), "nested_f1": {"mean": mean, "sd": sd}, "dev_seeds": 5,
                "vs_floor": ft.verdict(mean, sd, floor), "bootstrap_all_seeds_ci_excludes_0": boot,
                "dev_gain_vs_floor": devgain, "cv_text_agreement_min": 1.0 if gate else 0.9, "dev_text_agreement_min": 1.0}

    def test_rules(self):
        d = c4.decide({c4.PRIMARY: self._e(0.594, 0.001), c4.SECOND: self._e(0.581, 0.001)}, "text", {"pass": True})
        self.assertEqual(d["candidate"], c4.PRIMARY)
        d = c4.decide({c4.PRIMARY: self._e(0.594, 0.001), c4.SECOND: self._e(0.581, 0.001)}, "text", {"pass": False})
        self.assertEqual(d["candidate"], c4.SECOND)
        d = c4.decide({c4.PRIMARY: dict(self._e(0.594, 0.001), dev_seeds=4), c4.SECOND: self._e(0.581, 0.001)}, "text")
        self.assertIsNone(d["candidate"])
        d = c4.decide({c4.PRIMARY: self._e(0.594, 0.001, devgain=-0.01), c4.SECOND: self._e(0.581, 0.001, devgain=-0.01)}, "text")
        self.assertEqual(d["candidate"], "floor")
        d = c4.decide({c4.PRIMARY: dict(self._e(0.594, 0.001), seeds=[42, 123])}, "text")
        self.assertIsNone(d["candidate"])


class PairedCompareTest(unittest.TestCase):
    def _rep(self, a, b):
        return {c4.PRIMARY: {"per_seed": {str(s): {"nested_f1": x} for s, x in zip(c4.SEEDS5, a)}},
                c4.SECOND: {"per_seed": {str(s): {"nested_f1": x} for s, x in zip(c4.SEEDS5, b)}}}

    def test_paired_sd_of_differences(self):
        b = [0.580, 0.590, 0.570, 0.585, 0.575]             # large between-seed SD, shared by both blends
        a = [x + 0.006 + 0.0002 * i for i, x in enumerate(b)]
        r = c4.paired_compare(self._rep(a, b), {}, n_boot=0)
        self.assertTrue(r["exceeds_1sd"] and r["meets_min_effect"])
        self.assertFalse(r["pass"])                          # no bootstrap -> cannot pass
        r = c4.paired_compare(self._rep([x + 0.003 for x in b], b), {}, n_boot=0)
        self.assertFalse(r["meets_min_effect"])


class MultiRootTest(unittest.TestCase):
    def _write(self, root, rel, seed, f, n=10):
        ft._atomic_npz(Path(root) / rel / f"s{seed}_f{f}.npz", idx=np.arange(f * n, (f + 1) * n),
                       lang_idx=np.zeros(n, int), log_prior=np.zeros((3, 8)), logp=np.zeros((n, 8)), logp_wrong=np.zeros((n, 8)))

    def test_large_folds_gathered_over_six_roots(self):
        with tempfile.TemporaryDirectory() as t:
            roots = [Path(t) / f"s{k}" for k in range(5, 11)]
            for k in range(6):
                for j in c4.large_jobs(k, 6):
                    if j["kind"] == "cv":
                        self._write(roots[k], "cv/text_large", j["seed"], j["fold"])
            for s in c4.SEEDS_LARGE:
                o = c4.find_seed(roots, "cv/text_large", s)
                self.assertEqual(len(o["idx"]), 50)
                self.assertEqual(sorted(set(o["fold"].tolist())), [0, 1, 2, 3, 4])
            self.assertIsNone(c4.find_seed(roots, "cv/text_large", 7))
            (roots[0] / "cv/text_large" / "s42_f0.npz").unlink()
            with self.assertRaises(c4.IncompleteSeed):
                c4.find_seed(roots, "cv/text_large", 42)
            inc = []
            self.assertEqual(c4.seeds_available(roots, "text", ("large",), c4.SEEDS_LARGE, inc), [123, 2024])
            self.assertEqual(len(inc), 1)


class EndToEndReportTest(unittest.TestCase):
    """eval_family over files in the real layouts (cv/, floor/, dev/), as the sessions and the merge write them."""

    def test_eval_family_text(self):
        n, rng = 500, np.random.default_rng(5)
        tr = pd.DataFrame({"language": rng.choice(LANGS, n), "emotion": rng.choice(data.EMOTIONS, n),
                           "painting": (np.arange(n) // 5).astype(str)})
        y = tr["emotion"].map(data.EMOTIONS.index).to_numpy()
        ndev = 120
        inp = pd.DataFrame({"id": [f"d{i}" for i in range(ndev)], "language": rng.choice(LANGS, ndev // 2).repeat(2),
                            "caption": np.arange(ndev // 2).astype(str).repeat(2), "real": np.tile([True, False], ndev // 2)})
        inp["emotion"] = np.where(inp["real"], rng.choice(data.EMOTIONS, ndev), None)
        ydev = inp["emotion"].map(lambda e: data.EMOTIONS.index(e) if e else 0).to_numpy()
        old = list(c4._LANGS)
        c4._LANGS[:] = LANGS
        try:
            with tempfile.TemporaryDirectory() as t:
                roots = [Path(t) / "s1", Path(t) / "s2"]
                for comp, rel in c4.comp_dirs("text").items():
                    if comp == "large":
                        continue
                    for s in c4.SEEDS5:
                        root = roots[0] if s in (42, 123) else roots[1]
                        folds = (np.arange(n) + s) % 5
                        for f in range(5):
                            m = folds == f
                            z = rng.normal(size=(m.sum(), 8))
                            z[np.arange(m.sum()), y[m]] += 1.2
                            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
                            ft._atomic_npz(root / rel / f"s{s}_f{f}.npz", idx=np.where(m)[0], lang_idx=np.zeros(m.sum(), int),
                                           log_prior=np.zeros((3, 8)), logp=lp, logp_wrong=lp)
                        zd = rng.normal(size=(ndev, 8))
                        zd[np.arange(ndev), ydev] += 1.2
                        zd[1::2] = zd[0::2]      # a decoy row = its real row for a text-only model
                        name = c4.dev_name(comp, "text")
                        ft._atomic_npz(root / "dev" / name / (f"s{s}.npz" if comp != "floor" else "s0.npz"),
                                       ids=inp["id"].to_numpy().astype(str), logp=zd, log_prior=np.zeros((3, 8)))
                blends = {k: v for k, v in c4.BLENDS["text"].items() if "large" not in v}
                rep = c4.eval_family(roots, "text", tr, inp, n_boot=50, blends=blends)
        finally:
            c4._LANGS[:] = old
        prim = rep["blends"][c4.PRIMARY]
        self.assertEqual(prim["seeds"], list(c4.SEEDS5))
        self.assertGreater(prim["nested_f1"]["mean"], prim["floor_f1"]["mean"])
        self.assertEqual(prim["cv_text_agreement_min"], 1.0)
        self.assertEqual(prim["dev_text_agreement_min"], 1.0)
        self.assertIn("dev_f1", prim)
        self.assertIn(rep["decision"]["candidate"], (c4.PRIMARY, c4.SECOND, "floor"))
        self.assertEqual(prim["dev_seeds"], 5)
        self.assertEqual(rep["primary_vs_second"]["seeds"], list(c4.SEEDS5))
        self.assertIn("bootstrap", rep["primary_vs_second"])


class VlmProbeTest(unittest.TestCase):
    def test_pick_bs_with_margin(self):
        from artemotion import vlm
        self.assertEqual(vlm.pick_bs({8: 13.9, 4: 9.5, 2: 6.0, 1: 4.0}, 14.5), 4)    # 13.9 > 0.7 x 14.5
        self.assertEqual(vlm.pick_bs({8: None, 4: None, 2: 9.0, 1: 5.0}, 14.5), 2)
        self.assertIsNone(vlm.pick_bs({8: None, 4: None, 2: None, 1: 12.0}, 14.5))
        self.assertEqual(vlm.EFFECTIVE_BS // 4, 4)

    def test_longest_rows(self):
        from artemotion import vlm
        f = pd.DataFrame({"caption": ["a", "abcd", "ab", "abcdef"], "language": "x"})
        self.assertEqual(list(vlm.longest_rows(f, 2)["caption"]), ["abcdef", "abcd"])

    def test_visual_token_cap(self):
        from artemotion import vlm
        self.assertEqual((vlm.IMG_SIDE // 14) ** 2 // 4, vlm.MAX_VIS_TOKENS)
        self.assertLessEqual(vlm.IMG_SIDE ** 2, vlm.MAX_PIX)


class St2ClipTest(unittest.TestCase):
    def test_clip_records_max_z(self):
        m = st2.ShrinkRich(clip=5.0)
        self.assertEqual(m.clip, 5.0)
        self.assertIsNone(m.max_abs_z)


if __name__ == "__main__":
    unittest.main()
