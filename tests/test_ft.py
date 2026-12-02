import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from artemotion import data, ft, submission


class PureLogicTest(unittest.TestCase):
    def test_jobs_and_shards_cover_everything_once(self):
        jobs = ft.cv_jobs((42, 123, 2024))
        self.assertEqual(len(jobs), 15)
        sh = [ft.shard(jobs, g, 2) for g in range(2)]
        self.assertEqual(sorted(sh[0] + sh[1]), sorted(jobs))
        self.assertLessEqual(abs(len(sh[0]) - len(sh[1])), 1)

    def test_budget_gate(self):
        self.assertTrue(ft.can_start(0, 8, 0))
        self.assertFalse(ft.can_start(7.5 * 3600, 8, 0))
        self.assertTrue(ft.can_start(3600, 8, 1200))
        self.assertFalse(ft.can_start(7 * 3600, 8, 1800))

    def test_logit_adjustment_per_language(self):
        logp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
        prior = np.log(np.array([[0.9, 0.1], [0.5, 0.5]]))
        self.assertEqual(ft.decide(logp, [0, 1], prior, 0.0).tolist(), [0, 0])
        self.assertEqual(ft.decide(logp, [0, 1], prior, 1.0).tolist(), [1, 0])

    def test_unique_keys_identical_rows_share_one_prediction(self):
        f = pd.DataFrame({"language": ["a", "a", "b", "a"], "caption": ["x", "x", "x", "y"], "img": ["", "", "", ""]})
        first, inv = ft.unique_keys(f, ["language", "caption", "img"])
        self.assertEqual(len(first), 3)
        self.assertEqual(inv[0], inv[1])
        self.assertNotEqual(inv[0], inv[2])
        self.assertTrue((f.iloc[first].reset_index(drop=True).iloc[inv].reset_index(drop=True) == f).all().all())

    def test_kill_criterion(self):
        self.assertTrue(ft.verdict(0.56, 0.002, 0.5514)["beats_floor"])
        self.assertFalse(ft.verdict(0.553, 0.002, 0.5514)["beats_floor"])
        self.assertFalse(ft.verdict(0.5516, 0.0, 0.5514)["beats_floor"])  # floor SD 0.0003 is the minimum

    def test_log_prior_matrix(self):
        fr = pd.DataFrame({"language": ["A"] * 4, "emotion": ["awe", "awe", "awe", "fear"]})
        m = ft.log_prior_matrix(fr, ["A", "B"])
        self.assertAlmostEqual(np.exp(m[0][data.EMOTIONS.index("awe")]), 0.75)
        self.assertEqual(m.shape, (2, 8))


class AggregateTest(unittest.TestCase):
    def _gold(self, n=40):
        rng = np.random.default_rng(0)
        return pd.DataFrame({"painting": [f"p{i % 8}" for i in range(n)], "language": ["A", "B"] * (n // 2),
                             "emotion": rng.choice(data.EMOTIONS, n)})

    def test_perfect_logits_give_f1_one_and_decoy_gate_counts(self):
        g = self._gold()
        y = g["emotion"].map(data.EMOTIONS.index).to_numpy()
        lp = np.full((len(g), 8), -5.0)
        lp[np.arange(len(g)), y] = 0.0
        wrong = np.roll(lp, 1, axis=1)
        r = ft.aggregate_seed(g, lp, None, np.zeros((len(g), 8)), wrong, taus=(0.0,))
        self.assertAlmostEqual(r["f1_tau0.0"], 1.0)
        self.assertEqual(r["decoy_wrong_wins_tau0.0"], 0)
        self.assertGreater(r["decoy_real_wins_tau0.0"], 0)

    def test_collect_cv_needs_all_five_folds_and_reads_back(self):
        g = self._gold(50).reset_index(drop=True)
        d = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(1)
        for f in range(5):
            idx = np.arange(f, 50, 5)
            ft._atomic_npz(d / "cv" / "text_base" / f"s42_f{f}.npz", idx=idx, logp=rng.normal(size=(10, 8)),
                           lang_idx=np.zeros(10, int), log_prior=np.zeros((2, 8)))
        got, missing = ft.collect_cv(d, "text_base", g, ["A", "B"], (42, 123))
        self.assertEqual(len(got), 1)
        self.assertEqual(missing, [123])
        self.assertEqual(len(got[0][1]), 50)
        # resume-safety: no partial tmp file left behind
        self.assertEqual(list((d / "cv" / "text_base").glob("*.tmp*")), [])


class CandidateZipTest(unittest.TestCase):
    def test_candidate_frames_pass_official_validator(self):
        inp = pd.DataFrame({"id": ["a", "b", "c"], "language": ["A", "B", "A"]})
        lp = np.log(np.full((3, 8), 1 / 8))
        pri = np.zeros((2, 8))
        fr = ft.build_candidate((lp, pri), (lp, pri), inp, ["A", "B"], 0.5)
        p = Path(tempfile.mkdtemp()) / "c.zip"
        submission.write_zip(p, fr)
        self.assertEqual(submission.validate_zip(p, "st1", expected=inp[["id"]]), [])
        self.assertEqual(list(fr["predictions_text.csv"].columns), ["id", "label"])

    def test_arms_are_consistent(self):
        for name, c in ft.ARMS.items():
            self.assertTrue(set(c["seeds"]) <= {42, 123, 2024}, name)
            self.assertEqual(c["mm"], name.startswith("mm"))


class TinyNetTest(unittest.TestCase):
    def test_forward_shapes_and_image_branch(self):
        try:
            import torch
            from transformers import XLMRobertaConfig, XLMRobertaModel
        except ImportError:
            self.skipTest("torch/transformers not installed")
        cfg = XLMRobertaConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=32, max_position_embeddings=40)
        torch.manual_seed(0)
        net = ft.make_net(XLMRobertaModel(cfg), n_lang=3, img_dim=8).eval()
        ids = torch.randint(3, 50, (4, 6))
        mask = torch.ones(4, 6, dtype=torch.long)
        lang = torch.tensor([0, 1, 2, 0])
        a, b = torch.randn(4, 8), torch.randn(4, 8)
        with torch.no_grad():
            self.assertEqual(net(ids, mask, lang, a).shape, (4, 8))
            net.film.bias.data.normal_()
            net.film.weight.data.normal_()
            self.assertFalse(torch.allclose(net(ids, mask, lang, a), net(ids, mask, lang, b)))
        text = ft.make_net(XLMRobertaModel(cfg), n_lang=3, img_dim=0).eval()
        with torch.no_grad():  # text-only ignores any image argument
            self.assertTrue(torch.equal(text(ids, mask, lang), text(ids, mask, lang, a)))


if __name__ == "__main__":
    unittest.main()
