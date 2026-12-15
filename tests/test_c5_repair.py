"""c5 repair round (c5-rep, sessions 23-30): one test per c5-r1/r2 failure fix, CPU only, seconds, no download.
s1 retry OOM (net kept alive), s6 HARD_STOP gate (wait counted as job time), s11 Serengeti tokenizer, s14-s18 smoke
loss guard + LLM BOS prefix + early divergence stop, s21 fp16 checkpoint, and the repair session map (every missing
pre-registered cell exactly once, K1 reported only, s1's retry only, walls <= 8.5 h, manifest)."""
import gc
import json
import re
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

from artemotion import c5, enc5, harness, llmcls

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    from tests import test_c5 as T5
except ImportError:   # unittest discover -s tests
    import test_c5 as T5

ROOT = Path(__file__).resolve().parents[1]


class _Ctx:
    def __init__(self, out, size="full"):
        self.out, self.size, self.msgs = Path(out), size, []

    def log(self, m):
        self.msgs.append(m)


class _Net:   # weakref-able stand-in for a model
    pass


class RetryTest(unittest.TestCase):
    """s1: K4 failed, the retry built a second XLM-R-large next to the first one -> CUDA OOM."""

    def _runner(self, seeds, alive):
        class Run:
            def fit(self, fit_df, seed, out, anchor=None, max_steps=None, stats=None):
                gc.collect()
                alive.append(sum(1 for r in refs if r() is not None))   # models alive when this attempt starts
                seeds.append(seed)
                n = _Net()
                refs.append(weakref.ref(n))
                bad = seed < 1000   # the first attempt fails the LARE rule, the retry passes
                stats.update(epoch_loss=[1.06 if bad else 0.9], first_loss=1.05, enc_grad_ok=True, steps=10,
                             skipped_steps=0, lare=True)
                return n, "cpu"
        refs = []
        return Run()

    def test_first_net_is_released_before_the_retry(self):
        seeds, alive = [], []
        with tempfile.TemporaryDirectory() as d:
            net, dev, st = c5.fit_checked(self._runner(seeds, alive), None, None, 123, _Ctx(d), "cv:xl_lare_l96:s123_f1")
        self.assertEqual(seeds, [123, 1123])
        self.assertEqual(alive, [0, 0])   # nothing from attempt 1 survives into attempt 2
        self.assertEqual(st["seed_used"], 1123)

    def test_retry_only_runs_only_the_retry_in_full_runs(self):
        seeds, alive = [], []
        with tempfile.TemporaryDirectory() as d:
            st = c5.fit_checked(self._runner(seeds, alive), None, None, 123, _Ctx(d), "t", retry_only=True)[2]
            self.assertEqual(seeds, [1123])
            self.assertTrue(st["retry_only"])
            seeds.clear()
            c5.fit_checked(self._runner(seeds, alive), None, None, 42, _Ctx(d, "smoke"), "t", retry_only=True)
            self.assertEqual(seeds, [42])   # the smoke always runs the plain seed

    def test_retry_only_failure_is_failed_training(self):
        class Bad:
            def fit(self, fit_df, seed, out, anchor=None, max_steps=None, stats=None):
                stats.update(epoch_loss=[1.1], first_loss=1.0, enc_grad_ok=True, steps=10, skipped_steps=0, lare=True)
                return _Net(), "cpu"
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, "FAILED_TRAINING"):
                c5.fit_checked(Bad(), None, None, 123, _Ctx(d), "t", retry_only=True)


@unittest.skipIf(torch is None, "torch not installed")
class EncFitReleaseTest(unittest.TestCase):
    """s1: grads of a trailing, never-stepped accumulation must not stay on the returned net."""

    def test_no_gradients_left_after_fit(self):
        FakeTok, fake_encoder, frame = T5.FakeTok, T5.fake_encoder, T5.frame
        with mock.patch.object(enc5, "load_encoder", lambda hf, ckpt, *a: (FakeTok(), fake_encoder())):
            run = enc5.EncRunner("xl_plain_l96", dict(c5.ARMS["xl_plain_l96"], max_len=16), ["Yoruba", "English", "Korean"])
            fr = frame(96).reset_index(drop=True)   # 96 rows / bs 32 = 3 micro-batches: the last one is never stepped
            with tempfile.TemporaryDirectory() as d:
                st = {}
                net, _ = run.fit(fr, 42, d, max_steps=None, stats=st, deadline=False,
                                 cfg=dict(enc5.RECIPE, epochs=1))
        self.assertTrue(all(p.grad is None for p in net.parameters()))


class WaitExclusionTest(unittest.TestCase):
    """s6: the TAPT wait (5100 s) was counted as job time -> estimate 14191 s -> a fitting job was skipped."""

    def test_wait_time_is_not_job_time(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "tapt" / "result.json"
            threading.Timer(0.4, lambda: (target.parent.mkdir(parents=True, exist_ok=True), target.write_text("{}"))).start()
            t0 = time.time()
            c5.WAITED[0] = 0.0
            c5.wait_for([target], d, "TAPT result", poll=0.05, builder=False)
            time.sleep(0.2)   # the job's own work
            secs = c5.job_secs(t0)
        self.assertGreater(c5.WAITED[0], 0.3)
        self.assertGreater(secs, 0.15)
        self.assertLess(secs, 0.35)

    def test_s6_gate_would_now_start_the_job(self):
        with tempfile.TemporaryDirectory() as d:
            ck = harness.JobClock(Path(d) / "jt.jsonl", c5.PRIOR_SECS)
            for s in (5512, 10916 - 5100, 5444, 5829, 5855):   # s6 cv_large96 jobs, the waited one without its wait
                ck.record("cv_large96", s)
            now = 0.0
            stop = now + 3.91 * 3600   # what was left when s6's gate fired
            self.assertTrue(ck.can_start("cv_large96", now=now, stop=stop))


class SmokeGuardTest(unittest.TestCase):
    """s14-s18: an untrained 8B head starts above ln 8; a 3-step smoke must not be judged on its loss level."""

    def test_smoke_judges_finiteness_and_gradients_only(self):
        ok = {"epoch_loss": [3.4104], "first_loss": 3.4, "enc_grad_ok": True}
        self.assertTrue(c5.train_ok(ok, "smoke")[0])
        self.assertTrue(c5.train_ok(dict(ok, epoch_loss=[6.59]), "smoke")[0])
        self.assertFalse(c5.train_ok(dict(ok, epoch_loss=[float("nan")]), "smoke")[0])
        self.assertFalse(c5.train_ok(dict(ok, enc_grad_ok=False), "smoke")[0])
        self.assertFalse(c5.train_ok(ok, "full")[0])   # the full run keeps the < 1.5 rule

    def test_early_divergence_stop(self):
        self.assertIsNone(llmcls.diverged([3.0] * 300, 400, 300, max_steps=3))      # never in smoke
        self.assertIsNone(llmcls.diverged([3.0] * 300, 399, 300))                    # only at warm + 100
        self.assertIn("ln 8", llmcls.diverged([2.2] * 300, 400, 300))
        self.assertIsNone(llmcls.diverged([2.5] * 100 + [1.4] * 200, 400, 300))      # tiny-aya-like: passes

    @unittest.skipIf(torch is None, "torch not installed")
    def test_fit_raises_on_divergence(self):
        fake_llm_instance, frame = T5.fake_llm_instance, T5.frame
        from artemotion import data
        m = fake_llm_instance()
        fr = frame(64)
        with mock.patch.object(llmcls, "DIVERGE_AFTER", 1), mock.patch.object(llmcls, "DIVERGE_MAX", -1.0):
            with self.assertRaisesRegex(RuntimeError, "FAILED_TRAINING"):
                m.fit(m.encode(fr), fr["emotion"].map(data.EMOTIONS.index).to_numpy(), 4, 1, time.time() + 600, 42)


class SpecialPrefixTest(unittest.TestCase):
    """s15: the BOS must be what the tokenizer itself adds, not getattr(tok, 'add_bos_token', True)."""

    class Tok:
        def __init__(self, prefix, add_bos_attr):
            self.prefix, self.add_bos_token = prefix, add_bos_attr

        def __call__(self, text, add_special_tokens=False):
            ids = [10 + (ord(c) % 50) for c in text]
            return {"input_ids": (self.prefix + ids) if add_special_tokens else ids}

    def test_llama_like_post_processor_bos(self):
        self.assertEqual(llmcls.special_prefix(self.Tok([128000], False)), [128000])   # attr says False, BOS added

    def test_qwen_like_no_prefix(self):
        self.assertEqual(llmcls.special_prefix(self.Tok([], True)), [])


def _xlmr_like_repo(d):
    """tokenizer.json (WordLevel + RobertaProcessing) and a transformers-4.18 tokenizer_config with an AddedToken
    dict as mask_token, as in UBC-NLP/serengeti."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "c": 6, "<mask>": 7}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
    t.save(str(Path(d) / "tokenizer.json"))
    cfg = {"tokenizer_class": "XLMRobertaTokenizer", "bos_token": "<s>", "eos_token": "</s>", "sep_token": "</s>",
           "cls_token": "<s>", "pad_token": "<pad>", "unk_token": "<unk>",
           "mask_token": {"__type": "AddedToken", "content": "<mask>", "lstrip": True, "rstrip": False,
                          "normalized": True, "single_word": False}}
    (Path(d) / "tokenizer_config.json").write_text(json.dumps(cfg))
    (Path(d) / "special_tokens_map.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "tokenizer_class"}))


class TokenizerFallbackTest(unittest.TestCase):
    """s11: AutoTokenizer('UBC-NLP/serengeti') -> TypeError: 'dict' object is not an instance of 'Sequence'."""

    def test_special_strings_flattens_addedtoken_dicts(self):
        with tempfile.TemporaryDirectory() as d:
            _xlmr_like_repo(d)
            sp = enc5._special_strings(d)
        self.assertEqual(sp["mask_token"], "<mask>")
        self.assertEqual(sp["pad_token"], "<pad>")

    def test_fallback_to_tokenizer_json(self):
        import transformers
        err = TypeError("'dict' object is not an instance of 'Sequence'")
        with tempfile.TemporaryDirectory() as d:
            _xlmr_like_repo(d)
            with mock.patch.object(transformers.AutoTokenizer, "from_pretrained", side_effect=err):
                tok = enc5.load_tokenizer(d, log=d)
            self.assertIn("fallback", (Path(d) / "ft_progress.log").read_text())
        ids = tok(["a b c", "a"], truncation=True, max_length=64, add_special_tokens=True)["input_ids"]
        self.assertEqual(ids[0], [0, 4, 5, 6, 2])
        self.assertEqual(tok.pad_token_id, 1)
        self.assertEqual(tok.mask_token, "<mask>")
        self.assertTrue(tok.c5_fallback)
        good = type("C", (), {"pad_token_id": 1, "bos_token_id": 0, "eos_token_id": 2})()
        enc5.check_tokenizer(tok, good, "x")
        with self.assertRaises(ValueError):
            enc5.check_tokenizer(tok, type("C", (), {"pad_token_id": 5})(), "x")

    def test_default_path_untouched(self):
        import transformers
        sentinel = object()
        with mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=sentinel):
            self.assertIs(enc5.load_tokenizer("FacebookAI/xlm-roberta-large"), sentinel)


@unittest.skipIf(torch is None, "torch not installed")
class Fp32LoadTest(unittest.TestCase):
    """s21: microsoft/mdeberta-v3-base came up in fp16 -> 'Attempting to unscale FP16 gradients'."""

    def test_encoder_is_loaded_in_fp32(self):
        import transformers
        FakeTok, fake_encoder = T5.FakeTok, T5.fake_encoder
        seen = {}

        def fake_from_pretrained(hf, **kw):
            seen.update(kw)
            return fake_encoder()
        with mock.patch.object(enc5, "load_tokenizer", lambda hf, log=None: FakeTok()), \
                mock.patch.object(transformers.AutoModel, "from_pretrained", side_effect=fake_from_pretrained):
            enc5.load_encoder("microsoft/mdeberta-v3-base", False)
        self.assertIs(seen.get("dtype"), torch.float32)


class RepairMapTest(unittest.TestCase):
    def jobs(self):
        return [j for k in c5.REPAIR for lane in c5.SESSIONS[k]["lanes"] for j in lane]

    def expected_missing(self):
        """Built from the session logs of c5-r1/r2 (not from repair_sessions)."""
        miss = ["cv:xl_lare_l96:s123_f1", "cv:xl_lare_l96:s123_f0", "cv:xl_lare_l96:s2024_f0",
                "cv:af_lare_tapt_l96:s2024_f1"]
        miss += [c5.job_id(j) for lane in c5.SESSIONS[11]["lanes"] for j in lane if j["arm"].startswith("se_")]
        miss += [c5.job_id(j) for lane in c5.SESSIONS[12]["lanes"] for j in lane]
        for arm in ("llm_qwen3_8b_plain_l256", "llm_llama31_8b_plain_l256", "llm_ayaexp_8b_plain_l256"):
            miss += [f"cv:{arm}:s42_f{f}" for f in range(5)] + [f"dev:{arm}:s42"]
        miss += [f"cv:mdeberta_plain_l96:s42_f{f}" for f in range(5)] + ["dev:mdeberta_plain_l96:s42"]
        return miss

    def test_every_missing_cell_exactly_once(self):
        got = [c5.job_id(j) for j in self.jobs() if j["kind"] in ("cv", "dev")]
        self.assertEqual(sorted(got), sorted(self.expected_missing()))
        se = [x for x in got if ":se_" in x]
        self.assertEqual(len(se), 34)   # every Serengeti job of r1: 15 + 15 CV, dev plain s42 + LARE 3 seeds

    def test_session_rules(self):
        self.assertEqual(c5.REPAIR, tuple(range(23, 31)))
        self.assertLessEqual(len(c5.REPAIR), 12)
        for k in c5.REPAIR:
            self.assertEqual(c5.SESSIONS[k]["release"], c5.REPAIR_RELEASE)
            self.assertLessEqual(c5.planned_wall(k), c5.MAX_PLANNED_WALL_H, k)
        self.assertTrue(all(j.get("k1") == "report" for j in self.jobs() if j["kind"] != "tapt"))
        retry = [c5.job_id(j) for j in self.jobs() if j.get("retry_only")]
        self.assertEqual(retry, ["cv:xl_lare_l96:s123_f1"])
        lanes23 = c5.SESSIONS[23]["lanes"]
        self.assertEqual(lanes23[0][0]["kind"], "tapt")   # the AF job follows TAPT on the same lane: no wait
        self.assertFalse(any(c5.ARMS[j["arm"]].get("tapt") for j in lanes23[1]))
        for k in (26, 27, 28, 29, 30):   # every LLM session has the e5 probe (K3 input, smoke K3 too)
            self.assertEqual(c5.SESSIONS[k]["lanes"][0][0]["arm"], "fe_e5l_perlang_text")

    def test_k1_reported_not_acted_on_in_repair_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = type("Ctx", (), {"out": Path(d), "size": "full"})()
            c5.k1_record(d, "xl", {"pass": False, "lare_f1": 0.4, "floor_f1": 0.5})
            j = next(j for j in self.jobs() if j["arm"] == "xl_lare_l96" and j["fold"] == 0)
            self.assertEqual(c5.resolve(ctx, j), (j, ""))
            plain = c5.J("cv", "xl_lare_l96", 123, 0)   # an r1 job would still be replaced
            self.assertEqual(c5.resolve(ctx, plain)[0]["arm"], "xl_plain_l96")

    def test_r1_r2_session_map_frozen(self):
        # sessions 1-22 are built with the v1 cost table: the measured table must not move a single job
        self.assertEqual(c5.COST_H_V1[("tapt", "tapt")], 0.8)
        self.assertEqual(len([j for lane in c5.SESSIONS[12]["lanes"] for j in lane]), 36)
        self.assertEqual(c5.COST_H[("tapt", "tapt")], 1.7)

    def test_manifest(self):
        txt = (ROOT / "kaggle-run.yml").read_text()
        if not re.search(r"(?m)^sessions: \[23", txt):
            self.skipTest("kaggle-run.yml now holds a later round's manifest (c5-rep was released from 6f3f08f)")
        self.assertRegex(txt, r"(?m)^notebook: artemotion28-ci2\b")
        self.assertRegex(txt, r"(?m)^sessions: \[23, 24, 25, 26, 27, 28, 29, 30\]")
        self.assertRegex(txt, r"(?m)^budget_hours: 11\.5\b")


if __name__ == "__main__":
    unittest.main()
