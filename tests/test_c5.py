"""c5 (LARE x backbone factorial): pure logic and the torch training loop on a tiny fake encoder (CPU, no download).
Covers: NFC; zero-init => initial logits == floor; LARE encoder gradient from step 2; anchor cross-fit leakage;
routing rule and composition; session -> arms map vs the pre-registered jobs; planned wall per session <= 8.5 h;
deadline gate; verdict functions (H5a/H5b/H5c, Holm); merge composition + paired blends on synthetic files; LLM
planning helpers; TAPT masking; kNN; family-pooled floor."""
import json
import time
import os
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from artemotion import c5, data, enc5, ft, harness, lare, llmcls, route, tapt

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

LANGS28 = sorted(lare.GROUP_OF)


# ---------------------------------------------------------------- fakes for the torch path
class FakeTok:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = [0, 1, 2]

    def __call__(self, texts, truncation=True, max_length=64, add_special_tokens=True):
        out = []
        for t in texts:
            body = [3 + (ord(c) % 40) for c in str(t)][: max_length - 2]
            out.append([1] + body + [2])
        return {"input_ids": out}


class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


def fake_encoder(hidden=16):
    nn = torch.nn

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, hidden)
            self.lin = nn.Linear(hidden, hidden)
            self.config = type("C", (), {"hidden_size": hidden})()

        def forward(self, input_ids, attention_mask):
            return _Out(torch.tanh(self.lin(self.emb(input_ids))))

        def gradient_checkpointing_enable(self, **kw):
            pass

    return Enc()


def frame(n=200, seed=0, langs=("Yoruba", "English", "Korean")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"language": rng.choice(langs, n), "emotion": rng.choice(data.EMOTIONS, n),
                         "caption": [f"cap {i} {'x' * int(rng.integers(1, 30))}" for i in range(n)],
                         "painting": rng.integers(0, 40, n).astype(str)})


def norm_logp(z):
    return lare.log_softmax_np(z)


# ================================================================ text, LARE algebra
class TextTest(unittest.TestCase):
    def test_nfc_composes_tone_marks_and_strips_zero_width(self):
        nfd = unicodedata.normalize("NFD", "ẹ̀kọ́")
        self.assertNotEqual(nfd, unicodedata.normalize("NFC", nfd))
        self.assertEqual(lare.nfc(nfd), unicodedata.normalize("NFC", "ẹ̀kọ́"))
        self.assertEqual(lare.nfc("a​b‌c", strip_zw=True), "abc")
        self.assertEqual(lare.nfc("a​b"), "a​b")

    def test_groups_cover_the_28_languages(self):
        self.assertEqual(len(lare.GROUP_OF), 28)
        self.assertEqual(len(lare.AFRICAN), 10)
        sets = lare.lang_sets(LANGS28)
        self.assertEqual(len(sets["25L"]), 25)
        self.assertEqual(sum(len(sets[g]) for g in lare.GROUPS), 28)


class LareAlgebraTest(unittest.TestCase):
    def test_beta_init_and_clamp(self):
        self.assertAlmostEqual(float(lare.beta_of(lare.softplus_inv(1.0))), 1.0, places=10)
        self.assertEqual(float(lare.beta_of(50.0)), lare.BETA_MAX)
        self.assertGreaterEqual(float(lare.beta_of(-50.0)), 0.0)

    def test_zero_dense_gives_the_floor(self):
        rng = np.random.default_rng(0)
        fl = norm_logp(rng.normal(size=(20, 8)))
        z = lare.lare_logits_np(np.zeros((20, 8)), fl, np.full(3, lare.softplus_inv(1.0)), np.zeros((3, 8)),
                                rng.integers(0, 3, 20))
        np.testing.assert_allclose(norm_logp(z), fl, atol=1e-12)


@unittest.skipIf(torch is None, "torch not installed")
class LareNetTest(unittest.TestCase):
    def test_initial_logits_equal_floor_and_encoder_grad_from_step_two(self):
        torch.manual_seed(0)
        net = lare.make_net(fake_encoder(), 3, lare=True)
        ids = torch.randint(3, 40, (6, 10))
        mask = torch.ones_like(ids)
        lang = torch.tensor([0, 1, 2, 0, 1, 2])
        fl = torch.log_softmax(torch.randn(6, 8), -1)
        net.eval()
        z, g = net(ids, mask, lang, fl)
        np.testing.assert_allclose(torch.log_softmax(z, -1).detach().numpy(), fl.numpy(), atol=1e-6)
        self.assertTrue(torch.all(g == 0))
        net.train()
        opt = torch.optim.SGD(net.parameters(), lr=0.5)
        y = torch.tensor([0, 1, 2, 3, 4, 5])
        z, _ = net(ids, mask, lang, fl)
        torch.nn.functional.cross_entropy(z, y).backward()
        g1 = sum(float(p.grad.abs().sum()) for p in net.enc.parameters() if p.grad is not None)
        self.assertEqual(g1, 0.0)                      # zero last layer: no encoder gradient at step 1
        opt.step()
        opt.zero_grad()
        z, _ = net(ids, mask, lang, fl)
        torch.nn.functional.cross_entropy(z, y).backward()
        g2 = sum(float(p.grad.abs().sum()) for p in net.enc.parameters() if p.grad is not None)
        self.assertGreater(g2, 0.0)                    # ... and from step 2 on

    def test_plain_net_has_encoder_grad_at_step_one(self):
        net = lare.make_net(fake_encoder(), 3, lare=False)
        ids = torch.randint(3, 40, (4, 8))
        z, g = net(ids, torch.ones_like(ids), torch.tensor([0, 1, 2, 0]))
        self.assertTrue(torch.equal(z, g))
        torch.nn.functional.cross_entropy(z, torch.tensor([0, 1, 2, 3])).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in net.enc.parameters()), 0.0)

    def test_lare_without_anchor_raises(self):
        net = lare.make_net(fake_encoder(), 2, lare=True)
        ids = torch.randint(3, 40, (2, 5))
        with self.assertRaises(ValueError):
            net(ids, torch.ones_like(ids), torch.tensor([0, 1]))


@unittest.skipIf(torch is None, "torch not installed")
class EncRunnerTest(unittest.TestCase):
    """The real c5 training / prediction loop (enc5.EncRunner) on CPU with a fake encoder and tokenizer."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p1 = mock.patch.object(enc5, "load_encoder", lambda hf, ckpt, *a: (FakeTok(), fake_encoder()))
        self.p1.start()
        self.spec = dict(c5.ARMS["xl_lare_l96"])

    def tearDown(self):
        self.p1.stop()
        self.tmp.cleanup()

    def runner(self, lare_):
        spec = dict(self.spec, lare=lare_)
        r = enc5.EncRunner("t", spec, ["English", "Korean", "Yoruba"], hf_path="fake")
        r.tok = FakeTok()
        return r

    def test_zero_steps_lare_predicts_the_anchor(self):
        fr = frame(60)
        anc = norm_logp(np.random.default_rng(1).normal(size=(60, 8)))
        r = self.runner(True)
        st = {}
        net, dev = r.fit(fr, 42, self.tmp.name, anchor=anc, max_steps=0, stats=st, deadline=False)
        comb, dense = r.predict(net, dev, fr, anc)
        np.testing.assert_allclose(comb, anc, atol=1e-5)
        np.testing.assert_allclose(dense, np.full((60, 8), -np.log(8)), atol=1e-5)

    def test_lare_fit_trains_and_sees_encoder_grad(self):
        fr = frame(256)
        anc = norm_logp(np.random.default_rng(2).normal(size=(256, 8)))
        r = self.runner(True)
        st = {}
        cfg = dict(enc5.RECIPE, epochs=2, bs=16, accum=1, lr=1e-2, lr_head=1e-2)
        net, dev = r.fit(fr, 42, self.tmp.name, anchor=anc, stats=st, deadline=False, cfg=cfg)
        self.assertTrue(st["enc_grad_ok"])
        self.assertTrue(np.isfinite(st["epoch_loss"]).all())
        self.assertEqual(len(st["beta"]), 3)
        comb, dense = r.predict(net, dev, fr.head(30), anc[:30])
        self.assertTrue(np.isfinite(comb).all() and np.isfinite(dense).all())
        ok, why = c5.train_ok(dict(st, epoch_loss=[1.0]), "full")
        self.assertTrue(ok, why)

    def test_out_of_range_token_ids_fail_before_the_gpu(self):
        # checker fix: an id >= embedding rows is a CUDA device-side assert that poisons the worker's lane
        enc5.check_ids([[1, 5, 63]], 64)
        with self.assertRaises(ValueError):
            enc5.check_ids([[1, 5, 64]], 64, "mono_x")
        r = self.runner(False)
        r.n_vocab = 4   # FakeTok gives ids up to 5 for "zzzz"
        with self.assertRaises(ValueError):
            r.tokenize(["zzzz"])

    def test_lare_fit_rejects_missing_anchor(self):
        with self.assertRaises(ValueError):
            self.runner(True).fit(frame(20), 42, self.tmp.name, anchor=None, max_steps=1, deadline=False)

    def test_duplicates_and_decoys_get_identical_predictions(self):
        fr = frame(40)
        anc = norm_logp(np.random.default_rng(3).normal(size=(40, 8)))
        r = self.runner(True)
        net, dev = r.fit(fr, 42, self.tmp.name, anchor=anc, max_steps=2, deadline=False)
        dup = pd.concat([fr.head(5), fr.head(5)]).reset_index(drop=True)
        comb, _ = r.predict(net, dev, dup, np.concatenate([anc[:5], anc[:5]]))
        np.testing.assert_array_equal(comb[:5], comb[5:])

    def test_memory_probe_reaches_max_len_and_checks_grad(self):
        r = self.runner(True)
        r.max_len = 24
        peak = enc5.memory_probe(r, frame(80), self.tmp.name, cfg=dict(enc5.RECIPE, bs=4))
        self.assertEqual(peak, 0.0)   # CPU

    def test_nfc_applied_before_tokenizing(self):
        r = self.runner(False)
        nfd = unicodedata.normalize("NFD", "ọ̀rọ̀")
        self.assertEqual(r.tokenize([nfd]), r.tokenize([unicodedata.normalize("NFC", nfd)]))


# ================================================================ anchor cross-fit
class AnchorLeakageTest(unittest.TestCase):
    def test_no_fit_row_anchor_uses_its_own_label(self):
        fr = frame(300, seed=4)
        fr["rid"] = np.arange(len(fr))
        seen_by_model = []

        def fit_fn(sub):
            seen_by_model.append(set(sub["rid"]))
            return {"rids": set(sub["rid"]), "labels": dict(zip(sub["rid"], sub["emotion"])),
                    "paintings": set(sub["painting"])}

        def predict_fn(m, sub):
            assert not (set(sub["rid"]) & m["rids"]), "a predicted row was in the model's training rows"
            assert not (set(sub["painting"]) & m["paintings"]), "a predicted painting was seen in training"
            out = np.full((len(sub), 8), np.log(1 / 8))
            for i, r in enumerate(sub["rid"]):   # a memorising model: one-hot on the label of rows it trained on
                if r in m["labels"]:
                    out[i] = np.log(np.where(np.arange(8) == data.EMOTIONS.index(m["labels"][r]), 0.999, 0.001 / 7))
            return out

        lp, inner = lare.crossfit_anchor(fr, 123, fit_fn, predict_fn)
        self.assertEqual(len(seen_by_model), 5)
        np.testing.assert_allclose(lp, np.log(1 / 8))      # never the memorised one-hot: no own-label leak
        self.assertTrue((inner >= 0).all())
        for f in range(5):   # each row predicted exactly once, by the model of its inner fold
            self.assertTrue(set(fr["rid"][inner == f]).isdisjoint(seen_by_model[f]))

    def test_inner_folds_are_seeded_by_the_outer_seed(self):
        fr = frame(300, seed=5)
        f = lambda sub: None
        p = lambda m, sub: np.zeros((len(sub), 8))
        _, a = lare.crossfit_anchor(fr, 42, f, p)
        _, b = lare.crossfit_anchor(fr, 42, f, p)
        _, c = lare.crossfit_anchor(fr, 123, f, p)
        np.testing.assert_array_equal(a, b)
        self.assertFalse((a == c).all())

    def test_dev_anchor_equals_outer_floor_oof(self):
        """The dev LARE fit's anchor is the floor OOF of its seed: inner folds of ALL train paintings seeded by the
        seed = the outer folds of that seed (cv.painting_folds of the same paintings and seed)."""
        from artemotion import cv
        pts = frame(300, seed=6)["painting"]
        outer = [sorted(te) for _, te in cv.painting_folds(pts, 2024)]
        inner = [sorted(te) for _, te in cv.painting_folds(pts.to_numpy(), 2024, 5)]
        self.assertEqual(outer, inner)

    def test_align_and_missing_rows(self):
        v = np.arange(12).reshape(6, 2)
        np.testing.assert_array_equal(c5.align([10, 11, 12, 13, 14, 15], v, [12, 10]), v[[2, 0]])
        with self.assertRaises(RuntimeError):
            c5.align([1, 2], v[:2], [3])


# ================================================================ routing
class RouteTest(unittest.TestCase):
    def test_apriori_rule_gives_the_preregistered_table(self):
        self.assertEqual(route.apriori_route(), route.ROUTE)
        self.assertEqual(route.ROUTE["AfrIn"], "af")
        self.assertEqual(route.ROUTE["AfrNot"], "se")
        self.assertNotIn("xl", route.eligible("AfrIn"))

    def _parts(self):
        idx = np.arange(10)
        langs = np.array(["Hausa", "Setswana", "English", "Korean", "Yoruba", "Emakhuwa", "Thai", "Igbo", "Urdu", "Kazakh"])
        fold = idx % 5
        mk = lambda v, rows: {"idx": rows, "fold": fold[rows], "logp": np.full((len(rows), 8), v), "prior": np.zeros((len(rows), 8))}
        afr = np.where(np.isin(langs, lare.AFRICAN))[0]
        parts = {"xl": mk(1.0, idx), "af": mk(2.0, idx), "se": mk(3.0, afr)}
        return parts, langs

    def test_compose_takes_each_group_from_its_routed_backbone(self):
        parts, langs = self._parts()
        r = route.compose(parts, lambda i: langs[i])
        want = {"Hausa": 2, "Yoruba": 2, "Igbo": 2, "Setswana": 3, "Emakhuwa": 3}
        for i, lg in enumerate(langs):
            self.assertEqual(r["logp"][i, 0], want.get(lg, 1.0), lg)
        np.testing.assert_array_equal(r["logp"], r["logp_wrong"])

    def test_compose_fails_when_a_routed_backbone_lacks_rows(self):
        parts, langs = self._parts()
        keep = parts["se"]["idx"] != 1          # drop the Setswana row (routed to Serengeti)
        parts["se"] = {k: (v[keep] if hasattr(v, "__len__") else v) for k, v in parts["se"].items()}
        with self.assertRaises(ValueError):
            route.compose(parts, lambda i: langs[i])

    def test_compose_dev(self):
        ids = np.array(["a", "b", "c"])
        langs = {"a": "Hausa", "b": "English", "c": "Setswana"}
        parts = {"xl": (ids, np.zeros((3, 8)), np.zeros((28, 8))), "af": (ids, np.ones((3, 8)), None),
                 "se": (np.array(["c"]), np.full((1, 8), 5.0), None)}
        out_ids, lp, _ = route.compose_dev(parts, lambda x: [langs[i] for i in x])
        np.testing.assert_array_equal(lp[:, 0], [1.0, 0.0, 5.0])


# ================================================================ session map, cost plan
class SessionMapTest(unittest.TestCase):
    def all_jobs(self, ks):
        return [c5.job_id(j) for k in ks for lane in c5.SESSIONS[k]["lanes"] for j in lane]

    def test_r1_covers_every_preregistered_job_exactly_once(self):
        want = []
        for bb in c5.CELL:
            want += [c5.job_id(j) for u in c5.backbone_jobs(bb) for j in u]
        got = [x for x in self.all_jobs(c5.R1) if not x.startswith("tapt")]
        self.assertEqual(sorted(got), sorted(want))
        self.assertEqual(len(want), 4 * 34)
        for bb, (pl, lr) in c5.CELL.items():
            for s in c5.SEEDS3:
                for f in range(5):
                    self.assertIn(f"cv:{pl}:s{s}_f{f}", got)
                    self.assertIn(f"cv:{lr}:s{s}_f{f}", got)
                self.assertIn(f"dev:{lr}:s{s}", got)
            self.assertIn(f"dev:{pl}:s42", got)

    def test_confirmatory_arms_only_in_r1_and_every_arm_scheduled(self):
        sched = {j["arm"] for k in c5.SESSIONS for lane in c5.SESSIONS[k]["lanes"] for j in lane}
        self.assertEqual(set(c5.ARMS) - sched, set())
        for k in c5.R2_GPU + c5.R2_CPU:
            self.assertFalse(any(c5.is_confirmatory(a) for a in c5.session_arms(k)), k)
        for k in range(6, 11):   # TAPT first on lane 0 of every AF session
            self.assertEqual(c5.SESSIONS[k]["lanes"][0][0]["kind"], "tapt")

    def test_every_r2_preregistered_llm_and_mono_job(self):
        got = self.all_jobs(c5.R2_GPU)
        for arm in c5.LLM_ARMS:
            for f in range(5):
                self.assertIn(f"cv:{arm}:s42_f{f}", got)
            self.assertIn(f"dev:{arm}:s42", got)
        mono = [a for a in c5.ARMS if a.startswith("mono_")]
        self.assertEqual(len(mono), 30)
        for a in mono:
            self.assertIn(f"dev:{a}:s42", got)
        for s in c5.SEEDS3:
            self.assertIn(f"dev:mmbert_plain_l192:s{s}", got)

    def test_manifest_sizes(self):
        self.assertEqual(c5.R1, tuple(range(1, 13)))
        self.assertLessEqual(len(c5.R1), 12)
        self.assertLessEqual(len(c5.R2_GPU), 12)
        self.assertEqual(c5.SESSIONS[22]["kind"], "cpu")
        self.assertTrue(all(c5.SESSIONS[k]["release"] == "c5-r1" for k in c5.R1))

    def test_planned_wall_le_8_5h(self):
        for k in c5.SESSIONS:
            self.assertLessEqual(c5.planned_wall(k), c5.MAX_PLANNED_WALL_H, k)
        # and the HARD_STOP margin covers a TAPT at the v2 estimate (1.7 h) on top of the plan
        s = c5.SESSIONS[6]
        self.assertLess(c5.planned_wall(6) - s["tapt_wait"] + 1.7, 11.5 - 1.25)

    def test_lane_order_plain_before_lare(self):
        for k in c5.R1:
            for lane in c5.SESSIONS[k]["lanes"]:
                lares = [bool(c5.ARMS[j["arm"]].get("lare")) for j in lane if j["kind"] in ("cv", "dev")]
                self.assertEqual(lares, sorted(lares))

    def test_smoke_lanes_cover_every_trainable_arm(self):
        for k in c5.SESSIONS:
            sm = [j for lane in c5.smoke_lanes(k) for j in lane]
            for a in c5.session_arms(k):
                if c5.ARMS[a]["fam"] in ("enc", "llm"):
                    self.assertIn(c5.job_id(c5.J("cv", a, 42, 0)), [c5.job_id(j) for j in sm], (k, a))
                    self.assertIn(c5.job_id(c5.J("dev", a, 42)), [c5.job_id(j) for j in sm], (k, a))
            if c5.SESSIONS[k]["kind"] == "tapt":
                self.assertEqual(c5.smoke_lanes(k)[0][0]["kind"], "tapt")

    def test_anchor_tasks_put_lare_anchors_first(self):
        tasks = c5.anchor_tasks(c5.SESSIONS[1]["lanes"])
        kinds = [t[0] for t in tasks]
        self.assertIn("anchor", kinds)
        lare_cv = {(j["seed"], j["fold"]) for lane in c5.SESSIONS[1]["lanes"] for j in lane
                   if j["kind"] == "cv" and c5.ARMS[j["arm"]]["lare"]}
        self.assertEqual({(s, f) for k, s, f in tasks if k == "anchor"}, lare_cv)
        self.assertEqual(len(tasks), len(set(tasks)))
        last_anchor = max(i for i, t in enumerate(tasks) if t[0] == "anchor")
        plain_only = {(j["seed"], j["fold"]) for lane in c5.SESSIONS[1]["lanes"] for j in lane
                      if j["kind"] == "cv" and not c5.ARMS[j["arm"]]["lare"]} - lare_cv
        for i, t in enumerate(tasks):
            if t[0] == "floor" and (t[1], t[2]) in plain_only:
                self.assertGreater(i, last_anchor)

    def test_job_ids_and_files(self):
        j = c5.J("cv", "xl_lare_l96", 123, 4)
        self.assertEqual(c5.job_id(j), "cv:xl_lare_l96:s123_f4")
        self.assertTrue(str(c5.job_file("/o", j)).endswith("cv/xl_lare_l96/s123_f4.npz"))
        self.assertEqual(c5.kind_of(j), "cv_large96")
        for k in c5.SESSIONS:   # every scheduled job kind has a prior in the deadline gate
            for lane in c5.SESSIONS[k]["lanes"]:
                for jj in lane:
                    if jj["kind"] != "cpu":
                        self.assertIn(c5.kind_of(jj), c5.PRIOR_SECS, jj)


class KillRuleTest(unittest.TestCase):
    def test_k1_replacement_and_first_writer_wins(self):
        r = c5.k1_replacement(c5.J("cv", "af_lare_tapt_l96", 2024, 3))
        self.assertEqual((r["arm"], r["seed"], r["fold"]), ("af_plain_tapt_l96", 7, 3))
        with tempfile.TemporaryDirectory() as d:
            c5.k1_record(d, "xl", {"pass": False, "lare_f1": 0.4, "floor_f1": 0.5})
            c5.k1_record(d, "xl", {"pass": True, "lare_f1": 0.6, "floor_f1": 0.5})
            self.assertFalse(c5.k1_state(d, "xl")["pass"])

    def test_resolve_applies_k1_k3_and_drops(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = type("Ctx", (), {"out": Path(d), "size": "full"})()
            j = c5.J("cv", "xl_lare_l96", 42, 1)
            self.assertEqual(c5.resolve(ctx, j)[0], j)
            c5.k1_record(d, "xl", {"pass": False, "lare_f1": 0.4, "floor_f1": 0.5})
            jj, why = c5.resolve(ctx, j)
            self.assertEqual(jj["arm"], "xl_plain_l96")
            self.assertIn("K1", why)
            Path(d, "k3_llm_tinyaya_plain_l256.json").write_text(json.dumps({"stop": True}))
            self.assertIsNone(c5.resolve(ctx, c5.J("cv", "llm_tinyaya_plain_l256", 42, 2))[0])
            c5.drop_arm(d, "mono_klue_kor_plain_l64", "smoke failed")
            self.assertIsNone(c5.resolve(ctx, c5.J("cv", "mono_klue_kor_plain_l64", 42, 0))[0])
            ctx.size = "smoke"   # in the smoke K1 is reported, never acted on
            self.assertEqual(c5.resolve(ctx, j)[0], j)

    def test_sanity_rules(self):
        self.assertFalse(c5.train_ok({"epoch_loss": [1.0], "first_loss": 2.0, "enc_grad_ok": False}, "full")[0])
        self.assertFalse(c5.train_ok({"epoch_loss": [1.6], "first_loss": 2.0, "enc_grad_ok": True}, "full")[0])
        self.assertTrue(c5.train_ok({"epoch_loss": [1.6], "first_loss": 2.0, "enc_grad_ok": True}, "smoke")[0])
        lp = np.log(np.full((100, 8), 1 / 8))
        lp[:, 0] += 1
        self.assertFalse(c5.pred_ok(lp, "full")[0])

    def test_sanity_catches_a_fold_that_never_trained(self):
        # checker fix: a LARE model starts AT the floor, whose loss can already be < 1.5; it must have moved
        ok = {"epoch_loss": [1.2], "first_loss": 1.4, "enc_grad_ok": True, "steps": 100, "skipped_steps": 0, "lare": True}
        self.assertTrue(c5.train_ok(ok, "full")[0])
        self.assertFalse(c5.train_ok(dict(ok, epoch_loss=[1.41]), "full")[0])          # LARE stuck at the floor
        self.assertTrue(c5.train_ok(dict(ok, epoch_loss=[1.41], lare=False), "full")[0])
        self.assertFalse(c5.train_ok(dict(ok, skipped_steps=60), "full")[0])          # fp16 overflow skips
        self.assertTrue(c5.train_ok(dict(ok, epoch_loss=[1.41], skipped_steps=60), "smoke")[0])

    def test_confirmatory_failure_drops_only_its_backbone(self):
        # checker fix: s11-s12 hold two confirmatory backbones; a Serengeti failure must not kill Glot500
        with tempfile.TemporaryDirectory() as d:
            c5.drop_backbone(d, "se_lare_l64_afr", "boom")
            arms = c5.session_arms(11)
            conf, live = c5.conf_state(d, arms)
            self.assertEqual(sorted(live), ["gl_lare_l96", "gl_plain_l96"])
            self.assertEqual(set(c5.dropped_arms(d)), {"se_lare_l64_afr", "se_plain_l64_afr"})
            self.assertTrue(all(v.startswith(c5.CONF_DROP) for v in c5.dropped_arms(d).values()))
            j = c5.J("cv", "se_plain_l64_afr", 42, 0)
            ctx = type("Ctx", (), {"out": Path(d), "size": "full"})()
            self.assertIsNone(c5.resolve(ctx, j)[0])
            self.assertEqual(c5.resolve(ctx, c5.J("cv", "gl_plain_l96", 42, 0))[0]["arm"], "gl_plain_l96")

    def test_prefetch_failure_of_one_confirmatory_backbone(self):
        import huggingface_hub

        def fake_dl(repo, **kw):
            if repo == "UBC-NLP/serengeti":
                raise OSError("401")

        api = type("A", (), {"list_repo_files": lambda self, r: ["model.safetensors"]})
        with mock.patch.object(huggingface_hub, "HfApi", api), mock.patch.object(huggingface_hub, "snapshot_download", fake_dl):
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(c5.cmd_prefetch(type("a", (), {"session": "11", "out": d})()), 0)
                self.assertEqual(set(c5.dropped_arms(Path(d) / "smoke")), {"se_lare_l64_afr", "se_plain_l64_afr"})
            fail_all = lambda repo, **kw: (_ for _ in ()).throw(OSError("down"))
            with mock.patch.object(huggingface_hub, "snapshot_download", fail_all), tempfile.TemporaryDirectory() as d:
                self.assertEqual(c5.cmd_prefetch(type("a", (), {"session": "1", "out": d})()), 7)


class DeadlineTest(unittest.TestCase):
    def test_job_gate_uses_cost_table_and_partial_zip(self):
        with tempfile.TemporaryDirectory() as d:
            ck = harness.JobClock(Path(d) / "t.jsonl", c5.PRIOR_SECS)
            now = 1000.0
            est = ck.estimate("cv_large96")
            self.assertAlmostEqual(est, 1.8 * 3600, delta=1)
            self.assertTrue(ck.can_start("cv_large96", now=now, stop=now + est + 1))
            self.assertFalse(ck.can_start("cv_large96", now=now, stop=now + est - 1))
            ck.record("cv_large96", 9000, ok=False)            # a failed long job raises the estimate
            self.assertGreater(ck.estimate("cv_large96"), 9000)
            src = Path(d) / "pack"
            (src / "cv").mkdir(parents=True)
            (src / "cv" / "a.npz").write_bytes(b"x")
            (src / "w.safetensors").write_bytes(b"x")
            with mock.patch.dict(os.environ, {"STAGE": "c5_round", "SESSION": "3"}):
                n = harness.partial_zip(src, extra=[], out=d)
                self.assertEqual(n, 1)
                self.assertTrue((Path(d) / "c5_round_s3_partial.zip").exists())


# ================================================================ verdicts
class VerdictTest(unittest.TestCase):
    def pair(self, diffs, lo, hi, p=0.001):
        d = np.asarray(diffs, float)
        return {"seeds": list(range(len(d))), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                "threshold": max(float(d.std(ddof=1)), c5.SD_FLOOR), "all_ci_lo_gt_0": lo, "any_ci_hi_lt_0": hi,
                "max_p_le_0": p}

    def test_h5a(self):
        good = self.pair([0.004, 0.005, 0.0045], True, False)
        bad = self.pair([0.001, -0.002, 0.0], False, False)
        self.assertEqual(c5.h5a_verdict({"xl": good, "af": good, "gl": good, "se": bad})["verdict"], "supported")
        self.assertEqual(c5.h5a_verdict({"xl": good, "af": good, "gl": bad, "se": bad})["verdict"], "not supported")
        harm = self.pair([-0.004, -0.005, -0.0045], False, True)
        self.assertEqual(c5.h5a_verdict({"xl": good, "af": good, "gl": good, "se": harm})["verdict"], "not supported")
        self.assertEqual(c5.h5a_verdict({"xl": good, "af": {"seeds": [42]}, "gl": good, "se": good})["verdict"], "incomplete")

    def test_holm_and_h5b(self):
        self.assertEqual(c5.holm({"a": 0.01, "b": 0.02}, 0.025), {"a": True, "b": True})
        self.assertEqual(c5.holm({"a": 0.013, "b": 0.02}, 0.025), {"a": False, "b": False})
        r = c5.h5b_verdict({"AfrIn": self.pair([0.02, 0.025, 0.022], True, False, 0.0),
                            "AfrNot": self.pair([0.005, 0.006, 0.004], True, False, 0.0)})
        self.assertEqual(r["AfrIn"]["verdict"], "supported")
        self.assertEqual(r["AfrNot"]["verdict"], "not supported")   # < .010

    def test_h5c_needs_five_seeds_and_every_rule(self):
        self.assertEqual(c5.h5c_verdict({"seeds": [42, 123, 2024]}, False)["verdict"], "incomplete")
        per = {str(s): {"dev_a": {"f1": 0.61, "text_agreement": 1.0}, "dev_b": {"f1": 0.60}, "agreement_cv_a": 1.0}
               for s in c5.SEEDS5}
        p = dict(self.pair([0.01, 0.012, 0.011, 0.009, 0.0105], True, False), per_seed=per)
        self.assertEqual(c5.h5c_verdict(p, False)["verdict"], "S replaces b3")
        per["7"]["dev_a"]["text_agreement"] = 0.95
        self.assertEqual(c5.h5c_verdict(p, False)["verdict"], "b3 stays")


# ================================================================ merge on synthetic files
class MergeSyntheticTest(unittest.TestCase):
    """Merger.compose_all + paired blends on synthetic per-fold files (no World, no data)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        n = 1400
        langs = np.array(LANGS28)[np.arange(n) % 28]
        self.tr = pd.DataFrame({"language": langs, "emotion": rng.choice(data.EMOTIONS, n),
                                "painting": rng.integers(0, 120, n).astype(str)})
        y = self.tr["emotion"].map(data.EMOTIONS.index).to_numpy()
        lang_of = {lg: i for i, lg in enumerate(LANGS28)}

        def write(rel, seed, noise, rows=None):
            from artemotion import cv
            for f, (_, tep) in enumerate(cv.painting_folds(self.tr["painting"], seed)):
                te = self.tr[self.tr["painting"].isin(tep)]
                if rows is not None:
                    te = te[te["language"].isin(rows)]
                z = rng.normal(size=(len(te), 8)) * noise
                z[np.arange(len(te)), y[te.index]] += 1.0
                lp = lare.log_softmax_np(z)
                ft._atomic_npz(root / "s" / rel / f"s{seed}_f{f}.npz", idx=te.index.to_numpy(),
                               lang_idx=te["language"].map(lang_of).to_numpy(), log_prior=np.zeros((28, 8)),
                               logp=lp, logp_wrong=lp)
        for s in c5.SEEDS3:
            for rel in ("floor/text", "cv/fe_e5l_perlang_text", "cv/text_base", "cv/xl_lare_l96", "cv/af_lare_tapt_l96",
                        "cv/gl_lare_l96", "cv/xl_plain_l96"):
                write(rel, s, 1.5)
            write("cv/se_lare_l64_afr", s, 1.0, lare.AFRICAN)
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def merger(self):
        M = c5.Merger.__new__(c5.Merger)
        M.roots = [self.root / "s", self.root / "out" / "compose"]
        M.c4_roots, M.all_roots = [], M.roots
        M.out = self.root / "out"
        M.langs = LANGS28
        M.tr = self.tr
        M.inp = pd.DataFrame({"id": [], "language": []})
        M.incomplete = []
        M.sets = lare.lang_sets(LANGS28)
        M.dev = lambda c, s: None
        return M

    def test_compose_and_paired_blends(self):
        blend_cache = c5.blend._CACHE
        blend_cache.clear()
        M = self.merger()
        rep = M.compose_all()
        self.assertEqual(set(rep["r_route_lare"]["42"]["source_counts"]), {"xl", "af", "se"})
        self.assertIn("missing", rep["r_route_lare"]["7"])           # seeds 7/99 come in c5-r3
        r = M.seed("r_route_lare", 42)
        x = M.seed("xl_lare_l96", 42)
        np.testing.assert_array_equal(r["idx"], x["idx"])
        non_afr = ~self.tr.loc[r["idx"], "language"].isin(lare.AFRICAN).to_numpy()
        np.testing.assert_array_equal(r["logp"][non_afr], x["logp"][non_afr])   # R == XL-LARE outside Africa
        p = M.paired(("floor", "e5", "r_route_lare"), ("floor", "e5", "xl_lare_l96"), c5.SEEDS3,
                     lare.GROUPS["AfrNot"], n_boot=20)
        self.assertEqual(p["seeds"], list(c5.SEEDS3))
        self.assertIn("max_p_le_0", p)
        q = M.paired(("floor", "e5", "r_route_lare"), ("floor", "e5", "xl_lare_l96"), c5.SEEDS3,
                     lare.GROUPS["Turkic"], n_boot=0)
        for v in q["per_seed"].values():                              # exactly 0 outside Africa
            self.assertEqual(v["diff"], 0.0)
        se = M.paired(("floor", "e5", "se_lare_l64_afr"), ("floor", "e5", "gl_lare_l96"), (42,), lare.AFRICAN, 0)
        g = se["per_seed"]["42"]["groups_a"]
        self.assertEqual(set(g) & {"Turkic", "Eng"}, set())             # Serengeti rows are African only
        self.assertEqual(M.incomplete, [])


# ================================================================ LLM helpers, TAPT, kNN, CPU rows
class LLMHelperTest(unittest.TestCase):
    def test_build_ids_keeps_suffix_and_cap(self):
        ids = llmcls.build_ids([5, 6], list(range(100, 600)), [7, 8, 9], [1], max_len=256)
        self.assertEqual(len(ids), 256)
        self.assertEqual(ids[-3:], [7, 8, 9])
        self.assertEqual(ids[:3], [1, 5, 6])
        self.assertEqual(llmcls.build_ids([5], [9], [7], [], 256), [5, 9, 7])

    def test_plan_rows(self):
        rows, det = llmcls.plan_rows(130_000, 3.75 * 3600, 300, 33_000, 0.05, 1500.0, 8 * 120, 8, 2)
        self.assertGreater(rows, 0)
        self.assertEqual(rows % 16, 0)
        self.assertLessEqual(rows, 130_000)
        slow, _ = llmcls.plan_rows(130_000, 3.75 * 3600, 300, 33_000, 0.05, 150.0, 8 * 120, 8, 2)
        self.assertLess(slow, rows)
        none, _ = llmcls.plan_rows(130_000, 600, 300, 33_000, 0.05, 1500.0, 8 * 120, 8, 2)
        self.assertEqual(none, 0)
        allrows, _ = llmcls.plan_rows(1000, 3.75 * 3600, 300, 100, 0.01, 1e6, 8 * 120, 8, 2)
        self.assertLessEqual(allrows, 1000)

    def test_stratified_subsample_keeps_language_shares(self):
        fr = frame(3000, seed=7)
        sub = llmcls.stratified_subsample(fr, 600, 0)
        a = fr["language"].value_counts(normalize=True)
        b = sub["language"].value_counts(normalize=True)
        self.assertLess(float((a - b).abs().max()), 0.02)
        self.assertEqual(len(llmcls.stratified_subsample(fr, 5000, 0)), 3000)

    def test_letter_scores_and_mass(self):
        z = np.full(50, -10.0)
        z[[3, 4]] = 5.0                      # 'A' variants
        lp, mass = llmcls.letter_scores(z, [[3, 4]] + [[10 + i] for i in range(7)])
        self.assertAlmostEqual(float(np.exp(lp).sum()), 1.0, places=9)
        self.assertEqual(int(np.argmax(lp)), 0)
        self.assertGreater(mass, 0.99)

    def test_expected_padded_tokens_and_pick_bs(self):
        self.assertAlmostEqual(llmcls.expected_padded_tokens([10] * 50, 4), 40.0)
        self.assertEqual(llmcls.pick_bs({8: 12.0, 4: 9.0, 2: 6.0, 1: None}, 14.5), 4)
        self.assertIsNone(llmcls.pick_bs({8: None}, 14.5))

    def test_retrieve_shots_same_language(self):
        rng = np.random.default_rng(0)
        pool = rng.normal(size=(40, 4))
        pool /= np.linalg.norm(pool, axis=1, keepdims=True)
        pl = np.array(["A", "B"] * 20)
        shots = llmcls.retrieve_shots(pool[:2], np.array(["A", "B"]), pool, pl, np.array([f"c{i}" for i in range(40)]),
                                      np.array(["awe"] * 40), k=8)
        self.assertEqual(len(shots[0]), 8)
        self.assertEqual(shots[0][0][0], "c0")      # itself is the nearest
        self.assertTrue(all(int(c[1:]) % 2 == 1 for c, _ in shots[1]))


@unittest.skipIf(torch is None, "torch not installed")
class TaptTest(unittest.TestCase):
    def test_split_and_batches(self):
        tr, ho = tapt.split_texts([f"t{i}" for i in range(500)] * 2, 40)
        self.assertEqual(len(ho), 40)
        self.assertEqual(set(tr) & set(ho), set())
        bs = tapt.length_batches([5, 1, 3, 9, 2, 8, 7], 3, np.random.default_rng(0))
        self.assertEqual(sorted(int(i) for b in bs for i in b), list(range(7)))

    def test_mask_never_touches_special_tokens(self):
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(5, 100, (64, 20))
        ids[:, 0] = 1
        ids[:, -3:] = 0
        special = (ids == 0) | (ids == 1)
        inp, lab = tapt.mask_tokens(torch, ids, special, 4, 100, 0.15, g)
        self.assertTrue(torch.all(lab[special] == -100))
        self.assertTrue(torch.all(inp[special] == ids[special]))
        frac = float((lab != -100).float().sum() / (~special).float().sum())
        self.assertAlmostEqual(frac, 0.15, delta=0.03)


@unittest.skipIf(torch is None, "torch not installed")
class KnnTest(unittest.TestCase):
    def test_knn_logp_normalised(self):
        rng = np.random.default_rng(0)
        pool = rng.normal(size=(100, 6)).astype("float32")
        y = rng.integers(0, 8, 100)
        lp = c5.knn_logp(pool[:10], pool, y, np.log(np.full(8, 1 / 8)), k=32)
        np.testing.assert_allclose(np.exp(lp).sum(1), 1.0, atol=1e-6)


class CpuRowsTest(unittest.TestCase):
    def test_fampool_fit_predict(self):
        rng = np.random.default_rng(0)
        langs = ["Hausa", "Igbo", "English"]
        fr = pd.DataFrame({"language": rng.choice(langs, 400), "emotion": rng.choice(data.EMOTIONS, 400),
                           "caption": [f"{w} word{w} sad happy" for w in rng.integers(0, 30, 400)]})
        m = c5.fampool_fit(fr, langs)
        self.assertEqual(set(m), {"AfrIn", "Eng"})
        lp = c5.fampool_predict(m, fr.head(50))
        self.assertTrue(np.isfinite(lp).all())
        self.assertTrue(np.allclose(np.exp(lp).sum(1), 1.0, atol=1e-6))

    def test_nfc_frame(self):
        fr = pd.DataFrame({"caption": [unicodedata.normalize("NFD", "ẹ̀")]})
        self.assertEqual(c5.nfc_frame(fr)["caption"][0], unicodedata.normalize("NFC", "ẹ̀"))


class PrefetchTest(unittest.TestCase):
    def test_ignore_patterns_and_models(self):
        self.assertIn("*.bin", c5.ignore_patterns(["model.safetensors", "pytorch_model.bin"]))
        self.assertNotIn("*.bin", c5.ignore_patterns(["pytorch_model.bin"]))
        ids = [hf for hf, _ in c5.session_models(14)]
        self.assertIn("Qwen/Qwen3-8B", ids)
        self.assertIn("CohereLabs/tiny-aya-global", ids)
        self.assertIn("intfloat/multilingual-e5-large", ids)
        self.assertTrue(all("/" in hf for k in c5.SESSIONS for hf, _ in c5.session_models(k)))   # full HF ids only


if __name__ == "__main__":
    unittest.main()


# ================================================================ the real job functions on synthetic data (fakes)
def synth_world(n_paint=60, langs=("Yoruba", "English", "Setswana"), seed=0):
    rng = np.random.default_rng(seed)
    words = {e: [f"{e[:3]}{i}" for i in range(4)] for e in data.EMOTIONS}
    rows = []
    for p in range(n_paint):
        for lg in langs:
            for _ in range(4):
                e = data.EMOTIONS[int(rng.integers(0, 8))]
                rows.append({"painting": f"p{p}", "language": lg, "emotion": e, "image_name": f"p{p}.jpg",
                             "caption": " ".join(rng.choice(words[e], 3)) + f" {lg[:2]} n{int(rng.integers(0, 9))}"})
    tr = pd.DataFrame(rows)
    val = tr.sample(n=40, random_state=1)
    real = val.assign(id=[f"r{i}" for i in range(40)], real=True)
    decoy = val.assign(id=[f"d{i}" for i in range(40)], real=False, emotion=np.nan, image_name="other.jpg")
    inp = pd.concat([real, decoy]).reset_index(drop=True)
    return tr, inp


@unittest.skipIf(torch is None, "torch not installed")
class SessionJobsTest(unittest.TestCase):
    """enc_cv_job / enc_dev_job / anchors / K1 / smoke_checks end to end with a fake encoder (CPU, seconds)."""

    def setUp(self):
        from artemotion import cv
        self.tmp = tempfile.TemporaryDirectory()
        self.p1 = mock.patch.object(enc5, "load_encoder", lambda hf, ckpt, *a: (FakeTok(), fake_encoder()))
        self.p1.start()
        tr, inp = synth_world()
        ctx = c5.Ctx.__new__(c5.Ctx)
        ctx.out, ctx.size = Path(self.tmp.name), "smoke"
        ctx.tr, ctx._inp = tr, inp
        ctx.langs = sorted(tr["language"].unique())
        ctx.lang_of = {lg: i for i, lg in enumerate(ctx.langs)}
        ctx._folds, ctx.probed, ctx.llm_plan = {}, set(), {}
        self.ctx = ctx
        self.cv = cv
        folds = {42: list(cv.painting_folds(tr["painting"], 42))}
        for f in range(5):
            c5.build_floor(ctx.out, tr, ctx.langs, 42, f, 1, folds)
        c5.build_anchor(ctx.out, tr, ctx.langs, 42, 0, 1, folds)
        c5.build_devfloor(ctx.out, type("W", (), {})(), tr, ctx.langs, 1) if False else self._devfloor()

    def _devfloor(self):
        ctx = self.ctx
        lp = c5._floor_predict(c5._floor_models(ctx.tr, ctx.langs, 1), ctx._inp)
        ft._atomic_npz(c5.devfloor_path(ctx.out), ids=ctx._inp["id"].to_numpy().astype(str), logp=lp,
                       log_prior=ft.log_prior_matrix(ctx.tr, ctx.langs))

    def tearDown(self):
        self.p1.stop()
        self.tmp.cleanup()

    def test_anchor_files_are_cross_fitted(self):
        a = np.load(c5.anchor_path(self.ctx.out, 42, 0))
        trp, _ = self.ctx.folds(42)[0]
        fit = self.ctx.tr[self.ctx.tr["painting"].isin(trp)]
        self.assertEqual(sorted(a["fit_idx"]), sorted(fit.index))
        self.assertTrue(np.isfinite(a["fit_logp"]).all())
        self.assertEqual(set(a["inner_fold"]), set(range(5)))

    def test_lare_and_plain_jobs_k1_and_smoke_checks(self):
        ctx = self.ctx
        for arm in ("xl_plain_l96", "xl_lare_l96"):
            c5.enc_cv_job(ctx, c5.J("cv", arm, 42, 0))
            c5.enc_dev_job(ctx, c5.J("dev", arm, 42))
            z = np.load(ctx.out / "cv" / arm / "s42_f0.npz")
            self.assertTrue(np.isfinite(z["logp"]).all())
            meta = json.loads((ctx.out / "dev" / arm / "s42.json").read_text())
            self.assertEqual(meta["dev_check"]["text_agreement"], 1.0)
            chk = c5.smoke_checks(ctx.out, ctx.tr, arm)
            self.assertTrue(chk["ok"], chk)
        k1 = c5.k1_state(ctx.out, "xl")
        self.assertEqual(k1["job"], "cv:xl_lare_l96:s42_f0")
        self.assertEqual(k1["size"], "smoke")

    def test_serengeti_rows_are_african_only(self):
        ctx = self.ctx
        c5.enc_cv_job(ctx, c5.J("cv", "se_lare_l64_afr", 42, 0))
        z = np.load(ctx.out / "cv" / "se_lare_l64_afr" / "s42_f0.npz")
        self.assertTrue(ctx.tr.loc[z["idx"], "language"].isin(lare.AFRICAN).all())
        c5.enc_dev_job(ctx, c5.J("dev", "se_lare_l64_afr", 42))
        d = np.load(ctx.out / "dev" / "se_lare_l64_afr" / "s42.npz")
        ids = set(ctx._inp.loc[ctx._inp["language"].isin(lare.AFRICAN), "id"])
        self.assertEqual(set(d["ids"]), ids)

    def test_wait_for_fails_fast_on_a_failure_marker(self):
        p = Path(self.tmp.name) / "tapt" / "result.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".failed").write_text("boom")
        with self.assertRaises(RuntimeError):
            c5.wait_for([p], self.tmp.name, "TAPT", builder=False, fail=[p.with_suffix(".failed")], poll=0)


class FakeMLMTok(FakeTok):
    mask_token_id = 3

    def __len__(self):
        return 64

    def save_pretrained(self, d):
        Path(d).mkdir(parents=True, exist_ok=True)


@unittest.skipIf(torch is None, "torch not installed")
class TaptRunTest(unittest.TestCase):
    """tapt.run end to end on CPU with a fake MLM (masking, held-out loss, K2 decision, result.json)."""

    def fake_mlm(self):
        nn = torch.nn

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(64, 16)

            def forward(self, input_ids, attention_mask):
                return _Out(self.emb(input_ids))

        class MLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model = Base()
                self.lm_head = nn.Linear(16, 64)

            def gradient_checkpointing_enable(self, **kw):
                pass

            def save_pretrained(self, d):
                Path(d).mkdir(parents=True, exist_ok=True)

        return MLM()

    def test_run_and_k2(self):
        texts = [f"aaa bbb {i % 7} ccc" for i in range(400)]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: FakeMLMTok()), \
                mock.patch("transformers.AutoModelForMaskedLM.from_pretrained", lambda *a, **k: self.fake_mlm()):
            cfg = dict(tapt.TAPT, lr=5e-2, epochs=3, bs=16, heldout=40)
            res = tapt.run("fake/mlm", texts, Path(d) / "m", d, cfg=cfg)
            self.assertIn(res["used"], ("tapt", "base"))
            self.assertTrue(np.isfinite(res["loss_before"]) and np.isfinite(res["loss_after"]))
            self.assertEqual(res["used"] == "tapt", res["drop"] >= tapt.MIN_DROP)
            self.assertTrue((Path(d) / "tapt" / "result.json").exists())
            res2 = tapt.run("fake/mlm", texts, Path(d) / "m2", d, cfg=cfg, max_steps=2)
            self.assertEqual(res2["used"], "base")
            self.assertTrue((Path(d) / "tapt" / "result_smoke_run.json").exists())


REAL_LLMCLS = llmcls.LLMCls


class FakeLLMTok:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 50) for c in str(text)]}


def fake_llm_instance(hidden=12):
    nn = torch.nn

    class Causal(nn.Module):   # causal: position t sees tokens <= t only (cumulative mean)
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, hidden)

        def forward(self, input_ids, attention_mask):
            e = self.emb(input_ids) * attention_mask.unsqueeze(-1)
            c = e.cumsum(1) / torch.arange(1, e.shape[1] + 1).view(1, -1, 1)
            return _Out(torch.tanh(c))

    m = REAL_LLMCLS.__new__(REAL_LLMCLS)
    m.torch, m.dev, m.hf, m.anchor = torch, "cpu", "fake/llm", False
    m.model = Causal()
    m.head = nn.Linear(hidden, 8)
    m.tok = FakeLLMTok()
    m.pad, m.bos, m.suf, m._pre, m.load_s = 0, [1], m.tok(llmcls.SUFFIX)["input_ids"], {}, 0.0
    return m


@unittest.skipIf(torch is None, "torch not installed")
class LLMClsTest(unittest.TestCase):
    def test_last_token_pooling_ignores_right_padding(self):
        m = fake_llm_instance()
        seqs = [[1, 5, 6, 7, 8, 9], [1, 5, 6]]
        with torch.no_grad():
            both = m.logits(seqs)
            alone = m.logits([seqs[1]])
        np.testing.assert_allclose(both[1].numpy(), alone[0].numpy(), atol=1e-6)

    def test_fit_and_predict(self):
        m = fake_llm_instance()
        fr = frame(64)
        seqs = m.encode(fr)
        self.assertTrue(all(len(s) <= llmcls.MAX_LEN and s[-len(m.suf):] == m.suf for s in seqs))
        st = m.fit(seqs, fr["emotion"].map(data.EMOTIONS.index).to_numpy(), 8, 2, time.time() + 600, 42)
        self.assertTrue(st["enc_grad_ok"])
        self.assertGreater(st["steps"], 0)
        lp = m.predict(pd.concat([fr.head(4), fr.head(4)]), bs=3)
        np.testing.assert_array_equal(lp[:4], lp[4:])
        self.assertTrue(np.isfinite(lp).all())

    def test_fit_stops_at_the_job_cap(self):
        m = fake_llm_instance()
        fr = frame(64)
        st = m.fit(m.encode(fr), fr["emotion"].map(data.EMOTIONS.index).to_numpy(), 8, 1, time.time() - 1, 42)
        self.assertEqual(st["steps"], 0)
        self.assertIn("job cap", st["stopped"])


@unittest.skipIf(torch is None, "torch not installed")
class LLMJobTest(SessionJobsTest):
    """c5.llm_job (probe -> plan -> subsample -> fit -> predict -> files) and K3 with a fake LLM."""

    def test_llm_cv_dev_and_k3(self):
        ctx = self.ctx
        ctx.size = "full"   # the real planning path (rows from the measured speed), with a fake model

        class FakeLLM:
            def __init__(self, hf, n_lang, anchor=False):
                self.m = fake_llm_instance()
                self.load_s = 1.0
                self.bos = self.m.bos

            def encode(self, fr):
                return self.m.encode(fr)

            def probe(self, seqs, total_gb):
                return {"bs": 4, "accum": 4, "tok_s": 5000.0, "peak_gb": 1.0, "tried": [], "total_gb": total_gb,
                        "load_s": 1.0}

            def fit(self, seqs, y, bs, accum, stop_at, seed, log=None, max_steps=None, **kw):
                st = self.m.fit(seqs, y, bs, accum, stop_at, seed, log)
                return dict(st, epoch_loss=[1.0])

            def predict(self, frame, bs=16, **kw):
                return self.m.predict(frame, bs=bs)

        e5 = ctx.out / "cv" / "fe_e5l_perlang_text"
        fl = np.load(c5.floor_path(ctx.out, 42, 0))
        ft._atomic_npz(e5 / "s42_f0.npz", idx=fl["idx"], lang_idx=fl["lang_idx"], log_prior=fl["log_prior"],
                       logp=fl["logp"], logp_wrong=fl["logp"])
        props = type("P", (), {"total_memory": 15 * 2 ** 30})()
        with mock.patch.object(llmcls, "LLMCls", FakeLLM), mock.patch("torch.cuda.get_device_properties", lambda i: props), \
                mock.patch.object(c5, "pred_ok", lambda lp, size: (True, "ok")):
            c5.llm_job(ctx, c5.J("cv", "llm_tinyaya_plain_l256", 42, 0))
            c5.llm_job(ctx, c5.J("dev", "llm_tinyaya_plain_l256", 42))
        meta = json.loads((ctx.out / "cv" / "llm_tinyaya_plain_l256" / "s42_f0.json").read_text())
        self.assertGreater(meta["rows_planned"], 0)
        self.assertLessEqual(meta["rows_planned"], meta["n_fit"])
        k3 = json.loads((ctx.out / "k3_llm_tinyaya_plain_l256.json").read_text())
        self.assertIn("gain", k3)
        self.assertTrue(k3["stop"])        # a near-random fake LLM must be stopped by K3
        self.assertIsNone(c5.resolve(ctx, c5.J("cv", "llm_tinyaya_plain_l256", 42, 1))[0])
        dm = json.loads((ctx.out / "dev" / "llm_tinyaya_plain_l256" / "s42.json").read_text())
        self.assertEqual(dm["dev_check"]["text_agreement"], 1.0)
