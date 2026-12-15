"""C6 (c6-r1 + ff-r2; PROTOCOL 2026-12-16): the c6-r1 session map (exactly the missing af_plain_tapt_l96 cells, measured
costs, <= 8.5 h), the H6 merge / decision on synthetic files in the real layouts, the FF_A6 config writer and guard,
and the ff6 final-fit pieces (A6 mixture, joint fallback rule, CPU-vs-GPU check, the GPU fit job end to end with a
fake encoder and a local hub). CPU, seconds, no download."""
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from artemotion import c4, c5, c6, data, ff, ff6, ft

ROOT = Path(__file__).resolve().parents[1]
LANGS = ["English", "Yoruba", "Korean"]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


# ================================================================ c6-r1 session map
class C6MapTest(unittest.TestCase):
    def jobs(self):
        return [j for k in c5.C6 for lane in c5.SESSIONS[k]["lanes"] for j in lane]

    def test_exactly_the_missing_cells_once(self):
        got = sorted(c5.job_id(j) for j in self.jobs() if j["kind"] in ("cv", "dev"))
        want = sorted([f"cv:af_plain_tapt_l96:s{s}_f{f}" for s in (7, 99) for f in range(5)]
                      + [f"dev:af_plain_tapt_l96:s{s}" for s in (123, 2024, 7, 99)])
        self.assertEqual(got, want)
        r1 = {c5.job_id(j) for k in range(6, 11) for lane in c5.SESSIONS[k]["lanes"] for j in lane}
        self.assertFalse(set(got) & r1)                       # nothing of c5-r1 is rerun
        self.assertIn("dev:af_plain_tapt_l96:s42", r1)          # the seed-42 dev fit exists already

    def test_sessions_rules(self):
        self.assertEqual(c5.C6, (31, 32))
        for k in c5.C6:
            s = c5.SESSIONS[k]
            self.assertEqual((s["release"], s["kind"]), ("c6-r1", "tapt"))
            self.assertEqual(s["lanes"][0][0]["kind"], "tapt")               # TAPT first on lane 0
            self.assertEqual(s["lanes"][0][0]["arm"], "af_plain_tapt_l96")
            self.assertLessEqual(c5.planned_wall(k), c5.MAX_PLANNED_WALL_H, k)
            self.assertEqual(c5.session_arms(k), ["af_plain_tapt_l96"])
            for j in (j for lane in s["lanes"] for j in lane):
                self.assertIn(c5.kind_of(j), c5.PRIOR_SECS)
            sm = c5.smoke_lanes(k)
            self.assertEqual(sm[0][0]["kind"], "tapt")
            self.assertEqual({c5.job_id(j) for lane in sm for j in lane if j["kind"] != "tapt"},
                             {"cv:af_plain_tapt_l96:s42_f0", "dev:af_plain_tapt_l96:s42"})
        self.assertEqual(round(sum(2 * c5.planned_wall(k) for k in c5.C6), 1), 31.4)

    def test_cost_table_covers_the_measured_af_times(self):
        # c5-r1 s6-s10 job_times.jsonl maxima (h): TAPT 1.42, cv af_plain 1.53, dev af_plain 1.90
        self.assertGreaterEqual(c5.COST_H_C6[("tapt", "tapt")], 1.42)
        self.assertGreaterEqual(c5.COST_H_C6[("cv", "large96")], 1.53)
        self.assertGreaterEqual(c5.COST_H_C6[("dev", "large96")], 1.90)
        self.assertEqual(c5.COST_H_V1[("cv", "large96")], 1.8)   # r1/r2 maps untouched

    def test_kind_and_af_arm_unchanged(self):
        a = c5.ARMS["af_plain_tapt_l96"]
        self.assertEqual((a["hf"], a["max_len"], a["lare"], a["tapt"], a["ckpt"]),
                         ("Davlan/afro-xlmr-large-76L", 96, False, True, True))
        self.assertIn("1-32", (ROOT / "run_kaggle.sh").read_text())


# ================================================================ H6 merge on synthetic files
def _write_family(roots, tr, inp, rng, strength, fam):
    """OOF + dev files of every C6 component in the session layouts (c4 roots for floor/e5/ft, c5 roots for af)."""
    n, ndev = len(tr), len(inp)
    y = tr["emotion"].map(data.EMOTIONS.index).to_numpy()
    ydev = inp["emotion"].map(lambda e: data.EMOTIONS.index(e) if e else 0).to_numpy()
    for comp, rel in c4.comp_dirs(fam).items():
        if comp not in strength:
            continue
        for s in c4.SEEDS5:
            root = roots[0] if comp != "af" else roots[1]
            folds = (np.arange(n) + s) % 5
            for f in range(5):
                m = folds == f
                z = rng.normal(size=(m.sum(), 8))
                z[np.arange(m.sum()), y[m]] += strength[comp]
                lp = z - np.log(np.exp(z).sum(1, keepdims=True))
                ft._atomic_npz(root / rel / f"s{s}_f{f}.npz", idx=np.where(m)[0], lang_idx=np.zeros(m.sum(), int),
                               log_prior=np.zeros((3, 8)), logp=lp, logp_wrong=lp)
            zd = rng.normal(size=(ndev, 8))
            zd[np.arange(ndev), ydev] += strength[comp]
            zd[1::2] = zd[0::2]
            ft._atomic_npz(root / "dev" / c4.dev_name(comp, fam) / (f"s{s}.npz" if comp != "floor" else "s0.npz"),
                           ids=inp["id"].to_numpy().astype(str), logp=zd, log_prior=np.zeros((3, 8)))


class H6MergeTest(unittest.TestCase):
    def setUp(self):
        self.old = list(c4._LANGS)
        c4._LANGS[:] = LANGS

    def tearDown(self):
        c4._LANGS[:] = self.old

    def data(self, seed=7):
        n, rng = 600, np.random.default_rng(seed)
        tr = pd.DataFrame({"language": rng.choice(LANGS, n), "emotion": rng.choice(data.EMOTIONS, n),
                           "painting": (np.arange(n) // 5).astype(str)})
        ndev = 160
        inp = pd.DataFrame({"id": [f"d{i}" for i in range(ndev)], "language": rng.choice(LANGS, ndev // 2).repeat(2),
                            "caption": np.arange(ndev // 2).astype(str).repeat(2), "real": np.tile([True, False], ndev // 2)})
        inp["emotion"] = np.where(inp["real"], rng.choice(data.EMOTIONS, ndev), None)
        return tr, inp, rng

    def run_text(self, strength, drop_af_dev=None):
        tr, inp, rng = self.data()
        with tempfile.TemporaryDirectory() as t:
            roots = [Path(t) / "c4", Path(t) / "c6"]
            _write_family(roots, tr, inp, rng, strength, "text")
            if drop_af_dev:
                (roots[1] / "dev" / c6.AF / f"s{drop_af_dev}.npz").unlink()
            preds = {}
            rep = c4.eval_family(roots, "text", tr, inp, 50, blends=c6.CONF, preds_out=preds)
            pair = c4.paired_compare(rep["blends"], preds, 50, a="a6", b=c4.PRIMARY)
        return rep, pair, c6.h6_family("text", rep, pair)

    def test_registered_component_layout(self):
        self.assertEqual(c4.comp_dirs("text")["af"], "cv/af_plain_tapt_l96")
        self.assertEqual(c4.comp_dirs("mm")["af"], "cv/af_plain_tapt_l96")    # text model in both families
        self.assertEqual(c4.dev_name("af", "mm"), "af_plain_tapt_l96")
        self.assertEqual(c4.dev_name("floor", "mm"), "floor_mm")
        self.assertEqual(c6.CONF["a6"], ("floor", "e5", "af"))
        self.assertEqual(c6.CONF[c4.PRIMARY], ("floor", "e5", "ft"))

    def test_strong_af_passes_every_rule(self):
        rep, pair, h = self.run_text({"floor": 1.0, "e5": 0.8, "ft": 0.6, "af": 2.5})
        self.assertEqual(rep["blends"]["a6"]["seeds"], list(c4.SEEDS5))
        self.assertEqual(rep["blends"]["a6"]["dev_seeds"], 5)
        self.assertEqual(pair["seeds"], list(c4.SEEDS5))
        self.assertIn("bootstrap", pair)
        self.assertEqual(h["verdict"], c6.PASS, h)
        self.assertEqual(set(h["rules"]), {"r1_beats_floor", "r2_every_seed_ci_vs_floor_gt_0", "r3a_dev_gain_vs_floor_gt_0",
                                           "r3b_dev_gain_vs_b3_gt_0", "r4_text_agreement", "r5_paired_vs_b3"})

    def test_weak_af_keeps_b3(self):
        _, pair, h = self.run_text({"floor": 1.0, "e5": 0.8, "ft": 0.9, "af": 0.0})
        self.assertEqual(h["verdict"], c6.STAYS)
        self.assertFalse(h["rules"]["r5_paired_vs_b3"])

    def test_missing_dev_seed_is_incomplete(self):
        _, _, h = self.run_text({"floor": 1.0, "e5": 0.8, "ft": 0.6, "af": 2.5}, drop_af_dev=99)
        self.assertEqual(h["verdict"], c6.INCOMPLETE)
        self.assertTrue(any("dev seeds 4" in m for m in h["missing"]))

    def test_joint_verdict(self):
        P, S, I = c6.PASS, c6.STAYS, c6.INCOMPLETE
        j = lambda a, b: c6.h6_joint({"text": {"verdict": a}, "mm": {"verdict": b}})
        self.assertEqual(j(P, P), P)
        self.assertEqual(j(P, S), S)
        self.assertEqual(j(S, P), S)
        self.assertEqual(j(P, I), I)

    def test_single_rule_failures(self):
        base = {"seeds": list(c4.SEEDS5), "dev_seeds": 5, "incomplete": [], "vs_floor": {"beats_floor": True},
                "bootstrap_all_seeds_ci_excludes_0": True, "dev_gain_vs_floor": 0.01, "dev_f1": {"mean": 0.62},
                "nested_f1": {"mean": 0.61}, "floor_f1": {"mean": 0.55}, "dev_floor_f1": 0.56,
                "cv_decoy_pass_all_seeds": True, "dev_decoy_pass_all_seeds": True,
                "cv_text_agreement_min": 1.0, "dev_text_agreement_min": 1.0}
        b3 = dict(base, dev_f1={"mean": 0.60}, nested_f1={"mean": 0.594})
        ok = c6.h6_family("mm", {"blends": {"a6": base, c4.PRIMARY: b3}}, {"pass": True, "mean": .016})
        self.assertEqual(ok["verdict"], c6.PASS)
        for key, val in (("dev_f1", {"mean": 0.59}), ("dev_decoy_pass_all_seeds", False), ("dev_gain_vs_floor", -0.01),
                         ("bootstrap_all_seeds_ci_excludes_0", False), ("vs_floor", {"beats_floor": False})):
            r = c6.h6_family("mm", {"blends": {"a6": dict(base, **{key: val}), c4.PRIMARY: b3}}, {"pass": True})
            self.assertEqual(r["verdict"], c6.STAYS, key)
        r = c6.h6_family("mm", {"blends": {"a6": base, c4.PRIMARY: b3}}, {"pass": False})
        self.assertEqual(r["verdict"], c6.STAYS)
        r = c6.h6_family("mm", {"blends": {"a6": dict(base, seeds=[42, 123, 2024]), c4.PRIMARY: b3}}, {"pass": True})
        self.assertEqual(r["verdict"], c6.INCOMPLETE)

    def test_exploratory_rows_never_bootstrapped(self):
        self.assertEqual(c6.EXPL["text"]["x_a6_tinyaya"], ("floor", "e5", "af", "tinyaya"))
        self.assertEqual(c4.comp_dirs("text")["tinyaya"], "cv/llm_tinyaya_plain_l256")
        src = (ROOT / "src" / "artemotion" / "c6.py").read_text()
        self.assertIn("c4.eval_family(search, fam, tr, inp, 0, blends=EXPL[fam])", src)


# ================================================================ FF_A6 config writer and guard
def _rep_with_weights(verdict=c6.PASS):
    ps = {str(s): {"w_all_rows": [0.4, 0.2, 0.4]} for s in c4.SEEDS5}
    return {"text": {"blends": {"a6": {"per_seed": ps}}}, "mm": {"blends": {"a6": {"per_seed": ps}}},
            "H6": {"verdict": verdict, "families": {"text": {"verdict": verdict}, "mm": {"verdict": verdict}}}}


class FFConfigTest(unittest.TestCase):
    def test_committed_config_is_locked(self):
        c = json.loads(c6.FF_CFG.read_text())
        self.assertIsNone(c["h6_verdict"])
        self.assertIsNone(c["st1"]["weights"]["a6"])
        self.assertTrue(ff6.guard(c))
        self.assertEqual(c["hf_repo"], ff.cfg()["hf_repo"])
        self.assertEqual(c["seeds"], ff.cfg()["seeds"])
        self.assertEqual(c["tau"], ff.cfg()["tau"])
        self.assertEqual(c["af"]["arm"], c5.C6_ARM)
        self.assertEqual(sorted(s for v in c["fit_sessions"].values() for s in v), sorted(c["seeds"]))

    def test_writer_and_guard(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "FF_A6.json"
            shutil.copyfile(c6.FF_CFG, p)
            c = c6.write_ff_config(_rep_with_weights(), p)
            self.assertEqual(c["h6_verdict"], c6.PASS)
            self.assertEqual(ff6.guard(c), [])
            c = c6.write_ff_config(_rep_with_weights(c6.STAYS), p)
            self.assertTrue(ff6.guard(c))
            rep = _rep_with_weights()
            del rep["mm"]["blends"]["a6"]["per_seed"]["99"]
            c = c6.write_ff_config(rep, p)
            self.assertEqual(c["h6_verdict"], c6.INCOMPLETE)
            self.assertIsNone(c["st1"]["weights"]["a6"])
            rep = _rep_with_weights()
            rep["floor_equality"] = {"checked": 1, "bad": ["floor/text s42_f0"]}
            c = c6.write_ff_config(rep, p)   # merge exit 3: a PASS verdict must not unlock ff-r2
            self.assertEqual(c["h6_verdict"], c6.FLOORS_DIFFER)
            self.assertIsNone(c["st1"]["weights"]["a6"])
            self.assertTrue(ff6.guard(c))

    def test_every_ff6_session_refuses_while_locked(self):
        with tempfile.TemporaryDirectory() as t:
            for stage, k in (("ff6_fit", 11), ("ff6_fit", 12), ("ff6_dry", 13), ("ff6_test", 14)):
                a = type("A", (), {"session": k, "size": "smoke", "stage": stage, "out": t})()
                self.assertEqual(ff6.cmd_session(a), 11, stage)
            self.assertIn("GUARD FAIL", (Path(t) / "ft_progress.log").read_text())


# ================================================================ ff6 pure pieces
class FF6PlanTest(unittest.TestCase):
    def test_fit_lanes_and_walls(self):
        for k in (11, 12):
            lanes = ff6.fit_lanes(k, "full")
            self.assertEqual(lanes[0][0]["kind"], "tapt")
            self.assertFalse(any(j["kind"] == "tapt" for j in lanes[1]))
            self.assertLessEqual(ff6.planned_wall(k), 8.5)
        seeds = [j["seed"] for k in (11, 12) for lane in ff6.fit_lanes(k, "full") for j in lane if j["kind"] == "fit"]
        self.assertEqual(sorted(seeds), sorted(c4.SEEDS5))
        self.assertEqual(ff6.fit_lanes(11, "smoke"), [[{"kind": "tapt"}], [{"kind": "fit", "seed": 42}]])
        self.assertAlmostEqual(ff6.planned_wall(11), 6.2, places=2)
        self.assertAlmostEqual(ff6.planned_wall(12), 4.05, places=2)

    def test_a6_mixture_equals_c4_mix_and_seed_mean(self):
        rng = np.random.default_rng(0)
        fl, e5, af = rng.normal(size=(9, 8)), {s: rng.normal(size=(9, 8)) for s in (42, 7)}, {s: rng.normal(size=(9, 8)) for s in (42, 7)}
        W = {"text": {"42": [0.5, 0.2, 0.3], "7": [0.3, 0.3, 0.4]}}
        z = ff6.a6_z("text", fl, e5, af, [42, 7], W)
        want = np.mean([c4.mix([fl, e5[s], af[s]], W["text"][str(s)]) for s in (42, 7)], 0)
        np.testing.assert_allclose(z, want)

    def test_joint_a6_rule(self):
        e5 = {"text": [42, 123, 2024, 7, 99], "mm": [42, 123, 2024, 7, 99]}
        self.assertEqual(ff6.a6_use(e5, [42, 123, 2024], 3)["mm"], [42, 123, 2024])
        self.assertIsNone(ff6.a6_use(e5, [42, 123], 3))
        self.assertIsNone(ff6.a6_use({"text": [42, 123, 2024], "mm": [42]}, [42, 123, 2024], 3))

    def test_cpu_vs_gpu(self):
        rng = np.random.default_rng(1)
        n = 12
        inp = pd.DataFrame({"id": [f"i{k}" for k in range(n)]})
        prior = np.zeros((n, 8))
        fl = rng.normal(size=(n, 8))
        e5 = {"text": {42: rng.normal(size=(n, 8))}, "mm": {42: rng.normal(size=(n, 8))}}
        af = {42: rng.normal(size=(n, 8))}
        comps = {f: {"floor": fl, "e5": e5[f]} for f in ff6.FAMS}
        W = {"st1": {"weights": {"a6": {f: {"42": [0.4, 0.3, 0.3]} for f in ff6.FAMS}}}}
        with tempfile.TemporaryDirectory() as t:
            perm = rng.permutation(n)   # GPU files may list the ids in another order
            def put(name, lp):
                p = Path(t) / f"{name}.npz"
                np.savez(p, ids=inp["id"].to_numpy().astype(str)[perm], logp=lp[perm])
                return p
            devlp = {("e5", f, 42): put(f"e5{f}", e5[f][42]) for f in ff6.FAMS}
            devlp[("ft", "text", 42)] = put("ft", rng.normal(size=(n, 8)))
            res = ff6.cpu_vs_gpu(inp, comps, af, devlp, {42: put("af", af[42])}, prior, 0.5, "a6",
                                 {f: [42] for f in ff6.FAMS}, W)
        for k in ("af_s42", "e5_text_s42", "e5_mm_s42", "blend_text", "blend_mm"):
            self.assertEqual(res[k]["label_agreement"], 1.0, k)
        self.assertEqual(ff6.cpu_vs_gpu(inp, comps, af, {}, {}, prior, 0.5, "b3", {}, W), {})


# ================================================================ ff6 GPU fit job end to end (fake encoder, local hub)
class FakeTok:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, truncation=True, max_length=96, add_special_tokens=True):
        return {"input_ids": [[1] + [3 + (ord(c) % 40) for c in str(t)][: max_length - 2] + [2] for t in texts]}

    def save_pretrained(self, d):
        Path(d, "tokenizer.json").write_text("{}")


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


@unittest.skipIf(torch is None, "torch not installed")
class FF6FitJobTest(unittest.TestCase):
    def test_fit_job_saves_reloads_uploads(self):
        from artemotion import enc5, lare
        rng = np.random.default_rng(0)
        n = 120
        fitdf = pd.DataFrame({"language": rng.choice(LANGS, n), "emotion": rng.choice(data.EMOTIONS, n),
                              "caption": [f"caption {i} " + "y" * int(rng.integers(1, 20)) for i in range(n)],
                              "painting": (np.arange(n) // 4).astype(str)})
        inp = pd.DataFrame({"id": [f"d{i}" for i in range(20)], "language": rng.choice(LANGS, 10).repeat(2),
                            "caption": [f"dev {i}" for i in range(10) for _ in (0, 1)], "real": np.tile([True, False], 10)})
        inp["emotion"] = np.where(inp["real"], rng.choice(data.EMOTIONS, 20), None)

        def skeleton():
            torch.manual_seed(123)
            return lare.make_net(fake_encoder(), len(LANGS), False)

        def fake_load_af(wpath, base_dir, n_lang):
            from safetensors.torch import load_file
            net = skeleton()
            ff.load_params(net, load_file(str(wpath)))
            return net.eval()

        def fake_save_base(src, dest):
            Path(dest).mkdir(parents=True, exist_ok=True)
            Path(dest, "tokenizer.json").write_text("{}")
            Path(dest, "config.json").write_text("{}")
            return Path(dest)

        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            (out / "tapt").mkdir(parents=True)
            (out / "tapt" / "result.json").write_text(json.dumps({"used": "tapt", "path": t, "drop": 0.6}))
            ctx = type("Ctx", (), {"out": out, "size": "smoke"})()
            hub = ff.LocalHub(Path(t) / "hub")
            env = {"FF_WEIGHTS_DIR": str(Path(t) / "w"), "FF_BASE_DIR": str(Path(t) / "b")}
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(c5, "hf_path_of", return_value=(t, "tapt")), \
                    mock.patch.object(enc5, "load_encoder", side_effect=lambda *a, **k: (FakeTok(), fake_encoder())), \
                    mock.patch.object(enc5, "load_tokenizer", return_value=FakeTok()), \
                    mock.patch.object(enc5, "memory_probe", return_value=0.0), \
                    mock.patch.object(ff6, "load_af", side_effect=fake_load_af), \
                    mock.patch.object(ff6, "save_af_base", side_effect=fake_save_base):
                meta = ff6.af_fit_job(ctx, 42, fitdf, inp, hub, LANGS, set())
            files = hub.files()
        self.assertEqual(meta["arm"], "af_plain_tapt_l96")
        self.assertEqual(meta["tapt"]["used"], "tapt")
        self.assertLessEqual(meta["reload_max_abs_dlogp"], 0.05)
        for p in ("ft/af_plain_tapt_l96/s42.safetensors", "ft/af_plain_tapt_l96/s42.json",
                  "dev/af_plain_tapt_l96/s42.npz", "base/af_tapt/config.json", "base/af_tapt/tokenizer.json"):
            self.assertIn(p, files)


# ================================================================ manifests and the harness stage
class ManifestTest(unittest.TestCase):
    def read(self, name):
        return (ROOT / "configs" / "c6_manifests" / name).read_text()

    def test_c6_r1_manifest(self):
        txt = self.read("c6_r1.yml")
        self.assertRegex(txt, r"(?m)^notebook: artemotion28-ci2\b")       # an existing slug: new versions only
        self.assertRegex(txt, r"(?m)^sessions: \[31, 32\]")
        self.assertRegex(txt, r"(?m)^accelerator: gpu\b")
        self.assertRegex(txt, r"(?m)^budget_hours: 11\.5\b")
        self.assertIn('run: "STAGE=c5_round bash run_kaggle.sh {session}"', txt)
        self.assertNotIn("secrets", re.sub(r"#.*", "", txt))                # every model is ungated

    def test_ff6_manifests(self):
        for name, slug, sess, acc in (("ff6_fit.yml", "artemotion28-ff-fit", "[11, 12]", "gpu"),
                                      ("ff6_dry.yml", "artemotion28-ff-st1dry", "[13]", "none"),
                                      ("ff6_test.yml", "artemotion28-ff-st1", "[14]", "none")):
            txt = self.read(name)
            self.assertRegex(txt, rf"(?m)^notebook: {slug}\b", name)
            self.assertRegex(txt, rf"(?m)^sessions: {re.escape(sess)}", name)
            self.assertRegex(txt, rf"(?m)^accelerator: {acc}\b", name)
            self.assertRegex(txt, r'(?m)^secrets: \["HF_TOKEN"\]', name)
            self.assertIn("STAGE=ff6_", txt)

    def test_run_kaggle_stage(self):
        sh = (ROOT / "run_kaggle.sh").read_text()
        self.assertIn("ff6_fit|ff6_dry|ff6_test)", sh)
        self.assertIn("python3 -m artemotion.ff6 guard", sh)
        self.assertIn("ff6_dry|ff6_test) NEED_GPU=0", sh)


if __name__ == "__main__":
    unittest.main()
