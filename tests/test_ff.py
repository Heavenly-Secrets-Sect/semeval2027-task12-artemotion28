"""ff-r1 (final fit): frozen config, ST1 decision and fallback, gold-free decoy checks, the CPU test path's maths
(numpy probe, encoder-once prediction), fp16 weights save / strict reload, the hub upload checks, the test-input
fallback, manifests. Seconds, CPU, no download (fake encoder / tokenizer / hub)."""
import json
import os
import subprocess
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from artemotion import c4, data, ff, ft

ROOT = Path(__file__).resolve().parents[1]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class ConfigTest(unittest.TestCase):
    def test_weights_are_simplex_points_for_every_seed(self):
        c = ff.cfg()
        self.assertEqual(c["seeds"], list(c4.SEEDS5))
        self.assertEqual(c["tau"], ft.TAU_FROZEN)
        for system, n in (("b3", 3), ("b2", 2)):
            for fam in ff.FAMS:
                w = c["st1"]["weights"][system][fam]
                self.assertEqual(sorted(w, key=int), sorted(map(str, c["seeds"]), key=int))
                for v in w.values():
                    self.assertEqual(len(v), n)
                    self.assertAlmostEqual(sum(v), 1.0)
                    self.assertTrue(all(abs(x * 10 - round(x * 10)) < 1e-9 for x in v))   # c4 grid step 0.1

    def test_weights_equal_the_c4_all_train_oof_weights(self):
        p = ROOT / "outputs" / "c4" / "report_c4_merged.json"
        if not p.exists():
            self.skipTest("c4 merged report not on this machine (outputs/ is git-ignored)")
        r = json.loads(p.read_text())
        c = ff.cfg()["st1"]["weights"]
        for fam in ff.FAMS:
            for system, bname in (("b3", "b3_primary"), ("b2", "b2_floor_e5")):
                got = {s: v["w_all_rows"] for s, v in r[fam]["blends"][bname]["per_seed"].items()}
                self.assertEqual(got, c[system][fam], f"{system} {fam}")
            self.assertEqual(r[fam]["decision"]["candidate"], "b3_primary")

    def test_floors_equal_c0(self):
        c, c0 = ff.cfg(), json.loads(ff.C0_PATH.read_text())
        self.assertEqual(c["st3"], c0["st3"])
        self.assertEqual({k: v for k, v in c["st2"].items() if k != "seed"}, c0["st2"])
        for fam, key in (("text", "st1_text"), ("mm", "st1_mm")):
            self.assertEqual(c["st1"]["floor"][fam]["C"], c0[key]["C"])
            self.assertEqual(c["st1"]["floor"][fam]["scale"], c0[key]["scale"])
            self.assertEqual(c0[key]["tau"], c["tau"])

    def test_arms_are_the_c4_components(self):
        c = ff.cfg()["st1"]["arms"]
        self.assertEqual({f: c[f]["ft"] for f in ff.FAMS}, c4.FT)
        self.assertEqual({f: c[f]["e5"] for f in ff.FAMS}, c4.E5)
        self.assertEqual(ft.ARMS["text_base"]["lr"], 3e-5)
        self.assertFalse(ft.ARMS["text_base"]["mm"])
        self.assertTrue(ft.ARMS["mm_base"]["mm"])
        self.assertTrue(ff.cfg()["hf_repo"].startswith("kietnt0603/semeval2027-"))


class DecisionTest(unittest.TestCase):
    def test_choose_system_joint_fallback(self):
        full = {f: {"e5": [42, 123, 2024, 7, 99], "ft": [42, 123, 2024, 7, 99]} for f in ff.FAMS}
        self.assertEqual(ff.choose_system(full, 3)[0], "b3")
        part = json.loads(json.dumps(full))
        part["mm"]["ft"] = [42, 7]                                  # mm fine-tunes mostly failed
        sysname, use = ff.choose_system(part, 3)
        self.assertEqual(sysname, "b2")                             # BOTH runs drop to floor+e5 (same family rule)
        self.assertEqual(use["text"], [7, 42, 99, 123, 2024])
        three = json.loads(json.dumps(full))
        three["mm"]["ft"] = [42, 123, 99]
        sysname, use = ff.choose_system(three, 3)
        self.assertEqual((sysname, use["mm"]), ("b3", [42, 99, 123]))
        self.assertEqual(ff.choose_system({f: {"e5": [], "ft": []} for f in ff.FAMS}, 3)[0], "floor")
        self.assertEqual(ff.choose_system({f: {"e5": [42], "ft": [42]} for f in ff.FAMS}, 1)[0], "b3")

    def test_final_z_is_the_seed_average_of_per_seed_mixtures(self):
        rng = np.random.default_rng(0)
        n = 50
        comps = {"floor": rng.normal(size=(n, 8)), "e5": {s: rng.normal(size=(n, 8)) for s in (42, 123)},
                 "ft": {s: rng.normal(size=(n, 8)) for s in (42, 123)}}
        w = {"b3": {"mm": {"42": [0.5, 0.2, 0.3], "123": [0.4, 0.3, 0.3]}},
             "b2": {"mm": {"42": [0.6, 0.4], "123": [0.5, 0.5]}}}
        z = ff.final_z("b3", "mm", comps, [42, 123], w)
        want = ((0.5 * comps["floor"] + 0.2 * comps["e5"][42] + 0.3 * comps["ft"][42])
                + (0.4 * comps["floor"] + 0.3 * comps["e5"][123] + 0.3 * comps["ft"][123])) / 2
        np.testing.assert_allclose(z, want)
        z2 = ff.final_z("b2", "mm", comps, [42], w)
        np.testing.assert_allclose(z2, 0.6 * comps["floor"] + 0.4 * comps["e5"][42])
        np.testing.assert_allclose(ff.final_z("floor", "mm", comps, [], w), comps["floor"])
        prior = np.log(np.full((n, 8), 1 / 8))
        np.testing.assert_array_equal(ff.decide(z, prior, 0.5), z.argmax(1))   # flat prior: plain argmax

    def test_single_seed_equals_c4_mix(self):
        rng = np.random.default_rng(1)
        lps = [rng.normal(size=(20, 8)) for _ in range(3)]
        w = {"b3": {"text": {"42": [0.5, 0.3, 0.2]}}}
        z = ff.final_z("b3", "text", {"floor": lps[0], "e5": {42: lps[1]}, "ft": {42: lps[2]}}, [42], w)
        np.testing.assert_allclose(z, c4.mix(lps, [0.5, 0.3, 0.2]))


def pairs_frame():
    return pd.DataFrame({
        "id": [f"i{i}" for i in range(8)],
        "language": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "caption": ["x", "x", "y", "y", "z", "z", "z", "w"],
        "image_name": ["p1", "p2", "p3", "p4", "p1", "p2", "p3", "p4"]})


class PairChecksTest(unittest.TestCase):
    def test_pairs_only_groups_of_two_with_two_images(self):
        f = pairs_frame()
        r = ff.pair_checks(f, ["awe", "awe", "fear", "fear", "awe", "awe", "awe", "awe"],
                           ["awe", "fear", "fear", "fear", "awe", "awe", "awe", "awe"])
        self.assertEqual(r["pairs"], 2)                 # (A, x), (A, y); (B, z) has 3 rows; (B, w) 1
        self.assertEqual(r["text_agreement"], 1.0)
        self.assertEqual(r["mm_differs_share"], 0.5)
        r2 = ff.pair_checks(f, ["awe", "fear"] + ["awe"] * 6, ["awe"] * 8)
        self.assertEqual(r2["text_agreement"], 0.5)
        self.assertEqual(r2["mm_differs_share"], 0.0)

    def test_smoke_rows_keep_pair_partners(self):
        f = pairs_frame().assign(caption=["long caption"] * 2 + ["s"] * 2 + ["mid one"] * 3 + ["t"])
        s = ff.smoke_rows(f, n=2)
        self.assertEqual(sorted(s["caption"].unique()), ["long caption", "mid one"])
        self.assertEqual(len(s), 5)


@unittest.skipIf(torch is None, "torch not installed")
class ProbeNumpyTest(unittest.TestCase):
    def test_equals_torch_lp_logp(self):
        from artemotion import frozen
        rng = np.random.default_rng(0)
        L, D, n = 4, 12, 300
        W, b = rng.normal(size=(L, D, 8)).astype("float32"), rng.normal(size=(L, 8)).astype("float32")
        X, li = rng.normal(size=(n, D)).astype("float32"), rng.integers(0, L, n)
        p = {"W": torch.tensor(W), "b": torch.tensor(b), "mode": "perlang"}
        want = frozen.lp_logp(p, torch.tensor(X), torch.tensor(li))
        np.testing.assert_allclose(ff.probe_logp_np(W, b, X, li), want, atol=1e-4)


class FakeEnc(torch.nn.Module if torch else object):
    def __init__(self, vocab=60, h=16):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=h)
        self.emb = torch.nn.Embedding(vocab, h)
        self.lin = torch.nn.Linear(h, h)
        self.register_buffer("position_ids", torch.arange(64))

    def forward(self, input_ids, attention_mask):
        return types.SimpleNamespace(last_hidden_state=torch.tanh(self.lin(self.emb(input_ids))))


class FakeTok:
    pad_token_id = 0

    def __call__(self, texts, truncation=True, max_length=64, add_special_tokens=True):
        return {"input_ids": [[1] + [2 + (ord(ch) % 50) for ch in t][:max_length - 1] for t in texts]}


def fake_runner(arm, frame, img_names):
    rng = np.random.default_rng(3)
    w = types.SimpleNamespace(rows1=frame, emb=lambda kind, extra=(): {n: rng.normal(size=512).astype("float32")
                                                                         for n in sorted(set(img_names))})
    run = ft.Runner(arm, w)
    run.tok = FakeTok()
    return run


def fake_net(mm, seed=0):
    torch.manual_seed(seed)
    return ft.make_net(FakeEnc(), 2, 512 if mm else 0).eval()


@unittest.skipIf(torch is None, "torch not installed")
class CpuPathTest(unittest.TestCase):
    def frame(self):
        f = pairs_frame()
        f["caption"] = ["a red sky", "a red sky", "calm sea at dusk", "calm sea at dusk", "storm", "storm", "storm", "x"]
        return f

    def test_predict_fast_equals_runner_predict(self):
        f = self.frame()
        for arm in ("text_base", "mm_base"):
            run = fake_runner(arm, f, f["image_name"])
            net = fake_net(run.cfg["mm"])
            a = run.predict(net, "cpu", f)
            b = ff.predict_fast(net, run, f, "cpu", batch=3)
            np.testing.assert_allclose(a, b, atol=1e-5, err_msg=arm)
            if not run.cfg["mm"]:   # text: a real row and its decoy get bit-identical scores
                np.testing.assert_array_equal(b[0], b[1])
            wrong = f["image_name"].to_numpy()[::-1]
            np.testing.assert_allclose(run.predict(net, "cpu", f, wrong), ff.predict_fast(net, run, f, "cpu", image_names=wrong),
                                       atol=1e-5)

    def test_fp16_save_and_strict_reload(self):
        import importlib.util
        if importlib.util.find_spec("safetensors") is None:
            self.skipTest("safetensors not installed")
        from safetensors.torch import load_file
        net = fake_net(True, seed=1)
        with tempfile.TemporaryDirectory() as d:
            p = ff.save_fp16(net, Path(d) / "ft" / "mm_base" / "s42.safetensors")
            sd = load_file(str(p))
            self.assertTrue(all(v.dtype == torch.float16 for k, v in sd.items() if v.is_floating_point()))
            fresh = fake_net(True, seed=2)
            ff.load_params(fresh, sd)
            for k, v in net.state_dict().items():
                if v.is_floating_point():
                    np.testing.assert_allclose(fresh.state_dict()[k].numpy(), v.half().float().numpy(), atol=0)
            # a version whose encoder does not persist position_ids still loads; a missing parameter does not
            no_buf = {k: v for k, v in sd.items() if not k.endswith("position_ids")}
            ff.load_params(fake_net(True, seed=3), no_buf)
            bad = {k: v for k, v in sd.items() if not k.startswith("head.")}
            with self.assertRaises(RuntimeError):
                ff.load_params(fake_net(True), bad)
            with self.assertRaises(RuntimeError):   # text network cannot take mm weights
                ff.load_params(fake_net(False), sd)


class HubTest(unittest.TestCase):
    def test_upload_verified_put_json_selftest(self):
        with tempfile.TemporaryDirectory() as d:
            hub = ff.LocalHub(Path(d) / "hub")
            hub.ensure_private()
            f = Path(d) / "x.bin"
            f.write_bytes(b"abc" * 100)
            self.assertEqual(ff.upload_verified(hub, f, "ft/text_base/s42.safetensors"), 300)
            ff.put_json(hub, {"a": 1}, "ft/text_base/s42.json", Path(d) / "tmp")
            self.assertEqual(hub.files(), {"ft/text_base/s42.safetensors", "ft/text_base/s42.json"})
            ff.hub_selftest(hub, Path(d) / "out", mb=1)
            self.assertNotIn("smoke", " ".join(hub.files()))

    def test_upload_fails_loudly_on_size_mismatch(self):
        class Bad(ff.LocalHub):
            def size(self, path):
                return 1
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.bin"
            f.write_bytes(b"abcdef")
            with self.assertRaises(RuntimeError):
                ff.upload_verified(Bad(Path(d) / "hub"), f, "a.bin", retries=2, wait_s=0)

    def test_fetch_checks_sha256_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(ff, "cfg", return_value=ff.cfg()):
            hub = ff.LocalHub(Path(d) / "hub")
            for kind, comp, main in (("probe", "e5", ff.probe_path), ("ft", "ft", ff.ft_path)):
                for fam in ff.FAMS:
                    arm = ff.arm_of(fam, comp)
                    f = Path(d) / f"{arm}.bin"
                    f.write_bytes(arm.encode() * 10)
                    ff.upload_verified(hub, f, main(arm, 42))
                    sha = ff.sha256(f) if not (kind == "ft" and fam == "mm") else "0" * 64   # corrupt mm weights
                    ff.put_json(hub, {"sha256": sha}, ff.meta_path(kind, arm, 42), Path(d) / "tmp")
            got, devlp, base_dir, problems = ff.fetch(hub, Path(d) / "art", ff.FAMS, (42, 123), Path(d) / "out")
            self.assertEqual(set(got), {("e5", "text", 42), ("ft", "text", 42), ("e5", "mm", 42)})
            self.assertTrue(any("sha256 mismatch" in p for p in problems))
            self.assertEqual(sum("missing" in p for p in problems), 4)         # seed 123: 2 families x 2 kinds


class TestInputTest(unittest.TestCase):
    def make_root(self, d, with_file=True, with_image=True):
        root = Path(d) / "task"
        (root / "phase_inputs" / "test").mkdir(parents=True)
        (root / "images" / "Style").mkdir(parents=True)
        if with_file:
            pd.DataFrame({"painting": ["p"], "language": ["Hausa"], "image": ["Style/p.jpg"]}).to_csv(
                root / "phase_inputs" / "test" / "st3_test.csv", index=False)
        if with_image:
            (root / "images" / "Style" / "p.jpg").write_bytes(b"jpg")
        return root

    def test_clone_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.make_root(d)
            with mock.patch.dict(os.environ, {"ARTEMOTION_DATA": str(root)}):
                r = ff.ensure_test_input("st3", Path(d) / "out")
            self.assertEqual((r["source"], r["rows"], r["images_missing"]), ("task repo clone", 1, 0))

    def test_missing_image_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.make_root(d, with_image=False)
            with mock.patch.dict(os.environ, {"ARTEMOTION_DATA": str(root)}), self.assertRaises(FileNotFoundError):
                ff.ensure_test_input("st3", Path(d) / "out")

    def test_hf_dataset_fallback_overlays_without_overwriting(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.make_root(d, with_file=False, with_image=False)
            src = self.make_root(Path(d) / "hfsrc")
            (root / "images" / "keep.jpg").write_bytes(b"mine")
            (src / "images" / "keep.jpg").write_bytes(b"theirs")

            def fake_snapshot(repo, repo_type, local_dir, token=None):
                import shutil
                shutil.copytree(src, local_dir, dirs_exist_ok=True)
                return local_dir
            env = {"ARTEMOTION_DATA": str(root), "FF_TEST_TMP": str(Path(d) / "dl"), "FF_TEST_HF_DATASET": "x/y"}
            with mock.patch.dict(os.environ, env), mock.patch("huggingface_hub.snapshot_download", fake_snapshot):
                r = ff.ensure_test_input("st3", Path(d) / "out")
            self.assertTrue(r["source"].startswith("HF dataset"))
            self.assertEqual((root / "images" / "keep.jpg").read_bytes(), b"mine")
            self.assertTrue((root / "images" / "Style" / "p.jpg").exists())

    def test_nothing_anywhere_is_exit_6(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.make_root(d, with_file=False)
            env = {"ARTEMOTION_DATA": str(root), "FF_TEST_TMP": str(Path(d) / "dl"), "FF_TEST_HF_DATASET": "x/y"}
            with mock.patch.dict(os.environ, env), \
                    mock.patch("huggingface_hub.snapshot_download", side_effect=RuntimeError("404")):
                a = types.SimpleNamespace(session="6", size="smoke", stage="ff_test", out=str(Path(d) / "out"))
                self.assertEqual(ff.cmd_session(a), 6)


class FitReportTest(unittest.TestCase):
    def test_smoke_report_lists_local_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for kind, comp in (("probe", "e5"), ("ft", "ft")):
                for fam in ff.FAMS:
                    p = out / ff.meta_path(kind, ff.arm_of(fam, comp), 42)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("{}")
            hub = ff.LocalHub(out / "hub")
            self.assertEqual(ff.fit_report(out, 1, "smoke", ff.FAMS, (42,), hub, 0, [0, 0]), 0)
            (out / ff.meta_path("ft", "mm_base", 42)).unlink()
            self.assertEqual(ff.fit_report(out, 1, "smoke", ff.FAMS, (42,), hub, 0, [0, 0]), 1)
            self.assertEqual(ff.fit_report(out, 1, "smoke", ("text",), (42,), hub, 0, [1]), 1)   # worker exit code


class ManifestTest(unittest.TestCase):
    def test_templates(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")
        files = sorted((ROOT / "configs" / "ff_manifests").glob("*.yml"))
        self.assertEqual(len(files), 6)
        slugs, sessions = set(), []
        for f in files:
            m = yaml.safe_load(f.read_text())
            stage = m["run"].split()[0].split("=")[1]
            self.assertIn(stage, ff.STAGE_SESSIONS)
            self.assertTrue(set(m["sessions"]) <= set(ff.STAGE_SESSIONS[stage]), f.name)
            self.assertEqual(m["accelerator"], "gpu" if stage == "ff_fit" else "none", f.name)
            self.assertRegex(m["notebook"], r"^[a-z0-9-]{5,50}$")
            self.assertLessEqual(m["budget_hours"], 11.5)
            if m["sessions"] != [4]:
                self.assertEqual(m.get("secrets"), ["HF_TOKEN"], f.name)
            slugs.add(m["notebook"])
            sessions += m["sessions"]
        self.assertEqual(len(slugs), 6)            # never two ff sessions as versions of one notebook
        self.assertEqual(sorted(sessions), [1, 4, 5, 6, 7, 8])

    def test_run_kaggle_routes_the_ff_stages(self):
        sh = (ROOT / "run_kaggle.sh").read_text()
        self.assertIn("ff_fit|ff_dry|ff_test)", sh)
        self.assertIn('case "$STAGE" in ff_dry|ff_test) NEED_GPU=0', sh)
        self.assertEqual(subprocess.run(["bash", "-n", str(ROOT / "run_kaggle.sh")]).returncode, 0)

    def test_session_numbers(self):
        a = types.SimpleNamespace(session="5", size="smoke", stage="ff_test", out=tempfile.mkdtemp())
        self.assertEqual(ff.cmd_session(a), 4)


class PackageScriptTest(unittest.TestCase):
    def test_check_st1_zip_against_an_input(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("ff_package", ROOT / "scripts" / "ff_package.py")
        pk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pk)
        f = pairs_frame().rename(columns={"image_name": "image"})
        text = ["awe", "awe", "fear", "fear", "sadness", "anger", "awe", "contentment"]
        mm = ["awe", "fear", "fear", "fear", "sadness", "anger", "awe", "contentment"]
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "s.zip"
            with zipfile.ZipFile(z, "w") as zz:
                zz.writestr("predictions_text.csv", pd.DataFrame({"id": f["id"], "label": text}).to_csv(index=False))
                zz.writestr("predictions_multimodal.csv", pd.DataFrame({"id": f["id"], "label": mm}).to_csv(index=False))
            with mock.patch.object(data, "phase_input", return_value=f), \
                    mock.patch("artemotion.submission.phase_input", return_value=f):
                blob, rep = pk.find(z, "st1", "test")
                res = pk.check(blob, "st1", "test")
            self.assertEqual(res["problems"], [])
            self.assertEqual(res["pairs"]["pairs"], 2)


@unittest.skipIf(torch is None, "torch not installed")
class FinalJobTest(unittest.TestCase):
    """ft_final_job end to end with a fake model: fit -> dev prediction -> fp16 save -> strict reload -> agreement ->
    upload of weights, dev log-probs and the sidecar json (last) -> local weights deleted."""

    def test_full_job_uploads_and_cleans_up(self):
        import importlib.util
        if importlib.util.find_spec("safetensors") is None:
            self.skipTest("safetensors not installed")
        from safetensors.torch import load_file
        rng = np.random.default_rng(0)
        n = 120
        inp = pd.DataFrame({"id": [f"d{i}" for i in range(n)], "language": rng.choice(["A", "B"], n),
                            "caption": [f"caption number {i} " + "x" * int(rng.integers(1, 30)) for i in range(n)],
                            "image_name": rng.choice(["p1", "p2", "p3"], n), "emotion": rng.choice(data.EMOTIONS, n)})
        inp["real"] = np.arange(n) % 2 == 0
        fitdf = inp.assign(painting="q")
        run = fake_runner("mm_base", inp, inp["image_name"])

        def fit(fit_df, seed, out, max_steps=None, stats=None, deadline=False):
            stats.update(epoch_loss=[1.2, 0.9], first_loss=2.0, steps=10)
            return fake_net(True, seed=seed), "cpu"
        run.fit = fit

        def load(path, arm, base_dir, n_lang):
            return ff.load_params(fake_net(True, seed=99), load_file(str(path))).eval()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"FF_WEIGHTS_DIR": str(Path(d) / "w")}), \
                mock.patch.object(ff, "load_ft", load), mock.patch.object(c4, "pred_ok", return_value=(True, "ok")):
            hub = ff.LocalHub(Path(d) / "hub")
            meta = ff.ft_final_job(run, fitdf, inp, 42, Path(d) / "out", "full", hub, Path(d) / "base", ["A", "B"])
            self.assertEqual(meta["reload_label_agreement"], 1.0)
            self.assertLess(meta["reload_max_abs_dlogp"], 0.05)
            self.assertEqual(meta["seed_used"], 42)
            self.assertEqual(hub.files(), {"ft/mm_base/s42.safetensors", "dev/mm_base/s42.npz", "ft/mm_base/s42.json"})
            up = json.loads((hub.root / "ft/mm_base/s42.json").read_text())
            self.assertEqual(up["sha256"], ff.sha256(hub.root / "ft/mm_base/s42.safetensors"))
            self.assertFalse((Path(d) / "w" / "full" / "ft/mm_base/s42.safetensors").exists())
            z = np.load(hub.root / "dev/mm_base/s42.npz")
            self.assertEqual(list(z["ids"]), list(inp["id"]))

    def test_training_sanity_retry_then_failed(self):
        run = types.SimpleNamespace(cfg=ft.ARMS["text_base"], calls=[])

        def fit(fit_df, seed, out, max_steps=None, stats=None, deadline=False):
            run.calls.append(seed)
            stats.update(epoch_loss=[1.9], first_loss=2.0)
            return object(), "cpu"
        run.fit = fit
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            ff.fit_checked(run, None, 42, Path(d), "full", "t")
        self.assertEqual(run.calls, [42, 1042])


class CpuVsGpuTest(unittest.TestCase):
    def test_agreement_report(self):
        rng = np.random.default_rng(0)
        n = 40
        inp = pd.DataFrame({"id": [f"d{i}" for i in range(n)]})
        lp = {k: rng.normal(size=(n, 8)) for k in ("floor", "e5", "ft")}
        comps = {f: {"floor": lp["floor"], "e5": {42: lp["e5"]}, "ft": {42: lp["ft"]}} for f in ff.FAMS}
        with tempfile.TemporaryDirectory() as d:
            devlp = {}
            order = np.arange(n)[::-1]          # the GPU file is in another row order: matched by id
            for comp in ("e5", "ft"):
                for fam in ff.FAMS:
                    p = Path(d) / f"{comp}_{fam}.npz"
                    np.savez(p, ids=inp["id"].to_numpy()[order].astype(str), logp=lp[comp][order] + 1e-4)
                    devlp[(comp, fam, 42)] = p
            prior = np.zeros((n, 8))
            r = ff.cpu_vs_gpu(inp, comps, devlp, prior, 0.5, "b3", {"text": [42], "mm": [42]}, ff.cfg())
        self.assertEqual(set(r), {"e5_text_s42", "ft_text_s42", "e5_mm_s42", "ft_mm_s42", "blend_text", "blend_mm"})
        self.assertTrue(all(v["label_agreement"] == 1.0 for v in r.values()))


if __name__ == "__main__":
    unittest.main()
