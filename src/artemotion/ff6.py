"""Final fit ff-r2 of A6 (PROTOCOL 2026-12-16 'C6'; cycles.md C6): released ONLY after H6 passed.

A6 (both ST1 runs) = per seed s: z_s = w_floor * floor + w_e5 * e5_s + w_af * af_s (weights: the A6 all-train-OOF weights
of the c6 merge, configs/FF_A6.json), z = mean over seeds, label = argmax(z - .5 log prior), prior = train+val shares.
floor and e5 are the ff-r1 components (floor refit on CPU, e5 probes from the private hub); af = AfroXLMR-large-76L
with in-session TAPT (c5 recipe, all train+val captions) + plain CE head (c5 arm af_plain_tapt_l96), refit on train+val.
Joint fallback: A6 over the seeds having both e5 and af if >= 3 in both families; else the ff-r1 chain (b3 -> b2 ->
floor, configs/FF_final.json).

Stages (run_kaggle.sh) and sessions:
  ff6_fit  (GPU) 11 = TAPT + af seeds 42/123/2024 | 12 = TAPT + af seeds 7/99. Lane 0: TAPT then fits; lane 1 waits
           for the TAPT result. fp16 weights, GPU dev log-probs and a sidecar json (LAST) go to the private hub; a seed
           whose sidecar is on the hub is skipped (rerun = resume); the TAPT base config / tokenizer go to base/af_tapt.
  ff6_dry  (CPU) 13 = A6 on the dev inputs through the CPU path (gates: CPU-vs-GPU agreement, decoy gate, text agreement)
  ff6_test (CPU) 14 = ST1 TEST with A6 (on or after 17 Jan 06:00 UTC; test input as ff-r1).
Every session first runs itself with --size smoke and refuses to run at all (exit 11) unless FF_A6.json carries the
verdict 'A6 replaces b3' and every weight. Full-run exit codes: 0 ok, 1 gate / missing output, 6 test input missing,
11 guard, 20 a fallback system was used (zip still written).

    python -m artemotion.ff6 guard
    python -m artemotion.ff6 env     --stage ff6_fit|ff6_dry|ff6_test --out DIR
    python -m artemotion.ff6 session --stage S --session K --size smoke|full --out DIR
    internal: worker --jobs-file F
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, c2, c5, data, ff, ft, harness, submission

CFG6 = Path(__file__).resolve().parents[2] / "configs" / "FF_A6.json"
PASS = "A6 replaces b3"
AF = c5.C6_ARM
FAMS = ff.FAMS
STAGE_SESSIONS = {"ff6_fit": (11, 12), "ff6_dry": (13,), "ff6_test": (14,)}
# GPU (s): TAPT measured 5022-5117 (c5-r1 s6-s10); af dev fit on train 6833 (c5-r1 s6) -> train+val (+5 %), two dev
# predictions, fp16 save / reload, a 1.1 GB upload. CPU: e5-large on 7,971 dev captions took 1,881 s in ff-r1-s5; an
# AfroXLMR-large pass at 96 tokens is assumed similar per model (guess, refined in-session by the JobClock).
PRIOR_SECS = {"ff6_tapt": 1.45 * 3600, "ff6_fit": 2.15 * 3600, "cpu_af": 2400.0}
PLAN_H = {"setup": 0.1, "smoke": 0.35, "tapt": 1.45, "fit": 2.15}


def cfg6():
    return json.loads(Path(os.environ.get("FF6_CFG") or CFG6).read_text())


def guard(c=None):
    """Problems that forbid any ff6 session (PROTOCOL C6: ff-r2 runs only after H6 passed)."""
    c = c or cfg6()
    probs = []
    if c.get("h6_verdict") != PASS:
        probs.append(f"h6_verdict is {c.get('h6_verdict')!r}, not {PASS!r} (run `c6 merge --write-ff-config` after H6)")
    w = (c.get("st1", {}).get("weights") or {}).get("a6")
    for fam in FAMS:
        for s in c["seeds"]:
            v = ((w or {}).get(fam) or {}).get(str(s))
            if not v or len(v) != 3 or abs(sum(v) - 1) > 1e-6:
                probs.append(f"A6 weights missing or invalid: {fam} seed {s} -> {v}")
    return probs


def fit_lanes(k, size):
    """[[jobs of GPU 0], [jobs of GPU 1]]: lane 0 = TAPT then fits, lane 1 = fits (they wait for the TAPT result)."""
    if size == "smoke":
        return [[{"kind": "tapt"}], [{"kind": "fit", "seed": 42}]]
    seeds = cfg6()["fit_sessions"][str(k)]
    return [[{"kind": "tapt"}] + [{"kind": "fit", "seed": s} for s in seeds[0::2]],
            [{"kind": "fit", "seed": s} for s in seeds[1::2]]]


def planned_wall(k):
    lanes = fit_lanes(k, "full")
    walls = [sum(PLAN_H[j["kind"]] for j in lane) + (PLAN_H["tapt"] if i else 0.0) for i, lane in enumerate(lanes)]
    return PLAN_H["setup"] + PLAN_H["smoke"] + max(walls)


# ---------------------------------------------------------------- the AF network: skeleton from a config, fp16 weights
def af_spec():
    return c5.ARMS[AF]


def load_af(wpath, base_dir, n_lang):
    """Untrained skeleton from the saved base config (no weight download) + the fp16 state dict, strict (ff.load_params)."""
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel
    from . import lare
    enc = AutoModel.from_config(AutoConfig.from_pretrained(str(base_dir)))
    net = lare.make_net(enc, n_lang, False)
    ff.load_params(net, load_file(str(wpath)))
    return net.eval()


def save_af_base(src, dest):
    """Tokenizer + config of the backbone the fine-tune started from (the TAPT dir, or the base id after a K2 fallback)."""
    from transformers import AutoConfig
    from . import enc5
    dest = Path(dest)
    if not (dest / "config.json").exists():
        dest.mkdir(parents=True, exist_ok=True)
        enc5.load_tokenizer(str(src)).save_pretrained(str(dest))
        AutoConfig.from_pretrained(str(src)).save_pretrained(str(dest))
    return dest


def af_runner(langs, base_dir, tok=None):
    from . import enc5
    run = enc5.EncRunner(AF, af_spec(), langs, str(base_dir))
    run.tok = tok or enc5.load_tokenizer(str(base_dir))
    return run


# ---------------------------------------------------------------- ff6_fit (GPU)
def fit_checked(run, fitdf, seed, out, size, tag):
    """C5 K4 training sanity (c5.train_ok): one retry at seed + 1000, else FAILED_TRAINING; drops its reference to a
    failed model before the retry (c5-r1 s1 OOM lesson)."""
    why = ""
    for off in (0, 1000):
        st = {}
        net, dev = run.fit(fitdf, seed + off, out, max_steps=c5.SIZES[size]["max_steps"], stats=st)
        ok, why = c5.train_ok(st, size)
        if ok:
            return net, dev, dict(st, seed_used=seed + off, sanity=why)
        ff.log(out, f"[{tag}] training sanity failed (seed {seed + off}): {why}" + ("; retrying" if off == 0 else ""))
        net = None
        ff.free_gpu()
    raise RuntimeError(f"FAILED_TRAINING: {why}")


def af_fit_job(ctx, seed, fitdf, inp, hub, langs, probed):
    """TAPT backbone (waits for it) -> fit on train+val -> dev predict -> fp16 save -> strict reload into a skeleton
    built from the saved base config -> predict again (agreement) -> upload weights, dev log-probs, base files (once),
    sidecar json LAST. Returns the sidecar."""
    from . import enc5
    out, size = ctx.out, ctx.size
    t0 = time.time()
    path, used = c5.hf_path_of(ctx, AF)
    base_dir = save_af_base(path, Path(os.environ.get("FF_BASE_DIR") or "/kaggle/temp/ff_base") / size / "af_tapt")
    run = enc5.EncRunner(AF, af_spec(), langs, path)
    if path not in probed:   # train mode, bs 32 x 96 tokens on worst-case captions: fails at once on OOM
        enc5.memory_probe(run, fitdf, out)
        probed.add(path)
    net, dev, st = fit_checked(run, fitdf.reset_index(drop=True), seed, out, size, f"ff6 {AF} s{seed}")
    net.zero_grad(set_to_none=True)
    lp, _ = run.predict(net, dev, inp)
    wpath = ff.save_fp16(net, ff.weights_dir() / size / ff.ft_path(AF, seed))
    del net
    ff.free_gpu()
    ok, why = c5.pred_ok(lp, size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    net2 = load_af(wpath, base_dir, len(langs)).to(dev)
    lp2, _ = af_runner(langs, base_dir).predict(net2, dev, inp)
    del net2
    ff.free_gpu()
    prior = ft.log_prior_matrix(fitdf, langs)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    tau = cfg6()["tau"]
    agree = float((ff.decide(lp, prior[li], tau) == ff.decide(lp2, prior[li], tau)).mean())
    maxdiff = float(np.abs(lp - lp2).max())
    if (size == "full" and agree < 0.995) or (size == "smoke" and maxdiff > 0.05):
        raise RuntimeError(f"RELOAD MISMATCH: fp16 reload label agreement {agree:.4f}, max |dlogp| {maxdiff:.4f}")
    real = inp["real"].to_numpy()
    lab = ff.decide(lp, prior[li], tau)
    dfile = Path(out) / "dev" / AF / f"s{seed}.npz"
    ft._atomic_npz(dfile, ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=prior)
    tres = json.loads((Path(out) / "tapt" / "result.json").read_text())
    meta = dict(kind="ft", arm=AF, seed=seed, sha=ff.git_sha(), size=size, n_fit=len(fitdf), langs=langs,
                backbone=af_spec()["hf"], tapt_used=used, tapt=tres, max_len=af_spec()["max_len"],
                reload_label_agreement=agree, reload_max_abs_dlogp=maxdiff, pred_check=why, sha256=ff.sha256(wpath),
                bytes=wpath.stat().st_size, dev_f1_in_sample=blend.f1_of(inp[real], lab[real]),
                **{k: v for k, v in st.items() if k not in ("secs", "n_fit")}, train_secs=st.get("secs"))
    if hub is not None:
        bdir = cfg6()["af"]["base_dir"]
        if f"{bdir}/config.json" not in hub.files():
            for p in sorted((p for p in base_dir.iterdir() if p.is_file()), key=lambda p: (p.name == "config.json", p.name)):
                ff.upload_verified(hub, p, f"{bdir}/{p.name}")   # config.json last: its presence = base complete
        ff.upload_verified(hub, wpath, ff.ft_path(AF, seed))
        ff.upload_verified(hub, dfile, ff.devlp_path(AF, seed))
        ff.put_json(hub, dict(meta, secs=time.time() - t0), ff.meta_path("ft", AF, seed), Path(out) / "hub_tmp")
        wpath.unlink()
    meta["secs"] = time.time() - t0
    d = Path(out) / "ft" / AF
    d.mkdir(parents=True, exist_ok=True)
    (d / f"s{seed}.json").write_text(json.dumps(meta, indent=1, default=ff._json))
    ff.log(out, f"[ff6] {AF} s{seed} (seed used {st.get('seed_used')}, TAPT {used}): epoch loss {st.get('epoch_loss')}, "
                f"reload agreement {agree:.4f} max|dlogp| {maxdiff:.4f}, dev F1 in-sample {meta['dev_f1_in_sample']:.4f}, "
                f"{meta['secs']:.0f}s" + (", uploaded" if hub is not None else ""))
    return meta


def cmd_worker(a):
    from . import experiments as ex
    out, size = Path(a.out), a.size
    jobs = json.loads(Path(a.jobs_file).read_text())
    hub = ff.make_hub() if size == "full" else None
    ctx = c5.Ctx(out, size)
    langs = ctx.langs
    fitdf = ff.fit_frame(ctx.w, size)
    inp = ex.dev_st1_inputs(ctx.w, "dev")
    if size == "smoke":
        inp = ff.smoke_rows(inp)
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    lg = out / "ft_progress.log"
    failed, probed = 0, set()
    for i, job in enumerate(jobs):
        kind = f"ff6_{job['kind']}"
        tag = "tapt" if job["kind"] == "tapt" else f"{AF} s{job['seed']}"
        if job["kind"] == "fit" and hub is not None and ff.meta_path("ft", AF, job["seed"]) in hub.files():
            harness.heartbeat(f"[ff6 worker] {tag} already on the hub: skipped", lg)
            continue
        if size == "full" and not ck.can_start(kind):
            harness.heartbeat(f"[ff6 worker] HARD_STOP gate: {kind} estimate {ck.estimate(kind):.0f}s does not fit", lg)
            failed += 1
            break
        harness.heartbeat(f"[ff6 worker] start {tag}", lg, i, len(jobs))
        t = time.time()
        c5.WAITED[0] = 0.0
        try:
            if job["kind"] == "tapt":
                c5.tapt_job(ctx, {"kind": "tapt", "arm": AF, "seed": 42, "fold": None})
            else:
                af_fit_job(ctx, int(job["seed"]), fitdf, inp, hub, langs, probed)
            ck.record(kind, c5.job_secs(t), True, tag)
        except Exception as e:  # noqa: BLE001
            failed += 1
            ck.record(kind, c5.job_secs(t), False, f"{tag} {type(e).__name__}")
            import traceback
            msg = f"{type(e).__name__}: {e}\nsecs {time.time() - t:.0f}\n\n{traceback.format_exc()}"
            mk = (out / "tapt" / "result.failed") if job["kind"] == "tapt" else (out / "ft" / AF / f"s{job['seed']}.failed")
            mk.parent.mkdir(parents=True, exist_ok=True)
            mk.write_text(msg)   # a TAPT failure marker stops the other lane's wait at once
            ff.log(out, f"[ff6 worker] {tag} FAILED after {time.time() - t:.0f}s: {type(e).__name__}: {e}")
            ff.free_gpu()
            if isinstance(e, harness.Deadline) or size == "smoke" or job["kind"] == "tapt":
                break
        harness.heartbeat(f"[ff6 worker] end {tag}", lg, i + 1, len(jobs))
        harness.partial_zip(out if size == "full" else out.parent)
    return 1 if failed else 0


def _py(args, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return subprocess.Popen([sys.executable, "-m", "artemotion.ff6"] + args, env=env)


def fit_session(k, size, out):
    lanes = fit_lanes(k, size)
    seeds = [j["seed"] for lane in lanes for j in lane if j["kind"] == "fit"]
    ng = max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))
    lg = out / "ft_progress.log"
    harness.heartbeat(f"[ff6_fit s{k} {size}] seeds {seeds} GPUs {ng} lanes {lanes}", lg)
    hub = ff.make_hub()
    hub.ensure_private(create=True)                   # private repo (exists since ff-r1); refuses a public one
    if size == "smoke":
        ff.hub_selftest(hub, out)
    else:
        have = hub.files()
        if all(ff.meta_path("ft", AF, s) in have for s in seeds):
            harness.heartbeat(f"[ff6_fit s{k}] every seed already on the hub: nothing to do", lg)
            return fit_report(out, k, size, seeds, hub, [0])
    if ng == 1:
        lanes = [[j for lane in lanes for j in lane]]
    procs = []
    for g, lane in enumerate(lanes):
        if lane:
            jf = out / f"ff6jobs_{size}_{g}.json"
            jf.write_text(json.dumps(lane))
            procs.append(_py(["worker", "--out", str(out), "--jobs-file", str(jf), "--size", size], gpu=g))
    c2.wait_procs(out, procs)
    return fit_report(out, k, size, seeds, hub, [p.returncode for p in procs])


def fit_report(out, k, size, seeds, hub, rc_workers):
    """Every seed of the session needs its sidecar (on the hub for a full run, locally for the smoke)."""
    have = hub.files() if size == "full" else {p.relative_to(out).as_posix() for p in Path(out).rglob("*.json")}
    rows = {ff.meta_path("ft", AF, s): ff.meta_path("ft", AF, s) in have for s in seeds}
    missing = [p for p, ok in rows.items() if not ok]
    tp = Path(out) / "tapt" / "result.json"
    rep = {"session": k, "size": size, "sha": ff.git_sha(), "seeds": seeds, "artifacts": rows, "missing": missing,
           "rc_workers": rc_workers, "hub": hub.repo, "tapt": json.loads(tp.read_text()) if tp.exists() else None}
    if size == "full":
        rep["base_on_hub"] = f"{cfg6()['af']['base_dir']}/config.json" in have
        if not rep["base_on_hub"]:
            missing.append("base config")
        rep["hub_files"] = sorted(have)
        ff.put_json(hub, rep, f"manifest_ff6_fit_s{k}_{ff.git_sha()}.json", out / "hub_tmp")
    (out / f"report_ff6_fit_s{k}.json").write_text(json.dumps(rep, indent=1, default=ff._json))
    ok = not missing and not any(rc_workers)
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} ff6_fit s{k}: "
                      f"{len(rows) - len([m for m in missing if m in rows])}/{len(rows)} af artifacts"
                      + (f", missing {missing}" if missing else ""), out / "ft_progress.log")
    return 0 if ok else 1


# ---------------------------------------------------------------- ST1 with A6 (CPU: sessions 13, 14)
def fetch_af(hub, dest, seeds, out):
    """AF artifacts (sha256 vs the sidecar), GPU dev log-probs, the base config / tokenizer. Missing -> logged, left out."""
    files = hub.files()
    dest = Path(dest)
    bdir = cfg6()["af"]["base_dir"]
    got, devlp, problems = {}, {}, []
    base = sorted(p for p in files if p.startswith(bdir + "/"))
    if f"{bdir}/config.json" not in files:
        problems.append(f"missing {bdir}/config.json")
    for p in base:
        hub.get(p, dest)
    for s in seeds:
        mp = ff.meta_path("ft", AF, s)
        if mp not in files:
            problems.append(f"missing {mp}")
            continue
        try:
            meta = json.loads(hub.get(mp, dest).read_text())
            w = hub.get(ff.ft_path(AF, s), dest)
            if ff.sha256(w) != meta["sha256"]:
                problems.append(f"sha256 mismatch {ff.ft_path(AF, s)}")
                continue
            got[s] = w
            if ff.devlp_path(AF, s) in files:
                devlp[s] = hub.get(ff.devlp_path(AF, s), dest)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{mp}: {type(e).__name__}: {str(e)[:200]}")
    for p in problems:
        ff.log(out, f"[fetch af] PROBLEM {p}")
    ff.log(out, f"[fetch af] {len(got)} af artifacts verified, base files {len(base)}, {len(problems)} problems")
    return got, devlp, dest / bdir, problems


def af_components(w, inp, art, base_dir, seeds, size, out, ck):
    """{seed: (len(inp), 8)} AF log-probs on CPU (identical (language, caption) rows scored once), gated by HARD_STOP."""
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    langs = sorted(w.rows1["language"].unique())
    res = {}
    run = None
    for s in seeds:
        p = art.get(s)
        if p is None:
            continue
        if size == "full" and not ck.can_start("cpu_af"):
            ff.log(out, f"[st1 a6] HARD_STOP gate: {AF} s{s} not started (estimate {ck.estimate('cpu_af'):.0f}s)")
            continue
        t = time.time()
        try:
            run = run or af_runner(langs, base_dir)
            net = load_af(p, base_dir, len(langs))
            res[s], _ = run.predict(net, "cpu", inp, batch=64)
            del net
            ck.record("cpu_af", time.time() - t, True, f"{AF} s{s}")
            ff.log(out, f"[st1 a6] {AF} s{s} predicted on cpu ({time.time() - t:.0f}s)")
        except Exception as e:  # noqa: BLE001
            ck.record("cpu_af", time.time() - t, False, f"{AF} s{s} {type(e).__name__}")
            ff.log(out, f"[st1 a6] {AF} s{s} FAILED: {type(e).__name__}: {e}")
        harness.partial_zip(out if size == "full" else out.parent)
    return res


def a6_use(e5_seeds, af_seeds, min_seeds):
    """Joint rule: A6 over the seeds with both e5 and af in each family, if every family has >= min_seeds; else None."""
    use = {f: sorted(set(e5_seeds[f]) & set(af_seeds)) for f in FAMS}
    return use if all(len(u) >= min_seeds for u in use.values()) else None


def a6_z(fam, floor, e5, af, seeds, weights):
    """Seed-averaged log-linear mixture with the A6 per-seed weights (order floor, e5, af)."""
    zs = []
    for s in seeds:
        wv = weights[fam][str(s)]
        assert len(wv) == 3, f"A6 {fam} seed {s}: {len(wv)} weights"
        zs.append(wv[0] * np.asarray(floor, float) + wv[1] * np.asarray(e5[s], float) + wv[2] * np.asarray(af[s], float))
    return np.mean(zs, 0)


def st1_a6_session(phase, size, out):
    """ST1 with A6 on the `phase` input (dev = dry run, test = the submission); fallback = the ff-r1 chain."""
    from . import experiments as ex
    c, c1 = cfg6(), ff.cfg()
    tau = c["tau"]
    min_seeds = 1 if size == "smoke" else c["min_seeds"]
    seeds = (42,) if size == "smoke" else tuple(c["seeds"])
    if phase == "test":
        ff.ensure_test_input("st1", out)
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    inp = ex.dev_st1_inputs(w, phase)
    if size == "smoke":
        inp = ff.smoke_rows(inp)
    fit = ff.fit_frame(w, size)
    try:
        hub = ff.make_hub()
        hub.ensure_private(create=False)
        art, devlp, base_dir, problems = ff.fetch(hub, ff.art_dir(), FAMS, seeds, out)
        af_art, af_devlp, af_base, af_problems = fetch_af(hub, ff.art_dir(), seeds, out)
    except Exception as e:  # noqa: BLE001
        if phase == "dev":
            raise
        ff.log(out, f"[st1 a6] HUB UNAVAILABLE ({type(e).__name__}: {str(e)[:200]}): fallback chain applies")
        art, devlp, base_dir, problems = {}, {}, ff.art_dir() / ff.BASE_DIR, [f"hub: {type(e).__name__}"]
        af_art, af_devlp, af_base, af_problems = {}, {}, None, []
    ck = harness.JobClock(out / "job_times.jsonl", {**ff.PRIOR_SECS, **PRIOR_SECS})
    e5_art = {k: v for k, v in art.items() if k[0] == "e5"}
    comps = ff.st1_components(w, inp, fit, e5_art, base_dir, FAMS, seeds, size, out, ck)   # floors + e5 probes
    af = af_components(w, inp, af_art, af_base, seeds, size, out, ck) if af_art else {}
    use = a6_use({f: sorted(comps[f]["e5"]) for f in FAMS}, sorted(af), min_seeds)
    prior = ft.log_prior_matrix(fit, langs)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    zs, labels = {}, {}
    if use is not None:
        system = "a6"
        for fam in FAMS:
            zs[fam] = a6_z(fam, comps[fam]["floor"], comps[fam]["e5"], af, use[fam], c["st1"]["weights"]["a6"])
    else:   # pre-registered fallback: the ff-r1 chain (XLM-R-base fine-tunes only now, floor refit is cheap)
        ff.log(out, f"[st1 a6] A6 incomplete (af seeds {sorted(af)}): ff-r1 fallback chain")
        ft_art = {k: v for k, v in art.items() if k[0] == "ft"}
        c2_ = ff.st1_components(w, inp, fit, ft_art, base_dir, FAMS, seeds, size, out, ck)
        for fam in FAMS:
            comps[fam]["ft"] = c2_[fam]["ft"]
        avail = {f: {"e5": sorted(comps[f]["e5"]), "ft": sorted(comps[f]["ft"])} for f in FAMS}
        system, use = ff.choose_system(avail, min_seeds)
        for fam in FAMS:
            zs[fam] = ff.final_z(system, fam, comps[fam], use[fam], c1["st1"]["weights"])
    for fam in FAMS:
        labels[fam] = np.array(data.EMOTIONS)[ff.decide(zs[fam], prior[li], tau)]
    rep = {"phase": phase, "size": size, "sha": ff.git_sha(), "system": system, "seeds_used": use,
           "af_seeds": sorted(af), "e5_seeds": {f: sorted(comps[f]["e5"]) for f in FAMS},
           "fetch_problems": problems + af_problems, "rows": len(inp), "fit_rows": len(fit), "fallback": system != "a6"}
    rep["pairs"] = ff.pair_checks(inp, labels["text"], labels["mm"])
    gates = {"text_agreement_ge_99": (rep["pairs"]["text_agreement"] or 0) >= 0.99,
             "mm_uses_image": (rep["pairs"]["mm_differs_share"] or 0) > 0}
    for fam in FAMS:
        sh = pd.Series(labels[fam]).value_counts(normalize=True)
        rep[f"label_share_{fam}"] = sh.round(4).to_dict()
        gates[f"no_collapse_{fam}"] = bool(size == "smoke" or (sh.max() <= 0.8 and len(sh) >= 4))
    if phase == "dev":
        rep["agreement_cpu_vs_gpu"] = cpu_vs_gpu(inp, comps, af, devlp, af_devlp, prior[li], tau, system, use, c)
        gates["cpu_vs_gpu_ge_99"] = bool(rep["agreement_cpu_vs_gpu"]) and all(
            v["label_agreement"] >= (0.9 if size == "smoke" else 0.99) for v in rep["agreement_cpu_vs_gpu"].values())
        s = ex.score_st1_dev(inp, labels["text"], labels["mm"])
        rep["dev_in_sample"] = dict(s, note="IN-SAMPLE: the val paintings are in the train+val fit set; never upload, "
                                             "never compare with the Codabench dev scores")
        if size == "full":
            gates["dry_run_uses_a6_all_seeds"] = bool(system == "a6" and all(len(v) == len(seeds) for v in use.values()))
            gates["dev_decoy_gate"] = bool(s["decoy_p"] < 0.05 and s["decoy_real_wins"] > s["decoy_wrong_wins"])
            gates["dev_text_agreement_ge_99"] = bool(s["text_agreement"] >= 0.99)
    frames = {"predictions_text.csv": pd.DataFrame({"id": inp["id"], "label": labels["text"]}),
              "predictions_multimodal.csv": pd.DataFrame({"id": inp["id"], "label": labels["mm"]})}
    zdir = out / "submission"
    zdir.mkdir(parents=True, exist_ok=True)
    zp = zdir / f"st1_{phase}{'_ffdry' if phase == 'dev' else ''}.zip"
    submission.write_zip(zp, frames)
    rep["zip"] = zp.name
    rep["zip_problems"] = submission.validate_zip(zp, "st1", phase, expected=inp if size == "smoke" else None)
    gates["zip_valid"] = not rep["zip_problems"]
    rep["gates"] = gates
    np.savez_compressed(out / f"st1_{phase}_a6_z.npz", ids=inp["id"].to_numpy().astype(str), z_text=zs["text"],
                        z_mm=zs["mm"], prior_rows=prior[li])
    (out / f"report_ff_st1_{phase}_a6.json").write_text(json.dumps(rep, indent=1, default=ff._json))
    ok = all(gates.values())
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} st1 {phase} (ff6): system {system} "
                      f"seeds {use} gates {gates}" + (" FALLBACK" if system != "a6" else ""), out / "ft_progress.log")
    if not ok:
        return 1
    return 20 if (system != "a6" and size == "full") else 0


def cpu_vs_gpu(inp, comps, af, devlp, af_devlp, prior_rows, tau, system, use, c):
    """Dry run: CPU-path e5 / af components and the A6 blend vs the GPU sessions' dev log-probs (same artifacts)."""
    if system != "a6":
        return {}
    ids = inp["id"].to_numpy().astype(str)

    def gpu_rows(p):
        z = np.load(p, allow_pickle=False)
        pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str))
        return z["logp"][pos.loc[ids].to_numpy()]

    res, g_af, g_e5 = {}, {}, {f: {} for f in FAMS}
    agree = lambda a, b: float((ff.decide(a, prior_rows, tau) == ff.decide(b, prior_rows, tau)).mean())
    for s, p in af_devlp.items():
        if s in af:
            g_af[s] = gpu_rows(p)
            res[f"af_s{s}"] = {"label_agreement": agree(af[s], g_af[s]), "max_abs_dlogp": float(np.abs(af[s] - g_af[s]).max())}
    for (comp, fam, s), p in devlp.items():
        if comp == "e5" and s in comps[fam]["e5"]:
            g_e5[fam][s] = gpu_rows(p)
            res[f"e5_{fam}_s{s}"] = {"label_agreement": agree(comps[fam]["e5"][s], g_e5[fam][s]),
                                     "max_abs_dlogp": float(np.abs(comps[fam]["e5"][s] - g_e5[fam][s]).max())}
    W = c["st1"]["weights"]["a6"]
    for fam in FAMS:
        if not all(s in g_af and s in g_e5[fam] for s in use[fam]):
            continue
        zc = a6_z(fam, comps[fam]["floor"], comps[fam]["e5"], af, use[fam], W)
        zg = a6_z(fam, comps[fam]["floor"], g_e5[fam], g_af, use[fam], W)
        res[f"blend_{fam}"] = {"label_agreement": agree(zc, zg), "max_abs_dz": float(np.abs(zc - zg).max())}
    return res


# ---------------------------------------------------------------- CLI
def cmd_guard(a):
    probs = guard()
    for p in probs:
        print(f"GUARD: {p}", flush=True)
    print("GUARD PASS: H6 passed and the A6 weights are set" if not probs else
          "GUARD FAIL: ff-r2 is released only after H6 passed (PROTOCOL 2026-12-16 C6)", flush=True)
    return 11 if probs else 0


def cmd_env(a):
    rc = ff.cmd_env(argparse.Namespace(out=a.out, stage=a.stage))
    if a.stage == "ff6_fit":
        import torch
        assert torch.cuda.is_available(), "ff6_fit needs CUDA"
    return rc


def cmd_session(a):
    k, size, stage = int(a.session), a.size, a.stage
    if k not in STAGE_SESSIONS.get(stage, ()):
        print(f"{stage} has sessions {STAGE_SESSIONS.get(stage)}", file=sys.stderr)
        return 4
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probs = guard()
    if probs:
        harness.heartbeat(f"GUARD FAIL (exit 11): {probs[:3]}", out / "ft_progress.log")
        return 11
    harness.heartbeat(f"[ff6] stage {stage} session {k} size {size} sha {ff.git_sha()}", out / "ft_progress.log")
    try:
        if stage == "ff6_fit":
            return fit_session(k, size, out)
        return st1_a6_session("dev" if k == 13 else "test", size, out)
    except FileNotFoundError as e:
        if "TEST INPUT MISSING" in str(e) or "TEST IMAGES MISSING" in str(e):
            ff.log(out, f"FATAL {e}")
            return 6
        raise


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("guard", cmd_guard), ("env", cmd_env), ("session", cmd_session), ("worker", cmd_worker)):
        c = sp.add_parser(name)
        c.add_argument("--out", default=".")
        c.add_argument("--stage", default="ff6_fit")
        c.add_argument("--session", default="11")
        c.add_argument("--size", default="full", choices=["smoke", "full"])
        c.add_argument("--jobs-file", dest="jobs_file")
        c.set_defaults(fn=fn)
    a = p.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
