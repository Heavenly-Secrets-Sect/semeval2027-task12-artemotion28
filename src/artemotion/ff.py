"""Final fit (round ff-r1; cycles.md FF; PROTOCOL change log 2026-12-12): the frozen submission systems.

ST1, both runs = the pre-registered 3-way blend b3 of c4-r1: TF-IDF floor (+ CLIP B/32 block for mm) + frozen
multilingual-e5-large per-language probe + XLM-R-base fine-tune at the C1 config, every component refit on train+val
for seeds 42/123/2024/7/99. Per seed s the log-probs are mixed log-linearly with that seed's c4-r1 all-train-OOF weights
(configs/FF_final.json), the five mixtures are averaged and the label is argmax(z - 0.5 * log prior_language), prior of
train+val. Fallback chain (joint for both runs): b3 on >= 3 complete seeds -> 2-way floor+e5 (c4 b2 weights) on >= 3
seeds -> the C0 floor. ST2 = C0 shrink floor (seed-42 simulated triples); ST3 = C0 ridge floor on CLIP B/32 + L/14.

Stages (run_kaggle.sh) and sessions:
  ff_fit  (GPU, 2 x T4) 1 = text + mm | 2 = text only | 3 = mm only. e5 embeddings + probes (GPU 0), then the 5-seed
          fine-tunes on two GPU lanes; every artifact goes to the PRIVATE HF model repo (hf_repo in the config) with a
          sidecar json written LAST; a (family, seed) whose json is already on the hub is skipped (rerun = resume).
  ff_dry  (CPU) 4 = C0 reproduction on dev (ST1 floor, ST2 seed 42, ST3: gates vs the Codabench dev scores) + ST2 /
          ST3 / ST1-floor test-path rehearsal on the dev inputs; 5 = ST1 final system on the dev inputs from the hub
          artifacts (CPU path), official zip, decoy gate, text agreement, CPU-vs-GPU agreement.
  ff_test (CPU) 6 = ST3 test (from 10 Jan) | 7 = ST2 test (from 17 Jan 00:00 UTC) | 8 = ST1 test (from 17 Jan 06:00 UTC)
Every session first runs itself with --size smoke (same code, small inputs, the real HF calls) and exits non-zero
within minutes on a failure. Exit codes of the full run: 0 ok, 1 gate / missing output, 20 ST1 fallback used (the
submission zip is still written and validated), 6 test input missing.

    python -m artemotion.ff env     --stage ff_fit|ff_dry|ff_test --out DIR
    python -m artemotion.ff session --stage S --session K --size smoke|full --out DIR
    internal: probes --fams text,mm --seeds .. | ftworker --jobs-file F
"""
import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, c2, c4, data, ft, harness, submission

CFG_PATH = Path(__file__).resolve().parents[2] / "configs" / "FF_final.json"
C0_PATH = Path(__file__).resolve().parents[2] / "configs" / "C0_floor.json"
FAMS = ("text", "mm")
FIT_SESSIONS = {1: FAMS, 2: ("text",), 3: ("mm",)}
STAGE_SESSIONS = {"ff_fit": (1, 2, 3), "ff_dry": (4, 5), "ff_test": (6, 7, 8)}
BASE_ID = "FacebookAI/xlm-roberta-base"
BASE_DIR = "base/xlmr_base"
# GPU job priors (s): c4-r1 dev fits on 100 % of train measured 1889-2064 (text) / 1958-2138 (mm); train+val is +5 %,
# plus dev prediction, fp16 save, reload check and upload. CPU priors are guesses (4 cores, fp32), refined in-session.
PRIOR_SECS = {"ff_text_base": 2500.0, "ff_mm_base": 2700.0, "cpu_ft_text": 1200.0, "cpu_ft_mm": 1500.0}
SMOKE_PAINTINGS = 240
# c4-r1 image (env.txt of every c4-r1 / c5 GPU zip); the CPU image is not pinned by Kaggle: drift is logged, the dev
# reproduction gates of session 4 and the CPU-vs-GPU agreement gate of session 5 catch numeric drift
PIN = {"torch": "2.11.0+cu130", "transformers": "5.20.2", "tokenizers": "0.23.3", "huggingface_hub": "1.33.0",
       "scikit-learn": "1.6.1", "numpy": "2.1.3", "pandas": "2.3.3", "safetensors": "0.8.0"}
BUFFER_OK = ("position_ids", "token_type_ids")   # non-parameter buffers whose persistence differs across versions


def cfg():
    return json.loads(CFG_PATH.read_text())


def art_dir():
    return Path(os.environ.get("FF_ART_DIR") or "/kaggle/temp/ff_art")


def weights_dir():
    return Path(os.environ.get("FF_WEIGHTS_DIR") or "/kaggle/temp/ff_weights")


def git_sha():
    try:
        return subprocess.check_output(["git", "-C", str(CFG_PATH.parents[1]), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return os.environ.get("CI_SHA", "unknown")


def log(out, msg):
    ft._log(out, msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(o):
    return c4._jsonable(o)


# ---------------------------------------------------------------- artifact layout on the hub
def arm_of(fam, comp):
    return cfg()["st1"]["arms"][fam][comp]


def ft_path(arm, seed):
    return f"ft/{arm}/s{seed}.safetensors"


def probe_path(arm, seed):
    return f"probe/{arm}/s{seed}.npz"


def meta_path(kind, arm, seed):
    """Sidecar json, uploaded LAST: its presence on the hub means the (kind, arm, seed) artifact is complete."""
    return f"{kind}/{arm}/s{seed}.json"


def devlp_path(arm, seed):
    return f"dev/{arm}/s{seed}.npz"


# ---------------------------------------------------------------- hub (private HF model repo) and a local stand-in
class Hub:
    """The private HF model repo. Token from $HF_TOKEN (manifest secrets), never printed or logged."""

    def __init__(self, repo):
        from huggingface_hub import HfApi
        self.repo, self.kind = repo, "model"
        self.token = os.environ.get("HF_TOKEN") or None
        self.api = HfApi(token=self.token)

    def ensure_private(self, create=True):
        if create:
            self.api.create_repo(self.repo, repo_type=self.kind, private=True, exist_ok=True)
        info = self.api.repo_info(self.repo, repo_type=self.kind)
        if not getattr(info, "private", False):
            raise RuntimeError(f"{self.repo} exists but is NOT private: refusing to upload")

    def files(self):
        return set(self.api.list_repo_files(self.repo, repo_type=self.kind))

    def size(self, path):
        info = self.api.get_paths_info(self.repo, [path], repo_type=self.kind)
        return getattr(info[0], "size", None) if info else None

    def put(self, local, path):
        self.api.upload_file(path_or_fileobj=str(local), path_in_repo=path, repo_id=self.repo, repo_type=self.kind,
                             commit_message=f"ff-r1: {path}")

    def get(self, path, dest):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(self.repo, path, repo_type=self.kind, local_dir=str(dest), token=self.token))

    def delete(self, path):
        self.api.delete_file(path, self.repo, repo_type=self.kind, commit_message=f"ff-r1: remove {path}")


class LocalHub:
    """Directory with the hub's interface (unit tests; FF_LOCAL_HUB for a local dry run of the packaging)."""

    def __init__(self, root):
        self.root = Path(root)
        self.repo = str(root)

    def ensure_private(self, create=True):
        self.root.mkdir(parents=True, exist_ok=True)

    def files(self):
        return {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()} if self.root.exists() else set()

    def size(self, path):
        p = self.root / path
        return p.stat().st_size if p.exists() else None

    def put(self, local, path):
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, self.root / path)

    def get(self, path, dest):
        if not (self.root / path).exists():
            raise FileNotFoundError(path)
        d = Path(dest) / path
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / path, d)
        return d

    def delete(self, path):
        (self.root / path).unlink()


def make_hub():
    if os.environ.get("FF_LOCAL_HUB"):
        return LocalHub(os.environ["FF_LOCAL_HUB"])
    return Hub(cfg()["hf_repo"])


def upload_verified(hub, local, path, retries=3, wait_s=10.0):
    """Upload, then check that the hub lists the file with the local size. Raises after `retries` failures."""
    size = Path(local).stat().st_size
    err = ""
    for i in range(retries):
        try:
            hub.put(local, path)
            got = hub.size(path)
            if got == size:
                return size
            err = f"hub size {got} != local {size}"
        except Exception as e:  # noqa: BLE001  (messages carry no token: the token is only in the client headers)
            err = f"{type(e).__name__}: {str(e)[:300]}"
        time.sleep(wait_s * (i + 1))
    raise RuntimeError(f"UPLOAD FAILED {path}: {err}")


def put_json(hub, obj, path, tmpdir):
    p = Path(tmpdir) / path.replace("/", "__")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=_json))
    upload_verified(hub, p, path)


def hub_selftest(hub, out, mb=12):
    """Real upload path with a throw-away file (> 10 MB, so the large-file path is used): upload, size check,
    download, sha256 check, delete, listing check. Raises on any failure."""
    tmp = Path(out) / "hub_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    f = tmp / "selftest.bin"
    f.write_bytes(np.random.default_rng(int(time.time())).integers(0, 255, mb << 20, dtype=np.uint8).tobytes())
    path = f"smoke/selftest_{git_sha()}_{int(time.time())}.bin"
    upload_verified(hub, f, path)
    got = hub.get(path, tmp / "dl")
    assert sha256(got) == sha256(f), "hub self-test: downloaded file differs"
    hub.delete(path)
    assert path not in hub.files(), "hub self-test: delete did not take effect"
    shutil.rmtree(tmp, ignore_errors=True)
    log(out, f"[hub] self-test passed on {hub.repo}: {mb} MB upload, size check, download, sha256, delete")


# ---------------------------------------------------------------- fp16 weights: save, strict reload
def save_fp16(net, path):
    from safetensors.torch import save_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: (v.detach().half() if v.is_floating_point() else v.detach()).contiguous().cpu()
          for k, v in net.state_dict().items()}
    tmp = path.with_name(path.name + ".tmp")
    save_file(sd, str(tmp))
    os.replace(tmp, path)
    return path


def load_params(net, sd):
    """Every parameter of `net` must be in `sd` with its shape; extra or missing entries are allowed only for the
    position / token-type id buffers (their persistence differs across transformers versions)."""
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    params = dict(net.named_parameters())
    own = net.state_dict()
    missing = [k for k in params if k not in sd]
    shape = [k for k in params if k in sd and tuple(sd[k].shape) != tuple(params[k].shape)]
    extra = [k for k in sd if k not in own and not k.endswith(BUFFER_OK)]
    left = [k for k in own if k not in sd and k not in params and not k.endswith(BUFFER_OK)]
    if missing or shape or extra or left:
        raise RuntimeError(f"weights do not match the network: missing {missing[:5]}, shape {shape[:5]}, "
                           f"unexpected {extra[:5]}, buffers {left[:5]}")
    net.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)
    return net


def build_net(arm, base_dir, n_lang):
    """Untrained network skeleton of an arm (no weight download): encoder from the saved base config."""
    from transformers import AutoConfig, AutoModel
    try:   # the saved config; the public one (same architecture, no weights) if this image cannot read it
        conf = AutoConfig.from_pretrained(str(base_dir))
    except Exception as e:  # noqa: BLE001
        print(f"FALLBACK config: {base_dir} unreadable ({type(e).__name__}); using {BASE_ID}", flush=True)
        conf = AutoConfig.from_pretrained(BASE_ID)
    enc = AutoModel.from_config(conf)
    return ft.make_net(enc, n_lang, 512 if ft.ARMS[arm]["mm"] else 0)


def load_ft(path, arm, base_dir, n_lang):
    from safetensors.torch import load_file
    net = build_net(arm, base_dir, n_lang)
    load_params(net, load_file(str(path)))
    return net.eval()


def load_tokenizer(base_dir, out=None):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(str(base_dir))
    except Exception as e:  # noqa: BLE001
        if out:
            log(out, f"FALLBACK tokenizer: saved base tokenizer failed ({type(e).__name__}: {e}); using {BASE_ID}")
        return AutoTokenizer.from_pretrained(BASE_ID)


def save_base(dest):
    """Tokenizer + config of the fine-tuned backbone (small) into dest; returns dest."""
    from transformers import AutoConfig, AutoTokenizer
    dest = Path(dest)
    if not (dest / "config.json").exists():
        dest.mkdir(parents=True, exist_ok=True)
        AutoTokenizer.from_pretrained(BASE_ID).save_pretrained(str(dest))
        AutoConfig.from_pretrained(BASE_ID).save_pretrained(str(dest))
    return dest


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------- CPU / GPU prediction helpers
def head_of(net, pooled, lang, img=None):
    """The part of ft.make_net's forward after the encoder (identical maths)."""
    torch = ft._torch()
    le = net.lang(lang)
    z = [pooled, le]
    if net.use_img:
        g, b = net.film(le).chunk(2, dim=-1)
        z.append(net.img(img) * (1 + g) + b)
    return net.head(torch.cat(z, -1))


def predict_fast(net, run, frame, dev="cpu", batch=128, image_names=None):
    """(len(frame), 8) log-probs with the same maths as ft.Runner.predict (unit-tested equal), but the encoder runs
    once per unique (language, caption) and only the head per unique (language, caption, image): a real row and its
    decoy share the encoder pass (the CPU test path for mm halves its encoder work)."""
    torch = ft._torch()
    names = frame["image_name"].to_numpy() if image_names is None else np.asarray(image_names)
    tfirst, tinv = ft.unique_keys(frame, ["language", "caption"])
    sub = frame.iloc[tfirst]
    ids = run.tokenize(sub["caption"])
    order = np.argsort([len(s) for s in ids], kind="stable")
    pooled = None
    net.eval()
    pad = run.tok.pad_token_id
    with torch.no_grad():
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            x, m = ft._collate(torch, ids, b, pad, dev)
            hs = net.enc(input_ids=x, attention_mask=m).last_hidden_state.float()
            mm = m.unsqueeze(-1).float()
            p = ((hs * mm).sum(1) / mm.sum(1).clamp(min=1)).cpu().numpy()
            if pooled is None:
                pooled = np.zeros((len(sub), p.shape[1]), dtype="float32")
            pooled[b] = p
        key = frame[["language", "caption"]].assign(img=names if run.cfg["mm"] else "")
        first, inv = ft.unique_keys(key, ["language", "caption", "img"])
        P = pooled[tinv[first]]
        L = frame["language"].iloc[first].map(run.lang_of).to_numpy()
        out = np.zeros((len(first), len(data.EMOTIONS)), dtype="float32")
        for s in range(0, len(first), 4096):
            sl = slice(s, s + 4096)
            img = torch.tensor(run.img_matrix(names[first][sl])).to(dev) if run.cfg["mm"] else None
            lg = head_of(net, torch.tensor(P[sl]).to(dev), torch.tensor(L[sl]).to(dev), img)
            out[sl] = torch.log_softmax(lg.float(), -1).cpu().numpy()
    return out[inv]


def probe_logp_np(W, b, X, lang_idx):
    """Per-language linear probe in numpy (= frozen.lp_logp for mode perlang): X standardised (n, D)."""
    from scipy.special import logsumexp
    X, lang_idx = np.asarray(X, "float32"), np.asarray(lang_idx)
    z = np.zeros((len(X), W.shape[-1]), dtype="float64")
    for lg in np.unique(lang_idx):
        m = lang_idx == lg
        z[m] = X[m] @ W[lg]
    z += b[lang_idx]
    return (z - logsumexp(z, axis=1, keepdims=True)).astype("float32")


# ---------------------------------------------------------------- the frozen ST1 decision (pure, unit-tested)
def choose_system(avail, min_seeds):
    """avail: {fam: {"e5": [seeds], "ft": [seeds]}} (floor is always computed). Joint rule for both runs (PROTOCOL:
    the same family produces both ST1 runs): b3 when every family has >= min_seeds seeds with both e5 and ft, else b2
    (floor+e5) when every family has >= min_seeds e5 seeds, else the floor. Returns (system, {fam: seeds})."""
    b3 = {f: sorted(set(a.get("e5", [])) & set(a.get("ft", []))) for f, a in avail.items()}
    if all(len(s) >= min_seeds for s in b3.values()):
        return "b3", b3
    b2 = {f: sorted(set(a.get("e5", []))) for f, a in avail.items()}
    if all(len(s) >= min_seeds for s in b2.values()):
        return "b2", b2
    return "floor", {f: [] for f in avail}


def final_z(system, fam, comps, seeds, weights):
    """Seed-averaged log-linear mixture. comps: {"floor": (n, 8), "e5": {seed: (n, 8)}, "ft": {seed: (n, 8)}};
    weights: config st1.weights. Floor alone when system == 'floor'."""
    if system == "floor":
        return np.asarray(comps["floor"], float)
    zs = []
    for s in seeds:
        wv = weights[system][fam][str(s)]
        parts = [comps["floor"], comps["e5"][s]] + ([comps["ft"][s]] if system == "b3" else [])
        assert len(wv) == len(parts), f"{system} {fam} seed {s}: {len(wv)} weights for {len(parts)} components"
        zs.append(sum(w * np.asarray(p, float) for w, p in zip(wv, parts)))
    return np.mean(zs, 0)


def decide(z, prior_rows, tau):
    return blend.decide_rows(z, prior_rows, tau)


def pair_checks(inp, text, mm):
    """Gold-free decoy checks (valid on the test file): groups of exactly two rows with the same (language, caption)
    and different images are a real row and its decoy. Text run: share of pairs labelled identically (must be >= .99).
    Multimodal run: share of pairs whose labels differ (0 would mean the run ignores the image)."""
    f = inp[["language", "caption", "image_name"]].assign(text=np.asarray(text), mm=np.asarray(mm))
    g = f.groupby(["language", "caption"], sort=False)
    size = g["text"].transform("size")
    nimg = g["image_name"].transform("nunique")
    p = f[(size == 2) & (nimg == 2)]
    if not len(p):
        return {"pairs": 0, "text_agreement": None, "mm_differs_share": None}
    gp = p.groupby(["language", "caption"], sort=False)
    return {"pairs": int(gp.ngroups), "text_agreement": float((gp["text"].nunique() == 1).mean()),
            "mm_differs_share": float((gp["mm"].nunique() > 1).mean())}


# ---------------------------------------------------------------- frames
def fit_frame(w, size, seed=0):
    """ST1 rows of train+val (the final fit set); smoke: a fixed subset of paintings covering every language."""
    rows = w.rows1
    if size == "smoke":
        ps = np.array(sorted(rows["painting"].unique()))
        keep = set(ps[np.random.default_rng(seed).permutation(len(ps))[:SMOKE_PAINTINGS]])
        rows = rows[rows["painting"].isin(keep)]
        missing = set(w.rows1["language"]) - set(rows["language"])
        assert not missing, f"smoke subset lacks languages {missing}"
    return rows.reset_index(drop=True)


def smoke_rows(inp, n=96):
    """The rows of the n longest captions (and every row sharing them: decoy pairs), the real-length smoke input."""
    caps = inp["caption"].astype(str)
    uniq = caps.drop_duplicates()
    top = set(uniq.iloc[np.argsort(-uniq.str.len().to_numpy(), kind="stable")[:n]])
    return inp[caps.isin(top)].reset_index(drop=True)


# ---------------------------------------------------------------- environment check
def cmd_env(a):
    import importlib
    import importlib.metadata as md
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for dist in PIN:
        try:
            got[dist] = md.version(dist)
        except md.PackageNotFoundError:
            got[dist] = None
    for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "safetensors", "huggingface_hub", "PIL"):
        importlib.import_module(mod)   # ImportError -> non-zero exit (run_kaggle.sh: exit 8)
    import torch
    import transformers
    v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    assert v >= (4, 46), f"transformers {transformers.__version__} < 4.46"
    drift = {k: (PIN[k], got[k]) for k in PIN if got[k] != PIN[k]}
    rep = {"stage": a.stage, "versions": got, "pin": PIN, "drift": drift, "cuda": bool(torch.cuda.is_available()),
           "threads": torch.get_num_threads(), "cpus": os.cpu_count()}
    (out / "env_check.json").write_text(json.dumps(rep, indent=1))
    print("versions", json.dumps(got), flush=True)
    if drift:
        print(f"PIN DRIFT vs the c4-r1 image (logged, not fatal; the gates check the numbers): {drift}", flush=True)
    if a.stage == "ff_fit":
        assert torch.cuda.is_available(), "ff_fit needs CUDA"
    return 0


# ---------------------------------------------------------------- ff_fit: probes (GPU 0)
def cmd_probes(a):
    import torch
    from . import experiments as ex
    from . import frozen
    out, size = Path(a.out), a.size
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hub = make_hub() if size == "full" else None
    have = hub.files() if hub else set()
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    fitdf = fit_frame(w, size)
    inp = ex.dev_st1_inputs(w, "dev")
    texts = (sorted(set(fitdf["caption"].astype(str)) | set(inp["caption"].astype(str))) if size == "smoke"
             else frozen.text_universe(w))
    feats = frozen.Features(w, texts)
    feats.img["b32"] = w.emb("b32", inp["image_name"])
    prior = ft.log_prior_matrix(fitdf, langs)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    rc = 0
    for fam in a.fams.split(","):
        arm = arm_of(fam, "e5")
        spec = frozen.ALL_LP_ARMS[arm]
        for seed in (int(s) for s in a.seeds.split(",")):
            if meta_path("probe", arm, seed) in have:
                log(out, f"[probe] {arm} s{seed} already on the hub: skipped")
                continue
            t = time.time()
            try:
                fit_p, val_p = c2.inner_split(fitdf["painting"].unique(), seed, 99)
                p, st, (mu, sd) = frozen.fit_select(feats, spec, fitdf[fitdf["painting"].isin(fit_p)].reset_index(drop=True),
                                                    fitdf[fitdf["painting"].isin(val_p)].reset_index(drop=True), langs, dev)
                assert p["mode"] == "perlang", "the e5 probe of b3 is per-language"
                x = ((feats.rows(spec, inp) - mu) / sd).astype("float32")
                lp_t = frozen.lp_logp(p, torch.as_tensor(x, device=dev), torch.as_tensor(li, device=dev))
                W, b = p["W"].float().cpu().numpy(), p["b"].float().cpu().numpy()
                lp_n = probe_logp_np(W, b, x, li)
                diff = float(np.abs(lp_n - lp_t).max())
                assert diff < 1e-3, f"numpy probe (CPU test path) differs from torch by {diff}"
                ok, why = c4.pred_ok(lp_t, size)
                assert ok, f"probe prediction check: {why}"
                d = Path(out) / "probe" / arm
                d.mkdir(parents=True, exist_ok=True)
                pf = d / f"s{seed}.npz"
                np.savez(pf, W=W, b=b, mu=mu.astype("float32"), sd=sd.astype("float32"), langs=np.array(langs),
                         lam=np.array(st["lambda"]), img=np.array(spec["img"] or ""), text=np.array(spec["text"]))
                df = Path(out) / "dev" / arm / f"s{seed}.npz"
                ft._atomic_npz(df, ids=inp["id"].to_numpy().astype(str), logp=lp_t, log_prior=prior)
                real = inp["real"].to_numpy()
                lab = decide(lp_t, prior[li], cfg()["tau"])
                meta = dict(kind="probe", arm=arm, seed=seed, sha=git_sha(), n_fit=len(fitdf), lam=st["lambda"],
                            val_nll=st["val_nll"], numpy_vs_torch_maxdiff=diff, pred_check=why, secs=time.time() - t,
                            sha256=sha256(pf), bytes=pf.stat().st_size, langs=langs,
                            dev_f1_in_sample=blend.f1_of(inp[real], lab[real]), size=size)
                (d / f"s{seed}.json").write_text(json.dumps(meta, indent=1, default=_json))
                if hub:
                    upload_verified(hub, pf, probe_path(arm, seed))
                    upload_verified(hub, df, devlp_path(arm, seed))
                    put_json(hub, meta, meta_path("probe", arm, seed), Path(out) / "hub_tmp")
                log(out, f"[probe] {arm} s{seed} lambda {st['lambda']} np-vs-torch {diff:.2e} "
                         f"dev F1 (in-sample) {meta['dev_f1_in_sample']:.4f} ({time.time() - t:.0f}s)")
            except Exception as e:  # noqa: BLE001
                rc = 1
                log(out, f"[probe] {arm} s{seed} FAILED: {type(e).__name__}: {e}")
                if size == "smoke":
                    return 1
        harness.partial_zip(out if size == "full" else out.parent)
    return rc


# ---------------------------------------------------------------- ff_fit: fine-tunes (one worker per GPU)
def fit_checked(run, fit_df, seed, out, size, tag):
    """C4 training-sanity rule (c4.train_ok): one retry at seed + 1000, else FAILED_TRAINING. Unlike c4.fit_checked,
    this frame drops ITS reference to a failed model before the retry (c5-r1 s1 OOM lesson)."""
    why = ""
    for off in (0, 1000):
        stats = {}
        net, dev = run.fit(fit_df, seed + off, out, max_steps=c4.SIZES[size]["max_steps"], stats=stats, deadline=True)
        ok, why = c4.train_ok(stats, size, run.cfg["ckpt"])
        if ok:
            return net, dev, dict(stats, seed_used=seed + off, sanity=why)
        log(out, f"[{tag}] training sanity failed (seed {seed + off}): {why}" + ("; retrying" if off == 0 else ""))
        net = None
        free_gpu()
    raise RuntimeError(f"FAILED_TRAINING: {why}")


def ft_final_job(run, fitdf, inp, seed, out, size, hub, base_dir, langs):
    """Fit one fine-tune on train+val (C4 training-sanity rule: one retry at seed + 1000), predict the dev input,
    save fp16 safetensors, reload them into a fresh network and predict again (the artifact must reproduce the
    in-memory labels), upload weights + dev log-probs + sidecar json (last), delete the local weights."""
    torch = ft._torch()
    arm = run.arm
    t0 = time.time()
    net, dev, st = fit_checked(run, fitdf, seed, out, size, f"ff {arm} s{seed}")
    net.zero_grad(set_to_none=True)
    lp = run.predict(net, dev, inp)
    wpath = save_fp16(net, weights_dir() / size / ft_path(arm, seed))
    del net
    free_gpu()
    ok, why = c4.pred_ok(lp, size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    net2 = load_ft(wpath, arm, base_dir, len(langs)).to(dev)
    lp2 = run.predict(net2, dev, inp)
    del net2
    free_gpu()
    prior = ft.log_prior_matrix(fitdf, langs)
    li = inp["language"].map(run.lang_of).to_numpy()
    tau = cfg()["tau"]
    agree = float((decide(lp, prior[li], tau) == decide(lp2, prior[li], tau)).mean())
    maxdiff = float(np.abs(lp - lp2).max())
    # a 3-step smoke model is nearly flat (argmax ties flip under fp16 rounding): smoke judges the log-prob difference
    if (size == "full" and agree < 0.995) or (size == "smoke" and maxdiff > 0.05):
        raise RuntimeError(f"RELOAD MISMATCH: fp16 reload label agreement {agree:.4f}, max |dlogp| {maxdiff:.4f}")
    real = inp["real"].to_numpy()
    lab = decide(lp, prior[li], tau)
    dfile = Path(out) / "dev" / arm / f"s{seed}.npz"
    ft._atomic_npz(dfile, ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=prior)
    meta = dict(kind="ft", arm=arm, seed=seed, sha=git_sha(), size=size, n_fit=len(fitdf), langs=langs,
                img_dim=512 if run.cfg["mm"] else 0, config=run.cfg, reload_label_agreement=agree,
                reload_max_abs_dlogp=maxdiff, pred_check=why, sha256=sha256(wpath), bytes=wpath.stat().st_size,
                dev_f1_in_sample=blend.f1_of(inp[real], lab[real]), torch=torch.__version__,
                **{k: v for k, v in st.items() if k != "secs"}, train_secs=st.get("secs"))
    if hub is not None:
        upload_verified(hub, wpath, ft_path(arm, seed))
        upload_verified(hub, dfile, devlp_path(arm, seed))
        put_json(hub, dict(meta, secs=time.time() - t0), meta_path("ft", arm, seed), Path(out) / "hub_tmp")
        wpath.unlink()
    meta["secs"] = time.time() - t0
    d = Path(out) / "ft" / arm
    d.mkdir(parents=True, exist_ok=True)
    (d / f"s{seed}.json").write_text(json.dumps(meta, indent=1, default=_json))
    log(out, f"[ft] {arm} s{seed} (seed used {st.get('seed_used')}): epoch loss {st.get('epoch_loss')}, reload agreement "
             f"{agree:.4f} max|dlogp| {maxdiff:.4f}, dev F1 in-sample {meta['dev_f1_in_sample']:.4f}, {meta['secs']:.0f}s"
             + (", uploaded" if hub is not None else ""))
    return meta


def cmd_ftworker(a):
    from . import experiments as ex
    out, size = Path(a.out), a.size
    jobs = json.loads(Path(a.jobs_file).read_text())
    hub = make_hub() if size == "full" else None
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    fitdf = fit_frame(w, size)
    inp = ex.dev_st1_inputs(w, "dev")
    base_dir = Path(a.base_dir)
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    lg = out / "ft_progress.log"
    runs, failed = {}, 0
    for i, job in enumerate(jobs):
        arm, seed = arm_of(job["fam"], "ft"), int(job["seed"])
        kind = f"ff_{arm}"
        if hub is not None and meta_path("ft", arm, seed) in hub.files():
            harness.heartbeat(f"[ftworker] {arm} s{seed} already on the hub: skipped", lg)
            continue
        if size == "full" and not ck.can_start(kind):
            harness.heartbeat(f"[ftworker] HARD_STOP gate: {kind} estimate {ck.estimate(kind):.0f}s does not fit", lg)
            failed += 1
            break
        if arm not in runs:
            run = ft.Runner(arm, w)
            run.tok = load_tokenizer(base_dir, out)
            if run.cfg["mm"]:
                run.emb = w.emb("b32", inp["image_name"])
            c4.memory_probe(run, out, size)   # train mode, real micro-batch, 64 tokens: fails at once on OOM
            runs[arm] = run
        harness.heartbeat(f"[ftworker] start {arm} s{seed}", lg, i, len(jobs))
        t = time.time()
        try:
            ft_final_job(runs[arm], fitdf, inp, seed, out, size, hub, base_dir, langs)
            ck.record(kind, time.time() - t, True, f"{arm} s{seed}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            ck.record(kind, time.time() - t, False, f"{arm} s{seed} {type(e).__name__}")
            d = Path(out) / "ft" / arm
            d.mkdir(parents=True, exist_ok=True)
            (d / f"s{seed}.failed").write_text(f"{type(e).__name__}: {e}\nsecs {time.time() - t:.0f}\n")
            log(out, f"[ftworker] {arm} s{seed} FAILED after {time.time() - t:.0f}s: {type(e).__name__}: {e}")
            free_gpu()
            if isinstance(e, harness.Deadline) or size == "smoke":
                break
        harness.heartbeat(f"[ftworker] end {arm} s{seed}", lg, i + 1, len(jobs))
        harness.partial_zip(out if size == "full" else out.parent)
    return 1 if failed else 0


def _py(args, gpu=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return subprocess.Popen([sys.executable, "-m", "artemotion.ff"] + args, env=env)


def fit_session(k, size, out):
    fams = FIT_SESSIONS[k]
    c = cfg()
    seeds = (42,) if size == "smoke" else tuple(c["seeds"])
    ng = max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))
    lg = out / "ft_progress.log"
    harness.heartbeat(f"[ff_fit s{k} {size}] families {fams} seeds {seeds} GPUs {ng}", lg)
    hub = make_hub()
    hub.ensure_private(create=True)                   # private repo, created if missing; refuses a public one
    if size == "smoke":
        hub_selftest(hub, out)
    base_dir = save_base(Path(os.environ.get("FF_BASE_DIR") or "/kaggle/temp/ff_base"))
    load_tokenizer(base_dir)
    build_net("text_base", base_dir, 28)              # skeleton from the saved config (the CPU path's loader)
    if size == "full" and f"{BASE_DIR}/config.json" not in hub.files():
        for p in sorted((p for p in base_dir.iterdir() if p.is_file()), key=lambda p: (p.name == "config.json", p.name)):
            upload_verified(hub, p, f"{BASE_DIR}/{p.name}")   # config.json last: its presence = base complete
    ss = ",".join(map(str, seeds))
    rc_p = _py(["probes", "--out", str(out), "--fams", ",".join(fams), "--seeds", ss, "--size", size], gpu=0).wait()
    if rc_p and size == "smoke":
        return 1
    jobs = [{"fam": f, "seed": s} for s in seeds for f in fams]
    parts = c2.balance(jobs, ng, cost=lambda j: PRIOR_SECS[f"ff_{arm_of(j['fam'], 'ft')}"])
    procs = []
    for g, part in enumerate(parts):
        if part:
            jf = out / f"ffjobs_{g}.json"
            jf.write_text(json.dumps(part))
            procs.append(_py(["ftworker", "--out", str(out), "--jobs-file", str(jf), "--size", size,
                              "--base-dir", str(base_dir)], gpu=g))
    c2.wait_procs(out, procs)
    return fit_report(out, k, size, fams, seeds, hub, rc_p, [p.returncode for p in procs])


def fit_report(out, k, size, fams, seeds, hub, rc_probes, rc_workers):
    """Completeness verdict: every (family, seed) needs its probe and its fine-tune (on the hub for a full run)."""
    have = hub.files() if size == "full" else {p.relative_to(out).as_posix() for p in Path(out).rglob("*.json")}
    rows, missing = {}, []
    for fam in fams:
        for s in seeds:
            for kind, comp in (("probe", "e5"), ("ft", "ft")):
                mp = meta_path(kind, arm_of(fam, comp), s)
                okk = mp in have
                rows[mp] = okk
                if not okk:
                    missing.append(mp)
    rep = {"session": k, "size": size, "sha": git_sha(), "families": fams, "seeds": seeds, "artifacts": rows,
           "missing": missing, "rc_probes": rc_probes, "rc_workers": rc_workers, "hub": hub.repo}
    if size == "full":
        files = sorted(hub.files())
        rep["hub_files"] = files
        put_json(hub, rep, f"manifest_ff_fit_s{k}_{git_sha()}.json", out / "hub_tmp")
    (out / f"report_ff_fit_s{k}.json").write_text(json.dumps(rep, indent=1, default=_json))
    ok = not missing and rc_probes == 0 and not any(rc_workers)
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} ff_fit s{k}: "
                      f"{len(rows) - len(missing)}/{len(rows)} artifacts" + (f", missing {missing}" if missing else ""),
                      out / "ft_progress.log")
    return 0 if ok else 1


# ---------------------------------------------------------------- test input (release day)
def ensure_test_input(task, out):
    """The test file of `task` (st1|st2|st3) and, for st1/st3, every image it names. Source 1: the task repo clone
    made by run_kaggle.sh (the organisers add phase_inputs/test/ and the test images to GitHub). Source 2 (only when
    the clone lacks the file): the private HF dataset test_hf_dataset (env FF_TEST_HF_DATASET), same layout:
    phase_inputs/test/stN_test.csv and images/<path as in the csv>; copied into the clone, never overwriting."""
    root = data.root()
    f = root / "phase_inputs" / "test" / f"{task}_test.csv"
    src = "task repo clone"
    if not f.exists():
        repo = os.environ.get("FF_TEST_HF_DATASET") or cfg()["test_hf_dataset"]
        src = f"HF dataset {repo}"
        try:
            from huggingface_hub import snapshot_download
            tmp = Path(os.environ.get("FF_TEST_TMP") or "/kaggle/temp/ff_testdata")
            snapshot_download(repo, repo_type="dataset", local_dir=str(tmp), token=os.environ.get("HF_TOKEN") or None)
            for p in tmp.rglob("*"):
                if p.is_file() and p.relative_to(tmp).parts[0] in ("phase_inputs", "images"):
                    d = root / p.relative_to(tmp)
                    if not d.exists():
                        d.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(p, d)
        except Exception as e:  # noqa: BLE001
            log(out, f"[test input] {task}: not in the clone, HF dataset {repo} failed: {type(e).__name__}: {str(e)[:200]}")
    if not f.exists():
        raise FileNotFoundError(f"TEST INPUT MISSING: {f} (clone) and the HF dataset fallback")
    df = pd.read_csv(f)
    res = {"task": task, "source": src, "rows": len(df), "file": str(f), "sha256": sha256(f)}
    if "image" in df.columns:
        imgs = df["image"].astype(str).str.strip().unique()
        miss = [i for i in imgs if not (root / "images" / i).exists()]
        res.update(images=len(imgs), images_missing=len(miss))
        if miss:
            raise FileNotFoundError(f"TEST IMAGES MISSING: {len(miss)} of {len(imgs)}, e.g. {miss[:3]}")
    log(out, f"[test input] {json.dumps(res)}")
    return res


# ---------------------------------------------------------------- ST1 (CPU path: sessions 5 and 8)
def fetch(hub, dest, fams, seeds, out):
    """Download and verify (sha256 vs the sidecar json) every ST1 artifact. Returns {(kind, fam, seed): local path},
    the GPU-session dev log-probs and the base dir. A missing or corrupt artifact is logged and left out."""
    files = hub.files()
    dest = Path(dest)
    got, devlp, problems = {}, {}, []
    base_files = sorted(p for p in files if p.startswith(BASE_DIR + "/"))
    for p in base_files:
        hub.get(p, dest)
    base_dir = dest / BASE_DIR
    for fam in fams:
        for s in seeds:
            for kind, comp, main in (("probe", "e5", probe_path), ("ft", "ft", ft_path)):
                arm = arm_of(fam, comp)
                mp = meta_path(kind, arm, s)
                if mp not in files:
                    problems.append(f"missing {mp}")
                    continue
                try:
                    meta = json.loads(hub.get(mp, dest).read_text())
                    lp = hub.get(main(arm, s), dest)
                    if sha256(lp) != meta["sha256"]:
                        problems.append(f"sha256 mismatch {main(arm, s)}")
                        continue
                    got[(comp, fam, s)] = lp
                    if devlp_path(arm, s) in files:
                        devlp[(comp, fam, s)] = hub.get(devlp_path(arm, s), dest)
                except Exception as e:  # noqa: BLE001
                    problems.append(f"{mp}: {type(e).__name__}: {str(e)[:200]}")
    for p in problems:
        log(out, f"[fetch] PROBLEM {p}")
    log(out, f"[fetch] {len(got)} artifacts verified, base files {len(base_files)}, {len(problems)} problems")
    return got, devlp, base_dir, problems


def st1_components(w, inp, fit, art, base_dir, fams, seeds, size, out, ck):
    """Log-probs of every available component on `inp`, fitted / trained on `fit` (train+val). Order: floors, e5
    probes, then the fine-tunes seed by seed (text, mm alternating), each gated by HARD_STOP."""
    import torch
    from . import frozen, st1
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    c = cfg()
    langs = sorted(w.rows1["language"].unique())
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    emb = w.emb("b32", inp["image_name"])
    comps = {f: {"floor": None, "e5": {}, "ft": {}} for f in fams}
    nj = max(1, min(4, os.cpu_count() or 1))
    for fam in fams:
        t = time.time()
        sp = c["st1"]["floor"][fam]
        e = emb if sp["scale"] else None
        models = st1.fit_all(fit, langs, sp["C"], e, sp["scale"], nj)
        comps[fam]["floor"] = st1.predict_logp(models, inp, e)
        log(out, f"[st1] floor {fam} ({time.time() - t:.0f}s)")
    texts = sorted(set(inp["caption"].astype(str)))
    feats = None
    for fam in fams:
        for s in seeds:
            p = art.get(("e5", fam, s))
            if p is None:
                continue
            if feats is None:
                t = time.time()
                feats = frozen.Features(w, texts)
                feats.img["b32"] = emb
                feats.text_emb("e5l")
                log(out, f"[st1] e5-large embeddings of {len(texts)} captions on {'GPU' if torch.cuda.is_available() else 'CPU'} ({time.time() - t:.0f}s)")
            z = np.load(p, allow_pickle=False)
            assert list(z["langs"]) == langs, "probe language order differs"
            spec = frozen.ALL_LP_ARMS[arm_of(fam, "e5")]
            x = (feats.rows(spec, inp) - z["mu"]) / z["sd"]
            comps[fam]["e5"][s] = probe_logp_np(z["W"], z["b"], x, li)
    log(out, f"[st1] e5 probes: { {f: sorted(comps[f]['e5']) for f in fams} }")
    tok = load_tokenizer(base_dir, out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for s in seeds:
        for fam in fams:
            p = art.get(("ft", fam, s))
            if p is None:
                continue
            arm = arm_of(fam, "ft")
            kind = f"cpu_ft_{fam}"
            if size == "full" and not ck.can_start(kind):
                log(out, f"[st1] HARD_STOP gate: {arm} s{s} not started (estimate {ck.estimate(kind):.0f}s)")
                continue
            t = time.time()
            try:
                run = ft.Runner(arm, w)
                run.tok = tok
                if run.cfg["mm"]:
                    run.emb = emb
                net = load_ft(p, arm, base_dir, len(langs)).to(dev)
                comps[fam]["ft"][s] = predict_fast(net, run, inp, dev)
                del net
                free_gpu()
                ck.record(kind, time.time() - t, True, f"{arm} s{s}")
                log(out, f"[st1] {arm} s{s} predicted on {dev} ({time.time() - t:.0f}s)")
            except Exception as e:  # noqa: BLE001
                ck.record(kind, time.time() - t, False, f"{arm} s{s} {type(e).__name__}")
                log(out, f"[st1] {arm} s{s} FAILED: {type(e).__name__}: {e}")
            harness.partial_zip(out if size == "full" else out.parent)
    return comps


def st1_session(phase, size, out):
    """ST1 final system on the `phase` input (dev = dry run, test = the submission), fit set = train+val."""
    from . import experiments as ex
    c = cfg()
    tau = c["tau"]
    min_seeds = 1 if size == "smoke" else c["min_seeds"]
    seeds = (42,) if size == "smoke" else tuple(c["seeds"])
    if phase == "test":
        ensure_test_input("st1", out)
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    inp = ex.dev_st1_inputs(w, phase)
    if size == "smoke":
        inp = smoke_rows(inp)
    fit = fit_frame(w, size)
    try:
        hub = make_hub()
        hub.ensure_private(create=False)
        art, devlp, base_dir, problems = fetch(hub, art_dir(), FAMS, seeds, out)
    except Exception as e:  # noqa: BLE001
        if phase == "dev":   # the dry run exists to catch this
            raise
        # test day: no hub -> the pre-registered fallback (the floor) still yields a valid zip (exit 20)
        log(out, f"[st1] HUB UNAVAILABLE ({type(e).__name__}: {str(e)[:200]}): fallback chain applies")
        art, devlp, base_dir, problems = {}, {}, art_dir() / BASE_DIR, [f"hub: {type(e).__name__}"]
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    comps = st1_components(w, inp, fit, art, base_dir, FAMS, seeds, size, out, ck)
    avail = {f: {"e5": sorted(comps[f]["e5"]), "ft": sorted(comps[f]["ft"])} for f in FAMS}
    system, use = choose_system(avail, min_seeds)
    prior = ft.log_prior_matrix(fit, langs)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    labels, zs = {}, {}
    for fam in FAMS:
        zs[fam] = final_z(system, fam, comps[fam], use[fam], c["st1"]["weights"])
        labels[fam] = np.array(data.EMOTIONS)[decide(zs[fam], prior[li], tau)]
    rep = {"phase": phase, "size": size, "sha": git_sha(), "system": system, "seeds_used": use, "available": avail,
           "fetch_problems": problems, "rows": len(inp), "fit_rows": len(fit), "fallback": system != "b3"}
    rep["pairs"] = pair_checks(inp, labels["text"], labels["mm"])
    gates = {"text_agreement_ge_99": (rep["pairs"]["text_agreement"] or 0) >= 0.99,
             "mm_uses_image": (rep["pairs"]["mm_differs_share"] or 0) > 0}
    for fam in FAMS:   # label distribution: a collapse check that needs no gold
        sh = pd.Series(labels[fam]).value_counts(normalize=True)
        rep[f"label_share_{fam}"] = sh.round(4).to_dict()
        gates[f"no_collapse_{fam}"] = bool(size == "smoke" or (sh.max() <= 0.8 and len(sh) >= 4))
    if phase == "dev":
        rep["agreement_cpu_vs_gpu"] = cpu_vs_gpu(inp, comps, devlp, prior[li], tau, system, use, c)
        gates["cpu_vs_gpu_ge_99"] = all(v["label_agreement"] >= (0.9 if size == "smoke" else 0.99)
                                        for v in rep["agreement_cpu_vs_gpu"].values())
        s = ex.score_st1_dev(inp, labels["text"], labels["mm"])
        rep["dev_in_sample"] = dict(s, note="IN-SAMPLE: the val paintings are in the train+val fit set; never upload, "
                                             "never compare with the Codabench dev scores")
        if size == "full":
            gates["dry_run_uses_b3_all_seeds"] = bool(system == "b3" and all(len(v) == len(seeds) for v in use.values()))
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
    np.savez_compressed(out / f"st1_{phase}_z.npz", ids=inp["id"].to_numpy().astype(str), z_text=zs["text"],
                        z_mm=zs["mm"], prior_rows=prior[li])
    (out / f"report_ff_st1_{phase}.json").write_text(json.dumps(rep, indent=1, default=_json))
    ok = all(gates.values())
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} st1 {phase}: system {system} "
                      f"seeds {use} gates {gates}" + (" FALLBACK" if system != "b3" else ""), out / "ft_progress.log")
    if not ok:
        return 1
    return 20 if (system != "b3" and size == "full") else 0


def cpu_vs_gpu(inp, comps, devlp, prior_rows, tau, system, use, c):
    """Dev dry run: the CPU-path components and the final blend vs the GPU session's dev log-probs (same artifacts).
    Label agreement after the frozen logit adjustment, and the max abs difference of the log-probs."""
    res = {}
    ids = inp["id"].to_numpy().astype(str)
    gpu = {}
    for (comp, fam, s), p in devlp.items():
        z = np.load(p, allow_pickle=False)
        pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str))
        g = z["logp"][pos.loc[ids].to_numpy()]
        gpu[(comp, fam, s)] = g
        mine = comps[fam][comp].get(s)
        if mine is None:
            continue
        res[f"{comp}_{fam}_s{s}"] = {"label_agreement": float((decide(mine, prior_rows, tau) == decide(g, prior_rows, tau)).mean()),
                                     "max_abs_dlogp": float(np.abs(mine - g).max())}
    for fam in FAMS:   # final blend with the GPU log-probs (floor from this session: it is CPU in both cases)
        need = [("e5", fam, s) for s in use[fam]] + ([("ft", fam, s) for s in use[fam]] if system == "b3" else [])
        if system == "floor" or not all(k in gpu for k in need):
            continue
        gcomp = {"floor": comps[fam]["floor"], "e5": {s: gpu[("e5", fam, s)] for s in use[fam]},
                 "ft": {s: gpu[("ft", fam, s)] for s in use[fam]} if system == "b3" else {}}
        zg = final_z(system, fam, gcomp, use[fam], c["st1"]["weights"])
        zc = final_z(system, fam, comps[fam], use[fam], c["st1"]["weights"])
        res[f"blend_{fam}"] = {"label_agreement": float((decide(zc, prior_rows, tau) == decide(zg, prior_rows, tau)).mean()),
                               "max_abs_dz": float(np.abs(zc - zg).max())}
    return res


# ---------------------------------------------------------------- ST2 / ST3 / ST1-floor (CPU: sessions 4, 6, 7)
def _c0():
    return json.loads(C0_PATH.read_text())


def _zip(out, name, task, frame, phase, expected=None):
    zdir = out / "submission"
    zdir.mkdir(parents=True, exist_ok=True)
    zp = zdir / name
    submission.write_zip(zp, {"predictions.csv": frame} if task != "st1" else frame)
    return zp, submission.validate_zip(zp, task, phase, expected=expected)


def _p_sane(frame):
    p = frame["p_positive"].to_numpy(float)
    return bool(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() and np.unique(p).size > 1)


def dry_c0_session(size, out):
    """Session 4. C0 reproduction on dev (fit on train): ST3 contrast, ST2 seed-42 log loss, ST1 floor F1 + decoy gate,
    each within the tolerance of the Codabench dev scores; then the TEST path (fit on train+val) on the dev inputs:
    zips validated against the dev ids (in-sample; never uploaded)."""
    from . import experiments as ex
    from . import metrics
    c, ref = cfg(), cfg()["dev_reference"]
    tol = ref["tolerance"]
    w = ex.World()
    rep, gates = {"size": size, "sha": git_sha()}, {}
    if size == "smoke":   # real code on small inputs: both CLIP models on 8 images, ST2 end to end, zip validators
        from . import clipfeat
        names = sorted(w.image.unique())[:8]
        for m in (clipfeat.B32, clipfeat.L14):
            e = clipfeat.embed(names, m)
            gates[f"clip_{m.split('/')[-1]}"] = bool(len(e) == 8 and np.isfinite(np.stack(list(e.values()))).all())
        s2 = ex.predict_st2(w, c["st2"], "dev", seed=c["st2"]["seed"])
        zp, pr = _zip(out, "st2_dev.zip", "st2", s2, "dev")
        gates["st2_zip"] = not pr and _p_sane(s2)
        rep["gates"] = gates
        (out / "report_ff_dry_s4.json").write_text(json.dumps(rep, indent=1, default=_json))
        ok = all(gates.values())
        harness.heartbeat(f"SMOKE {'PASS' if ok else 'FAIL'} ff_dry s4 {gates}", out / "ft_progress.log")
        return 0 if ok else 1
    # ST3
    t = time.time()
    s3 = ex.predict_st3(w, c["st3"], "dev")
    rep["st3_dev_contrast"] = ex.dev_st3(w, c["st3"])["contrast"]   # the C0 function that gave .4488
    gates["st3_reproduces"] = abs(rep["st3_dev_contrast"] - ref["st3"]) <= tol
    zp, pr = _zip(out, "st3_dev.zip", "st3", s3, "dev")
    gates["st3_dev_zip"] = not pr and _p_sane(s3)
    s3t = ex.predict_st3(w, c["st3"], "test", test=data.phase_input("dev", "st3"), fit_all=True)
    zp, pr = _zip(out, "st3_testpath_on_dev.zip", "st3", s3t, "dev")
    gates["st3_testpath_zip"] = not pr and _p_sane(s3t)
    rep["st3_secs"] = time.time() - t
    log(out, f"[dry] ST3 dev contrast {rep['st3_dev_contrast']:.4f} (ref {ref['st3']}) ({rep['st3_secs']:.0f}s)")
    harness.partial_zip(out)
    # ST2
    s2 = ex.predict_st2(w, c["st2"], "dev", seed=c["st2"]["seed"])
    dv = ex.dev_st2_frame(w)   # the dev input (same row order as s2) with the val gold, as in ex.dev_st2
    rep["st2_dev_logloss_s42"] = metrics.st2_score(dv, s2["p_positive"].to_numpy())
    gates["st2_reproduces"] = abs(rep["st2_dev_logloss_s42"] - ref["st2_s42"]) <= tol
    zp, pr = _zip(out, "st2_dev.zip", "st2", s2, "dev")
    gates["st2_dev_zip"] = not pr and _p_sane(s2)
    s2t = ex.predict_st2(w, c["st2"], "test", seed=c["st2"]["seed"], test=data.phase_input("dev", "st2"), fit_all=True)
    zp, pr = _zip(out, "st2_testpath_on_dev.zip", "st2", s2t, "dev")
    gates["st2_testpath_zip"] = not pr and _p_sane(s2t)
    log(out, f"[dry] ST2 dev log loss s42 {rep['st2_dev_logloss_s42']:.4f} (ref {ref['st2_s42']})")
    harness.partial_zip(out)
    # ST1 floor (C0) on dev: the reproduction, the Codabench-checked zip and the official decoy checks
    c0 = _c0()
    inp, text, mm = ex.predict_st1(w, c0["st1_text"], c0["st1_mm"], "dev", n_jobs=max(1, min(4, os.cpu_count() or 1)))
    s = ex.score_st1_dev(inp, text, mm)
    rep["st1_floor_dev"] = s
    gates["st1_floor_text_reproduces"] = abs(s["f1_text"] - ref["st1_text"]) <= tol
    gates["st1_floor_mm_reproduces"] = abs(s["f1_mm"] - ref["st1_mm"]) <= tol
    gates["st1_floor_decoy"] = bool(s["decoy_p"] < 0.05 and s["decoy_real_wins"] > s["decoy_wrong_wins"])
    gates["st1_floor_text_agreement"] = s["text_agreement"] >= 0.99
    zp, pr = _zip(out, "st1_floor_dev.zip", "st1", {"predictions_text.csv": pd.DataFrame({"id": inp["id"], "label": text}),
                                                    "predictions_multimodal.csv": pd.DataFrame({"id": inp["id"], "label": mm})}, "dev")
    gates["st1_floor_dev_zip"] = not pr
    rep["pairs_gold_free"] = pair_checks(inp, text, mm)
    gates["pair_checks_gold_free"] = (rep["pairs_gold_free"]["text_agreement"] or 0) >= 0.99 and \
        (rep["pairs_gold_free"]["mm_differs_share"] or 0) > 0
    log(out, f"[dry] ST1 floor dev text {s['f1_text']:.4f} mm {s['f1_mm']:.4f} decoy {s['decoy_real_wins']}/{s['decoy_wrong_wins']}")
    rep["gates"] = gates
    (out / "report_ff_dry_s4.json").write_text(json.dumps(rep, indent=1, default=_json))
    ok = all(gates.values())
    harness.heartbeat(f"{'PASS' if ok else 'FAIL'} ff_dry s4: {gates}", out / "ft_progress.log")
    return 0 if ok else 1


def test_st23_session(task, size, out):
    """Sessions 6 (ST3) and 7 (ST2): the C0 floor refit on train+val, predicted for the test file, zip validated."""
    from . import experiments as ex
    c = cfg()
    info = ensure_test_input(task, out)
    w = ex.World()
    test = data.phase_input("test", task)
    rep, gates = {"task": task, "size": size, "sha": git_sha(), "input": info}, {}
    if size == "smoke":   # first rows only (ST3: their images through CLIP); the validator against the smoke rows
        test = test.head(40)
    if task == "st3":
        pred = ex.predict_st3(w, c["st3"], "test", test=test, fit_all=True)
    else:
        pred = ex.predict_st2(w, c["st2"], "test", seed=c["st2"]["seed"], test=test, fit_all=True)
    zp, pr = _zip(out, f"{task}_test.zip" if size == "full" else f"{task}_test_smoke.zip", task, pred, "test",
                  expected=test if size == "smoke" else None)
    rep.update(zip=zp.name, zip_problems=pr, rows=len(pred), p_min=float(pred["p_positive"].min()),
               p_max=float(pred["p_positive"].max()), p_mean_by_language=pred.groupby(pred.columns[-2])["p_positive"]
               .mean().round(4).to_dict())
    gates["zip_valid"] = not pr
    gates["p_sane"] = _p_sane(pred)
    gates["rows_match"] = len(pred) == len(test)
    rep["gates"] = gates
    (out / f"report_ff_{task}_test.json").write_text(json.dumps(rep, indent=1, default=_json))
    ok = all(gates.values())
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} {task} test: {gates}",
                      out / "ft_progress.log")
    return 0 if ok else 1


# ---------------------------------------------------------------- session dispatch
def cmd_session(a):
    k, size, stage = int(a.session), a.size, a.stage
    if k not in STAGE_SESSIONS.get(stage, ()):
        print(f"{stage} has sessions {STAGE_SESSIONS.get(stage)}", file=sys.stderr)
        return 4
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    harness.heartbeat(f"[ff] stage {stage} session {k} size {size} sha {git_sha()}", out / "ft_progress.log")
    try:
        if stage == "ff_fit":
            return fit_session(k, size, out)
        if k == 4:
            return dry_c0_session(size, out)
        if k == 5:
            return st1_session("dev", size, out)
        if k == 6:
            return test_st23_session("st3", size, out)
        if k == 7:
            return test_st23_session("st2", size, out)
        return st1_session("test", size, out)
    except FileNotFoundError as e:
        if "TEST INPUT MISSING" in str(e) or "TEST IMAGES MISSING" in str(e):
            log(out, f"FATAL {e}")
            return 6
        raise


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("env", cmd_env), ("session", cmd_session), ("probes", cmd_probes), ("ftworker", cmd_ftworker)):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--stage", default="ff_fit")
        c.add_argument("--session", default="1")
        c.add_argument("--size", default="full", choices=["smoke", "full"])
        c.add_argument("--fams", default="text,mm")
        c.add_argument("--seeds", default="42")
        c.add_argument("--jobs-file", dest="jobs_file")
        c.add_argument("--base-dir", dest="base_dir", default="")
        c.set_defaults(fn=fn)
    a = p.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
