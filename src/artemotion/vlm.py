"""C3 session 5 (EXPLORATORY): LoRA fine-tune of a small open VLM (Qwen2-VL-2B-Instruct, ungated) as an ST1 classifier.

Design (one seed, one outer fold; cheap enough for one T4 per arm, so both arms run in parallel):
- arms: vlm_mm (painting + caption) on GPU 0 and vlm_text (caption only, same prompt without the image) on GPU 1;
  the pair gives the VLM paradigm's mm-minus-text gain, the decoy gate (vlm_mm) and the text-agreement check (vlm_text).
- data: seed 42, outer fold 0 of the frozen grouped CV (same folds as C0-C2). Training rows = a language-stratified
  sample of the fold's inner-fit paintings (c2.inner_split), one pass, no repetition; 400 inner-validation rows give a
  held-out loss curve (diagnostic). Evaluation = a language-stratified sample of the outer test fold (EVAL_CAP rows per
  language), scored with real and wrong images; the TF-IDF floor (fold 0, computed in-session on the CPU) is scored on
  the SAME rows, so the comparison is paired.
- model: fp16 base weights (T4: no bf16), LoRA r=16 on the language model's q/k/v/o projections (fp32 adapter weights,
  GradScaler), a fp32 linear head on the last token's final hidden state (left padding), cross-entropy over 8 emotions.
- budget: the smoke gate measures seconds per optimiser step and per scored row; the plan (plan.json) sizes the training
  run so that training + scoring end before HARD_STOP with a margin. Training stops early (never crashes) when the
  margin is reached. If the smoke gate fails (download, OOM, NaN, API), plan.json says skip and the arm is skipped.
The result is exploratory (1 seed, 1 fold, sub-sampled): no p-value, no promotion (PROTOCOL change log 2026-12-03).
"""
import inspect
import json
import time
from pathlib import Path

import numpy as np

from . import cv, data, ft, harness

VLM_ID = "Qwen/Qwen2-VL-2B-Instruct"
MIN_PIX, MAX_PIX = 16 * 28 * 28, 64 * 28 * 28   # about 224 x 224 -> at most 64 visual tokens
MAX_VIS_TOKENS = 64      # asserted in the smoke probe (c4-r1 s11 OOM: the cap must be enforced, not assumed)
IMG_SIDE = 224           # images are resized to fit 224 x 224 before the processor (<= MAX_PIX pixels)
MEM_FRACTION = 0.70      # micro-batch chosen so the worst-case train-mode peak stays below 70 % of the GPU
EFFECTIVE_BS = 16        # bs x accum
MAX_TRAIN_ROWS = 40_000
EVAL_CAP = 700           # rows per language in the scored test-fold sample (<= about 19.6k rows)
VAL_ROWS = 400
SEED, FOLD = 42, 0
LR_LORA, LR_HEAD = 1e-4, 1e-3
CONFIGS = ((8, 2, False), (4, 4, False), (4, 4, True))  # c3-r1 only (kept for reference; c4 uses BS_CANDIDATES)
BS_CANDIDATES = (8, 4, 2, 1)   # probed largest first, always with gradient checkpointing, on the LONGEST real rows


def prompt(lang, caption):
    opts = ", ".join(data.EMOTIONS)
    return (f"A viewer wrote this caption about a painting, in {lang}:\n\"{caption}\"\n"
            f"Which emotion did the viewer feel? Options: {opts}.")


def stratified(frame, cap, seed):
    """Up to `cap` rows per language, random but seeded; returns the sampled frame (original index kept)."""
    parts = []
    for i, (_, g) in enumerate(frame.groupby("language", sort=True)):
        k = min(cap, len(g))
        parts.append(g.sample(n=k, random_state=seed + i))
    import pandas as pd
    return pd.concat(parts).sort_index()


def plan_steps(left_s, step_s, n_eval_rows, row_s, accum, bs, max_rows=MAX_TRAIN_ROWS, margin_s=1800, safety=1.3):
    """Number of optimiser steps that fit: training + scoring end margin_s before HARD_STOP (estimates x safety)."""
    eval_s = n_eval_rows * row_s * safety
    train_s = left_s - eval_s - margin_s
    by_time = int(train_s / (step_s * accum * safety)) if train_s > 0 else 0
    return max(0, min(by_time, max_rows // (bs * accum))), eval_s


# ---------------------------------------------------------------- model
class VLM:
    def __init__(self, dev, use_image, ckpt=False):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import Qwen2VLForConditionalGeneration as M
        except ImportError:  # very new or very old transformers
            from transformers import AutoModelForImageTextToText as M
        self.torch, self.dev, self.use_image = torch, dev, use_image
        self.proc = AutoProcessor.from_pretrained(VLM_ID, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
        ip = self.proc.image_processor   # set the pixel cap explicitly (kwargs alone are ignored by some versions)
        ip.min_pixels, ip.max_pixels = MIN_PIX, MAX_PIX
        if isinstance(getattr(ip, "size", None), dict):
            ip.size = dict(ip.size, shortest_edge=MIN_PIX, longest_edge=MAX_PIX)
        self.proc.tokenizer.padding_side = "left"
        self.image_token_id = getattr(self.model_config_probe(), "image_token_id", None)
        try:
            self.model = M.from_pretrained(VLM_ID, torch_dtype=torch.float16, attn_implementation="sdpa")
        except Exception:  # noqa: BLE001
            self.model = M.from_pretrained(VLM_ID, torch_dtype=torch.float16)
        self.model.to(dev)
        if ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.model = get_peft_model(self.model, cfg)
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()   # LoRA weights in fp32 (GradScaler needs fp32 master weights)
        sig = inspect.signature(self.model.get_base_model().forward).parameters
        self.kw = {"logits_to_keep": 1} if "logits_to_keep" in sig else {"num_logits_to_keep": 1} if "num_logits_to_keep" in sig else {}
        self.head = None
        self.images = {}

    @staticmethod
    def model_config_probe():
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(VLM_ID)

    def vis_tokens(self, inputs):
        """Max number of image tokens in any row of a batch (0 for the text arm or an unknown token id)."""
        if self.image_token_id is None or "input_ids" not in inputs:
            return 0
        return int((inputs["input_ids"] == self.image_token_id).sum(1).max().item())

    def image(self, name):
        if name not in self.images:
            from PIL import Image
            im = Image.open(data.root() / "images" / name).convert("RGB")
            im.thumbnail((IMG_SIDE, IMG_SIDE))
            self.images[name] = im
        return self.images[name]

    def batch(self, frame, image_names=None):
        names = frame["image_name"].to_numpy() if image_names is None else np.asarray(image_names)
        texts, imgs = [], []
        for (lg, cap), nm in zip(frame[["language", "caption"]].astype(str).itertuples(index=False), names):
            content = ([{"type": "image"}] if self.use_image else []) + [{"type": "text", "text": prompt(lg, cap)}]
            texts.append(self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                       add_generation_prompt=True))
            if self.use_image:
                imgs.append(self.image(nm))
        enc = self.proc(text=texts, images=imgs if self.use_image else None, padding=True, return_tensors="pt")
        return {k: v.to(self.dev) for k, v in enc.items()}

    def hidden(self, inputs):
        torch = self.torch
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.dev == "cuda"):
            out = self.model(**inputs, output_hidden_states=True, return_dict=True, **self.kw)
        return out.hidden_states[-1][:, -1].float()

    def ensure_head(self, frame):
        if self.head is None:
            with self.torch.no_grad():
                h = self.hidden(self.batch(frame.head(2)))
            self.head = self.torch.nn.Linear(h.shape[-1], len(data.EMOTIONS)).to(self.dev).float()
        return self.head

    def logits(self, inputs):
        return self.head(self.hidden(inputs))

    def predict(self, frame, image_names=None, batch=None, chunk_cb=None, margin_s=300):
        """(len(frame), 8) log-probs; identical (language, caption[, image]) rows are scored once. Checks HARD_STOP
        every batch: when less than margin_s is left it stops and returns NaN rows for what was not scored
        (self.truncated = True), so the caller can save the partial scores instead of being killed mid-scoring."""
        torch = self.torch
        names = frame["image_name"].to_numpy() if image_names is None else np.asarray(image_names)
        key = frame[["language", "caption"]].assign(img=names if self.use_image else "")
        first, inv = ft.unique_keys(key, ["language", "caption", "img"])
        sub, sub_names = frame.iloc[first], names[first]
        order = np.argsort(sub["caption"].astype(str).str.len().to_numpy(), kind="stable")
        out = np.full((len(sub), len(data.EMOTIONS)), np.nan, dtype="float32")
        self.truncated = False
        batch = batch or getattr(self, "eval_bs", 8)
        self.model.eval()
        with torch.no_grad():
            s, i = 0, 0
            while s < len(order):
                try:
                    harness.check_deadline(margin_s)
                except harness.Deadline:
                    self.truncated = True
                    break
                b = order[s:s + batch]
                try:
                    out[b] = torch.log_softmax(self.logits(self.batch(sub.iloc[b], sub_names[b])), -1).cpu().numpy()
                except Exception as e:  # noqa: BLE001  one OOM fallback per call: halve the scoring batch
                    if not is_oom(e) or batch == 1:
                        raise
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    self.eval_bs = batch
                    continue
                s += len(b)
                if chunk_cb and i % 100 == 0:
                    chunk_cb(s, len(order))
                i += 1
        self.model.train()
        return out[inv]

    def trainable(self):
        return [p for p in self.model.parameters() if p.requires_grad] + list(self.head.parameters())


def free(obj):
    import gc
    import torch
    del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- data
def fold_frames(w):
    """(train sample pool, inner-val rows, scored test sample, full outer fit rows) for seed 42 / fold 0."""
    from . import c2
    tr, _ = w.train_val(w.rows1)
    trp, tep = list(cv.painting_folds(tr["painting"], SEED))[FOLD]
    outer_fit = tr[tr["painting"].isin(trp)]
    fit_p, val_p = c2.inner_split(trp, SEED, FOLD)
    pool = outer_fit[outer_fit["painting"].isin(fit_p)]
    val = outer_fit[outer_fit["painting"].isin(val_p)].sample(n=VAL_ROWS, random_state=SEED)
    test = stratified(tr[tr["painting"].isin(tep)], EVAL_CAP, SEED)
    return tr, pool, val, test, outer_fit


# ---------------------------------------------------------------- smoke + plan
def is_oom(e):
    return "out of memory" in str(e).lower() or type(e).__name__ in ("OutOfMemoryError",)


def longest_rows(frame, n, proc_tok=None):
    """The n rows with the longest prompts (caption length in characters as the proxy, or tokens when a tokenizer is
    given): the worst case for activation memory."""
    lens = frame["caption"].astype(str).str.len().to_numpy()
    if proc_tok is not None:
        lens = np.array([len(proc_tok(prompt(lg, c))["input_ids"]) for lg, c in
                         frame[["language", "caption"]].astype(str).itertuples(index=False)])
    return frame.iloc[np.argsort(-lens, kind="stable")[:n]]


def pick_bs(peaks, total_gb, fraction=MEM_FRACTION):
    """Largest probed micro-batch whose peak stays below fraction x GPU memory (None when none does)."""
    ok = [bs for bs, pk in peaks.items() if pk is not None and pk <= fraction * total_gb]
    return max(ok) if ok else None


def smoke(out, w):
    """c4-r2: memory and speed probe for vlm_mm on GPU 0 at the REAL worst case: the longest prompts of the training
    pool and of the scored test sample, real images through the capped processor (<= MAX_VIS_TOKENS visual tokens,
    asserted), TRAIN mode with gradient checkpointing. Each micro-batch in BS_CANDIDATES is probed (largest first,
    2 optimiser steps); the largest whose peak stays below MEM_FRACTION of the GPU is chosen (accum = 16 / bs).
    Then 48 rows are scored with real and wrong images at the chosen scoring batch. Writes plan.json; never raises."""
    import torch
    out = Path(out)
    d = out / "vlm"
    d.mkdir(parents=True, exist_ok=True)
    plan = {"model": VLM_ID, "skip": None, "tried": [], "ckpt": True}
    try:
        from peft import LoraConfig, get_peft_model  # noqa: F401,F811  (the import itself is the check)
    except Exception as e:  # noqa: BLE001
        plan["skip"] = f"peft unavailable: {e}"
        (d / "plan.json").write_text(json.dumps(plan, indent=1))
        return plan
    m = None
    try:
        tr, pool, val, test, _ = fold_frames(w)
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        m = VLM("cuda", True, ckpt=True)
        tok = m.proc.tokenizer
        worst = longest_rows(pd_concat([longest_rows(pool, 400), longest_rows(test, 400)]), 2 * max(BS_CANDIDATES), tok)
        plan["worst_prompt_tokens"] = int(len(tok(prompt(*worst[["language", "caption"]].astype(str).iloc[0]))["input_ids"]))
        m.ensure_head(pool)
        opt = torch.optim.AdamW(m.trainable(), lr=1e-5)
        scaler = torch.amp.GradScaler("cuda")
        m.model.train()
        peaks, step_s = {}, {}
        for bs in BS_CANDIDATES:
            rows = worst.iloc[:bs]
            y = torch.tensor(rows["emotion"].map(data.EMOTIONS.index).to_numpy(), device="cuda")
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(2):
                    t = time.time()
                    inp = m.batch(rows)
                    vt = m.vis_tokens(inp)
                    assert vt <= MAX_VIS_TOKENS + 8, f"{vt} visual tokens per image > cap {MAX_VIS_TOKENS}"
                    loss = torch.nn.functional.cross_entropy(m.logits(inp), y)
                    assert torch.isfinite(loss), "non-finite loss"
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    times.append(time.time() - t)
                peaks[bs] = torch.cuda.max_memory_allocated() / 2 ** 30
                step_s[bs] = times[-1]
                plan["tried"].append({"bs": bs, "ok": True, "peak_gb": peaks[bs], "vis_tokens": vt,
                                      "seq_len": int(inp["input_ids"].shape[1]), "step_s": times[-1]})
            except Exception as e:  # noqa: BLE001
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                plan["tried"].append({"bs": bs, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                if not is_oom(e):
                    raise
                peaks[bs] = None
        bs = pick_bs(peaks, total_gb)
        if bs is None:
            raise RuntimeError(f"no micro-batch fits {MEM_FRACTION:.0%} of {total_gb:.1f} GB: {peaks}")
        accum = max(1, EFFECTIVE_BS // bs)
        m.eval_bs = 2 * bs
        t = time.time()
        probe = longest_rows(test, 48)
        lp = m.predict(probe)
        row_s = (time.time() - t) / 48
        assert lp.shape == (48, 8) and np.isfinite(lp).all(), "bad VLM predictions"
        from . import experiments as ex
        lpw = m.predict(probe, ex.wrong_images(probe, w.image, 0))
        assert np.isfinite(lpw).all(), "bad wrong-image predictions"
        plan.update(bs=bs, accum=accum, eval_bs=m.eval_bs, step_s=step_s[bs], row_s_mm=row_s, total_gb=total_gb,
                    peak_gb=peaks[bs], peaks=peaks)
    except Exception as e:  # noqa: BLE001
        plan["skip"] = f"smoke failed: {type(e).__name__}: {str(e)[:400]}"
    finally:
        if m is not None:
            free(m)
    if not plan.get("skip"):
        left = harness.seconds_left() - 600   # setup of the two arms after the smoke
        n_eval = len(test)
        # the mm arm scores real + wrong images; the text arm is faster (no image tokens), sized by the mm arm
        steps, eval_s = plan_steps(left, plan["step_s"], 2 * n_eval, plan["row_s_mm"], plan["accum"], plan["bs"])
        plan.update(steps=steps, n_eval_rows=n_eval, eval_est_s=eval_s, train_rows=steps * plan["bs"] * plan["accum"])
        if steps < 300:
            plan["skip"] = f"only {steps} optimiser steps fit before HARD_STOP"
    (d / "plan.json").write_text(json.dumps(plan, indent=1, default=float))
    ft._log(out, f"[vlm smoke] {json.dumps(plan, default=float)[:800]}")
    return plan


def pd_concat(frames):
    import pandas as pd
    return pd.concat(frames)


# ---------------------------------------------------------------- one arm
def run_arm(out, arm):
    """Train and score one arm (vlm_mm or vlm_text) on this process's GPU according to plan.json."""
    import torch
    from . import experiments as ex
    out = Path(out)
    d = out / "vlm" / arm
    d.mkdir(parents=True, exist_ok=True)
    log = out / "ft_progress.log"
    plan = json.loads((out / "vlm" / "plan.json").read_text())
    if plan.get("skip"):
        (d / "SKIPPED.txt").write_text(str(plan["skip"]) + "\n")
        harness.heartbeat(f"[{arm}] skipped: {plan['skip']}", log)
        return
    if (d / f"s{SEED}_f{FOLD}.npz").exists():
        return
    use_image = arm == "vlm_mm"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    lang_of = {lg: i for i, lg in enumerate(langs)}
    tr, pool, val, test, outer_fit = fold_frames(w)
    bs, accum, steps = plan["bs"], plan["accum"], plan["steps"]
    n_rows = steps * bs * accum
    per_lang = int(np.ceil(n_rows / len(langs)))
    train = stratified(pool, per_lang, SEED).sample(frac=1.0, random_state=SEED)  # shuffled
    n_rows = min(n_rows, len(train))
    train = train.iloc[:n_rows]
    m = VLM("cuda", use_image, True)   # gradient checkpointing always on (c4-r2)
    m.eval_bs = plan.get("eval_bs", 2 * bs)
    m.ensure_head(train)
    lora = [p for p in m.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": LR_LORA}, {"params": list(m.head.parameters()), "lr": LR_HEAD}],
                            weight_decay=0.01)
    total = max(1, n_rows // (bs * accum))
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda")
    y = torch.tensor(train["emotion"].map(data.EMOTIONS.index).to_numpy())
    yv = val["emotion"].map(data.EMOTIONS.index).to_numpy()
    hist = {"step": [], "train_loss": [], "val_loss": []}
    reserve = plan["eval_est_s"] * (1.0 if use_image else 0.6) + 900
    t0, run_loss, bad, step = time.time(), [], 0, 0
    stopped = None
    m.model.train()
    oom_fallback = None
    s, bi = 0, 0
    while s < n_rows:
        if harness.seconds_left() < reserve:
            stopped = f"time margin reached at micro-batch {bi} (step {step}/{total})"
            break
        b = slice(s, s + bs)
        try:
            loss = torch.nn.functional.cross_entropy(m.logits(m.batch(train.iloc[b])), y[b].cuda())
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
        except Exception as e:  # noqa: BLE001  ONE fallback on OOM: halve the micro-batch, double accumulation
            if not is_oom(e) or oom_fallback is not None or bs == 1:
                raise
            opt.zero_grad(set_to_none=True)
            loss = None
            free(None)
            bs, accum = max(1, bs // 2), accum * 2
            m.eval_bs = max(1, m.eval_bs // 2)
            oom_fallback = {"at_micro_batch": bi, "new_bs": bs, "new_accum": accum}
            harness.heartbeat(f"[{arm}] OOM at micro-batch {bi}: falling back to bs {bs} x accum {accum}", log)
            continue
        s += bs
        bi += 1
        if not torch.isfinite(loss):
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad > 20:
                stopped = "non-finite loss more than 20 times"
                break
            continue
        run_loss.append(float(loss.item()))
        if bi % accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.trainable(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 100 == 0:
                harness.heartbeat(f"[{arm}] step {step}/{total} loss {np.mean(run_loss[-100:]):.4f} ({time.time() - t0:.0f}s)", log)
            if step % max(1, total // 4) == 0 or step == total:
                vl = m.predict(val)
                hist["step"].append(step)
                hist["train_loss"].append(float(np.mean(run_loss[-200:])))
                hist["val_loss"].append(float(-vl[np.arange(len(yv)), yv].mean()))
                (d / "history.json").write_text(json.dumps(hist, indent=1))
                harness.partial_zip(out)
    meta = {"arm": arm, "seed": SEED, "fold": FOLD, "oom_fallback": oom_fallback, "steps_done": step, "steps_planned": total, "train_rows_seen": step * bs * accum,
            "train_secs": time.time() - t0, "stopped": stopped, "non_finite": bad, "plan": plan, "history": hist}
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    harness.heartbeat(f"[{arm}] training done ({step} steps); scoring {len(test)} rows", log)
    cb = lambda s, n: harness.heartbeat(f"[{arm}] scoring {s}/{n}", log)
    t1 = time.time()
    lp = m.predict(test, chunk_cb=cb)
    meta["real_truncated"] = bool(m.truncated)
    np.savez(d / "real_logp.npz", idx=test.index.to_numpy(), logp=lp)
    harness.partial_zip(out)
    wrong = ex.wrong_images(test, w.image, SEED)
    lpw = np.full_like(lp, np.nan)
    if not m.truncated:
        if use_image:
            lpw = m.predict(test, wrong, chunk_cb=cb)
        else:  # text-agreement check on a 2000-row sample (the text arm ignores the image by construction)
            k = min(2000, len(test))
            lpw[:k] = m.predict(test.iloc[:k], wrong[:k])
        meta["wrong_truncated"] = bool(m.truncated)
    meta["score_secs"] = time.time() - t1
    keep = np.isfinite(lp).all(1)   # rows scored before HARD_STOP (all of them unless the deadline cut scoring)
    meta["rows_scored"], meta["rows_planned"] = int(keep.sum()), int(len(test))
    test, lp, lpw = test[keep], lp[keep], lpw[keep]
    prior = ft.log_prior_matrix(outer_fit, langs)
    ft._atomic_npz(d / f"s{SEED}_f{FOLD}.npz", idx=test.index.to_numpy(), lang_idx=test["language"].map(lang_of).to_numpy(),
                   log_prior=prior, logp=lp, logp_wrong=lpw)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    harness.heartbeat(f"[{arm}] done", log)
    harness.partial_zip(out)


def report(out, w):
    """Paired comparison on the scored rows: VLM arms vs the TF-IDF floor (fold 0), decoy gate, text agreement,
    per-language F1, a NON-nested blend curve with the floor (exploratory, one fold: no nested choice possible)."""
    from . import blend, c2
    out = Path(out)
    tr, _ = w.train_val(w.rows1)
    rep = {"model": VLM_ID, "seed": SEED, "fold": FOLD, "exploratory": True, "arms": {}}
    try:
        rep["plan"] = json.loads((out / "vlm" / "plan.json").read_text())
    except Exception:  # noqa: BLE001
        rep["plan"] = None
    floors = {}
    for fam in ("text", "mm"):
        p = c2.floordir(out, fam) / f"s{SEED}_f{FOLD}.npz"
        if p.exists():
            z = np.load(p)
            floors[fam] = {"pos": {int(i): k for k, i in enumerate(z["idx"])}, "logp": z["logp"], "logp_wrong": z["logp_wrong"],
                           "prior": z["log_prior"][z["lang_idx"]]}
    for arm, fam in (("vlm_mm", "mm"), ("vlm_text", "text")):
        p = out / "vlm" / arm / f"s{SEED}_f{FOLD}.npz"
        if not p.exists():
            rep["arms"][arm] = {"missing": True}
            continue
        z = np.load(p)
        gold = tr.loc[z["idx"]]
        prior = z["log_prior"][z["lang_idx"]]
        pred = blend.decide_rows(z["logp"], prior)
        e = {"n_rows": int(len(gold)), "f1_tau0.5": blend.f1_of(gold, pred)}
        try:
            e["meta"] = {k: v for k, v in json.loads((out / "vlm" / arm / "meta.json").read_text()).items() if k != "plan"}
        except Exception:  # noqa: BLE001
            pass
        ok = ~np.isnan(z["logp_wrong"]).any(1)
        pw = blend.decide_rows(np.nan_to_num(z["logp_wrong"]), prior)
        if fam == "mm" and ok.any():   # decoy gate on the rows whose wrong-image pass was scored
            a, b, pv = blend.decoy_wins(gold[ok], pred[ok], pw[ok])
            e["decoy_gate"] = {"real_wins": a, "wrong_wins": b, "p": pv, "n_rows": int(ok.sum()),
                               "f1_wrong_images": blend.f1_of(gold[ok], pw[ok]), "pass": bool(pv < 0.05 and a > b)}
        elif fam == "mm":
            e["decoy_gate"] = {"missing": "wrong-image pass not scored before HARD_STOP"}
        else:
            e["text_agreement_sample"] = {"n": int(ok.sum()), "agreement": float((pred[ok] == pw[ok]).mean()) if ok.any() else None}
        if fam in floors:
            fl = floors[fam]
            pos = np.array([fl["pos"][int(i)] for i in z["idx"]])
            flp = fl["logp"][pos]
            e["floor_same_rows_f1"] = blend.f1_of(gold, blend.decide_rows(flp, prior))
            e["gain_vs_floor"] = e["f1_tau0.5"] - e["floor_same_rows_f1"]
            e["blend_curve_nonnested"] = {str(wt): blend.f1_of(gold, blend.decide_rows(blend.blend_logp(z["logp"], flp, wt), prior))
                                          for wt in blend.GRID}
        per = gold.assign(pred=[data.EMOTIONS[i] for i in pred])
        from . import metrics
        e["f1_per_language"] = {lg: metrics.macro_f1(g["emotion"], g["pred"]) for lg, g in per.groupby("language")}
        rep["arms"][arm] = e
    a, b = rep["arms"].get("vlm_mm", {}), rep["arms"].get("vlm_text", {})
    if "f1_tau0.5" in a and "f1_tau0.5" in b:
        rep["mm_minus_text"] = a["f1_tau0.5"] - b["f1_tau0.5"]
    (out / "report_vlm.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep
