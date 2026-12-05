"""C5-r2: decoder LLMs as ST1 classifiers (EXPLORATORY screen, PROPOSAL-v2 §4 r2) and the few-shot prompting row.

Classifier (QLoRA head): base weights 4-bit NF4 (double quant) with fp16 compute (T4: no bf16), LoRA r=16 / alpha 32
on every linear layer of the decoder (fp32 adapter weights, GradScaler), non-reentrant gradient checkpointing, a fp32
8-way linear head on the LAST real token's final hidden state (right padding, index = attention length - 1), 1 epoch,
cross-entropy. Prompt = "Language: <lang>\\nCaption: <caption NFC>\\nEmotion of the viewer:", at most MAX_LEN tokens (the
caption is truncated, the prefix and suffix never). An optional LARE anchor term (r3) is supported but not scheduled.

Budget (K3): every job is capped at JOB_CAP_S (3.75 h) by subsampling the fit rows, stratified by language, the same
cap for every LLM. The memory probe runs in TRAIN mode on the LONGEST prompts at each candidate micro-batch (c4-r2-s11
lesson) and measures tokens/s; plan_rows() turns it into a row count (logged in each job's json).

Few-shot row: the same model family loaded for scoring only (4-bit), 8 same-language shots retrieved by e5 cosine
from the fit rows, letter options A-H, the assistant turn prefilled with "Answer:"; the score is the next-token
distribution over the 8 letters (with and without a leading space). The smoke fails if the mean probability mass on
the valid letters is < 0.5 (hardening rule 6).
"""
import json
import time
from pathlib import Path

import numpy as np

from . import data, ft, harness, lare

LLMS = {"qwen3_8b": "Qwen/Qwen3-8B", "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
        "ayaexp_8b": "CohereLabs/aya-expanse-8b", "tinyaya": "CohereLabs/tiny-aya-global"}
MAX_LEN = 256
JOB_CAP_S = 3.75 * 3600
BS_CANDIDATES = (8, 4, 2, 1)
EFFECTIVE_BS = 16
MEM_FRACTION = 0.70
LR_LORA, LR_HEAD = 1e-4, 1e-3
PREFIX, SUFFIX = "Language: {lang}\nCaption: ", "\nEmotion of the viewer:"
LETTERS = "ABCDEFGH"
MIN_VALID_MASS = 0.5


# ---------------------------------------------------------------- pure helpers (unit-tested)
def build_ids(pre_ids, cap_ids, suf_ids, bos, max_len=MAX_LEN):
    """bos + prefix + caption (truncated) + suffix, never longer than max_len; the suffix is always kept."""
    room = max_len - len(bos) - len(pre_ids) - len(suf_ids)
    if room < 1:
        raise ValueError("prompt template longer than max_len")
    return list(bos) + list(pre_ids) + list(cap_ids)[:room] + list(suf_ids)


def special_prefix(tok, probe="Caption: a painting"):
    """The ids the tokenizer itself puts BEFORE a text with add_special_tokens=True (e.g. Llama-3 <|begin_of_text|>,
    Cohere <BOS_TOKEN>; nothing for Qwen3). Replaces the `getattr(tok, 'add_bos_token', True)` heuristic: under
    transformers 5 a tokenizer can add its BOS through its post-processor while `add_bos_token` reads False, so the
    model would see prompts without the BOS it was trained with."""
    a = list(tok(probe, add_special_tokens=True)["input_ids"])
    b = list(tok(probe, add_special_tokens=False)["input_ids"])
    for i in range(len(a) - len(b) + 1):
        if a[i:i + len(b)] == b:
            return a[:i]
    raise ValueError("special_prefix: the plain encoding is not inside the special-token encoding")


DIVERGE_AFTER = 100          # optimiser steps after the warmup at which a full LLM job checks its running loss
DIVERGE_MAX = float(np.log(8))   # running loss (last 200 micro-batches) must be below uniform (ln 8) by then


def diverged(losses, step, warm, max_steps=None, after=None, limit=None):
    """Early K4 for full LLM jobs (smoke / max_steps runs are never judged): at optimiser step warm + after, the mean
    of the last 200 micro-batch losses must be < ln 8, else the job stops as FAILED_TRAINING instead of burning the
    3.75 h cap (tiny-aya, the only LLM that trained in c5-r2: first-50 loss 2.2-2.4, 1.12 at step 1000)."""
    after = DIVERGE_AFTER if after is None else after
    limit = DIVERGE_MAX if limit is None else limit
    if max_steps is not None or step != warm + after or not losses:
        return None
    m = float(np.mean(losses[-200:]))
    return f"running loss {m:.4f} >= {limit:.4f} (ln 8) at step {step}" if m >= limit else None


def expected_padded_tokens(lengths, bs, n_draws=300, seed=0):
    """Mean padded tokens per random micro-batch (bs x the batch's max length), by simulation."""
    L = np.asarray(lengths)
    rng = np.random.default_rng(seed)
    mx = [L[rng.integers(0, len(L), bs)].max() for _ in range(n_draws)]
    return float(np.mean(mx)) * bs


def plan_rows(n_fit, cap_s, load_s, pred_rows, row_s, tok_s, padded_per_micro, bs, accum, margin_s=600, safety=1.3):
    """Training rows that fit in the job cap: cap - load - prediction (x safety) - margin, at the measured tokens/s.
    Returns (rows, details). rows is a multiple of bs x accum, at most n_fit (one epoch)."""
    pred_s = pred_rows * row_s * safety
    train_s = cap_s - load_s - pred_s - margin_s
    micro_s = padded_per_micro / max(tok_s, 1e-9) * safety
    n_micro = int(train_s / micro_s) if train_s > 0 else 0
    unit = bs * accum
    rows = min(n_fit, (n_micro * bs) // unit * unit)
    return max(0, rows), {"train_s_budget": train_s, "pred_s_est": pred_s, "micro_s_est": micro_s, "n_micro": n_micro}


def stratified_subsample(frame, n_rows, seed):
    """n_rows of frame, the same fraction from every language (seeded); all rows when n_rows >= len(frame)."""
    if n_rows >= len(frame):
        return frame
    frac = n_rows / len(frame)
    parts = [g.sample(n=max(1, int(round(frac * len(g)))), random_state=seed + i)
             for i, (_, g) in enumerate(frame.groupby("language", sort=True))]
    import pandas as pd
    return pd.concat(parts)


def pick_bs(peaks, total_gb, fraction=MEM_FRACTION):
    ok = [bs for bs, pk in peaks.items() if pk is not None and pk <= fraction * total_gb]
    return max(ok) if ok else None


def is_oom(e):
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def letter_scores(logits_row, letter_ids):
    """(8,) log-probs over the letters (renormalised) and the raw probability mass on them. letter_ids: list of 8
    lists of token ids (variants such as 'A' and ' A')."""
    z = np.asarray(logits_row, float)
    lp = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
    per = np.array([np.logaddexp.reduce(lp[ids]) for ids in letter_ids])
    mass = float(np.exp(per).sum())
    return per - np.logaddexp.reduce(per), mass


# ---------------------------------------------------------------- model
def bnb_config():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                              bnb_4bit_use_double_quant=True)


class LLMCls:
    def __init__(self, hf_id, n_lang, anchor=False):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.hf, self.dev = torch, hf_id, "cuda"
        t = time.time()
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModel.from_pretrained(hf_id, quantization_config=bnb_config(), torch_dtype=torch.float16,
                                          device_map={"": 0})
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", bias="none")
        self.model = get_peft_model(model, cfg)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()   # fp32 LoRA weights (GradScaler needs fp32 master weights)
        hdim = model.config.hidden_size
        self.head = torch.nn.Linear(hdim, len(data.EMOTIONS)).to(self.dev).float()
        self.anchor = bool(anchor)
        if self.anchor:   # LLM-LARE (r3): zero head, per-language beta and bias as in lare.make_net
            torch.nn.init.zeros_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)
            self.beta_raw = torch.nn.Parameter(torch.full((n_lang,), lare.softplus_inv(lare.BETA_INIT), device=self.dev))
            self.bias_lang = torch.nn.Parameter(torch.zeros(n_lang, len(data.EMOTIONS), device=self.dev))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.bos = special_prefix(self.tok)   # what the tokenizer adds itself (BOS or nothing); logged in the plan
        self.suf = self.tok(SUFFIX, add_special_tokens=False)["input_ids"]
        self.load_s = time.time() - t
        self._pre = {}

    def ids(self, lang, caption):
        if lang not in self._pre:
            self._pre[lang] = self.tok(PREFIX.format(lang=lang), add_special_tokens=False)["input_ids"]
        cap = self.tok(lare.nfc(caption), add_special_tokens=False)["input_ids"]
        return build_ids(self._pre[lang], cap, self.suf, self.bos)

    def encode(self, frame):
        return [self.ids(lg, c) for lg, c in frame[["language", "caption"]].astype(str).itertuples(index=False)]

    def collate(self, seqs):
        torch = self.torch
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        return ids.to(self.dev), att.to(self.dev)

    def logits(self, seqs, lang=None, anchor=None):
        torch = self.torch
        ids, att = self.collate(seqs)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            hs = self.model(input_ids=ids, attention_mask=att).last_hidden_state
        pos = att.sum(1) - 1
        h = hs[torch.arange(len(seqs), device=self.dev), pos].float()
        z = self.head(h)
        if self.anchor:
            beta = torch.clamp(torch.nn.functional.softplus(self.beta_raw), 0.0, lare.BETA_MAX)
            z = z + beta[lang].unsqueeze(-1) * anchor.float() + self.bias_lang[lang]
        return z

    def trainable(self):
        ps = [p for p in self.model.parameters() if p.requires_grad] + list(self.head.parameters())
        return ps + ([self.beta_raw, self.bias_lang] if self.anchor else [])

    def probe(self, seqs_longest, total_gb, steps=2):
        """Train-mode memory/speed probe on the longest prompts for each candidate micro-batch."""
        torch = self.torch
        opt = torch.optim.AdamW(self.trainable(), lr=0.0, weight_decay=0.0)   # states allocated, weights unchanged
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        self.model.train()
        peaks, tried = {}, []
        y_all = torch.zeros(max(BS_CANDIDATES), dtype=torch.long, device=self.dev)
        for bs in BS_CANDIDATES:
            seqs = seqs_longest[:bs]
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(steps):
                    t = time.time()
                    loss = torch.nn.functional.cross_entropy(self.logits(seqs), y_all[:bs])
                    assert torch.isfinite(loss), "non-finite probe loss"
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0
                                  for p in self.model.parameters() if p.requires_grad)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    times.append(time.time() - t)
                assert grad_ok, "LoRA weights received no gradient (checkpointing?)"
                peaks[bs] = torch.cuda.max_memory_allocated() / 2 ** 30
                T = max(len(s) for s in seqs)
                tried.append({"bs": bs, "ok": True, "peak_gb": peaks[bs], "seq_len": T, "step_s": times[-1],
                              "tok_s": bs * T / max(times[-1], 1e-6)})
            except Exception as e:  # noqa: BLE001
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                tried.append({"bs": bs, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                if not is_oom(e):
                    raise
                peaks[bs] = None
        del opt
        bs = pick_bs(peaks, total_gb)
        if bs is None:
            raise RuntimeError(f"no micro-batch fits {MEM_FRACTION:.0%} of {total_gb:.1f} GB: {tried}")
        rec = next(t for t in tried if t.get("bs") == bs and t["ok"])
        return {"bs": bs, "accum": max(1, EFFECTIVE_BS // bs), "tok_s": rec["tok_s"], "peak_gb": rec["peak_gb"],
                "tried": tried, "total_gb": total_gb, "load_s": self.load_s}

    def fit(self, seqs, y, bs, accum, stop_at, seed, log=None, lang=None, anchor=None, max_steps=None):
        """One epoch over seqs (already subsampled and shuffled); stops at the epoch end, max_steps, or wall time
        stop_at. Returns stats (epoch loss of the last 200 micro-batches, steps, stopped)."""
        torch = self.torch
        torch.manual_seed(seed)
        opt = torch.optim.AdamW([{"params": [p for p in self.model.parameters() if p.requires_grad], "lr": LR_LORA},
                                 {"params": list(self.head.parameters()), "lr": LR_HEAD}] +
                                ([{"params": [self.beta_raw, self.bias_lang], "lr": LR_HEAD, "weight_decay": 0.0}]
                                 if self.anchor else []), weight_decay=0.01)
        n = len(seqs)
        total = max(1, n // (bs * accum)) if max_steps is None else max_steps
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        yt = torch.tensor(np.asarray(y), device=self.dev)
        self.model.train()
        losses, bad, step, bi, t0, stopped, grad_ok = [], 0, 0, 0, time.time(), None, False
        for s in range(0, n, bs):
            if step >= total:
                break
            if time.time() > stop_at:
                stopped = f"job cap reached at micro-batch {bi} (step {step}/{total})"
                break
            if bi % 50 == 0:
                harness.check_deadline(600)
            sl = slice(s, s + bs)
            la = torch.tensor(lang[sl], device=self.dev) if self.anchor else None
            an = torch.tensor(anchor[sl], device=self.dev) if self.anchor else None
            loss = torch.nn.functional.cross_entropy(self.logits(seqs[sl], la, an), yt[sl])
            bi += 1
            if not torch.isfinite(loss):
                bad += 1
                opt.zero_grad(set_to_none=True)
                if bad > 20:
                    raise FloatingPointError("LLM loss non-finite more than 20 times")
                continue
            losses.append(float(loss.item()))
            scaler.scale(loss / accum).backward()
            if bi % accum == 0:
                scaler.unscale_(opt)
                if not grad_ok and step < 50:
                    grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0
                                  for p in self.model.parameters() if p.requires_grad)
                torch.nn.utils.clip_grad_norm_(self.trainable(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                why = diverged(losses, step, warm, max_steps)
                if why:
                    raise RuntimeError(f"FAILED_TRAINING: {why}")
                if step % 100 == 0:
                    harness.heartbeat(f"[llm] step {step}/{total} loss {np.mean(losses[-200:]):.4f} ({time.time() - t0:.0f}s)", log)
        del opt
        return {"epoch_loss": [float(np.mean(losses[-200:])) if losses else float("nan")],
                "first_loss": float(np.mean(losses[:50])) if losses else float("nan"), "steps": step,
                "steps_planned": total, "nonfinite_batches": bad, "secs": time.time() - t0, "stopped": stopped,
                "enc_grad_ok": grad_ok, "rows_seen": min(n, bi * bs)}

    def predict(self, frame, bs=16, lang_of=None, anchor=None):
        """(len(frame), 8) log-probs; identical (language, caption) rows are scored once; halves bs on OOM."""
        torch = self.torch
        first, inv = ft.unique_keys(frame[["language", "caption"]].astype(str), ["language", "caption"])
        sub = frame.iloc[first]
        seqs = self.encode(sub)
        order = np.argsort([len(s) for s in seqs], kind="stable")
        out = np.full((len(sub), len(data.EMOTIONS)), np.nan, dtype="float32")
        li = sub["language"].map(lang_of).to_numpy() if self.anchor else None
        an = np.asarray(anchor, "float32")[first] if self.anchor else None
        self.model.eval()
        s = 0
        with torch.no_grad():
            while s < len(order):
                harness.check_deadline(120)
                b = order[s:s + bs]
                try:
                    z = self.logits([seqs[i] for i in b],
                                    torch.tensor(li[b], device=self.dev) if self.anchor else None,
                                    torch.tensor(an[b], device=self.dev) if self.anchor else None)
                    out[b] = torch.log_softmax(z.float(), -1).cpu().numpy()
                except Exception as e:  # noqa: BLE001
                    if not is_oom(e) or bs == 1:
                        raise
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                s += len(b)
        self.model.train()
        return out[inv]


def free(obj):
    import gc
    import torch
    del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- few-shot prompting (scoring only)
def fewshot_prompt(lang, caption, shots):
    opts = "\n".join(f"{LETTERS[i]}) {e}" for i, e in enumerate(data.EMOTIONS))
    head = (f"A viewer wrote a caption about a painting, in {lang}. Which emotion did the viewer feel?\nOptions:\n{opts}\n"
            "Reply with the letter only.\n\n")
    body = "".join(f"Caption: {c}\nAnswer: {LETTERS[data.EMOTIONS.index(e)]}\n\n" for c, e in shots)
    return head + body + f"Caption: {caption}"


class FewShot:
    def __init__(self, hf_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, quantization_config=bnb_config(),
                                                          torch_dtype=torch.float16, device_map={"": 0}).eval()
        self.letter_ids = []
        for L in LETTERS:
            v = {self.tok(x, add_special_tokens=False)["input_ids"][0] for x in (L, " " + L)}
            self.letter_ids.append(sorted(v))
        flat = [i for v in self.letter_ids for i in v]
        if len(set(flat)) != len(flat):
            raise RuntimeError("letter token ids collide")

    def text(self, lang, caption, shots, max_cap_tokens=256, max_shot_tokens=96):
        cut = lambda s, k: self.tok.decode(self.tok(lare.nfc(s), add_special_tokens=False)["input_ids"][:k])
        user = fewshot_prompt(lang, cut(caption, max_cap_tokens), [(cut(c, max_shot_tokens), e) for c, e in shots])
        msgs = [{"role": "user", "content": user}]
        try:
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            t = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return t + "Answer:"

    def score(self, texts, bs=4):
        """(n, 8) letter log-probs and (n,) valid mass, texts scored in length order."""
        torch = self.torch
        enc = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        order = np.argsort([len(e) for e in enc], kind="stable")
        out = np.zeros((len(texts), 8))
        mass = np.zeros(len(texts))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            s = 0
            while s < len(order):
                harness.check_deadline(120)
                b = order[s:s + bs]
                L = max(len(enc[i]) for i in b)
                ids = torch.full((len(b), L), pad, dtype=torch.long)
                att = torch.zeros((len(b), L), dtype=torch.long)
                for r, i in enumerate(b):   # left padding: the next-token position is the last column
                    ids[r, L - len(enc[i]):] = torch.tensor(enc[i])
                    att[r, L - len(enc[i]):] = 1
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        lg = self.model(input_ids=ids.cuda(), attention_mask=att.cuda(), logits_to_keep=1).logits[:, -1]
                except TypeError:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        lg = self.model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits[:, -1]
                except Exception as e:  # noqa: BLE001
                    if not is_oom(e) or bs == 1:
                        raise
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                lg = lg.float().cpu().numpy()
                for r, i in enumerate(b):
                    out[i], mass[i] = letter_scores(lg[r], self.letter_ids)
                s += len(b)
        return out, mass


def retrieve_shots(q_emb, q_lang, pool_emb, pool_lang, pool_cap, pool_emo, k=8):
    """For each query row, the k most similar pool rows of the same language (cosine; embeddings L2-normalised).
    Returns a list of [(caption, emotion)] per query."""
    out = []
    by_lang = {}
    for lg in np.unique(q_lang):
        by_lang[lg] = np.where(pool_lang == lg)[0]
    for i in range(len(q_emb)):
        cand = by_lang[q_lang[i]]
        sims = pool_emb[cand] @ q_emb[i]
        top = cand[np.argsort(-sims, kind="stable")[:k]]
        out.append([(pool_cap[j], pool_emo[j]) for j in top])
    return out


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float))

