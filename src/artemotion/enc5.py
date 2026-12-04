"""C5 encoder cells: plain CE or LARE fine-tune of one HF encoder at the arm's max_len, NFC text (PROPOSAL-v2 §2
shared recipe: C1 large optimiser config lr 1.2e-5 encoder / 3e-4 head, beta, b; 3 epochs; bs 32 x accum 2; fp16
autocast; random batches; non-reentrant gradient checkpointing for the large backbones).

Differences from ft.Runner (C1/C4), all set before any c5 result:
- NFC normalisation of every caption before tokenizing (+ U+200B/U+200C stripping for the monolingual BERT-style
  models); max_len per arm (96 XLM-R family / Glot500 / LaBSE / mDeBERTa, 64 Serengeti and monolinguals, 192 mmBERT).
- LARE head (lare.make_net); beta and b get no weight decay.
- GradScaler init_scale 1024 (instead of 65536): the zero-initialised LARE head must not lose its first optimiser
  steps to fp16 overflow skips (otherwise the encoder sees no gradient for several steps). Used for plain cells too.
- Gradient checkpointing only where memory needs it (large backbones); it does not change the maths.
Torch / transformers are imported lazily.
"""
import math
import time

import numpy as np

from . import data, ft, harness, lare

RECIPE = dict(epochs=3, bs=32, accum=2, lr=1.2e-5, lr_head=3e-4, wd=0.01, warmup=0.06, init_scale=1024.0)
GRAD_CHECK_STEPS = 50     # the encoder must receive a non-zero gradient at some optimiser step among the first 50


def load_encoder(hf_id, ckpt):
    """(tokenizer, fp32 encoder). Full HF ids only; no fallback ids (a failed load is a FAIL, never a silent swap)."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id)
    enc = AutoModel.from_pretrained(hf_id)
    if ckpt:   # non-reentrant (reentrant checkpointing gives no encoder grads when inputs need no grad; Task 10)
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return tok, enc


def check_ids(ids, n_vocab, arm=""):
    """Token ids must index the embedding matrix: an out-of-range id is a device-side assert on the GPU that poisons
    the worker's CUDA context and fails every later job of the lane (s19: 15 monolingual tokenizers never run)."""
    if n_vocab is None or not ids:
        return
    mx = max((max(s) for s in ids if len(s)), default=-1)
    if mx >= n_vocab:
        raise ValueError(f"[{arm}] tokenizer id {mx} >= embedding rows {n_vocab} (tokenizer / model mismatch)")


class EncRunner:
    """One arm (spec from c5.ARMS: hf, max_len, lare, ckpt, strip_zw) for one process."""

    def __init__(self, arm, spec, langs, hf_path=None):
        self.arm, self.spec = arm, spec
        self.langs = list(langs)
        self.lang_of = {lg: i for i, lg in enumerate(self.langs)}
        self.hf = hf_path or spec["hf"]
        self.max_len = int(spec["max_len"])
        self.lare = bool(spec.get("lare"))
        self.tok = None
        self.segment = None   # optional word segmenter (PhoBERT: VnCoreNLP), list[str] -> list[str]
        self.n_vocab = None   # rows of the encoder's input embedding (set by build)

    def norm(self, captions):
        caps = [lare.nfc(c, self.spec.get("strip_zw", False)) for c in captions]
        return self.segment(caps) if self.segment is not None else caps

    def tokenize(self, captions):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.hf)
        enc = self.tok(self.norm(captions), truncation=True, max_length=self.max_len, add_special_tokens=True)
        ids = enc["input_ids"]
        check_ids(ids, self.n_vocab, self.arm)
        return ids

    def pad_id(self):
        p = self.tok.pad_token_id
        return p if p is not None else (self.tok.eos_token_id or 0)

    def build(self, dev):
        tok, enc = load_encoder(self.hf, self.spec.get("ckpt", False))
        self.tok = tok
        emb = enc.get_input_embeddings() if hasattr(enc, "get_input_embeddings") else None
        self.n_vocab = int(emb.num_embeddings) if emb is not None and hasattr(emb, "num_embeddings") else None
        return lare.make_net(enc, len(self.langs), self.lare).to(dev)

    def optimizer(self, net, total, cfg=RECIPE):
        torch = ft._torch()
        enc_ids = {id(p) for p in net.enc.parameters()}
        extra = net.extra_params()
        ex_ids = {id(p) for p in extra}
        rest = [p for p in net.parameters() if id(p) not in enc_ids and id(p) not in ex_ids]
        groups = [{"params": list(net.enc.parameters()), "lr": cfg["lr"], "weight_decay": cfg["wd"]},
                  {"params": rest, "lr": cfg["lr_head"], "weight_decay": cfg["wd"]}]
        if extra:
            groups.append({"params": extra, "lr": cfg["lr_head"], "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups)
        warm = max(1, int(cfg["warmup"] * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
        return opt, sched

    def fit(self, fit_df, seed, out, anchor=None, max_steps=None, stats=None, deadline=True, cfg=RECIPE):
        """Train on fit_df (rows in their order; anchor (n, 8) aligned with them for LARE). Returns (net, device).
        stats receives epoch_loss (combined loss for LARE), first_loss, steps, enc_grad_ok, secs."""
        torch = ft._torch()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        net = self.build(dev)
        ids = self.tokenize(fit_df["caption"])
        lang = torch.tensor(fit_df["language"].map(self.lang_of).to_numpy())
        y = torch.tensor(fit_df["emotion"].map(data.EMOTIONS.index).to_numpy())
        anc = None
        if self.lare:
            if anchor is None or len(anchor) != len(fit_df) or not np.isfinite(anchor).all():
                raise ValueError("LARE fit needs a finite anchor row for every fit row")
            anc = torch.tensor(np.asarray(anchor, "float32"))
        n, bs, accum = len(y), cfg["bs"], cfg["accum"]
        steps_epoch = math.ceil(n / bs)
        total = max(1, (cfg["epochs"] * steps_epoch) // accum)
        opt, sched = self.optimizer(net, total, cfg)
        use_amp = dev == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=cfg["init_scale"])
        pad = self.pad_id()
        net.train()
        bad, step, t0, skipped = 0, 0, time.time(), 0
        ep_losses, first, grad_ok = [], [], False
        for ep in range(cfg["epochs"]):
            perm = rng.permutation(n)
            tl, tn = 0.0, 0
            for bi, s in enumerate(range(0, n, bs)):
                if max_steps is not None and step >= max_steps:
                    break
                if deadline and bi % 100 == 0:
                    harness.check_deadline(300)
                b = perm[s:s + bs]
                x, m = ft._collate(torch, ids, b, pad, dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    z, _ = net(x, m, lang[b].to(dev), anc[b].to(dev) if anc is not None else None)
                loss = torch.nn.functional.cross_entropy(z.float(), y[b].to(dev))
                if not torch.isfinite(loss):
                    bad += 1
                    if bad > 50:
                        raise FloatingPointError("loss non-finite more than 50 times")
                    opt.zero_grad(set_to_none=True)
                    continue
                tl, tn = tl + float(loss.item()), tn + 1
                if len(first) < 50:
                    first.append(float(loss.item()))
                scaler.scale(loss / accum).backward()
                if (bi + 1) % accum == 0:
                    scaler.unscale_(opt)
                    if not grad_ok and step < GRAD_CHECK_STEPS:
                        grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.enc.parameters())
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    sc = scaler.get_scale() if use_amp else 1.0
                    scaler.step(opt)
                    scaler.update()
                    if use_amp and scaler.get_scale() < sc:   # inf/NaN gradients: GradScaler skipped this step
                        skipped += 1
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                if bi % 400 == 0:
                    ft._log(out, f"  [{self.arm}] ep{ep} batch {bi}/{steps_epoch} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
            ep_losses.append(tl / max(tn, 1))
            if max_steps is not None and step >= max_steps:
                break
        if stats is not None:
            st = dict(epoch_loss=ep_losses, first_loss=float(np.mean(first)) if first else float("nan"), steps=step,
                      nonfinite_batches=bad, secs=time.time() - t0, enc_grad_ok=grad_ok, n_fit=int(n),
                      skipped_steps=skipped, lare=self.lare)
            if self.lare:
                st.update(beta=net.beta().detach().cpu().numpy().tolist(),
                          bias_lang_absmean=float(net.bias_lang.detach().abs().mean()))
            stats.update(st)
        return net, dev

    def predict(self, net, dev, frame, anchor=None, batch=256):
        """(combined log-probs, dense-only log-probs), each (len(frame), 8). Identical (language, caption) rows are
        scored once (their anchors are identical too: the anchor floor is a function of language and caption), so a
        real row and its decoy always get the same text-only prediction."""
        torch = ft._torch()
        first, inv = ft.unique_keys(frame[["language", "caption"]].astype(str), ["language", "caption"])
        sub = frame.iloc[first]
        ids = self.tokenize(sub["caption"])
        lang = torch.tensor(sub["language"].map(self.lang_of).to_numpy())
        anc = torch.tensor(np.asarray(anchor, "float32")[first]) if self.lare else None
        order = np.argsort([len(s) for s in ids], kind="stable")
        comb = np.zeros((len(sub), len(data.EMOTIONS)), dtype="float32")
        dense = np.zeros_like(comb)
        net.eval()
        pad = self.pad_id()
        with torch.no_grad():
            for s in range(0, len(order), batch):
                b = order[s:s + batch]
                x, m = ft._collate(torch, ids, b, pad, dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    z, g = net(x, m, lang[b].to(dev), anc[b].to(dev) if anc is not None else None)
                comb[b] = torch.log_softmax(z.float(), -1).cpu().numpy()
                dense[b] = torch.log_softmax(g.float(), -1).cpu().numpy()
        net.train()
        return comb[inv], dense[inv]


def worst_case_captions(frame, runner, n):
    """n captions that reach the arm's max_len after tokenization (the longest real captions of the arm's languages,
    repeated until they are truncated): the activation-memory worst case."""
    caps = frame["caption"].astype(str)
    longest = frame.iloc[np.argsort(-caps.str.len().to_numpy(), kind="stable")[:n]]
    return longest.assign(caption=[" ".join([c] * 40) for c in longest["caption"].astype(str)])


def memory_probe(runner, frame, out, steps=3, cfg=RECIPE):
    """TRAIN mode at the real micro-batch on worst-case captions at the arm's max_len, the arm's checkpointing setting,
    `steps` optimiser steps (the LARE encoder gets its first gradient at step 2). Asserts finite losses, a full-length
    batch, and a non-zero encoder gradient at some step. Returns the peak GB."""
    torch = ft._torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = runner.build(dev)
    rows = worst_case_captions(frame, runner, cfg["bs"])
    ids = runner.tokenize(rows["caption"])
    assert max(len(s) for s in ids) == runner.max_len, f"probe did not reach max_len {runner.max_len}"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x, m = ft._collate(torch, ids, list(range(len(ids))), runner.pad_id(), dev)
    lang = torch.tensor(rows["language"].map(runner.lang_of).to_numpy()).to(dev)
    y = torch.tensor(rows["emotion"].map(data.EMOTIONS.index).to_numpy()).to(dev)
    anc = torch.full((len(rows), len(data.EMOTIONS)), -math.log(len(data.EMOTIONS)), device=dev) if runner.lare else None
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda", init_scale=cfg["init_scale"])
    net.train()
    grad_ok = False
    for _ in range(steps):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
            z, _ = net(x, m, lang, anc)
        loss = torch.nn.functional.cross_entropy(z.float(), y)
        assert torch.isfinite(loss), "memory probe: non-finite loss"
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_ok = grad_ok or any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.enc.parameters())
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    assert grad_ok, "memory probe: the encoder never received a gradient (checkpointing / zero head?)"
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    ft._log(out, f"[probe {runner.arm}] train mode, bs {cfg['bs']} x len {runner.max_len}, {steps} steps: "
                 f"loss {loss.item():.3f}, peak {peak:.2f} GB, encoder grad ok")
    del opt
    ft.free(net)
    return peak
