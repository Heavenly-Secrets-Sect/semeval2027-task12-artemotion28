"""C5: task-adaptive pretraining (TAPT) of AfroXLMR-large-76L, in-session (PROPOSAL-v2 §2, PROTOCOL 2026-12-05 K2).

MLM, 15 % of the non-special tokens selected (80 % -> <mask>, 10 % random token, 10 % unchanged, the BERT /
DataCollatorForLanguageModeling recipe), 2 epochs over the unique train+val captions (NFC, unlabeled). Batches are
length-bucketed (sorted by length, chunked, batch order shuffled per epoch) and the LM head is applied to the masked
positions only: both change the cost, not the objective. 1,000 captions are held out (never trained on) to measure
the held-out MLM loss before and after with a FIXED mask; K2: if the loss drops by < 10 %, the un-adapted backbone is
used and the event is logged (result.json 'used': 'base'). The adapted model is saved OUTSIDE the result pack.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import ft, harness, lare

TAPT = dict(epochs=2, bs=32, lr=3e-5, wd=0.01, warmup=0.06, max_len=96, mask_p=0.15, heldout=1000, init_scale=1024.0)
MIN_DROP = 0.10


def split_texts(texts, n_heldout, seed=42):
    """(train texts, held-out texts): a seeded split of the unique captions."""
    t = np.array(sorted(set(texts)), dtype=object)
    order = np.random.default_rng(seed).permutation(len(t))
    k = min(n_heldout, max(1, len(t) // 10))
    return list(t[order[k:]]), list(t[order[:k]])


def length_batches(lengths, bs, rng):
    """Length-bucketed batches: indices sorted by length, chunked into bs, chunk order shuffled."""
    order = np.argsort(np.asarray(lengths), kind="stable")
    chunks = [order[s:s + bs] for s in range(0, len(order), bs)]
    return [chunks[i] for i in rng.permutation(len(chunks))]


def mask_tokens(torch, ids, special, mask_id, vocab, p, gen):
    """BERT masking. ids (B, T) long with pad; special (B, T) bool (special or pad). Returns (inputs, labels)."""
    labels = ids.clone()
    prob = torch.full(ids.shape, p)
    prob[special] = 0.0
    sel = torch.bernoulli(prob, generator=gen).bool()
    labels[~sel] = -100
    inputs = ids.clone()
    rep = torch.bernoulli(torch.full(ids.shape, 0.8), generator=gen).bool() & sel
    inputs[rep] = mask_id
    rnd = torch.bernoulli(torch.full(ids.shape, 0.5), generator=gen).bool() & sel & ~rep
    inputs[rnd] = torch.randint(vocab, ids.shape, generator=gen)[rnd]
    return inputs, labels


def lm_head_of(model):
    for name in ("lm_head", "cls"):
        if hasattr(model, name):
            return getattr(model, name)
    raise AttributeError("no MLM head found (lm_head / cls)")


def _batch(torch, tok, ids_list, idx, dev):
    seqs = [ids_list[i] for i in idx]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        att[r, :len(s)] = 1
    sp = set(tok.all_special_ids) | {pad}
    special = torch.tensor([[t in sp for t in row] for row in ids.tolist()])
    return ids, att, special


def mlm_loss(torch, model, head, inputs, att, labels, dev):
    out = model.base_model(input_ids=inputs.to(dev), attention_mask=att.to(dev))
    hs = out.last_hidden_state
    sel = labels.to(dev) != -100
    if not bool(sel.any()):
        return None
    logits = head(hs[sel])
    return torch.nn.functional.cross_entropy(logits.float(), labels.to(dev)[sel])


def heldout_loss(torch, model, head, tok, ids_list, dev, cfg, bs=64):
    """Mean MLM loss on the held-out captions with a fixed mask (generator seed 0)."""
    gen = torch.Generator().manual_seed(0)
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(ids_list), bs):
            ids, att, special = _batch(torch, tok, ids_list, list(range(s, min(s + bs, len(ids_list)))), dev)
            inp, lab = mask_tokens(torch, ids, special, tok.mask_token_id, len(tok), cfg["mask_p"], gen)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = mlm_loss(torch, model, head, inp, att, lab, dev)
            if loss is not None:
                k = int((lab != -100).sum())
                tot, n = tot + float(loss) * k, n + k
    model.train()
    return tot / max(n, 1)


def run(hf_id, texts, save_dir, out, seed=42, max_steps=None, cfg=TAPT, log=None):
    """Adapt hf_id on `texts`. Returns the result dict (also written to out/tapt/result.json):
    {used: 'tapt'|'base', path, loss_before, loss_after, drop, steps, secs}."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    out = Path(out)
    (out / "tapt").mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForMaskedLM.from_pretrained(hf_id).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    head = lm_head_of(model)
    train_t, held_t = split_texts(texts, cfg["heldout"], seed)
    enc = lambda ts: tok([lare.nfc(t) for t in ts], truncation=True, max_length=cfg["max_len"])["input_ids"]
    tr_ids, ho_ids = enc(train_t), enc(held_t)
    before = heldout_loss(torch, model, head, tok, ho_ids, dev, cfg)
    n_batches = math.ceil(len(tr_ids) / cfg["bs"])
    total = cfg["epochs"] * n_batches if max_steps is None else max_steps
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    warm = max(1, int(cfg["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda", init_scale=cfg["init_scale"])
    gen = torch.Generator().manual_seed(seed)
    lens = [len(s) for s in tr_ids]
    step, bad, losses = 0, 0, []
    model.train()
    for ep in range(cfg["epochs"]):
        for bi, idx in enumerate(length_batches(lens, cfg["bs"], rng)):
            if step >= total:
                break
            if bi % 200 == 0:
                harness.check_deadline(600)
            ids, att, special = _batch(torch, tok, tr_ids, idx, dev)
            inp, lab = mask_tokens(torch, ids, special, tok.mask_token_id, len(tok), cfg["mask_p"], gen)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = mlm_loss(torch, model, head, inp, att, lab, dev)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                bad += 1
                opt.zero_grad(set_to_none=True)
                if bad > 50:
                    raise FloatingPointError("TAPT loss non-finite more than 50 times")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            losses.append(float(loss.item()))
            if step % 500 == 0:
                harness.heartbeat(f"[tapt] step {step}/{total} loss {np.mean(losses[-500:]):.4f} ({time.time() - t0:.0f}s)", log)
        if step >= total:
            break
    after = heldout_loss(torch, model, head, tok, ho_ids, dev, cfg)
    drop = (before - after) / before if before > 0 else 0.0
    res = {"hf": hf_id, "loss_before": before, "loss_after": after, "drop": drop, "min_drop": MIN_DROP, "steps": step,
           "nonfinite": bad, "n_train_texts": len(tr_ids), "n_heldout": len(ho_ids), "secs": time.time() - t0,
           "train_loss_last500": float(np.mean(losses[-500:])) if losses else None}
    if not (np.isfinite(before) and np.isfinite(after)):
        raise FloatingPointError(f"TAPT held-out loss not finite: {before} -> {after}")
    if drop >= MIN_DROP and max_steps is None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        res.update(used="tapt", path=str(save_dir))
    else:
        res.update(used="base", path=hf_id,
                   k2=("smoke: sanity rule not applied" if max_steps is not None else
                       f"K2 FIRED: held-out MLM loss drop {drop:.3f} < {MIN_DROP}; the un-adapted backbone is used"))
    # the smoke (max_steps set) writes its own result.json after exercising the adapted-model load path (c5.tapt_job);
    # writing result.json here would let the other GPU lane start on the un-adapted id
    name = "result.json" if max_steps is None else "result_smoke_run.json"
    tmp = out / "tapt" / f".{name}.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=float))
    os.replace(tmp, out / "tapt" / name)
    harness.heartbeat(f"[tapt] {res.get('used')}: held-out MLM loss {before:.4f} -> {after:.4f} (drop {drop:.1%})", log)
    del model, opt
    ft.free(None)
    return res
