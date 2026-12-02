"""Frozen, L2-normalised CLIP image embeddings, cached per model under data/cache/ (git-ignored)."""
import re

import numpy as np

from .data import root

B32 = "openai/clip-vit-base-patch32"
L14 = "openai/clip-vit-large-patch14"


def _cache(model_name):
    d = root().parent / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / (re.sub(r"\W+", "_", model_name) + ".npz")


def embed(names, model_name=B32, batch=32):
    """dict image_name -> unit vector. Embeds only images missing from the cache."""
    path = _cache(model_name)
    have = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        have = dict(zip(z["names"].tolist(), z["features"]))
    todo = sorted(set(names) - set(have))
    if todo:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_name).to(dev).eval()
        proc = CLIPProcessor.from_pretrained(model_name)
        for i in range(0, len(todo), batch):
            imgs = [Image.open(root() / "images" / n).convert("RGB") for n in todo[i:i + batch]]
            with torch.no_grad():
                f = model.get_image_features(**proc(images=imgs, return_tensors="pt").to(dev))
            if not torch.is_tensor(f):  # newer transformers can return an output object
                f = getattr(f, "image_embeds", None) if getattr(f, "image_embeds", None) is not None else f.pooler_output
            f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()
            have.update(zip(todo[i:i + batch], f))
        keys = sorted(have)
        np.savez(path, names=np.array(keys), features=np.stack([have[k] for k in keys]))
    return {n: have[n] for n in names}
