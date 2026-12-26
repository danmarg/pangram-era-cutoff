"""Neural detector for the GPU phase: upstream's ModernBERT recipe (encoder -> mean pool -> dropout -> linear, BCE,
AdamW, cosine schedule, fp16/bf16 autocast) with what upstream lacks: a --seed, atomic checkpoints with exact resume, and raw
logit export. Training data order and dropout depend only on (seed, step), so a resumed run reproduces an uninterrupted one."""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


def mean_pool(h, mask):
    m = mask.unsqueeze(-1).type_as(h)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)


class BinaryTextDetector(nn.Module):
    """Same as upstream 04_train_neural.py: Encoder -> MeanPool -> Dropout(0.1) -> Linear(H, 1)."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder, self.dropout = encoder, nn.Dropout(0.1)
        self.head = nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.dropout(mean_pool(h, attention_mask))).squeeze(-1)


@dataclass
class TrainConfig:
    backbone: str = "answerdotai/ModernBERT-base"
    seed: int = 0
    epochs: int = 2
    lr: float = 3e-5
    batch_size: int = 16
    max_length: int = 512
    ckpt_every: int = 200          # steps
    device: str = "auto"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(cfg: TrainConfig, encoder: nn.Module | None = None) -> BinaryTextDetector:
    torch.manual_seed(cfg.seed)                          # head init depends on the seed
    return BinaryTextDetector(encoder if encoder is not None else AutoModel.from_pretrained(cfg.backbone))


def _atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(model, tokenizer, texts, labels, cfg: TrainConfig, out_dir: Path, log=print, stop_after_step: int | None = None):
    """Train (or resume from out_dir/ckpt.pt). Returns the final global step. `stop_after_step` is for the resume test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device(cfg.device); model.to(dev)
    y = np.asarray(labels, dtype=np.float32); n = len(texts)
    spe = math.ceil(n / cfg.batch_size); total = spe * cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step = 0
    ck = out_dir / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        assert s["cfg"] == asdict(cfg) | {"device": s["cfg"]["device"]}, "checkpoint was made with a different config"
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); step = s["step"]
        log(f"resumed from step {step}/{total}")
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    while step < total:
        epoch, k = divmod(step, spe)
        order = np.random.default_rng(cfg.seed * 1000 + epoch).permutation(n)    # data order = f(seed, epoch)
        idx = order[k * cfg.batch_size:(k + 1) * cfg.batch_size]
        torch.manual_seed(cfg.seed * 1_000_003 + step)                          # dropout = f(seed, step)
        enc = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=cfg.max_length, return_tensors="pt")
        opt.zero_grad()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).float(), torch.from_numpy(y[idx]).to(dev))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        if step % 50 == 0:
            log(f"step {step}/{total} loss {loss.item():.4f}")
        if step % cfg.ckpt_every == 0 or step == total or step == stop_after_step:
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                          "scaler": scaler.state_dict(), "step": step, "cfg": asdict(cfg)}, ck)
        if step == stop_after_step:
            return step
    return step


@torch.no_grad()
def score(model, tokenizer, texts, cfg: TrainConfig, batch_size: int | None = None) -> np.ndarray:
    """Raw logits (log-odds of AI), in input order. Sorted by length for speed."""
    dev = pick_device(cfg.device); model.to(dev).eval()
    bs = batch_size or cfg.batch_size * 4
    order = np.argsort([len(t) for t in texts]); out = np.empty(len(texts), dtype=np.float64)
    use_amp = dev.type == "cuda"
    for i in range(0, len(texts), bs):
        j = order[i:i + bs]
        enc = tokenizer([texts[k] for k in j], padding=True, truncation=True, max_length=cfg.max_length, return_tensors="pt")
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            out[j] = model(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).float().cpu().numpy()
    return out
