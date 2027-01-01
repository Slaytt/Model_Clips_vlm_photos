"""Entraînement du Mini-CLIP. Ce fichier ne dépend pas de Modal."""

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .data import Collate, Flickr30k
from .metrics import recall_at_k
from .model import TEXT_MODEL, MiniCLIP, clip_loss

# Étapes gardées pour l'interprétabilité, en plus de la fin de chaque epoch.
SNAPSHOT_STEPS = {0, 10, 30, 100, 300, 1000, 3000}


@dataclass
class Config:
    run_name: str
    epochs: int = 30
    batch_size: int = 256
    embed_dim: int = 256
    temperature: float = 0.07
    learn_temperature: bool = True
    freeze_encoders: bool = False
    lr_encoders: float = 3e-5
    lr_heads: float = 5e-4
    weight_decay: float = 0.1
    warmup_ratio: float = 0.1
    seed: int = 0
    limit_train: int | None = None
    limit_eval: int | None = None
    dataset: str = "flickr30k"
    init_from: str | None = None  # run dont on reprend tous les poids


def make_optimizer(model, cfg):
    encoders, heads, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "logit_scale":
            no_decay.append(p)
        elif "encoder" in name:
            encoders.append(p)
        else:
            heads.append(p)
    groups = [
        {"params": encoders, "lr": cfg.lr_encoders, "weight_decay": cfg.weight_decay},
        {"params": heads, "lr": cfg.lr_heads, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "lr": cfg.lr_heads, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def make_scheduler(optimizer, total_steps, warmup_steps):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    images, texts, owners, seen = [], [], [], 0
    for pixels, ids, mask, owner in loader:
        with autocast(device):
            images.append(model.encode_image(pixels.to(device)))
            texts.append(model.encode_text(ids.to(device), mask.to(device)))
        owners.append(owner + seen)
        seen += len(pixels)
    return recall_at_k(torch.cat(images), torch.cat(texts), torch.cat(owners).to(device))


def atomic_save(obj, path):
    """Une coupure pendant l'écriture ne doit pas abîmer le checkpoint précédent."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_weights(model, path, skip_encoders=False):
    tmp = path.with_suffix(".tmp")
    save_file({
        k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
        if not (skip_encoders and "encoder" in k)
    }, tmp)
    os.replace(tmp, path)


def save_snapshot(model, run_dir, step):
    """Poids à une étape donnée. Encodeurs figés : seuls W_u, W_v et la température changent,
    on ne garde qu'eux (à charger avec strict=False)."""
    folder = run_dir / "snapshots"
    folder.mkdir(exist_ok=True)
    save_weights(model, folder / f"step_{step:06d}.safetensors", skip_encoders=model.freeze_encoders)


def train(cfg, data_dir, runs_dir, *, device="cuda", workers=8, usd_per_hour=0.0, max_cost=None,
          stop_after=None, on_epoch=None):
    """Entraîne, ou reprend si run_name a déjà un checkpoint.

    stop_after : s'arrête après N epochs dans cet appel (pour tester la reprise).
    on_epoch(run_dir, epoch) : appelé après chaque checkpoint (commit du Volume, envoi sur HF).
    """
    started = time.time()
    run_dir = Path(runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path, last_path, best_path = run_dir / "config.json", run_dir / "last.pt", run_dir / "best.safetensors"
    result_path = run_dir / "result.json"

    init_path = Path(runs_dir) / cfg.init_from / "best.safetensors" if cfg.init_from else None
    if init_path and not init_path.exists():
        raise ValueError(f"Le run {cfg.init_from!r} n'a pas de best.safetensors.")
    # asdict(Config(...)) complète les configs écrites avant l'ajout d'un champ.
    if config_path.exists() and asdict(Config(**json.loads(config_path.read_text()))) != asdict(cfg):
        raise ValueError(f"Le run {cfg.run_name!r} existe avec une autre config : choisis un autre nom.")
    config_path.write_text(json.dumps(asdict(cfg), indent=2))
    if result_path.exists():
        print("Run déjà terminé.")
        return json.loads(result_path.read_text())

    torch.manual_seed(cfg.seed)
    collate = Collate(AutoTokenizer.from_pretrained(TEXT_MODEL))
    train_set = Flickr30k(data_dir, "train", cfg.limit_train)
    common = {"num_workers": workers, "collate_fn": collate, "pin_memory": device == "cuda"}
    train_loader = DataLoader(train_set, cfg.batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(Flickr30k(data_dir, "val", cfg.limit_eval), 128, **common)
    if not len(train_loader):
        raise ValueError("Moins d'images que la taille du batch.")

    model = MiniCLIP(cfg.embed_dim, cfg.temperature, cfg.learn_temperature, cfg.freeze_encoders).to(device)
    if init_path:
        model.load_state_dict(load_file(init_path, device=device))
        print(f"Poids repris de {cfg.init_from}")
    optimizer = make_optimizer(model, cfg)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, total_steps, max(1, int(cfg.warmup_ratio * total_steps)))

    first_epoch, best, seconds_before, history = 0, -1.0, 0.0, []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch, best = state["epoch"], state["best"]
        seconds_before, history = state["seconds"], state["history"]
        print(f"Reprise après l'epoch {first_epoch}/{cfg.epochs}")

    if first_epoch == 0:
        save_snapshot(model, run_dir, 0)

    def spent():
        seconds = seconds_before + time.time() - started
        return seconds, seconds / 3600 * usd_per_hour

    for epoch in range(first_epoch + 1, cfg.epochs + 1):
        # Une graine par epoch : une reprise revoit les mêmes batchs qu'un run sans coupure.
        torch.manual_seed(cfg.seed + epoch)
        model.train()
        total_loss, epoch_start = 0.0, time.time()
        for step, (pixels, ids, mask, _) in enumerate(train_loader, 1):
            pixels, ids, mask = (t.to(device, non_blocking=True) for t in (pixels, ids, mask))
            with autocast(device):
                image_emb, text_emb = model.encode_image(pixels), model.encode_text(ids, mask)
            loss = clip_loss(image_emb, text_emb, model.logit_scale)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss non finie à l'epoch {epoch}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            model.clamp_temperature()
            total_loss += loss.item()
            global_step = (epoch - 1) * len(train_loader) + step
            if global_step in SNAPSHOT_STEPS or step == len(train_loader):
                save_snapshot(model, run_dir, global_step)
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f}", flush=True)

        train_seconds = time.time() - epoch_start
        val = evaluate(model, val_loader, device)
        seconds, cost = spent()
        row = {
            "epoch": epoch, "step": epoch * len(train_loader), "train_loss": total_loss / len(train_loader), "temperature": model.temperature,
            "images_per_second": len(train_loader) * cfg.batch_size / train_seconds,
            **{f"val_{k}": v for k, v in val.items()},
            "seconds": seconds, "cost_usd": cost,
        }
        history.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)

        if val["mean_recall"] > best:
            best = val["mean_recall"]
            save_weights(model, best_path)
        atomic_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "best": best, "seconds": spent()[0], "history": history,
        }, last_path)
        # Réécrit depuis le checkpoint : pas de doublon après une reprise.
        (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
        if on_epoch:
            on_epoch(run_dir, epoch)

        if epoch < cfg.epochs:
            if stop_after and epoch - first_epoch >= stop_after:
                print(f"Arrêt demandé après {stop_after} epoch(s). Relance la même commande pour reprendre.")
                return {"status": "paused", "epoch": epoch, "cost_usd": spent()[1]}
            if max_cost and spent()[1] >= max_cost:
                print(f"Budget de {max_cost} $ atteint : arrêt propre, checkpoint gardé.")
                return {"status": "budget", "epoch": epoch, "cost_usd": spent()[1]}

    # Le test ne sert qu'ici, une fois, avec le meilleur checkpoint choisi sur la validation.
    model.load_state_dict(load_file(best_path, device=device))
    test_loader = DataLoader(Flickr30k(data_dir, "test", cfg.limit_eval), 128, **common)
    test = evaluate(model, test_loader, device)
    seconds, cost = spent()
    result = {
        "status": "done", "best_epoch": max(history, key=lambda r: r["val_mean_recall"])["epoch"],
        "test": test, "seconds": seconds, "cost_usd": cost,
    }
    result_path.write_text(json.dumps(result, indent=2))
    if on_epoch:
        on_epoch(run_dir, cfg.epochs)
    return result
