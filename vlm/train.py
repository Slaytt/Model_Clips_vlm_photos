"""Entraînement du Mini-VLM. Ce fichier ne dépend pas de Modal.

Étape 1 (lora_rank = 0) : le MLP seul, sur des légendes.
Étape 2 (lora_rank > 0) : MLP + LoRA sur des questions-réponses, en partant du MLP de l'étape 1.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer

from clip.train import SNAPSHOT_STEPS, atomic_save, autocast, make_scheduler

from .data import CAPTION_PROMPT, IMAGE_TOKEN, ChatCollate, ImageDialogs
from .model import MiniVLM


@dataclass
class Config:
    run_name: str
    dataset: str  # dossier des données d'entraînement : "flickr30k" ou "vqav2"
    init_from: str | None = None  # run dont on reprend le MLP
    vision: str = "google/siglip2-base-patch16-224"
    llm: str = "Qwen/Qwen3-0.6B"
    lora_rank: int = 0
    epochs: int = 10
    batch_size: int = 64
    lr_projector: float = 1e-3
    lr_lora: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    seed: int = 0
    limit_train: int | None = None
    limit_eval: int | None = None
    descriptions: int = 50


def save_trainable(model, path):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(model.trainable_state(), tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, loader, device):
    """Loss par token de réponse, avec la bonne image puis avec celle du voisin (contrôle)."""
    model.eval()
    right = wrong = tokens = 0.0
    for pixels, ids, mask, labels in loader:
        pixels, ids, mask, labels = (t.to(device) for t in (pixels, ids, mask, labels))
        with autocast(device):
            total, count = model.loss(pixels, ids, mask, labels)
            swapped, _ = model.loss(pixels.roll(1, 0), ids, mask, labels)
        right, wrong, tokens = right + total.item(), wrong + swapped.item(), tokens + count.item()
    return {"val_loss": right / tokens, "val_loss_wrong_image": wrong / tokens}


@torch.no_grad()
def describe(model, images, collate, device, batch_size=25):
    """Décrit toujours les mêmes images, avec la même question : tous les prompts ont la même longueur."""
    model.eval()
    end = collate.tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt, out = torch.tensor(collate.prompt(CAPTION_PROMPT)), []
    for start in range(0, len(images), batch_size):
        pixels = torch.stack([images.pixels(i) for i in range(start, min(start + batch_size, len(images)))])
        with autocast(device):
            ids = model.generate(pixels.to(device), prompt.expand(len(pixels), -1).to(device), 40, end)
        out += [t.strip() for t in collate.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    return [{"filename": r["filename"], "description": t} for r, t in zip(images.records, out, strict=True)]


def train(cfg, data_root, runs_dir, *, device="cuda", workers=8, usd_per_hour=0.0, max_cost=None,
          stop_after=None, on_epoch=None):
    """Mêmes règles que clip.train.train : reprise automatique, arrêt au budget, on_epoch après chaque checkpoint."""
    started = time.time()
    data_root, run_dir = Path(data_root), Path(runs_dir) / cfg.run_name
    config_path, last_path, result_path = (run_dir / n for n in ("config.json", "last.pt", "result.json"))
    init_path = Path(runs_dir) / cfg.init_from / "best.safetensors" if cfg.init_from else None
    if init_path and not init_path.exists():
        raise ValueError(f"Le run {cfg.init_from!r} n'a pas de best.safetensors.")
    if config_path.exists() and json.loads(config_path.read_text()) != asdict(cfg):
        raise ValueError(f"Le run {cfg.run_name!r} existe avec une autre config : choisis un autre nom.")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(asdict(cfg), indent=2))
    if result_path.exists():
        print("Run déjà terminé.")
        return json.loads(result_path.read_text())

    torch.manual_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.llm)
    vision = AutoConfig.from_pretrained(cfg.vision)
    vision = getattr(vision, "vision_config", vision)
    collate = ChatCollate(tokenizer, (vision.image_size // vision.patch_size) ** 2)
    common = {"num_workers": workers, "collate_fn": collate, "pin_memory": device == "cuda"}
    train_set = ImageDialogs(data_root / cfg.dataset, "train", vision.image_size, cfg.limit_train)
    train_loader = DataLoader(train_set, cfg.batch_size, shuffle=True, drop_last=True, **common)
    val_set = ImageDialogs(data_root / cfg.dataset, "val", vision.image_size, cfg.limit_eval)
    val_loader = DataLoader(val_set, cfg.batch_size, **common)
    # Les images décrites viennent de la validation de Flickr30k aux deux étapes : on peut comparer.
    fixed = ImageDialogs(data_root / "flickr30k", "val", vision.image_size, cfg.descriptions)
    if not len(train_loader):
        raise ValueError("Moins d'images que la taille du batch.")

    model = MiniVLM(
        cfg.vision, cfg.llm, tokenizer.convert_tokens_to_ids(IMAGE_TOKEN), cfg.lora_rank,
        frozen_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    if init_path:
        fresh = model.load_trainable(load_file(init_path))
        print(f"MLP repris de {cfg.init_from} ; {len(fresh)} tenseurs LoRA neufs")
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    params = list(model.projector.parameters()) + lora
    print(f"Paramètres entraînés : {sum(p.numel() for p in params):,}")
    groups = [{"params": list(model.projector.parameters()), "lr": cfg.lr_projector}]
    if lora:
        groups.append({"params": lora, "lr": cfg.lr_lora})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = make_scheduler(optimizer, total_steps, max(1, int(cfg.warmup_ratio * total_steps)))

    first_epoch, best, seconds_before, history = 0, float("inf"), 0.0, []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_trainable(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch, best = state["epoch"], state["best"]
        seconds_before, history = state["seconds"], state["history"]
        print(f"Reprise après l'epoch {first_epoch}/{cfg.epochs}")

    def spent():
        seconds = seconds_before + time.time() - started
        return seconds, seconds / 3600 * usd_per_hour

    def checkpoint(epoch, row):
        """Validation, descriptions et sauvegarde. L'epoch 0 sert de point de comparaison."""
        nonlocal best
        row |= evaluate(model, val_loader, device)
        row["seconds"], row["cost_usd"] = spent()
        if device == "cuda":
            row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        history.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        folder = run_dir / "descriptions"
        folder.mkdir(exist_ok=True)
        texts = describe(model, fixed, collate, device)
        (folder / f"epoch_{epoch:03d}.json").write_text(json.dumps(texts, indent=2, ensure_ascii=False))
        print("exemple :", texts[0]["description"], flush=True)
        if row["val_loss"] < best:
            best = row["val_loss"]
            save_trainable(model, run_dir / "best.safetensors")
        atomic_save({
            "model": model.trainable_state(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best, "seconds": spent()[0],
            "history": history,
        }, last_path)
        (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
        if on_epoch:
            on_epoch(run_dir, epoch)

    if not history:
        save_trainable(model, run_dir / "snapshots" / "step_000000.safetensors")
        checkpoint(0, {"epoch": 0, "step": 0})

    for epoch in range(first_epoch + 1, cfg.epochs + 1):
        torch.manual_seed(cfg.seed + epoch)
        model.train()
        loss_sum = token_sum = 0.0
        epoch_start = time.time()
        for step, batch in enumerate(train_loader, 1):
            batch = [t.to(device, non_blocking=True) for t in batch]
            with autocast(device):
                total, count = model.loss(*batch)
            loss = total / count
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss non finie à l'epoch {epoch}, step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum, token_sum = loss_sum + total.item(), token_sum + count.item()
            global_step = (epoch - 1) * len(train_loader) + step
            if global_step in SNAPSHOT_STEPS or step == len(train_loader):
                save_trainable(model, run_dir / "snapshots" / f"step_{global_step:06d}.safetensors")
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f}", flush=True)
        speed = len(train_loader) * cfg.batch_size / (time.time() - epoch_start)
        checkpoint(epoch, {
            "epoch": epoch, "step": epoch * len(train_loader), "train_loss": loss_sum / token_sum,
            "images_per_second": speed,
        })
        if epoch < cfg.epochs:
            if stop_after and epoch - first_epoch >= stop_after:
                print(f"Arrêt demandé après {stop_after} epoch(s). Relance la même commande pour reprendre.")
                return {"status": "paused", "epoch": epoch, "cost_usd": spent()[1]}
            if max_cost and spent()[1] >= max_cost:
                print(f"Budget de {max_cost} $ atteint : arrêt propre, checkpoint gardé.")
                return {"status": "budget", "epoch": epoch, "cost_usd": spent()[1]}

    top = min(history, key=lambda r: r["val_loss"])
    result = {"status": "done", "best_epoch": top["epoch"], "val_loss": top["val_loss"],
              "val_loss_wrong_image": top["val_loss_wrong_image"], "seconds": spent()[0], "cost_usd": spent()[1]}
    result_path.write_text(json.dumps(result, indent=2))
    if on_epoch:
        on_epoch(run_dir, cfg.epochs)
    return result
