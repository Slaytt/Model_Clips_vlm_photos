"""Entraînement du Mini-VLM. Ce fichier ne dépend pas de Modal.

Étape 1 (lora_rank = 0) : le MLP seul, sur des légendes.
Étape 2 (lora_rank > 0) : MLP + LoRA sur des questions-réponses, en partant du MLP de l'étape 1.
Étape 3 : légendes et questions-réponses mélangées, en partant du MLP et de LoRA de l'étape 2.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import ConcatDataset, DataLoader
from transformers import AutoConfig, AutoTokenizer

from clip.train import SNAPSHOT_STEPS, atomic_save, autocast, make_scheduler

from .data import CAPTION_PROMPT, IMAGE_TOKEN, ChatCollate, ImageDialogs
from .model import MiniVLM


@dataclass
class Config:
    run_name: str
    dataset: str  # dossier des données : "flickr30k", "vqav2", ou les deux avec "flickr30k+vqav2"
    init_from: str | None = None  # run dont on reprend le MLP, et LoRA s'il en a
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
    limit_train: int | None = None  # par jeu de données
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


def epoch_batches(sizes, batch_size, seed):
    """Ordre des images pour une epoch, connu d'avance : on peut repartir du batch numéro k.

    Avec plusieurs jeux de données, chaque batch vient d'un seul : les légendes, courtes, ne sont pas
    complétées à la longueur des dialogues de VQAv2. C'est l'ordre des batchs qui est mélangé.
    """
    rng, batches, offset = torch.Generator().manual_seed(seed), [], 0
    for size in sizes:
        order = (torch.randperm(size, generator=rng) + offset).tolist()
        batches += [order[i : i + batch_size] for i in range(0, size - batch_size + 1, batch_size)]
        offset += size
    if len(sizes) > 1:
        batches = [batches[i] for i in torch.randperm(len(batches), generator=rng).tolist()]
    return batches


def train(cfg, data_root, runs_dir, *, device="cuda", workers=8, usd_per_hour=0.0, max_cost=None,
          stop_after=None, on_epoch=None, save_every=100, on_save=None):
    """Mêmes règles que clip.train.train : reprise automatique, arrêt au budget, on_epoch après chaque checkpoint.

    save_every : sauvegarde aussi tous les N steps, puis appelle on_save(). Modal peut reprendre la
    machine à tout moment, et une epoch de l'étape 2 dure près de 3 h.
    """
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
    sources = cfg.dataset.split("+")
    parts = [ImageDialogs(data_root / s, "train", vision.image_size, cfg.limit_train) for s in sources]
    train_set, sizes = ConcatDataset(parts), [len(p) for p in parts]
    steps_per_epoch = sum(size // cfg.batch_size for size in sizes)
    val_loaders = {
        s: DataLoader(ImageDialogs(data_root / s, "val", vision.image_size, cfg.limit_eval), cfg.batch_size, **common)
        for s in sources
    }
    # Les images décrites viennent de la validation de Flickr30k aux deux étapes : on peut comparer.
    fixed = ImageDialogs(data_root / "flickr30k", "val", vision.image_size, cfg.descriptions)
    if not steps_per_epoch:
        raise ValueError("Moins d'images que la taille du batch.")

    model = MiniVLM(
        cfg.vision, cfg.llm, tokenizer.convert_tokens_to_ids(IMAGE_TOKEN), cfg.lora_rank,
        frozen_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    if init_path:
        fresh = model.load_trainable(load_file(init_path))
        print(f"Poids repris de {cfg.init_from} ; {len(fresh)} tenseurs LoRA neufs")
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    params = list(model.projector.parameters()) + lora
    print(f"Paramètres entraînés : {sum(p.numel() for p in params):,}")
    groups = [{"params": list(model.projector.parameters()), "lr": cfg.lr_projector}]
    if lora:
        groups.append({"params": lora, "lr": cfg.lr_lora})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, total_steps, max(1, int(cfg.warmup_ratio * total_steps)))

    first_epoch, best, seconds_before, history = 0, float("inf"), 0.0, []
    partial = {"step": 0, "loss_sum": 0.0, "token_sum": 0.0}  # avancement dans l'epoch en cours
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_trainable(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch, best = state["epoch"], state["best"]
        seconds_before, history = state["seconds"], state["history"]
        partial = state.get("partial", partial)
        print(f"Reprise après l'epoch {first_epoch}/{cfg.epochs}, step {partial['step']}/{steps_per_epoch}")

    def spent():
        seconds = seconds_before + time.time() - started
        return seconds, seconds / 3600 * usd_per_hour

    def save_state(epoch, partial):
        atomic_save({
            "model": model.trainable_state(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "partial": partial, "best": best,
            "seconds": spent()[0], "history": history,
        }, last_path)

    def checkpoint(epoch, row):
        """Validation, descriptions et sauvegarde. L'epoch 0 sert de point de comparaison."""
        nonlocal best
        scores = {s: evaluate(model, loader, device) for s, loader in val_loaders.items()}
        for key in ("val_loss", "val_loss_wrong_image"):  # moyenne des jeux : c'est elle qui choisit le meilleur
            row[key] = sum(score[key] for score in scores.values()) / len(scores)
            if len(scores) > 1:
                row |= {f"{s}_{key}": score[key] for s, score in scores.items()}
        texts = describe(model, fixed, collate, device)
        row["words_per_description"] = sum(len(t["description"].split()) for t in texts) / len(texts)
        row["seconds"], row["cost_usd"] = spent()
        if device == "cuda":
            row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        history.append(row)
        print(json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        folder = run_dir / "descriptions"
        folder.mkdir(exist_ok=True)
        (folder / f"epoch_{epoch:03d}.json").write_text(json.dumps(texts, indent=2, ensure_ascii=False))
        print("exemple :", texts[0]["description"], flush=True)
        if row["val_loss"] < best:
            best = row["val_loss"]
            save_trainable(model, run_dir / "best.safetensors")
        save_state(epoch, {"step": 0, "loss_sum": 0.0, "token_sum": 0.0})
        (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
        if on_epoch:
            on_epoch(run_dir, epoch)

    if not history:
        save_trainable(model, run_dir / "snapshots" / "step_000000.safetensors")
        checkpoint(0, {"epoch": 0, "step": 0})

    for epoch in range(first_epoch + 1, cfg.epochs + 1):
        torch.manual_seed(cfg.seed + epoch)
        for part in parts:
            part.epoch_seed = cfg.seed + epoch
        done, loss_sum, token_sum = partial["step"], partial["loss_sum"], partial["token_sum"]
        partial = {"step": 0, "loss_sum": 0.0, "token_sum": 0.0}
        batches = epoch_batches(sizes, cfg.batch_size, cfg.seed + epoch)[done:]
        model.train()
        epoch_start = time.time()
        for step, batch in enumerate(DataLoader(train_set, batch_sampler=batches, **common), done + 1):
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
            global_step = (epoch - 1) * steps_per_epoch + step
            if global_step in SNAPSHOT_STEPS or step == steps_per_epoch:
                save_trainable(model, run_dir / "snapshots" / f"step_{global_step:06d}.safetensors")
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.3f}", flush=True)
            if save_every and step % save_every == 0 and step < steps_per_epoch:
                save_state(epoch - 1, {"step": step, "loss_sum": loss_sum, "token_sum": token_sum})
                if on_save:
                    on_save()
        speed = len(batches) * cfg.batch_size / (time.time() - epoch_start)
        checkpoint(epoch, {
            "epoch": epoch, "step": epoch * steps_per_epoch, "train_loss": loss_sum / token_sum,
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
