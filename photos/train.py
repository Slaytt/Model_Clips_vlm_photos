"""LoRA sur SigLIP 2 avec tes photos. Ce fichier ne dépend pas de Modal.

Trois groupes de photos, sans mélange :
    test   photos attendues par tes requêtes, et photos presque identiques : jamais vues
    val    10 % du reste, pour choisir la meilleure epoch
    train  les autres, avec les légendes du VLM
Le Recall@5 des requêtes se mesure en cherchant parmi TOUTES les photos.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
from safetensors.torch import save_file
from torchvision.transforms import v2
from transformers import AutoModel, AutoTokenizer


@dataclass
class Config:
    model: str = "google/siglip2-base-patch16-224"
    lora_rank: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 10
    batch_size: int = 32
    val_ratio: float = 0.1
    near_duplicate: float = 0.95  # cosinus au-delà duquel une photo compte comme une copie d'une photo de test
    seed: int = 0


def load_queries(path, names):
    queries = json.loads(Path(path).read_text(encoding="utf-8"))
    known = set(names)
    for q in queries:
        if not q["query"].strip() or not q["photos"] or not set(q["photos"]) <= known:
            raise ValueError(f"Requête invalide : {q}")
    return queries


class Encoder:
    def __init__(self, cfg, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        self.model = AutoModel.from_pretrained(cfg.model, dtype=torch.float32)
        self.model.requires_grad_(False)
        size = self.model.config.vision_config.image_size
        self.eval_transform = v2.Compose([
            v2.ToImage(), v2.Resize((size, size), antialias=True), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.5] * 3, [0.5] * 3),
        ])
        self.train_transform = v2.Compose([
            v2.ToImage(), v2.RandomResizedCrop((size, size), scale=(0.7, 1.0), antialias=True),
            v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def add_lora(self, rank):
        # Pas out_proj : la tête d'attention de SigLIP lit ce poids directement, LoRA y serait ignoré.
        inject_adapter_in_model(
            LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=["q_proj", "k_proj", "v_proj"]), self.model
        )
        self.trainable = {n: p for n, p in self.model.named_parameters() if "lora_" in n}
        for name, p in self.model.named_parameters():
            p.requires_grad_(name in self.trainable)
        self.model.to(self.device)

    def autocast(self):
        return torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda")

    def images(self, pixels):
        with self.autocast():
            out = self.model.vision_model(pixel_values=pixels.to(self.device)).pooler_output
        return F.normalize(out.float(), dim=-1)

    def texts(self, texts):
        # SigLIP 2 a été entraîné sur du texte en minuscules, complété à 64 tokens, sans masque.
        ids = self.tokenizer(
            [t.lower() for t in texts], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )["input_ids"]
        with self.autocast():
            out = self.model.text_model(input_ids=ids.to(self.device)).pooler_output
        return F.normalize(out.float(), dim=-1)

    @torch.no_grad()
    def embed_all(self, photos, names, batch_size=64):
        self.model.eval()
        return torch.cat([
            self.images(torch.stack([self.eval_transform(photos[n]) for n in names[k : k + batch_size]]))
            for k in range(0, len(names), batch_size)
        ])

    @torch.no_grad()
    def embed_texts(self, texts, batch_size=64):
        self.model.eval()
        return torch.cat([self.texts(texts[k : k + batch_size]) for k in range(0, len(texts), batch_size)])


def siglip_loss(image_emb, text_emb, scale, bias):
    """Chaque paire (i, j) est une question oui/non : cette légende décrit-elle cette photo ?"""
    logits = scale * image_emb @ text_emb.T + bias
    sign = 2 * torch.eye(len(logits), device=logits.device) - 1
    return -F.logsigmoid(sign * logits).sum(1).mean()


def search(image_emb, text_emb, names, queries, ks=(1, 5, 10)):
    """Une requête est réussie si AU MOINS UNE photo attendue est dans les K premières."""
    order = (text_emb @ image_emb.T).argsort(dim=1, descending=True).tolist()
    rows = []
    for q, ranking in zip(queries, order, strict=True):
        expected = set(q["photos"])
        rank = next(r for r, i in enumerate(ranking, 1) if names[i] in expected)
        rows.append({"query": q["query"], "expected": q["photos"], "rank": rank, "top5": [names[i] for i in ranking[:5]]})
    return {f"R@{k}": 100 * sum(r["rank"] <= k for r in rows) / len(rows) for k in ks}, rows


def zero_shot(model_name, images_dir, queries_path, *, device="cuda"):
    """Recherche avec un modèle d'origine, sans entraînement."""
    names = sorted(p.stem for p in Path(images_dir).glob("*.jpg"))
    queries = load_queries(queries_path, names)
    photos = {}
    for n in names:
        with Image.open(Path(images_dir) / f"{n}.jpg") as im:
            photos[n] = im.convert("RGB")
    encoder = Encoder(Config(model=model_name), device)
    encoder.model.to(device)
    gallery = encoder.embed_all(photos, names)
    scores, rows = search(gallery, encoder.embed_texts([q["query"] for q in queries]), names, queries)
    return {"model": model_name, "scores": scores, "mrr": sum(1 / r["rank"] for r in rows) / len(rows),
            "queries": rows, "names": names}, gallery.cpu().contiguous()


def split(names, queries, image_emb, cfg):
    test = {p for q in queries for p in q["photos"]}
    is_test = torch.tensor([n in test for n in names], device=image_emb.device)
    closest = (image_emb @ image_emb[is_test].T).amax(1)
    near = {n for n, s in zip(names, closest.tolist()) if s > cfg.near_duplicate} - test
    rest = [n for n in names if n not in test and n not in near]
    order = torch.randperm(len(rest), generator=torch.Generator().manual_seed(cfg.seed)).tolist()
    cut = max(1, round(cfg.val_ratio * len(rest)))
    return {"test": sorted(test), "near_test": sorted(near),
            "val": sorted(rest[i] for i in order[:cut]), "train": sorted(rest[i] for i in order[cut:])}


def train(cfg, images_dir, captions, queries_path, out_dir, *, device="cuda"):
    """captions : {nom de photo: [légendes]}."""
    started, out_dir = time.time(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    names = sorted(p.stem for p in Path(images_dir).glob("*.jpg"))
    queries = load_queries(queries_path, names)
    photos = {}
    for n in names:
        with Image.open(Path(images_dir) / f"{n}.jpg") as im:
            im = im.convert("RGB")
            im.thumbnail((512, 512))  # largement assez pour une entrée de 224 px
            photos[n] = im

    encoder = Encoder(cfg, device)
    encoder.add_lora(cfg.lora_rank)  # LoRA neuf = modèle d'origine, donc c'est bien la mesure de départ
    gallery = encoder.embed_all(photos, names)
    before, before_rows = search(gallery, encoder.embed_texts([q["query"] for q in queries]), names, queries)
    groups = split(names, queries, gallery, cfg)
    for group in ("train", "val"):
        missing = [n for n in groups[group] if not captions.get(n)]
        if missing:
            raise ValueError(f"{len(missing)} photos sans légende dans {group}, par exemple {missing[0]}")
    if len(groups["train"]) < cfg.batch_size:
        raise ValueError("Pas assez de photos pour l'entraînement.")
    print("Photos :", {k: len(v) for k, v in groups.items()}, "| avant :", before, flush=True)

    val_queries = [{"query": captions[n][0], "photos": [n]} for n in groups["val"]]

    def validate():
        emb = encoder.embed_all(photos, groups["val"])
        return search(emb, encoder.embed_texts([q["query"] for q in val_queries]), groups["val"], val_queries)[0]["R@1"]

    params = list(encoder.trainable.values())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * (len(groups["train"]) // cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, cfg.lr, total_steps=steps, pct_start=0.1)
    scale, bias = encoder.model.logit_scale.exp().to(device), encoder.model.logit_bias.to(device)

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in encoder.trainable.items()}

    best = {"epoch": 0, "val_R@1": validate(), "state": snapshot()}  # l'epoch 0 peut gagner
    history = [{"epoch": 0, "val_R@1": best["val_R@1"]}]
    for epoch in range(1, cfg.epochs + 1):
        encoder.model.train()
        order, losses = torch.randperm(len(groups["train"])).tolist(), []
        for k in range(0, len(order) - cfg.batch_size + 1, cfg.batch_size):
            batch = [groups["train"][i] for i in order[k : k + cfg.batch_size]]
            pixels = torch.stack([encoder.train_transform(photos[n]) for n in batch])
            texts = [captions[n][torch.randint(len(captions[n]), ()).item()] for n in batch]
            loss = siglip_loss(encoder.images(pixels), encoder.texts(texts), scale, bias)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "val_R@1": validate()})
        print(json.dumps(history[-1]), flush=True)
        if history[-1]["val_R@1"] > best["val_R@1"]:
            best = {"epoch": epoch, "val_R@1": history[-1]["val_R@1"], "state": snapshot()}

    encoder.model.load_state_dict(best["state"], strict=False)
    gallery = encoder.embed_all(photos, names)
    after, after_rows = search(gallery, encoder.embed_texts([q["query"] for q in queries]), names, queries)
    save_file(best["state"], out_dir / "lora.safetensors")
    save_file({"embeddings": gallery.cpu().contiguous()}, out_dir / "gallery.safetensors")
    result = {"config": asdict(cfg), "groups": {k: len(v) for k, v in groups.items()}, "queries": len(queries),
              "before": before, "after": after, "best_epoch": best["epoch"], "history": history,
              "seconds": time.time() - started}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    (out_dir / "queries_detail.json").write_text(json.dumps(
        [{**a, "rank_before": b["rank"], "top5_before": b["top5"]} for b, a in zip(before_rows, after_rows)],
        indent=2, ensure_ascii=False))
    (out_dir / "splits.json").write_text(json.dumps({**groups, "gallery": names}, indent=2))
    return result
