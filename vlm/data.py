"""Données du Mini-VLM, au même format que clip/data.py : images.bin + index.json.

Étape 1 : légendes de Flickr30k (déjà préparées). Étape 2 : questions-réponses de VQAv2.
"""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from clip.data import SHORT_SIDE

from .model import IGNORE

VQA_REPO = "HuggingFaceM4/the_cauldron"
VQA_REVISION = "847a98a779b1652d65111daf20c972dfcd333605"
VQA_VAL = 1000
IMAGE_TOKEN = "<|image_pad|>"  # existe déjà dans le vocabulaire de Qwen3
CAPTION_PROMPT = "Describe the image in one sentence."
MAX_TURNS = 8


def _shrink(raw):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    scale = SHORT_SIDE / min(image.size)
    if scale < 1:
        image = image.resize([max(SHORT_SIDE, round(s * scale)) for s in image.size], Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def pack_vqa(shards, out_dir, val_size=VQA_VAL, workers=8):
    """shards : chemins de fichiers parquet, lus un par un (peut être un générateur)."""
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index, seen, offset = [], set(), 0
    with open(out_dir / "images.bin", "wb") as blob, ProcessPoolExecutor(workers) as pool:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(256, columns=["images", "texts"]):
                raws, dialogs = [], []
                for row in batch.to_pylist():
                    raw = row["images"][0]["bytes"]
                    digest = hashlib.sha1(raw).digest()
                    if len(row["images"]) != 1 or digest in seen:
                        continue  # une image en double pourrait finir à la fois en train et en validation
                    seen.add(digest)
                    raws.append(raw)
                    dialogs.append([[t["user"], t["assistant"]] for t in row["texts"]])
                for jpeg, qas in zip(pool.map(_shrink, raws, chunksize=16), dialogs, strict=True):
                    blob.write(jpeg)
                    index.append({"split": "train", "qas": qas, "offset": offset, "size": len(jpeg)})
                    offset += len(jpeg)
    if len(index) <= val_size:
        raise ValueError("Pas assez d'images.")
    for i in torch.randperm(len(index), generator=torch.Generator().manual_seed(0))[:val_size].tolist():
        index[i]["split"] = "val"
    (out_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")  # en dernier : marque la fin
    return {s: sum(r["split"] == s for r in index) for s in ("train", "val")}


class ImageDialogs(Dataset):
    """Un élément = une image et une liste de (question, réponse)."""

    def __init__(self, data_dir, split, image_size, limit=None):
        data_dir = Path(data_dir)
        records = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
        self.records = [r for r in records if r["split"] == split][:limit]
        self.blob = np.fromfile(data_dir / "images.bin", dtype=np.uint8)
        self.train = split == "train"
        self.epoch_seed = 0  # changé à chaque epoch
        self.transform = v2.Compose([  # prétraitement de SigLIP 2 : image étirée en carré, valeurs dans [-1, 1]
            v2.ToImage(), v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.records)

    def pixels(self, i):
        r = self.records[i]
        jpeg = self.blob[r["offset"] : r["offset"] + r["size"]].tobytes()
        return self.transform(Image.open(io.BytesIO(jpeg)).convert("RGB"))

    def __getitem__(self, i):
        r = self.records[i]
        # Le hasard ne dépend que de (epoch, image) : une reprise en milieu d'epoch revoit les mêmes données.
        rng = torch.Generator().manual_seed(self.epoch_seed * 1_000_003 + i)
        if "captions" in r:
            k = torch.randint(len(r["captions"]), (), generator=rng).item() if self.train else 0
            qas = [[CAPTION_PROMPT, r["captions"][k].strip()]]
        else:
            order = torch.randperm(len(r["qas"]), generator=rng).tolist() if self.train else range(len(r["qas"]))
            qas = [r["qas"][k] for k in list(order)[:MAX_TURNS]]
        return self.pixels(i), qas


class ChatCollate:
    """Dialogue au format de Qwen3 sans réflexion. La loss ne porte que sur les réponses."""

    def __init__(self, tokenizer, patches):
        self.tokenizer = tokenizer
        self.image = IMAGE_TOKEN * patches + "\n"
        self.pad = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def prompt(self, question, first=True):
        question = question.replace(IMAGE_TOKEN, "")
        return self.ids(
            f"<|im_start|>user\n{self.image if first else ''}{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def encode(self, qas):
        ids, labels = [], []
        for turn, (question, answer) in enumerate(qas):
            prompt, reply = self.prompt(question, turn == 0), self.ids(answer + "<|im_end|>")
            newline = self.ids("\n")
            ids += prompt + reply + newline
            labels += [IGNORE] * len(prompt) + reply + [IGNORE] * len(newline)
        return ids, labels

    def __call__(self, batch):
        pixels, dialogs = zip(*batch)
        encoded = [self.encode(qas) for qas in dialogs]
        length = max(len(ids) for ids, _ in encoded)
        input_ids = torch.full((len(batch), length), self.pad)
        labels = torch.full((len(batch), length), IGNORE)
        mask = torch.zeros((len(batch), length), dtype=torch.long)
        for i, (ids, lab) in enumerate(encoded):
            input_ids[i, : len(ids)], labels[i, : len(ids)] = torch.tensor(ids), torch.tensor(lab)
            mask[i, : len(ids)] = 1
        return torch.stack(pixels), input_ids, mask, labels
