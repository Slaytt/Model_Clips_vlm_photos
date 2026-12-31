"""Flickr30k : préparation (une fois) et chargement.

Lire 31 000 petits fichiers sur un Volume est lent. La préparation réduit donc les
images (petit côté = 256 px) et les range dans un seul fichier, images.bin, que
index.json permet de découper.
"""

import csv
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

REPO = "nlphuji/flickr30k"
REVISION = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
SHORT_SIDE = 256
MAX_TOKENS = 64
EXPECTED = {"train": 29000, "val": 1014, "test": 1000}

_zip = None


def _open_zip(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def _shrink(member):
    image = Image.open(io.BytesIO(_zip.read(member))).convert("RGB")
    scale = SHORT_SIDE / min(image.size)
    if scale < 1:
        image = image.resize([max(SHORT_SIDE, round(s * scale)) for s in image.size], Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def pack(zip_path, csv_path, out_dir, workers=8):
    """Écrit images.bin et index.json. index.json arrive en dernier : s'il existe, tout est complet."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        members = {
            Path(name).name: name
            for name in archive.namelist()
            if name.endswith(".jpg") and "__MACOSX" not in name and not Path(name).name.startswith("._")
        }
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    index, offset = [], 0
    with (
        open(out_dir / "images.bin", "wb") as blob,
        ProcessPoolExecutor(workers, initializer=_open_zip, initargs=(str(zip_path),)) as pool,
    ):
        jpegs = pool.map(_shrink, [members[r["filename"]] for r in rows], chunksize=64)
        for row, jpeg in zip(rows, jpegs, strict=True):
            blob.write(jpeg)
            index.append({
                "filename": row["filename"], "split": row["split"], "captions": json.loads(row["raw"]),
                "offset": offset, "size": len(jpeg),
            })
            offset += len(jpeg)
    (out_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return {s: sum(r["split"] == s for r in index) for s in ("train", "val", "test")}


def _transform(train):
    crop = (
        v2.RandomResizedCrop(224, scale=(0.5, 1.0), antialias=True)
        if train
        else v2.Compose([v2.Resize(256, antialias=True), v2.CenterCrop(224)])
    )
    # Pas de flip horizontal : des légendes parlent de gauche et de droite.
    return v2.Compose([
        v2.ToImage(), crop, v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class Flickr30k(Dataset):
    """Un élément = une image. En train, une légende au hasard parmi les 5 ; sinon toutes.

    Une image n'apparaît donc qu'une fois par batch, ce qui évite les faux négatifs évidents.
    """

    def __init__(self, data_dir, split, limit=None):
        data_dir = Path(data_dir)
        records = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
        self.records = [r for r in records if r["split"] == split][:limit]
        self.blob = np.fromfile(data_dir / "images.bin", dtype=np.uint8)  # ~1 Go, en RAM
        self.train = split == "train"
        self.transform = _transform(self.train)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        jpeg = self.blob[r["offset"] : r["offset"] + r["size"]].tobytes()
        pixels = self.transform(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        captions = r["captions"]
        if self.train:
            captions = [captions[torch.randint(len(captions), ()).item()]]
        return pixels, captions


class Collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        pixels, captions = zip(*batch)
        tokens = self.tokenizer(
            [c for cs in captions for c in cs],
            padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt",
        )
        owner = torch.tensor([i for i, cs in enumerate(captions) for _ in cs])
        return torch.stack(pixels), tokens["input_ids"], tokens["attention_mask"], owner
