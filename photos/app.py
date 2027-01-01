"""Recherche de photos sur Modal, après photos.prepare. À lancer depuis la racine du repo :

    uv run modal run -m photos.app::upload                 # envoie les photos réduites sur ton Volume
    uv run modal run --detach -m photos.app::caption       # légendes par un VLM ouvert
    uv run modal run -m photos.app::finetune               # demande data/photos/queries.json
"""

import json
from pathlib import Path

import modal

from clip.app import VOL, volume

LOCAL = Path("data/photos")
REMOTE = "photos"
CAPTIONER = "Qwen/Qwen3-VL-4B-Instruct"
# Sans cette règle, le VLM devine les lieux et se contredit d'une photo à l'autre.
NO_PLACE = " Ne nomme aucun lieu, pays ou monument, sauf si son nom est écrit sur la photo."
PROMPTS = [
    "Décris cette photo en une phrase simple, en français.",
    "Écris en français la courte recherche (3 à 8 mots) que quelqu'un taperait pour retrouver cette photo. "
    "Réponds seulement avec la recherche.",
    "En une phrase, en français, décris le lieu, les objets visibles et les couleurs de cette photo.",
]

app = modal.App("photos")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.16.0", "torchvision==0.29.2", "transformers==5.27.1", "peft==0.22.0", "accelerate",
        "safetensors==0.8.0", "pillow==13.0.0", "sentencepiece", "numpy",
    )
    .env({"HF_HOME": f"{VOL}/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("clip", "photos")
)


@app.function(image=image, volumes={VOL: volume}, gpu="A10", cpu=4, memory=16384, timeout=3 * 3600)
def caption_remote(limit: int | None, batch_size: int = 16):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    volume.reload()
    root = Path(VOL) / REMOTE
    path = root / "captions.jsonl"
    done = {json.loads(line)["photo"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [p for p in sorted((root / "images").glob("*.jpg")) if p.stem not in done][:limit]
    print(f"{len(done)} déjà légendées, {len(todo)} à faire", flush=True)
    processor = AutoProcessor.from_pretrained(CAPTIONER)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(CAPTIONER, dtype=torch.bfloat16).cuda().eval()

    for k in range(0, len(todo), batch_size):
        batch, results = todo[k : k + batch_size], []
        photos = []
        for p in batch:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((768, 768))
                photos.append(im)
        for prompt in PROMPTS:
            text = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt + NO_PLACE}]}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(text=[text] * len(photos), images=photos, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            answers = processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            results.append([a.strip().strip('"«» ') for a in answers])
        with open(path, "a", encoding="utf-8") as f:
            for i, p in enumerate(batch):
                row = {"photo": p.stem, "captions": [r[i] for r in results if r[i]]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        volume.commit()  # une coupure ne perd qu'un batch
        print(f"{k + len(batch)}/{len(todo)}", results[0][0], "|", results[1][0], flush=True)
    return path.read_text()


@app.function(image=image, volumes={VOL: volume}, gpu="A10", cpu=4, memory=16384, timeout=3600)
def finetune_remote(config: dict, run_name: str):
    from photos.train import Config, train

    volume.reload()
    root = Path(VOL) / REMOTE
    rows = [json.loads(line) for line in (root / "captions.jsonl").read_text().splitlines()]
    out = root / "runs" / run_name
    if (out / "result.json").exists():
        raise ValueError(f"Le run {run_name!r} existe déjà.")
    train(Config(**config), root / "images", {r["photo"]: r["captions"] for r in rows}, root / "queries.json", out)
    volume.commit()
    return {p.name: p.read_bytes() for p in out.iterdir()}


@app.function(image=image, volumes={VOL: volume}, gpu="A10", cpu=4, memory=16384, timeout=1800)
def zero_shot_remote(model_name: str):
    from safetensors.torch import save

    from photos.train import zero_shot

    volume.reload()
    root = Path(VOL) / REMOTE
    result, gallery = zero_shot(model_name, root / "images", root / "queries.json")
    return result, save({"embeddings": gallery})


@app.local_entrypoint()
def compare(models: str = "google/siglip2-base-patch16-224,google/siglip2-large-patch16-384,google/siglip2-so400m-patch14-384"):
    """Compare des modèles d'origine sur tes requêtes, en parallèle."""
    for result, gallery in zero_shot_remote.map(models.split(",")):
        out = LOCAL / "runs" / ("origine-" + result["model"].split("/")[-1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "gallery.safetensors").write_bytes(gallery)
        print(result["model"], result["scores"], f"MRR {result['mrr']:.3f}", flush=True)


@app.local_entrypoint()
def upload():
    files = sorted((LOCAL / "images").glob("*.jpg"))
    if not (LOCAL / "manifest.json").exists() or not files:
        raise SystemExit("Lance d'abord photos.prepare.")
    with volume.batch_upload(force=True) as batch:  # le manifest, avec les noms d'origine, reste sur le Mac
        batch.put_directory(LOCAL / "images", f"/{REMOTE}/images")
    print(f"{len(files)} photos envoyées sur le Volume Modal")


@app.local_entrypoint()
def caption(limit: int = 0):
    text = caption_remote.remote(limit or None)
    (LOCAL / "captions.jsonl").write_text(text, encoding="utf-8")
    print(len(text.splitlines()), "photos légendées :", LOCAL / "captions.jsonl")


@app.local_entrypoint()
def finetune(run_name: str = "lora", epochs: int = 10, lr: float = 1e-4, seed: int = 0):
    queries = LOCAL / "queries.json"
    if not queries.exists():
        raise SystemExit(f"Il manque {queries}")
    with volume.batch_upload(force=True) as batch:
        batch.put_file(queries, f"/{REMOTE}/queries.json")
    files = finetune_remote.remote({"epochs": epochs, "lr": lr, "seed": seed}, run_name)
    out = LOCAL / "runs" / run_name
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    result = json.loads(files["result.json"])
    print("Avant :", result["before"], "\nAprès :", result["after"], "\nDétail :", out)
