"""Extrait une fois pour toutes les activations du Mini-CLIP, pour travailler ensuite sans GPU.

    uv run modal run --detach -m clip.activations

Repo privé slayt/mini-clip-activations (dataset) :
    meta.json                    images, splits, légendes, et indices des sous-ensembles
    full/{best,init,random}      run ref, toutes les images
    best/<run>                   meilleur checkpoint de chaque run, sous-ensemble
    steps/<run>/step_XXXXXX      tous les checkpoints de ref et ref-seed1, sous-ensemble

Dans chaque fichier : layer1, layer2, layer3 (moyennés sur l'image), h (sortie du ResNet, donc
layer4 moyenné), u ; g et v pour les légendes de val et test ; W_u, b_u, W_v, b_v, logit_scale.
"""

import json

import modal

from .app import DATA_DIR, RUNS_DIR, VOL, hf_secret, image, volume

RUNS = ["ref", "ref-seed1", "ref-seed2", "temp-fixe", "fige", "batch-64", "batch-1024"]
STEP_RUNS = ["ref", "ref-seed1"]
TRAIN_SUBSET = 2000
app = modal.App("mini-clip-activations")


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, gpu="A10", cpu=8, memory=32768, timeout=2 * 3600)
def extract(dry_run: bool):
    import tempfile
    from pathlib import Path

    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import load_file, save_file
    from torch.utils.data import ConcatDataset, DataLoader
    from torchvision.models import resnet50
    from torchvision.transforms import v2
    from transformers import AutoTokenizer

    from clip.data import Collate, Flickr30k
    from clip.metrics import recall_at_k
    from clip.model import TEXT_MODEL, MiniCLIP

    runs, out = Path(RUNS_DIR), Path(tempfile.mkdtemp())
    limit = 256 if dry_run else None

    # Images décodées une seule fois, en uint8, avec le recadrage de l'évaluation pour tous les splits.
    parts = [Flickr30k(DATA_DIR, s, limit) for s in ("train", "val", "test")]
    for part in parts:
        part.train = False
        part.transform = v2.Compose([v2.ToImage(), v2.Resize(256, antialias=True), v2.CenterCrop(224)])
    records = [r for part in parts for r in part.records]
    loader = DataLoader(ConcatDataset(parts), 256, num_workers=8, collate_fn=Collate(AutoTokenizer.from_pretrained(TEXT_MODEL)))
    pixels = torch.cat([batch[0] for batch in loader])
    print("Images :", tuple(pixels.shape), flush=True)

    held_out = [i for i, r in enumerate(records) if r["split"] != "train"]
    train_ids = [i for i, r in enumerate(records) if r["split"] == "train"]
    chosen = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(0))[:TRAIN_SUBSET].tolist()
    subset = sorted(train_ids[i] for i in chosen) + held_out
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    captions = [(i, c) for i in held_out for c in records[i]["captions"]]
    tokens = [
        tokenizer([c for _, c in captions[k : k + 256]], padding=True, truncation=True, max_length=64, return_tensors="pt")
        for k in range(0, len(captions), 256)
    ]
    (out / "meta.json").write_text(json.dumps({
        "images": [{k: r[k] for k in ("filename", "split", "captions")} for r in records],
        "subset": subset,  # ligne k des fichiers best/ et steps/ = image subset[k]
        "caption_image": [i for i, _ in captions],  # ligne j de g et v = légende de l'image caption_image[j]
    }))
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    def prepare(ids):
        return (pixels[ids].cuda().float() / 255 - mean) / std

    @torch.no_grad()
    def image_features(resnet, ids):
        grabbed, kept = {}, {n: [] for n in ("layer1", "layer2", "layer3", "h")}
        hooks = [
            getattr(resnet, n).register_forward_hook(lambda m, i, o, n=n: grabbed.update({n: o.mean((2, 3))}))
            for n in ("layer1", "layer2", "layer3")
        ]
        for k in range(0, len(ids), 256):
            grabbed["h"] = resnet(prepare(ids[k : k + 256]))
            for n in kept:
                kept[n].append(grabbed[n])
        for hook in hooks:
            hook.remove()
        return {n: torch.cat(v) for n, v in kept.items()}

    def save(path, tensors):
        half = {}
        for name, t in tensors.items():
            t = t.detach().contiguous().cpu()
            half[name] = t if name in ("W_u", "b_u", "W_v", "b_v", "logit_scale") else t.half()
            if not torch.isfinite(half[name]).all():
                raise RuntimeError(f"{path} : valeurs non finies dans {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(half, path)

    model = MiniCLIP().cuda()

    @torch.no_grad()
    def process(weights, path, ids):
        model.load_state_dict(load_file(weights), strict=True)
        model.eval()
        feats = image_features(model.image_encoder, ids)
        feats["u"] = torch.nn.functional.normalize(model.image_proj(feats["h"]), dim=-1)
        g = []
        for t in tokens:
            mask = t["attention_mask"].cuda()
            hidden = model.text_encoder(input_ids=t["input_ids"].cuda(), attention_mask=mask).last_hidden_state
            g.append((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
        feats["g"] = torch.cat(g)
        feats["v"] = torch.nn.functional.normalize(model.text_proj(feats["g"]), dim=-1)
        feats |= {"W_u": model.image_proj.weight, "b_u": model.image_proj.bias, "W_v": model.text_proj.weight,
                  "b_v": model.text_proj.bias, "logit_scale": model.logit_scale}
        save(path, feats)
        return feats

    def check(run, feats, ids):
        """Le Recall recalculé doit retomber sur celui du run."""
        rows = [k for k, i in enumerate(ids) if records[i]["split"] == "test"]
        position = {ids[k]: n for n, k in enumerate(rows)}
        cols = [j for j, (i, _) in enumerate(captions) if i in position]
        owner = torch.tensor([position[captions[j][0]] for j in cols]).cuda()
        got = recall_at_k(feats["u"][rows], feats["v"][cols], owner)
        want = json.loads((runs / run / "result.json").read_text())["test"]
        gap = max(abs(got[k] - want[k]) for k in want)
        print(f"{run} : t2i R@1 {got['t2i_R@1']:.2f} (run : {want['t2i_R@1']:.2f}), écart max {gap:.2f}", flush=True)
        if gap > 0.5 and not dry_run:
            raise RuntimeError("Le Recall ne correspond pas au run.")

    everything = list(range(len(records)))
    check("ref", process(runs / "ref/best.safetensors", out / "full/best.safetensors", everything), everything)
    process(runs / "ref/snapshots/step_000000.safetensors", out / "full/init.safetensors", everything)

    # Réseau aléatoire : on cale d'abord BatchNorm sur des images, sinon ses activations n'ont pas d'échelle.
    torch.manual_seed(0)
    random_net = resnet50(weights=None)
    random_net.fc = torch.nn.Identity()
    random_net.cuda().train()
    for m in random_net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = None
    with torch.no_grad():
        for k in range(0, min(5120, len(train_ids)), 256):
            random_net(prepare(train_ids[k : k + 256]))
    save(out / "full/random.safetensors", image_features(random_net.eval(), everything))
    print("full : fait", flush=True)

    for run in RUNS:
        check(run, process(runs / run / "best.safetensors", out / f"best/{run}.safetensors", subset), subset)
    for run in STEP_RUNS:
        files = sorted((runs / run / "snapshots").glob("*.safetensors"))
        for f in files[:2] if dry_run else files:
            process(f, out / f"steps/{run}/{f.name}", subset)
        print(f"steps/{run} : {len(files)} checkpoints", flush=True)

    sizes = {p.relative_to(out).as_posix(): p.stat().st_size for p in out.rglob("*") if p.is_file()}
    print(f"Total : {len(sizes)} fichiers, {sum(sizes.values()) / 1e9:.2f} Go", flush=True)
    if dry_run:
        return
    api = HfApi()
    repo_id = api.create_repo("mini-clip-activations", repo_type="dataset", private=True, exist_ok=True).repo_id
    if not api.repo_info(repo_id, repo_type="dataset").private:  # contient les légendes de Flickr30k
        raise RuntimeError(f"{repo_id} n'est pas privé.")
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=out, commit_message="Activations")
    remote = {e.path: e.size for e in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True) if hasattr(e, "size")}
    if any(remote.get(name) != size for name, size in sizes.items()):
        raise RuntimeError("Copie incomplète")
    print("OK activations envoyées", flush=True)


@app.local_entrypoint()
def main(dry_run: bool = False):
    if dry_run:
        extract.remote(True)
    else:
        print("Lancé :", extract.spawn(False).object_id)
