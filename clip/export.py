"""Copie les checkpoints intermédiaires du Volume vers Hugging Face (repo privé, ou public avec --public).

    uv run modal run -m clip.export::usage
    uv run modal run --detach -m clip.export --runs ref,ref-seed1,fige
"""

import json

import modal

from .app import DATA_DIR, RUNS_DIR, VOL, hf_secret, image, volume

REPO_NAME, PUBLIC_REPO_NAME = "mini-clip-checkpoints", "mini-clip-flickr30k-variants"
CARD = """---
tags: [clip, contrastive-learning, interpretability]
---

# Mini-CLIP variants: training checkpoints

Intermediate checkpoints of a small CLIP-style model (ResNet-50 + DistilBERT, 256-d shared space)
trained on Flickr30k for 30 epochs. One folder per run, with `config.json`, `metrics.jsonl`,
`result.json` and `snapshots/step_XXXXXX.safetensors`.

Learning project, for research and educational use only. Check the Flickr30k terms before any other use.
"""
app = modal.App("mini-clip-export")


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, timeout=600)
def usage():
    """Place prise sur Hugging Face (historique compris) et par les runs sur le Volume."""
    from pathlib import Path

    from huggingface_hub import HfApi

    api = HfApi()
    user, total = api.whoami()["name"], 0
    listings = (("model", api.list_models), ("dataset", api.list_datasets), ("space", api.list_spaces))
    for kind, listing in listings:
        for repo in listing(author=user):
            info = api.repo_info(repo.id, repo_type=kind, expand=["usedStorage", "private"])
            size = getattr(info, "used_storage", None) or 0
            total += size if info.private else 0
            print(f"HF {kind} {repo.id} privé={info.private} {size / 1e9:.1f} Go")
    print(f"HF total privé : {total / 1e9:.1f} Go")
    for run in sorted(Path(RUNS_DIR).iterdir()):
        files = list((run / "snapshots").glob("*.safetensors"))
        print(f"Volume {run.name} : {len(files)} checkpoints, {sum(f.stat().st_size for f in files) / 1e9:.1f} Go")


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, cpu=4, memory=16384, timeout=3 * 3600)
def export(runs: list[str], public: bool):
    from pathlib import Path

    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = api.create_repo(PUBLIC_REPO_NAME if public else REPO_NAME, private=not public, exist_ok=True).repo_id
    if api.repo_info(repo_id).private == public:
        raise RuntimeError(f"{repo_id} n'a pas la visibilité attendue.")
    if public:  # jamais d'images, de légendes ni de noms de fichiers ici
        api.upload_file(repo_id=repo_id, path_in_repo="README.md", path_or_fileobj=CARD.encode())
    else:
        index = json.loads((Path(DATA_DIR) / "index.json").read_text())
        splits = {s: [r["filename"] for r in index if r["split"] == s] for s in ("train", "val", "test")}
        api.upload_file(repo_id=repo_id, path_in_repo="splits.json", path_or_fileobj=json.dumps(splits).encode())

    for run in runs:  # un commit par run : une coupure ne perd pas les runs déjà envoyés
        folder = Path(RUNS_DIR) / run
        api.upload_folder(
            repo_id=repo_id, folder_path=folder, path_in_repo=run, commit_message=run,
            allow_patterns=["snapshots/*.safetensors", "*.json", "*.jsonl"],
        )
        local = {f"{run}/snapshots/{f.name}": f.stat().st_size for f in (folder / "snapshots").glob("*.safetensors")}
        remote = {e.path: e.size for e in api.list_repo_tree(repo_id, f"{run}/snapshots")}
        if local != remote:
            raise RuntimeError(f"{run} : copie incomplète")
        print(f"OK {run} : {len(local)} checkpoints, {sum(local.values()) / 1e9:.1f} Go", flush=True)


@app.local_entrypoint()
def main(runs: str, public: bool = False):
    names = [r.strip() for r in runs.split(",") if r.strip()]
    print("Lancé :", export.spawn(names, public).object_id, names, "PUBLIC" if public else "privé")
