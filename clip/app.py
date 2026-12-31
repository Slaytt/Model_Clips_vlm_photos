"""Mini-CLIP sur Modal. À lancer depuis la racine du repo :

    uv run modal run -m clip.app::check_secret
    uv run modal run -m clip.app::prepare
    uv run modal run -m clip.app --smoke --run-name smoke --stop-after 1   # puis sans --stop-after : reprise
    uv run modal run --detach -m clip.app --run-name ref
"""

import json
import modal

GPU_USD_PER_SECOND = {  # modal.com/pricing, relevé le 2026-12-30
    "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100-40GB": 0.000608, "A100-80GB": 0.000747,
}
CPU_CORES, MEMORY_GIB = 8, 24
VOL = "/vol"
DATA_DIR, RUNS_DIR = f"{VOL}/flickr30k", f"{VOL}/runs/clip"

app = modal.App("mini-clip")
volume = modal.Volume.from_name("model-clips", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.16.0", "torchvision==0.29.2", "transformers==5.27.1",
        "huggingface-hub==2.9.0", "safetensors==0.8.0", "pillow==13.0.0", "numpy",
    )
    .env({"HF_HOME": f"{VOL}/cache/hf", "TORCH_HOME": f"{VOL}/cache/torch", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("clip")
)


def usd_per_hour(gpu):
    return 3600 * (GPU_USD_PER_SECOND[gpu] + CPU_CORES * 0.0000131 + MEMORY_GIB * 0.00000222)


@app.function(image=image, secrets=[hf_secret], timeout=120)
def check_secret():
    """Affiche le compte et les droits du token, jamais le token."""
    from huggingface_hub import HfApi

    info = HfApi().whoami()
    token = info["auth"]["accessToken"]
    print("compte :", info["name"], "| rôle :", token["role"])
    if token["role"] == "fineGrained":
        print("droits :", json.dumps(token.get("fineGrained", {}), indent=2))


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, cpu=8, memory=8192, timeout=3600)
def prepare():
    import tempfile
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    from clip.data import EXPECTED, REPO, REVISION, pack

    if (Path(DATA_DIR) / "index.json").exists():
        print("Déjà préparé.")
        return
    with tempfile.TemporaryDirectory() as tmp:  # le zip de 4,4 Go ne va pas sur le Volume
        zip_path, csv_path = (
            hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=tmp)
            for name in ("flickr30k-images.zip", "flickr_annotations_30k.csv")
        )
        counts = pack(zip_path, csv_path, DATA_DIR)
    if counts != EXPECTED:
        (Path(DATA_DIR) / "index.json").unlink()
        raise RuntimeError(f"Splits inattendus : {counts}")
    volume.commit()
    print("Prêt :", counts)


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, gpu="A10",
              cpu=CPU_CORES, memory=MEMORY_GIB * 1024, timeout=6 * 3600)
def train_remote(config: dict, gpu: str, max_cost: float, stop_after: int | None, push: bool):
    from huggingface_hub import HfApi

    from clip.train import Config, train

    cfg = Config(**config)
    volume.reload()
    api = HfApi()
    repo_id = None
    if push:  # avant l'entraînement : un token sans écriture échoue tout de suite
        repo_id = api.create_repo("mini-clip-flickr30k", private=True, exist_ok=True).repo_id

    def on_epoch(run_dir, epoch):
        volume.commit()
        if not repo_id:
            return
        try:  # last.pt (optimiseur compris, ~1 Go) reste sur le Volume
            api.upload_folder(
                repo_id=repo_id, folder_path=run_dir, path_in_repo=cfg.run_name,
                allow_patterns=["*.json", "*.jsonl", "best.safetensors"], commit_message=f"{cfg.run_name} epoch {epoch}",
            )
        except Exception as error:  # une panne de HF ne doit pas tuer un run payant
            print(f"ATTENTION : envoi sur HF raté à l'epoch {epoch} : {error!r}", flush=True)

    result = train(
        cfg, DATA_DIR, RUNS_DIR, workers=CPU_CORES, usd_per_hour=usd_per_hour(gpu),
        max_cost=max_cost, stop_after=stop_after, on_epoch=on_epoch,
    )
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_name: str, epochs: int = 30, batch_size: int = 256, temperature: float = 0.07,
         fixed_temperature: bool = False, freeze_encoders: bool = False, seed: int = 0,
         gpu: str = "A10", max_cost: float = 8.0, stop_after: int = 0, push: bool = True, smoke: bool = False):
    config = {
        "run_name": run_name, "epochs": epochs, "batch_size": batch_size, "temperature": temperature,
        "learn_temperature": not fixed_temperature, "freeze_encoders": freeze_encoders, "seed": seed,
    }
    if smoke:
        config |= {"epochs": 3, "batch_size": 64, "limit_train": 640, "limit_eval": 200}
        max_cost = min(max_cost, 0.8)
    print(f"{gpu} : {usd_per_hour(gpu):.2f} $/h, arrêt après l'epoch qui dépasse {max_cost} $")
    result = train_remote.with_options(gpu=gpu).remote(config, gpu, max_cost, stop_after or None, push)
    print(json.dumps(result, indent=2))
