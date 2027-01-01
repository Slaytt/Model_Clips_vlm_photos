"""Mini-VLM sur Modal. À lancer depuis la racine du repo :

    uv run modal run --detach -m vlm.app::prepare_vqa
    uv run modal run -m vlm.app --stage 1 --run-name smoke1 --smoke
    uv run modal run -m vlm.app --stage 2 --run-name smoke2 --init-from smoke1 --smoke
    uv run modal run --detach -m vlm.app --stage 1 --run-name mlp
    uv run modal run --detach -m vlm.app --stage 2 --run-name lora --init-from mlp
    uv run modal run --detach -m vlm.app --stage 3 --run-name mix --init-from lora
"""

import json

import modal

from clip.app import CPU_CORES, MEMORY_GIB, VOL, hf_secret, usd_per_hour, volume

RUNS_DIR = f"{VOL}/runs/vlm"
VQA_SHARDS = 22  # tout VQAv2 : 82 772 images, avant retrait des doublons

app = modal.App("mini-vlm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.16.0", "torchvision==0.29.2", "transformers==5.27.1", "peft==0.22.0", "accelerate",
        "huggingface-hub==2.9.0", "safetensors==0.8.0", "pillow==13.0.0", "pyarrow==27.0.0", "numpy",
    )
    .env({"HF_HOME": f"{VOL}/cache/hf", "TORCH_HOME": f"{VOL}/cache/torch", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("clip", "vlm")
)


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, cpu=8, memory=16384, timeout=2 * 3600)
def prepare_vqa():
    import tempfile
    from pathlib import Path

    from huggingface_hub import HfApi, hf_hub_download

    from vlm.data import VQA_REPO, VQA_REVISION, pack_vqa

    out = Path(VOL) / "vqav2"
    if (out / "index.json").exists():
        print("Déjà préparé.")
        return
    files = HfApi().list_repo_files(VQA_REPO, repo_type="dataset", revision=VQA_REVISION)
    names = sorted(n for n in files if n.startswith("vqav2/") and n.endswith(".parquet"))
    if len(names) != VQA_SHARDS:
        raise RuntimeError(f"{len(names)} fichiers au lieu de {VQA_SHARDS}")

    def shards():  # un seul fichier (~600 Mo) sur le disque à la fois
        for name in names:
            with tempfile.TemporaryDirectory() as tmp:
                print(name, flush=True)
                yield hf_hub_download(VQA_REPO, name, repo_type="dataset", revision=VQA_REVISION, local_dir=tmp)

    counts = pack_vqa(shards(), out)
    volume.commit()
    print("Prêt :", counts)


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, gpu="A10",
              cpu=CPU_CORES, memory=MEMORY_GIB * 1024, timeout=12 * 3600)
def train_remote(config: dict, gpu: str, max_cost: float, stop_after: int | None, push: bool):
    from huggingface_hub import HfApi

    from vlm.train import Config, train

    cfg = Config(**config)
    volume.reload()
    api = HfApi()
    repo_id = api.create_repo("mini-vlm-siglip2-qwen3", private=True, exist_ok=True).repo_id if push else None

    def on_epoch(run_dir, epoch):
        volume.commit()
        if not repo_id:
            return
        try:
            api.upload_folder(
                repo_id=repo_id, folder_path=run_dir, path_in_repo=cfg.run_name,
                allow_patterns=["*.json", "*.jsonl", "best.safetensors"], commit_message=f"{cfg.run_name} epoch {epoch}",
            )
        except Exception as error:  # une panne de HF ne doit pas tuer un run payant
            print(f"ATTENTION : envoi sur HF raté à l'epoch {epoch} : {error!r}", flush=True)

    result = train(
        cfg, VOL, RUNS_DIR, workers=CPU_CORES, usd_per_hour=usd_per_hour(gpu),
        max_cost=max_cost, stop_after=stop_after, on_epoch=on_epoch,
        on_save=volume.commit,
    )
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_name: str, stage: int, init_from: str = "", epochs: int = 0, batch_size: int = 64,
         llm: str = "Qwen/Qwen3-0.6B", lora_rank: int = 16, seed: int = 0, gpu: str = "A10", max_cost: float = 8.0, stop_after: int = 0,
         push: bool = True, smoke: bool = False):
    if stage not in (1, 2, 3) or (stage > 1) != bool(init_from):
        raise SystemExit("--stage 1 sans --init-from, ou --stage 2 ou 3 avec --init-from <run de l'étape d'avant>")
    config = {"run_name": run_name, "batch_size": batch_size, "seed": seed, "llm": llm}
    if stage == 1:
        config |= {"dataset": "flickr30k", "epochs": epochs or 10}
    elif stage == 3:  # 29 000 images de chaque, autant que Flickr30k en a
        config |= {"dataset": "flickr30k+vqav2", "epochs": epochs or 1, "init_from": init_from, "limit_train": 29000,
                   "lora_rank": lora_rank, "lr_projector": 1e-4, "lr_lora": 1e-4}
    else:
        config |= {"dataset": "vqav2", "epochs": epochs or 3, "init_from": init_from,
                   "lora_rank": lora_rank, "lr_projector": 1e-4}
    if smoke:
        config |= {"epochs": 2, "limit_train": 1280, "limit_eval": 128, "descriptions": 5}
        max_cost = min(max_cost, 0.8)
    print(f"{gpu} : {usd_per_hour(gpu):.2f} $/h, arrêt après l'epoch qui dépasse {max_cost} $")
    fn, args = train_remote.with_options(gpu=gpu), (config, gpu, max_cost, stop_after or None, push)
    if smoke:
        print(json.dumps(fn.remote(*args), indent=2, ensure_ascii=False))
    else:  # spawn : ne dépend plus du Mac, à condition de lancer avec --detach
        print("Lancé :", fn.spawn(*args).object_id, "| suivi : uv run modal app logs <app-id> -f")
