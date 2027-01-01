"""Mini-CLIP sur Modal. À lancer depuis la racine du repo :

    uv run modal run -m clip.app::check_secret
    uv run modal run -m clip.app::prepare
    uv run modal run -m clip.app::main --smoke --run-name smoke --stop-after 1   # puis sans --stop-after : reprise
    uv run modal run --detach -m clip.app::main --run-name ref
    uv run modal run --detach -m clip.app::coco   # COCO, pré-entraînement, puis affinage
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

    from clip.data import EXPECTED, REPO, REVISION, flickr_rows, pack

    if (Path(DATA_DIR) / "index.json").exists():
        print("Déjà préparé.")
        return
    with tempfile.TemporaryDirectory() as tmp:  # le zip de 4,4 Go ne va pas sur le Volume
        zip_path, csv_path = (
            hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=tmp)
            for name in ("flickr30k-images.zip", "flickr_annotations_30k.csv")
        )
        counts = pack(zip_path, flickr_rows(csv_path), DATA_DIR)
    if counts != EXPECTED:
        (Path(DATA_DIR) / "index.json").unlink()
        raise RuntimeError(f"Splits inattendus : {counts}")
    volume.commit()
    print("Prêt :", counts)


@app.function(image=image, secrets=[hf_secret], volumes={VOL: volume}, gpu="A10",
              cpu=CPU_CORES, memory=MEMORY_GIB * 1024, timeout=6 * 3600,
              single_use_containers=True)  # volume.reload() échoue si un run précédent a laissé un fichier ouvert
def train_remote(config: dict, gpu: str, max_cost: float, stop_after: int | None, push: bool,
                 then: list | None = None):
    """then : arguments du run à lancer ensuite, si celui-ci va au bout."""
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
        # Les poids ne partent qu'à la fin : chaque version envoyée reste dans l'historique et use le quota
        # privé (100 Go). D'ici là, ils sont sur le Volume, comme last.pt.
        patterns = ["*.json", "*.jsonl"] + ["best.safetensors"] * (run_dir / "result.json").exists()
        try:
            api.upload_folder(
                repo_id=repo_id, folder_path=run_dir, path_in_repo=cfg.run_name,
                allow_patterns=patterns, commit_message=f"{cfg.run_name} epoch {epoch}",
            )
        except Exception as error:  # une panne de HF ne doit pas tuer un run payant
            print(f"ATTENTION : envoi sur HF raté à l'epoch {epoch} : {error!r}", flush=True)

    result = train(
        cfg, f"{VOL}/{cfg.dataset}", RUNS_DIR, workers=CPU_CORES, usd_per_hour=usd_per_hour(gpu),
        max_cost=max_cost, stop_after=stop_after, on_epoch=on_epoch,
    )
    volume.commit()
    if then and result["status"] == "done":
        print("Suite :", train_remote.spawn(*then).object_id, then[0]["run_name"], flush=True)
    return result


@app.function(image=image, volumes={VOL: volume}, cpu=8, memory=16384, timeout=2 * 3600)
def prepare_coco(then: list):
    """COCO train2017 depuis le site officiel, puis lance l'entraînement."""
    import shutil
    import tempfile
    import urllib.request
    import zipfile
    from pathlib import Path

    from clip.data import coco_rows, pack

    out = Path(VOL) / "coco"
    if not (out / "index.json").exists():
        flickr = json.loads((Path(DATA_DIR) / "index.json").read_text())
        excluded = {Path(r["filename"]).stem for r in flickr if r["split"] != "train"}
        with tempfile.TemporaryDirectory() as tmp:
            def fetch(url):
                path = Path(tmp) / Path(url).name
                with urllib.request.urlopen(url) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 22)
                print(path.name, f"{path.stat().st_size / 1e9:.1f} Go", flush=True)
                return path

            base = "http://images.cocodataset.org"
            with zipfile.ZipFile(fetch(f"{base}/annotations/annotations_trainval2017.zip")) as z:
                rows = coco_rows(json.loads(z.read("annotations/captions_train2017.json")), excluded)
            print("Prêt :", pack(fetch(f"{base}/zips/train2017.zip"), rows, out), flush=True)
        volume.commit()
    print("Suite :", train_remote.spawn(*then).object_id, then[0]["run_name"], flush=True)


@app.local_entrypoint()
def coco(epochs: int = 10, finetune_epochs: int = 30):
    """Affinage avec les réglages exacts de ref : seul le point de départ change."""
    pretrain = {"run_name": "coco", "dataset": "coco", "epochs": epochs}
    finetune = {"run_name": "coco-ft", "init_from": "coco", "epochs": finetune_epochs}
    print("Lancé :", prepare_coco.spawn([pretrain, "A10", 3.0, None, True, [finetune, "A10", 2.0, None, True]]).object_id)


@app.local_entrypoint()
def main(run_name: str, epochs: int = 30, batch_size: int = 256, temperature: float = 0.07,
         fixed_temperature: bool = False, freeze_encoders: bool = False, seed: int = 0,
         init_from: str = "", gpu: str = "A10", max_cost: float = 8.0,
         stop_after: int = 0, push: bool = True, smoke: bool = False):
    config = {
        "run_name": run_name, "epochs": epochs, "batch_size": batch_size, "temperature": temperature,
        "learn_temperature": not fixed_temperature, "freeze_encoders": freeze_encoders, "seed": seed,
        "init_from": init_from or None,
    }
    if smoke:
        config |= {"epochs": 3, "batch_size": 64, "limit_train": 640, "limit_eval": 200}
        max_cost = min(max_cost, 0.8)
    print(f"{gpu} : {usd_per_hour(gpu):.2f} $/h, arrêt après l'epoch qui dépasse {max_cost} $")
    fn, args = train_remote.with_options(gpu=gpu), (config, gpu, max_cost, stop_after or None, push)
    if smoke:
        print(json.dumps(fn.remote(*args), indent=2))
    else:
        # .remote() serait annulé si le Mac se met en veille, même avec --detach. spawn() ne dépend
        # plus du client, mais il faut --detach pour que l'app survive à la fin de cette commande.
        print("Lancé :", fn.spawn(*args).object_id, "| suivi : uv run modal app logs <app-id> -f")
