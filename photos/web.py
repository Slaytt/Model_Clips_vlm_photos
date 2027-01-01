"""La recherche du portfolio, sur les seules photos de data/photos/public.json.

    uv run --group local python -m photos.web prepare ~/chemin/vers/Portfolio   photos et exemples copiés dans le site
    uv run --group local python -m photos.web serve                             recherche libre en local, port 8798
    uv run --group local python -m photos.web space                             fabrique photos/space/public.safetensors

Modèle : SigLIP 2 base + LoRA entraîné sur mes photos (run `lora`).
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image
from safetensors.torch import load_file, save_file

from photos.search import ROOT, Index

COUNT = 6
EXAMPLES = {
    "fr": ["lac de montagne", "cascade", "bateaux", "rue colorée", "reflet dans l’eau"],
    "en": ["mountain lake", "waterfall", "boats", "colourful street", "reflection in the water"],
    "es": ["lago de montaña", "cascada", "barcos", "calle colorida", "reflejo en el agua"],
}


class PublicIndex:
    def __init__(self):
        index = Index("lora")
        self.names = json.loads((ROOT / "public.json").read_text())
        position = {name: i for i, name in enumerate(index.names)}
        self.gallery = index.gallery[[position[n] for n in self.names]].float()  # les autres photos ne sont pas gardées
        self.encoder, self.lock = index.encoder, index.lock

    def search(self, query):
        with self.lock:
            text = self.encoder.embed_texts([query]).float().cpu()[0]
        return [self.names[i] for i in (self.gallery @ text).topk(COUNT).indices.tolist()]


def prepare(site):
    site = Path(site).expanduser()
    room = site / "app/[lang]/salles/amerique-du-sud"
    if not room.is_dir():
        raise SystemExit(f"Salle introuvable : {room}")
    index, out, photos = PublicIndex(), site / "public/recherche", {}
    out.mkdir(parents=True, exist_ok=True)
    for name in index.names:
        with Image.open(ROOT / "images" / f"{name}.jpg") as image:  # déjà 1024 px et sans métadonnées
            image.convert("RGB").save(out / f"{name}.webp", quality=78, method=6)
            photos[name] = list(image.size)
    examples = {lang: {q: index.search(q) for q in queries} for lang, queries in EXAMPLES.items()}
    text = json.dumps({"photos": photos, "exemples": examples}, ensure_ascii=False)
    (room / "recherche.json").write_text(text + "\n", encoding="utf-8")
    print(len(photos), "photos,", round(sum(p.stat().st_size for p in out.iterdir()) / 1e6, 1), "Mo")


def space(out=Path(__file__).parent / "space"):
    """Ce que le Space public reçoit : LoRA du texte et vecteurs des photos choisies, rien d'autre."""
    index, run = PublicIndex(), ROOT / "runs/lora"
    lora = {k: v for k, v in load_file(run / "lora.safetensors").items() if k.startswith("text_model.")}
    save_file(
        {"gallery": index.gallery.contiguous(), **lora}, out / "public.safetensors",
        metadata={"names": json.dumps(index.names), "lora_scale": "2"},  # lora_alpha / r, voir Encoder.add_lora
    )
    print(len(index.names), "photos,", len(lora), "tenseurs LoRA")


def serve(port=8798):
    index = PublicIndex()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query).get("q", [""])[0].strip()[:200]
            ok = url.path == "/" and bool(query)
            body = json.dumps(index.search(query) if ok else []).encode()
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "http://localhost:3000")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"Prêt : http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        serve()
    elif sys.argv[1:] == ["space"]:
        space()
    elif len(sys.argv) == 3 and sys.argv[1] == "prepare":
        prepare(sys.argv[2])
    else:
        raise SystemExit(__doc__)
