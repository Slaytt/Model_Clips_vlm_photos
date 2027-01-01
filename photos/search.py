"""Recherche dans tes photos, entièrement sur ton Mac.

    uv run --group local python -m photos.search

Ouvre http://127.0.0.1:8799, accessible seulement depuis ce Mac. Rien n'est envoyé en ligne : internet
ne sert qu'au premier lancement, pour télécharger SigLIP 2.
"""

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
from safetensors.torch import load_file

from .train import Config, Encoder

ROOT = Path("data/photos")

PAGE = """<!DOCTYPE html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mes photos</title>
<style>
:root { color-scheme: light dark; }
body { font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1200px; padding: 0 16px 60px; }
form { position: sticky; top: 0; background: Canvas; padding: 16px 0; display: flex; gap: 8px; }
input { font: inherit; font-size: 18px; flex: 1; min-width: 0; padding: 10px 14px; }
button { font: inherit; padding: 10px 18px; cursor: pointer; }
#grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 16px; }
figure { margin: 0; }
img { width: 100%; height: 220px; object-fit: cover; display: block; border-radius: 6px; background: #8882; }
figcaption { font-size: 13px; opacity: .75; overflow-wrap: anywhere; }
</style>
<form role="search"><input id="q" type="search" autofocus aria-label="Recherche"
placeholder="Ex. : un chien sur la plage"><button>Chercher</button></form>
<p id="status" role="status">Décris la photo que tu cherches, avec tes mots.</p>
<div id="grid"></div>
<script>
const $ = id => document.getElementById(id);
let latest = 0;
document.querySelector("form").onsubmit = async e => {
  e.preventDefault();
  const q = $("q").value.trim(), mine = ++latest;
  if (!q) return;
  $("status").textContent = "Recherche…";
  try {
    const response = await fetch("/search?q=" + encodeURIComponent(q));
    if (!response.ok) throw new Error(response.status);
    const results = await response.json();
    if (mine !== latest) return;
    $("status").textContent = "Les " + results.length + " photos les plus proches de « " + q + " »";
    $("grid").replaceChildren(...results.map(r => {
      const figure = document.createElement("figure"), link = document.createElement("a");
      const img = document.createElement("img"), caption = document.createElement("figcaption");
      link.href = img.src = "/photo/" + r.name + ".jpg"; link.target = "_blank"; img.alt = r.original; img.loading = "lazy";
      caption.textContent = r.original + " · " + r.name + " · " + r.score.toFixed(3);
      link.append(img); figure.append(link, caption); return figure;
    }));
  } catch (error) { $("status").textContent = "La recherche a échoué : le serveur tourne-t-il encore ?"; }
};
</script></html>
"""


class Index:
    def __init__(self, run):
        folder = ROOT / "runs" / run
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        tuned = (folder / "lora.safetensors").exists()  # sinon, modèle d'origine choisi par photos.app::compare
        self.names = json.loads((folder / "splits.json").read_text())["gallery"] if tuned else result["names"]
        self.originals = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.gallery = load_file(folder / "gallery.safetensors")["embeddings"]
        if len(self.gallery) != len(self.names):
            raise SystemExit("La galerie ne correspond pas à la liste des photos.")
        cfg = Config(**result["config"]) if tuned else Config(model=result["model"])
        self.encoder = Encoder(cfg, "cpu")  # une phrase à la fois : le CPU suffit
        if tuned:
            self.encoder.add_lora(cfg.lora_rank)
            weights = load_file(folder / "lora.safetensors")
            if set(weights) != set(self.encoder.trainable):
                raise SystemExit("Les poids LoRA ne correspondent pas au modèle.")
            self.encoder.model.load_state_dict(weights, strict=False)
        self.encoder.model.vision_model = None  # les photos sont déjà encodées
        self.lock = threading.Lock()

    def search(self, query, count=24):
        with self.lock:
            scores = (self.encoder.embed_texts([query]) @ self.gallery.T)[0]
        top = scores.topk(min(count, len(self.names)))
        return [
            {"name": self.names[i], "original": self.originals.get(self.names[i], self.names[i]), "score": s}
            for s, i in zip(top.values.tolist(), top.indices.tolist())
        ]


def make_server(index, port):
    known = set(index.names)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            host = self.headers.get("Host", "")
            if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                return self.reply(b"", "text/plain", 403)  # un site web ne doit pas pouvoir lire tes photos
            url = urlparse(self.path)
            if url.path == "/":
                return self.reply(PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/search":
                query = parse_qs(url.query).get("q", [""])[0].strip()[:300]
                results = index.search(query) if query else []
                return self.reply(json.dumps(results, ensure_ascii=False).encode(), "application/json")
            name = url.path.removeprefix("/photo/").removesuffix(".jpg")
            path = ROOT / "images" / f"{name}.jpg"
            if name in known and path.exists():  # liste fermée : aucun autre fichier n'est accessible
                return self.reply(path.read_bytes(), "image/jpeg")
            self.reply(b"", "text/plain", 404)

        def log_message(self, *args):
            pass  # tes recherches ne sont pas enregistrées

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="origine-siglip2-large-patch16-384")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    print("Chargement du modèle…", flush=True)
    server = make_server(Index(args.run), args.port)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Prêt : {address} (Ctrl+C pour arrêter)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
