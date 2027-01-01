"""Prépare tes photos en local. Rien n'est envoyé en ligne, et les originaux ne sont jamais modifiés.

    uv run python -m photos.prepare ~/chemin/vers/tes/photos

Écrit dans data/photos/ (ignoré par git) :
    images/p0001.jpg ...  photos réduites à 1024 px, sans GPS ni autres métadonnées
    manifest.json         nom d'origine de chaque photo (reste sur ton Mac)
    index.html            page pour écrire tes requêtes en cliquant sur les photos
"""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 1024
OUT = Path("data/photos")

PAGE = """<!DOCTYPE html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mes requêtes</title>
<style>
:root { color-scheme: light dark; }
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 0 16px 60px; }
#bar { position: sticky; top: 0; background: Canvas; padding: 12px 0; z-index: 1; border-bottom: 1px solid #8886; }
form { display: flex; gap: 8px; flex-wrap: wrap; }
input { font: inherit; flex: 1 1 280px; padding: 8px; }
button { font: inherit; padding: 8px 14px; cursor: pointer; }
#grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin-top: 12px; }
#grid button { padding: 0; border: 4px solid transparent; background: none; }
#grid button[aria-pressed=true] { border-color: #1f6feb; }
img { width: 100%; height: 150px; object-fit: cover; display: block; }
li button { padding: 0 8px; margin-left: 8px; }
</style>
<h1>Mes requêtes de test</h1>
<p>Écris ce que tu taperais vraiment pour retrouver une photo, puis clique sur <b>toutes</b> les photos qui
conviennent. Vise 50 requêtes variées. Ces photos ne serviront pas à l'entraînement.</p>
<div id="bar"><form><input id="q" placeholder="Ex. : mon chien sur la plage" aria-label="Requête" required>
<button>Ajouter</button><button type="button" id="save">Télécharger queries.json</button></form>
<div id="status" role="status"></div></div>
<details><summary>Requêtes déjà écrites</summary><ol id="list"></ol></details>
<div id="grid"></div>
<script>
const names = __NAMES__, KEY = "photos-queries", chosen = new Set(), $ = id => document.getElementById(id);
let queries = [];
try { queries = JSON.parse(localStorage.getItem(KEY)) || []; } catch {}
function render() {
  try { localStorage.setItem(KEY, JSON.stringify(queries)); } catch {}
  $("status").textContent = queries.length + " requêtes · " + chosen.size + " photo(s) sélectionnée(s)";
  $("list").replaceChildren(...queries.map((q, i) => {
    const li = document.createElement("li"), del = document.createElement("button");
    li.textContent = q.query + " → " + q.photos.join(", ");
    del.textContent = "Supprimer"; del.onclick = () => { queries.splice(i, 1); render(); };
    li.append(del); return li;
  }));
}
for (const name of names) {
  const b = document.createElement("button"), img = document.createElement("img");
  img.src = "images/" + name + ".jpg"; img.loading = "lazy"; img.alt = name; b.title = name;
  b.setAttribute("aria-pressed", false);
  b.onclick = () => { chosen.has(name) ? chosen.delete(name) : chosen.add(name); b.setAttribute("aria-pressed", chosen.has(name)); render(); };
  b.append(img); $("grid").append(b);
}
document.querySelector("form").onsubmit = e => {
  e.preventDefault();
  if (!chosen.size) { $("status").textContent = "Sélectionne au moins une photo."; return; }
  queries.push({ query: $("q").value.trim(), photos: [...chosen].sort() });
  chosen.clear(); document.querySelectorAll("#grid [aria-pressed=true]").forEach(b => b.setAttribute("aria-pressed", false));
  $("q").value = ""; render();
};
$("save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(queries, null, 2)], { type: "application/json" }));
  a.download = "queries.json"; a.click();
};
render();
</script></html>
"""


def clean(path):
    """Image redressée, réduite et recopiée pixel par pixel : aucune métadonnée ne suit."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    blank = Image.new("RGB", image.size)
    blank.paste(image)
    return blank


def prepare(source, out=OUT):
    source, out = Path(source).expanduser().resolve(), Path(out)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} existe déjà : les numéros changeraient. Supprime ce dossier pour recommencer.")
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"} and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"Aucun JPEG dans {source}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    seen, manifest, skipped = set(), {}, []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            skipped.append(f"{path.name} (doublon)")
            continue
        try:
            image = clean(path)
        except Exception as error:
            skipped.append(f"{path.name} ({error})")
            continue
        seen.add(digest)
        name = f"p{len(manifest) + 1:04d}"
        image.save(out / "images" / f"{name}.jpg", "JPEG", quality=88)
        manifest[name] = str(path.relative_to(source))
        if len(manifest) % 200 == 0:
            print(len(manifest), "photos", flush=True)
    for name in manifest:  # contrôle sur les fichiers écrits, pas sur l'intention
        with Image.open(out / "images" / f"{name}.jpg") as image:
            if len(image.getexif()) or "exif" in image.info or "xmp" in image.info:
                raise SystemExit(f"{name} contient encore des métadonnées.")
    (out / "index.html").write_text(PAGE.replace("__NAMES__", json.dumps(list(manifest))), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in (out / "images").iterdir()) / 1e6
    print(f"{len(manifest)} photos prêtes, {size:.0f} Mo, sans métadonnées. Ignorées : {len(skipped)}")
    for line in skipped[:20]:
        print("  -", line)
    print("Page des requêtes :", (out / "index.html").resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    prepare(parser.parse_args().source)
