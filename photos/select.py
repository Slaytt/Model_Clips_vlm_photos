"""Crée la page où tu coches les photos à rendre publiques. Tout reste sur ton Mac.

    uv run python -m photos.select

Lit data/photos/ (images, captions.jsonl, published.json) et écrit data/photos/selection.html.
Le bouton « Télécharger » donne public.json, la seule liste qui servira à la démo en ligne.
"""

import json
import re
import webbrowser
from pathlib import Path

ROOT = Path("data/photos")
PEOPLE = re.compile(
    r"\b(personnes?|hommes?|femmes?|enfants?|filles?|fillettes?|garçons?|gens|foule|couple|bébés?|visages?|selfie|"
    r"portrait|jeunes?|amis?|amies?|touristes?|randonneu\w+|musicien\w*|danseu\w+|passants?|piétons?|silhouettes?|"
    r"joueu\w+|supporters?|vendeu\w+|cyclistes?|motards?)\b", re.I)

PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Photos à rendre publiques</title>
<style>
:root { color-scheme: light dark; --on: #1a7f37; }
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 0 16px 60px; }
#bar { position: sticky; top: 0; background: Canvas; padding: 12px 0; z-index: 1; border-bottom: 1px solid #8886; }
#bar, .row { display: flex; gap: 8px 12px; flex-wrap: wrap; align-items: center; }
button, select { font: inherit; padding: 8px 12px; cursor: pointer; }
#grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; margin-top: 12px; }
.card { position: relative; border: 4px solid transparent; }
.card.on { border-color: var(--on); }
.card > button { padding: 0; border: 0; background: none; width: 100%; display: block; }
.card img { width: 100%; height: 160px; object-fit: cover; display: block; }
.card label { display: flex; gap: 8px; align-items: center; padding: 6px 4px; cursor: pointer; font-size: 13px; }
input[type=checkbox] { width: 20px; height: 20px; accent-color: var(--on); }
dialog { width: 96vw; height: 96vh; max-width: none; max-height: none; box-sizing: border-box; padding: 12px; border: 0; }
dialog[open] { display: flex; flex-direction: column; gap: 10px; }
dialog img { flex: 1; min-height: 0; width: 100%; object-fit: contain; }
dialog .row { justify-content: center; }
#toggle.on { background: var(--on); color: #fff; }
</style></head><body>
<h1>Photos à rendre publiques</h1>
<p>Coche seulement ce que tu acceptes de montrer à tout le monde. Clique sur une photo pour l'agrandir, puis :
<b>Espace</b> coche, <b>← →</b> change de photo, <b>Échap</b> ferme. « Personne possible » vient des légendes automatiques,
qui se trompent parfois : vérifie les visages toi-même.</p>
<div id="bar"><select id="filter" aria-label="Afficher">
<option value="all">Toutes</option><option value="nobody">Sans personne repérée</option>
<option value="people">Personne possible</option><option value="unseen">Pas encore vues en grand</option>
<option value="on">Cochées</option></select>
<button id="save">Télécharger public.json</button><span id="status" role="status"></span></div>
<div id="grid"></div>
<dialog id="big" aria-label="Photo en grand"><img id="photo" alt=""><div class="row" id="info"></div>
<div class="row"><button id="prev">←</button><button id="toggle"></button><button id="next">→</button>
<button id="close">Fermer</button></div></dialog>
<script>
const photos = __PHOTOS__, KEY = "photos-publiques", $ = id => document.getElementById(id);
let saved = null;
try { saved = JSON.parse(localStorage.getItem(KEY)); } catch {}
const on = new Set(saved ? saved.on : photos.filter(p => p.published).map(p => p.name));
const seen = new Set(saved ? saved.seen : []), cards = new Map();
let shown = photos, at = 0;
const note = p => [p.name, p.published && "déjà sur ton site", p.people && "personne possible"].filter(Boolean).join(" · ");
function store() {
  let ok = true;
  try { localStorage.setItem(KEY, JSON.stringify({ on: [...on], seen: [...seen] })); } catch { ok = false; }
  $("status").textContent = `${on.size} cochées · ${shown.length} affichées` + (ok ? "" : " · sauvegarde impossible : télécharge avant de fermer");
}
function set(name, value) {
  value ? on.add(name) : on.delete(name);
  const c = cards.get(name); c.classList.toggle("on", value); c.querySelector("input").checked = value; store();
}
function filter() {
  const f = $("filter").value;
  shown = photos.filter(p => f == "all" || (f == "on" ? on.has(p.name) : f == "unseen" ? !seen.has(p.name) : p.people == (f == "people")));
  const names = new Set(shown.map(p => p.name));
  for (const [name, c] of cards) c.hidden = !names.has(name);
  store();
}
function show(i) {
  if (i < 0 || i >= shown.length) return;
  at = i; const p = shown[i], yes = on.has(p.name);
  $("photo").src = `images/${p.name}.jpg`; $("photo").alt = p.caption || p.name;
  $("info").textContent = `${i + 1} / ${shown.length} · ${note(p)}`;
  $("toggle").textContent = yes ? "✓ Publique" : "Rendre publique"; $("toggle").classList.toggle("on", yes);
  seen.add(p.name); store();
  if (shown[i + 1]) new Image().src = `images/${shown[i + 1].name}.jpg`;
}
const flip = () => { const n = shown[at].name; set(n, !on.has(n)); show(at); };
for (const p of photos) {
  const c = document.createElement("div"), b = document.createElement("button"), img = document.createElement("img");
  const l = document.createElement("label"), box = document.createElement("input");
  c.className = "card"; box.type = "checkbox"; img.loading = "lazy"; img.src = `images/${p.name}.jpg`; img.alt = p.caption || p.name;
  b.onclick = () => { show(shown.indexOf(p)); $("big").showModal(); $("toggle").focus(); };
  box.onchange = () => set(p.name, box.checked);
  b.append(img); l.append(box, note(p)); c.append(b, l); $("grid").append(c); cards.set(p.name, c);
  c.classList.toggle("on", on.has(p.name)); box.checked = on.has(p.name);
}
$("filter").onchange = filter; $("prev").onclick = () => show(at - 1); $("next").onclick = () => show(at + 1);
$("toggle").onclick = flip; $("close").onclick = () => $("big").close(); $("big").onclose = filter;
$("big").onkeydown = e => {
  if (e.key == "ArrowLeft") show(at - 1); else if (e.key == "ArrowRight") show(at + 1);
  else if (e.key == " ") { e.preventDefault(); if (!e.repeat) flip(); }
};
$("save").onclick = () => {
  const a = document.createElement("a"), list = photos.map(p => p.name).filter(n => on.has(n));
  a.href = URL.createObjectURL(new Blob([JSON.stringify(list, null, 2)], { type: "application/json" }));
  a.download = "public.json"; a.click();
};
filter();
</script></body></html>
"""


def build(root=ROOT):
    names = list(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    rows = map(json.loads, (root / "captions.jsonl").read_text(encoding="utf-8").splitlines())
    captions = {row["photo"]: row["captions"] for row in rows}
    published = root / "published.json"  # photos déjà visibles sur le portfolio, cochées d'avance
    published = set(json.loads(published.read_text())) if published.exists() else set()
    photos = [{"name": n, "caption": (captions.get(n) or [""])[0], "published": n in published,
               "people": bool(PEOPLE.search(" ".join(captions.get(n, []))))} for n in names]
    data = json.dumps(photos, ensure_ascii=False).replace("<", "\\u003c")
    page = root / "selection.html"
    page.write_text(PAGE.replace("__PHOTOS__", data), encoding="utf-8")
    print(f"{len(photos)} photos, {sum(p['people'] for p in photos)} avec personne possible, {len(published)} déjà publiées")
    return page


if __name__ == "__main__":
    webbrowser.open(build().resolve().as_uri())
