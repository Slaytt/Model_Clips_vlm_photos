"""Page locale pour classer à la main 50 erreurs texte -> image sur le test.

    uv run modal run -m clip.errors --run-name ref

Écrit data/erreurs/<run>.html (ignoré par git : les photos ne doivent pas être publiées).
"""

import base64
import json
from pathlib import Path

import modal

from .app import DATA_DIR, RUNS_DIR, VOL, image, volume

app = modal.App("mini-clip-errors")


@app.function(image=image, volumes={VOL: volume}, gpu="A10", cpu=8, memory=16384, timeout=600)
def find_errors(run_name: str, count: int, seed: int):
    import torch
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from clip.data import Collate, Flickr30k
    from clip.model import TEXT_MODEL, MiniCLIP

    run_dir = Path(RUNS_DIR) / run_name
    config = json.loads((run_dir / "config.json").read_text())
    model = MiniCLIP(embed_dim=config["embed_dim"])
    model.load_state_dict(load_file(run_dir / "best.safetensors"))
    model.cuda().eval()
    data = Flickr30k(DATA_DIR, "test")
    loader = DataLoader(data, 128, num_workers=8, collate_fn=Collate(AutoTokenizer.from_pretrained(TEXT_MODEL)))

    images, texts = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for pixels, ids, mask, _ in loader:
            images.append(model.encode_image(pixels.cuda()))
            texts.append(model.encode_text(ids.cuda(), mask.cuda()))
    captions = [(i, c) for i, r in enumerate(data.records) for c in r["captions"]]
    owner = torch.tensor([i for i, _ in captions])
    sims = (torch.cat(texts) @ torch.cat(images).T).cpu()  # cosinus, une ligne par légende
    best = sims.argmax(1)
    wrong = (best != owner).nonzero().flatten()
    picked = wrong[torch.randperm(len(wrong), generator=torch.Generator().manual_seed(seed))[:count]].tolist()

    def jpeg(i):
        r = data.records[i]
        return base64.b64encode(data.blob[r["offset"] : r["offset"] + r["size"]].tobytes()).decode()

    items = []
    for j in picked:
        right, chosen = owner[j].item(), best[j].item()
        items.append({
            "caption": captions[j][1], "rank": int((sims[j] > sims[j, right]).sum()) + 1,
            "right": jpeg(right), "right_score": sims[j, right].item(), "right_file": data.records[right]["filename"],
            "chosen": jpeg(chosen), "chosen_score": sims[j, chosen].item(), "chosen_file": data.records[chosen]["filename"],
        })
    return {"items": items, "errors": len(wrong), "total": len(captions)}


PAGE = """<!DOCTYPE html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>50 erreurs : __RUN__</title>
<style>
:root { color-scheme: light dark; }
body { font: 16px/1.5 system-ui, sans-serif; max-width: 860px; margin: 0 auto; padding: 24px 16px 80px; }
h1 { font-size: 22px; }
article { border-top: 1px solid #8886; padding: 24px 0; }
.caption { font-size: 19px; margin: 4px 0 12px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
figure { margin: 0; }
img { width: 100%; height: 280px; object-fit: contain; background: #8882; }
figcaption, .meta { font-size: 14px; opacity: .8; }
.choices { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
button { font: inherit; font-size: 14px; padding: 6px 12px; border: 1px solid #8888; border-radius: 6px; background: none; color: inherit; cursor: pointer; }
button[aria-pressed=true] { background: #1f5fbf; border-color: #1f5fbf; color: #fff; }
input { font: inherit; font-size: 14px; width: 100%; box-sizing: border-box; margin-top: 8px; padding: 6px 8px; }
#bar { position: sticky; top: 0; background: Canvas; padding: 10px 0; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 14px; z-index: 1; }
</style>
<h1>50 erreurs texte → image du run __RUN__</h1>
<p>__ERRORS__ légendes sur __TOTAL__ ne retrouvent pas leur image en premier. En voici 50, tirées au hasard.
Tes choix restent dans ce navigateur.</p>
<div id="bar"><span id="count"></span><button id="copy">Copier le bilan pour journal.md</button></div>
<main></main>
<script>
const items = __DATA__, KEY = "erreurs-__RUN__";
const labels = ["Légende ambiguë", "Mauvais objet", "Mauvaise action", "Mauvais nombre", "Autre"];
let saved = {};
try { saved = JSON.parse(localStorage.getItem(KEY)) || {}; } catch {}
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const tally = () => labels.map(l => [l, Object.values(saved).filter(s => s.label === l).length]);
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch {}
  document.getElementById("count").textContent =
    tally().reduce((n, t) => n + t[1], 0) + "/" + items.length + " classées · " + tally().map(t => t.join(" : ")).join(" · ");
}
const figure = (title, data, score) => el("figure", {},
  el("img", { src: "data:image/jpeg;base64," + data, alt: title, loading: "lazy" }),
  el("figcaption", { textContent: title + " · cosinus " + score.toFixed(3) }));
items.forEach((it, i) => {
  const choices = el("div", { className: "choices" });
  labels.forEach(label => {
    const b = el("button", { textContent: label });
    b.setAttribute("aria-pressed", saved[i]?.label === label);
    b.onclick = () => {
      saved[i] = { ...saved[i], label: saved[i]?.label === label ? null : label };
      [...choices.children].forEach(c => c.setAttribute("aria-pressed", c.textContent === saved[i].label));
      save();
    };
    choices.append(b);
  });
  const note = el("input", { placeholder: "Note (facultatif)", value: saved[i]?.note || "" });
  note.setAttribute("aria-label", "Note pour l'erreur " + (i + 1));
  note.oninput = () => { saved[i] = { ...saved[i], note: note.value }; save(); };
  document.querySelector("main").append(el("article", {},
    el("div", { className: "meta", textContent: "Erreur " + (i + 1) + " · la bonne image est au rang " + it.rank }),
    el("p", { className: "caption", textContent: it.caption }),
    el("div", { className: "pair" }, figure("Choix du modèle", it.chosen, it.chosen_score), figure("Bonne image", it.right, it.right_score)),
    choices, note));
});
document.getElementById("copy").onclick = async e => {
  const notes = items.map((it, i) => saved[i]?.note ? "- Erreur " + (i + 1) + " (" + (saved[i].label || "non classée") + ") : " + saved[i].note : "").filter(Boolean);
  await navigator.clipboard.writeText(tally().map(t => "- " + t.join(" : ")).concat(notes).join("\\n"));
  e.target.textContent = "Copié";
};
save();
</script></html>
"""


@app.local_entrypoint()
def main(run_name: str = "ref", count: int = 50, seed: int = 0):
    result = find_errors.remote(run_name, count, seed)
    page = PAGE.replace("__RUN__", run_name).replace("__ERRORS__", str(result["errors"]))
    page = page.replace("__TOTAL__", str(result["total"]))
    page = page.replace("__DATA__", json.dumps(result["items"]).replace("</", "<\\/"))
    out = Path("data/erreurs") / f"{run_name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"Recall@1 texte -> image : {100 * (1 - result['errors'] / result['total']):.2f} %")
    print("Page :", out.resolve())
