"""Recherche de photos avec des mots : SigLIP 2 base, ajusté avec LoRA. Les photos sont déjà encodées."""

import html
import json

import gradio as gr
import spaces
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

MODEL = "google/siglip2-base-patch16-224"
SITE = "https://teoranzi.dev/recherche"
COUNT = 6

with safe_open("public.safetensors", "pt") as file:
    NAMES = json.loads(file.metadata()["names"])
    LORA_SCALE = float(file.metadata()["lora_scale"])
    tensors = {key: file.get_tensor(key) for key in file.keys()}
gallery = tensors.pop("gallery")


def load_text_model():
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float32).text_model.eval().requires_grad_(False)
    layers = {key.rsplit(".lora_", 1)[0] for key in tensors}
    for name in layers:  # LoRA fusionné dans les poids : W + échelle · B A
        down, up = tensors[f"{name}.lora_A.default.weight"], tensors[f"{name}.lora_B.default.weight"]
        model.get_submodule(name.removeprefix("text_model.")).weight += LORA_SCALE * up @ down
    return model


device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = load_text_model().to(device)
gallery = gallery.to(device)


@spaces.GPU(duration=5)
@torch.no_grad()
def rank(input_ids):
    text = F.normalize(model(input_ids=input_ids.to(device)).pooler_output.float(), dim=-1)
    return (text @ gallery.T)[0].topk(COUNT).indices.tolist()


def search(query: str) -> list[str]:
    """Noms des photos les plus proches de la phrase, de la plus proche à la moins proche."""
    query = (query or "").strip()[:200].lower()  # SigLIP 2 a été entraîné sur du texte en minuscules
    if not query:
        return []
    ids = tokenizer([query], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
    return [NAMES[i] for i in rank(ids)]


def show(query):
    images = "".join(
        f'<img src="{SITE}/{name}.webp" alt="{html.escape(f"Résultat {i} : {query}", quote=True)}" '
        'style="width:100%;aspect-ratio:1;object-fit:cover">'
        for i, name in enumerate(search(query), 1)
    )
    return f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">{images}</div>'


with gr.Blocks(title="Recherche de photos") as demo:
    gr.Markdown(
        "# Cherchez avec vos mots\nSigLIP 2, ajusté sur mes photos de voyage, choisit parmi 200 d'entre elles. "
        "[Voir l'exposition](https://teoranzi.dev/fr/salles/amerique-du-sud)"
    )
    box = gr.Textbox(label="Votre phrase", placeholder="un cheval dans une rue", max_length=200)
    results = gr.HTML()
    gr.Examples(["lac de montagne", "waterfall", "barcos"], box)
    box.submit(show, box, results, api_visibility="private")
    gr.api(search, api_name="search")

demo.queue(max_size=20).launch()
