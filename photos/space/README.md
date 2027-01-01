---
title: Recherche de photos
emoji: 📷
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Search my travel photos with your own words
models:
  - google/siglip2-base-patch16-224
preload_from_hub:
  - google/siglip2-base-patch16-224
---

# Recherche de photos

Une phrase, et les photos de voyage les plus proches, sans mots-clés ni étiquettes. C'est le moteur de la salle
« Amérique du Sud » de [teoranzi.dev](https://teoranzi.dev/fr/salles/amerique-du-sud).

- **Modèle** : [SigLIP 2 base](https://huggingface.co/google/siglip2-base-patch16-224), de Google, ajusté avec LoRA sur
  1 015 de mes photos, décrites automatiquement par un autre modèle.
- **Mesure** : sur 39 requêtes écrites à la main, parmi 1 249 photos, la bonne photo est première 28 fois, contre 25
  avant l'ajustement. Avec si peu de requêtes, cet écart n'est pas concluant.
- **Ici** : `public.safetensors` contient la partie texte du LoRA et les vecteurs de 200 photos choisies. Les photos
  ne sont pas dans ce dépôt ; elles restent la propriété de Téo Ranzi et ne sont pas couvertes par la licence.

API : `POST /gradio_api/call/search` avec `{"data": ["lac de montagne"]}`.
