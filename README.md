# Des images et des mots

*Three small vision-language projects, trained on Modal: a mini-CLIP, a mini-VLM, and a search engine for my
travel photos. [Try the search](https://teoranzi.dev/en/salles/amerique-du-sud).*

Trois projets pour comprendre comment un modèle relie des images et du texte, du plus simple au plus utile :

1. **Mini-CLIP** : apprendre à associer une photo et sa légende.
2. **Mini-VLM** : brancher un modèle de vision sur un modèle de langage, pour décrire une image et répondre à des questions.
3. **Recherche de photos** : retrouver mes photos de voyage avec une phrase.

**Démo** : [teoranzi.dev](https://teoranzi.dev/fr/salles/amerique-du-sud) ·
[Space Hugging Face](https://huggingface.co/spaces/slayt/recherche-photos)

## Résultats

| Projet | Mesure | Résultat |
|---|---|---|
| Mini-CLIP | bonne image au 1er rang parmi 1 000 (hasard : 0,1 %) | 43,8 %, puis **48,2 %** avec pré-entraînement sur COCO |
| Mini-VLM | mots par description, après l'étape « questions » puis après mélange des tâches | 2,1 puis **10,9** |
| Recherche | bonne photo au 1er rang parmi 1 249, sur 39 requêtes | 25/39, puis 28/39 après entraînement ; **32/39** avec un plus gros modèle non entraîné |

Les runs principaux ont coûté de 1 à 9 $ chacun (GPU A10, sur Modal). Le détail est dans [journal.md](journal.md).

## 1. Mini-CLIP

ResNet-50 et DistilBERT, déjà pré-entraînés chacun de leur côté, sont projetés dans un même espace de 256 dimensions. La
loss InfoNCE rapproche chaque photo de sa légende et l'éloigne des autres légendes du batch. Données : Flickr30k.

| Test Flickr30k (1 000 images, 5 000 légendes) | R@1 | R@5 | R@10 |
|---|---|---|---|
| Texte → image | 43,8 % | 75,8 % | 84,4 % |
| Image → texte | 58,2 % | 83,0 % | 90,3 % |
| Texte → image, pré-entraîné sur COCO | **48,2 %** | 78,0 % | 86,2 % |

- Avec trois seeds, le premier chiffre va de 43,6 à 44,6 %. La version COCO n'a qu'une seed, et plus d'étapes au total.
- J'ai classé 50 erreurs à la main : 17 mauvaises actions, 10 légendes ambiguës, 9 mauvais objets, 8 mauvais nombres,
  6 autres.

## 2. Mini-VLM

SigLIP 2 (figé) → un MLP à deux couches → Qwen3-1.7B. Chaque morceau d'image devient un « mot » pour le modèle de langage.

1. **Légendes** : seul le MLP apprend, sur Flickr30k.
2. **Questions** : MLP et LoRA, sur VQAv2.
3. **Mélange** : les deux tâches ensemble.

| Loss de validation (plus bas = mieux) | Légendes | Questions | Mélange |
|---|---|---|---|
| Décrire (Flickr30k) | 2,154 | 3,450 | **2,120** |
| Décrire, avec une mauvaise image | 3,344 | 4,504 | 3,360 |
| Répondre (VQAv2) | 1,475 | **0,442** | 0,451 |
| Répondre, avec une mauvaise image | 1,803 | 1,061 | 1,067 |

**Le modèle oublie, puis réapprend.** En apprenant à répondre, il perd l'habitude de décrire. Mélanger les tâches corrige
cet oubli. Sur une même photo :

- après les questions : « Boat. »
- après le mélange : « A man in a red life jacket is rowing a boat. »

Le test de la mauvaise image est un contrôle : si la loss ne montait pas, le modèle n'utiliserait pas l'image.

## 3. Recherche de photos

SigLIP 2, ajusté avec LoRA (rang 8) sur 1 015 de mes photos, dont les légendes sont écrites par Qwen3-VL-4B. J'ai
écrit 39 requêtes avant de voir les résultats. Les photos attendues, et celles qui leur ressemblent trop, sont exclues de
l'entraînement.

| Modèle | 1er rang | 5 premiers |
|---|---|---|
| Base, 224 px | 25/39 | 38/39 |
| Base + LoRA | 28/39 | 38/39 |
| **Large, 384 px**, non entraîné | **32/39** | **39/39** |
| So400m, 384 px, non entraîné | 31/39 | 39/39 |

Ici, choisir un plus gros modèle semble compter plus que d'entraîner le petit. La démo utilise quand même **Base + LoRA** :
sur les 200 photos publiques, trois modèles testés (Base, Base + LoRA et Large) font jeu égal, et celui-ci est deux fois
plus léger que Large.

## Limites

- **39 requêtes, c'est peu.** Le gain de LoRA (4 requêtes gagnées, 1 perdue) peut être dû au hasard (p ≈ 0,38). Celui de
  Large sur Base n'est pas certain non plus (p ≈ 0,07).
- **Mini-VLM** : une seule seed, et des loss, pas un taux de bonnes réponses.
- **Large change deux choses à la fois**, la taille du modèle et la résolution : on ne sait pas laquelle aide.
- **La recherche renvoie toujours six photos**, même quand rien ne correspond.

## Lancer le code

Il faut [uv](https://docs.astral.sh/uv/), un compte [Modal](https://modal.com) et un jeton Hugging Face avec droit
d'écriture, enregistré dans Modal sous le nom `huggingface-secret` (clé `HF_TOKEN`). **Ces commandes sont
payantes.** Pour `clip.app::main` et `vlm.app`, `--max-cost` arrête le run après l'epoch qui dépasse le budget (8 $ par
défaut) ; les autres n'ont pas cette limite.

```bash
uv sync --group local
uv run modal run -m clip.app::check_secret

# Mini-CLIP
uv run modal run -m clip.app::prepare
uv run modal run -m clip.app::main --smoke --run-name smoke   # petit essai
uv run modal run --detach -m clip.app::main --run-name ref
uv run modal run --detach -m clip.app::coco                   # pré-entraînement COCO, puis Flickr30k

# Mini-VLM (après clip.app::prepare)
uv run modal run --detach -m vlm.app::prepare_vqa
uv run modal run --detach -m vlm.app --stage 1 --run-name mlp --llm Qwen/Qwen3-1.7B
uv run modal run --detach -m vlm.app --stage 2 --run-name lora --init-from mlp --llm Qwen/Qwen3-1.7B
uv run modal run --detach -m vlm.app --stage 3 --run-name mix --init-from lora --llm Qwen/Qwen3-1.7B

# Recherche dans tes photos
uv run python -m photos.prepare ~/chemin/vers/tes/photos      # puis écris tes requêtes dans data/photos/index.html
uv run modal run -m photos.app::upload
uv run modal run --detach -m photos.app::caption
uv run modal run -m photos.app::finetune                      # demande data/photos/queries.json
uv run --group local python -m photos.search --run lora       # page de recherche locale
```

## Organisation

| Dossier | Contenu |
|---|---|
| `clip/` | modèle, loss, Recall@K, entraînement, page de classement des erreurs |
| `vlm/` | modèle, données (Flickr30k, VQAv2), entraînement en trois étapes |
| `photos/` | préparation, légendes, LoRA, recherche locale, choix des photos publiques |
| `photos/space/` | code de la démo Hugging Face |
| `journal.md` | prédictions, résultats, coûts et incidents |

## Données et vie privée

- Mes photos ne sont pas dans ce dépôt. Elles sont réduites et débarrassées de leurs métadonnées (GPS compris) avant tout
  envoi, et seules celles que j'ai choisies sont publiques.
- Flickr30k, COCO et VQAv2 ne sont pas redistribués ici : chacun a ses propres conditions d'utilisation.
