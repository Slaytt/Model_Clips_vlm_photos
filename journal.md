# Journal

## Expérience 0 : le modèle marche-t-il ?

**Run :** `ref` (30 epochs, batch de 256, température apprise à partir de 0,07, encodeurs non figés, seed 0)

### Prédictions de Téo, écrites avant le lancement (2026-12-30)

1. Texte → image sur les 1 000 images de test : Recall@1 = 20 %, Recall@10 = 50 %
2. Meilleur Recall@1 : image → texte
3. Température : elle descend

Justifications : à compléter. (Ces valeurs reprennent l'exemple donné par Claude dans la question.)

### Résultat

Test, 1 000 images et 5 000 légendes, checkpoint de l'epoch 28 (choisi sur la validation) :

| Sens | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Texte → image | 43,8 % | 75,8 % | 84,4 % |
| Image → texte | 58,2 % | 83,0 % | 90,3 % |

- Hasard en texte → image : 0,1 %, 0,5 % et 1 %.
- Température : 0,070 → 0,036.
- Coût : 1,01 $ d'après le compteur du code. Une seule seed.
- Run coupé à l'epoch 3 (veille du Mac), repris après l'epoch 2.

### 50 erreurs classées par Téo (texte → image, tirées au hasard)

| Catégorie | Nombre |
|---|---|
| Mauvaise action | 17 |
| Légende ambiguë | 10 |
| Mauvais objet | 9 |
| Mauvais nombre | 8 |
| Autre | 6 |

Notes :

- Erreur 1 (Autre) : no shirtless. Légende : « A shirtless man in jean shorts fishing off the rocks. »
- Erreur 2 (Autre) : no leather pants here and its coop's jacket not cowboy. Légende : « A man wearing leather pants, a leather vest and a cowboy hat is standing here. »
- Erreur 4 (Mauvais objet) : it's grass. Légende : « The team of men are playing a game in the sand. »
- Erreur 5 (Autre) : its men, not skirt. Légende : « A group of young girls wearing blue tops and black skirts standing behind blue music stands. »
- Erreur 11 (Mauvaise action) : is chasing a ball. Légende : « A brown and white dog fetching a toy. »
- Erreur 14 (Mauvaise action) : no one sitting here. Légende : « There are people sitting around a market area with green fruit in the front drop. »
- Erreur 30 (Mauvais objet) : taxi car. Légende : « Kids getting off a yellow school bus. »
- Erreur 36 (Autre) : wrong background. Légende : « A man on a bicycle pedals through an archway. »
- Erreur 42 (Mauvaise action) : its a cat. Légende : « A man is dancing with a dog between his legs. »
- Erreur 45 (Mauvais objet) : no gates there. Légende : « A small black dog jumping over gates »
- Erreur 47 (Mauvais objet) : red bat. Légende : « The boy wearing a black shirt and blue jeans is holding a red baseball bat. »
- Erreur 48 (Mauvais nombre) : a group of personn missing. Légende : « A group of people watch young men play the drums using makeshift buckets as instruments. »

### Conclusion en deux phrases

- Ce que ça montre :
- Ce que ça ne montre pas :

## Variantes de `ref` (lancées le 2026-12-31)

Un seul paramètre change à chaque fois, seed 0 : `temp-fixe`, `fige`, `batch-64`, `batch-1024`. Seeds 1 et 2 de `ref` : `ref-seed1`, `ref-seed2`.

**Prédictions de Téo :** aucune, « aucune idée » pour l'instant. À compléter si possible avant de regarder les résultats.

**À garder en tête :** à 30 epochs, la taille du batch change aussi le nombre d'étapes (environ 13 590 pour 64, 3 390 pour 256, 840 pour 1024), avec le même learning rate.

## Pré-entraînement sur COCO : `coco` puis `coco-ft` (2026-12-31)

**Question :** partir d'un modèle pré-entraîné sur 116 281 images de COCO aide-t-il ? `coco-ft` a les réglages exacts de `ref`. Les 6 photos de COCO présentes dans la validation ou le test de Flickr30k ont été retirées.

**Prédiction de Téo :** demandée, pas donnée.

| Test Flickr30k | `ref` (3 seeds) | `coco-ft` (1 seed) |
|---|---|---|
| Texte → image R@1 | 43,8 / 44,6 / 43,6 % | 48,2 % |
| Texte → image R@5 | 75,8 / 75,0 / 75,1 % | 78,0 % |
| Texte → image R@10 | 84,4 / 84,0 / 83,2 % | 86,2 % |
| Image → texte R@1 | 58,2 / 59,3 / 59,1 % | 61,6 % |

Limites : une seule seed pour `coco-ft`, et il a vu plus d'étapes au total (4 540 sur COCO avant Flickr30k). Run coupé après l'epoch 11 (Mac), repris.

Conclusion de Téo :

## Projet 3 : recherche dans mes photos (2026-12-31)

SigLIP 2 base, LoRA rang 8, 1 249 photos (1 015 train, 113 validation, 99 test, 22 presque identiques au test et écartées). 39 requêtes écrites par Téo avant de voir les résultats, recherche parmi toutes les photos.

| Requêtes réussies | Avant | Après (epoch 7) |
|---|---|---|
| Recall@1 | 25/39 (64,1 %) | 28/39 (71,8 %) |
| Recall@5 | 38/39 (97,4 %) | 38/39 (97,4 %) |
| Recall@10 | 39/39 | 39/39 |

- Au Recall@1 : 4 requêtes gagnées, 1 perdue. Trop peu pour conclure (test des signes : p ≈ 0,38).
- Validation (légendes du VLM, R@1) : 83,2 % → 86,7 %.
- Requête la plus dure : « 4 jeunes qui montent le long d'un chemin de pierre », rang 10 → 8.
- À vérifier : des photos voisines d'une même série, non cochées, sortent en tête (p1144, p1145, p0727, p1014…). Certaines sont peut-être de bonnes réponses oubliées.

Conclusion de Téo :

### Un plus gros SigLIP 2, sans entraînement (2026-12-31)

| 39 requêtes | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| base 224 | 25/39 (64,1 %) | 38/39 | 0,792 |
| base 224 + LoRA | 28/39 (71,8 %) | 38/39 | 0,822 |
| **large 384** | **32/39 (82,1 %)** | **39/39** | **0,906** |
| so400m 384 | 31/39 (79,5 %) | 39/39 | 0,878 |

- large contre base : 9 requêtes gagnées, 2 perdues (p ≈ 0,07). large contre LoRA : 6 gagnées, 2 perdues (p ≈ 0,29).
- « 4 jeunes qui montent le long d'un chemin de pierre » passe du rang 10 au rang 1.
- large change à la fois la taille du modèle et la résolution (224 → 384 px) : on ne sait pas lequel des deux aide.

## Mini-VLM, étape 2 : `lora-17b` (2026-12-31)

Qwen3-1.7B, MLP + LoRA sur VQAv2, 2 epochs, 8,65 $ d'après le compteur (sans les 800 étapes perdues dans une coupure).

| Validation | Avant (étape 1) | Après |
|---|---|---|
| Loss VQAv2 | 1,475 | 0,442 |
| Loss VQAv2, mauvaise image | 1,803 | 1,061 |
| Loss des légendes Flickr30k | 2,154 | 3,450 |
| Mots par description | 11,2 | 2,1 |

Il répond bien mieux aux questions, mais il oublie comment décrire. Suite : `mix-17b`, légendes et questions mélangées.

## Mini-VLM, étape 3 : `mix-17b` (2026-12-31)

Départ de `lora-17b`, 29 000 images de Flickr30k et 29 000 de VQAv2, 1 epoch, 1 h 36, 2,51 $ d'après le compteur.

| Validation | Étape 1 (légendes) | Étape 2 (questions) | Étape 3 (mélange) |
|---|---|---|---|
| Loss légendes Flickr30k | 2,154 | 3,450 | **2,120** |
| Loss légendes, mauvaise image | 3,344 | 4,504 | 3,360 |
| Loss questions VQAv2 | 1,475 | **0,442** | 0,451 |
| Loss questions, mauvaise image | 1,803 | 1,061 | 1,067 |
| Mots par description | 11,2 | 2,1 | 10,9 |

Limites : un seul run, une seule seed. Ce sont des loss, pas un taux de bonnes réponses.

## Recherche publique sur teoranzi.dev (2027-01-01)

200 photos choisies, 18 des 39 requêtes y ont une réponse. Base, base + LoRA et large font tous 16/18 au rang 1 : impossible de les départager.
Le Space public `slayt/recherche-photos` (ZeroGPU, 0 $) utilise base + LoRA. En local, il donne les mêmes six photos que le code de `photos/search.py` sur 54 phrases.
