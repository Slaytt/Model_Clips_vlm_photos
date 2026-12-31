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
