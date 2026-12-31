# Plan

## Règles communes

- Faire un essai à moins de 1 $ avant chaque gros run.
- Régler le timeout à la main (5 min par défaut) et lancer avec `modal run --detach`, pour que ça continue si la connexion coupe.
- Envoyer un checkpoint sur Hugging Face à chaque epoch et pouvoir reprendre un run.
- Enregistrer la config, les courbes et le coût de chaque run.

## 1. Mini-CLIP (30-40 $)

- **Données :** Flickr30k
- **Modèle :** ResNet-50 + DistilBERT, projetés en dimension 256
- **Variantes :** température fixe ou apprise, batch de 64, 256 ou 1024, encodeurs figés ou non
- **Mesure :** Recall@1, @5 et @10 dans les deux sens, sur le split de test

## 2. Mini-VLM (30-60 $)

- **Modèle :** encodeur SigLIP 2 figé → MLP à 2 couches → petit LLM (0,5 à 2B)
- **Entraînement :** d'abord le MLP seul sur des légendes, puis MLP + LoRA sur des questions-réponses
- **Mesure :** la loss de validation et 50 images fixes, décrites à chaque checkpoint

## 3. Recherche de photos (15-20 $)

- **Préparation :** JPEG réduits à environ 1024 px, sans GPS, plus 50 requêtes écrites à la main
- **Entraînement :** légendes générées par un VLM ouvert, puis LoRA sur SigLIP 2, sans les photos du test
- **Mesure :** Recall@5 avant et après fine-tuning
- **Démo :** un Space, avec seulement les photos à rendre publiques

## L'ordre

Lancer le 1, et coder le 2 pendant qu'il tourne. En parallèle, exporter et envoyer les photos pour le 3. Si le temps manque, sacrifier d'abord les variantes, pas un projet entier.
