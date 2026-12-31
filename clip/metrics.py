"""Recall@K dans les deux sens."""

import torch


@torch.no_grad()
def recall_at_k(image_emb, text_emb, text_to_image, ks=(1, 5, 10)):
    """text_to_image[j] = index de l'image que décrit la légende j.

    image -> texte : réussi si AU MOINS UNE des légendes de l'image est dans le top K.
    texte -> image : réussi si L'image de la légende est dans le top K.
    """
    sims = image_emb @ text_emb.T
    top_texts = sims.topk(max(ks), dim=1).indices
    i2t_hits = text_to_image[top_texts] == torch.arange(len(image_emb), device=sims.device)[:, None]
    top_images = sims.T.topk(max(ks), dim=1).indices
    t2i_hits = top_images == text_to_image[:, None]

    out = {}
    for k in ks:
        out[f"i2t_R@{k}"] = 100 * i2t_hits[:, :k].any(1).float().mean().item()
        out[f"t2i_R@{k}"] = 100 * t2i_hits[:, :k].any(1).float().mean().item()
    out["mean_recall"] = sum(out.values()) / len(out)
    return out
