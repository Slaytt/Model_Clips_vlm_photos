"""Mini-CLIP : ResNet-50 + DistilBERT, projetés dans un espace commun."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50
from transformers import AutoModel

TEXT_MODEL = "distilbert-base-uncased"
MAX_LOGIT_SCALE = math.log(100)


class MiniCLIP(nn.Module):
    def __init__(self, embed_dim=256, temperature=0.07, learn_temperature=True, freeze_encoders=False):
        super().__init__()
        self.freeze_encoders = freeze_encoders
        self.image_encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        image_dim = self.image_encoder.fc.in_features
        self.image_encoder.fc = nn.Identity()
        self.text_encoder = AutoModel.from_pretrained(TEXT_MODEL, dtype=torch.float32)

        self.image_proj = nn.Linear(image_dim, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)
        # On apprend log(1/T) : T reste positive et le gradient est mieux conditionné.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)), requires_grad=learn_temperature)

        if freeze_encoders:
            self.image_encoder.requires_grad_(False)
            self.text_encoder.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoders:  # sinon BatchNorm et dropout bougeraient quand même
            self.image_encoder.eval()
            self.text_encoder.eval()
        return self

    def encode_image(self, pixels):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoders):
            features = self.image_encoder(pixels)
        return F.normalize(self.image_proj(features).float(), dim=-1)

    def encode_text(self, input_ids, attention_mask):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoders):
            hidden = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Moyenne sur les vrais tokens, sans le padding.
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        features = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(self.text_proj(features).float(), dim=-1)

    @torch.no_grad()
    def clamp_temperature(self):
        self.logit_scale.clamp_(max=MAX_LOGIT_SCALE)

    @property
    def temperature(self):
        return math.exp(-self.logit_scale.item())


def clip_loss(image_emb, text_emb, logit_scale):
    """InfoNCE symétrique : la paire i doit gagner sur sa ligne et sur sa colonne."""
    logits = logit_scale.exp() * image_emb @ text_emb.T
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
