"""Mini-VLM : SigLIP 2 (figé) -> MLP à 2 couches -> petit LLM (figé, puis LoRA)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from transformers import AutoModelForCausalLM, SiglipVisionModel

IGNORE = -100
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class MiniVLM(nn.Module):
    def __init__(self, vision_name, llm_name, image_token_id, lora_rank=0, frozen_dtype=torch.float32):
        super().__init__()
        self.image_token_id = image_token_id
        self.vision = SiglipVisionModel.from_pretrained(vision_name, dtype=frozen_dtype)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, dtype=frozen_dtype)
        self.vision.requires_grad_(False)
        self.llm.requires_grad_(False)

        width = self.llm.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(self.vision.config.hidden_size, width), nn.GELU(), nn.Linear(width, width)
        )
        if lora_rank:
            # B démarre à zéro : au départ, le LLM avec LoRA est exactement le LLM d'origine.
            inject_adapter_in_model(
                LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, target_modules=LORA_TARGETS), self.llm
            )
            for name, p in self.llm.named_parameters():
                p.requires_grad_("lora_" in name)
                if "lora_" in name:
                    p.data = p.data.float()
        # Recalcule les activations du LLM au lieu de les garder : sinon un batch de 64 ne tient pas sur 24 Go.
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def train(self, mode=True):
        super().train(mode)
        self.vision.eval()
        return self

    def trainable_state(self):
        """Seulement ce qui apprend : le MLP, et LoRA à l'étape 2. Quelques Mo."""
        return {n: p.detach().cpu().contiguous() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        known = {n for n, p in self.named_parameters() if p.requires_grad}
        if not set(state) <= known:
            raise ValueError(f"Poids inattendus : {sorted(set(state) - known)[:3]}")
        self.load_state_dict(state, strict=False)
        return known - set(state)  # ce qui garde son initialisation

    def embed(self, pixels, input_ids):
        """Remplace chaque token <image> par la projection d'un patch."""
        with torch.no_grad():
            patches = self.vision(pixel_values=pixels.to(self.vision.dtype)).last_hidden_state
        visual = self.projector(patches.float())
        text = self.llm.get_input_embeddings()(input_ids)
        where = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(text)
        return text.masked_scatter(where, visual.to(text.dtype))

    def loss(self, pixels, input_ids, attention_mask, labels):
        """Entropie croisée sommée sur les tokens de réponse, et leur nombre."""
        hidden = self.llm.model(
            inputs_embeds=self.embed(pixels, input_ids), attention_mask=attention_mask, use_cache=False
        ).last_hidden_state[:, :-1]
        target = labels[:, 1:]
        keep = target != IGNORE  # logits seulement là où il y a une loss : beaucoup moins de mémoire
        logits = self.llm.lm_head(hidden[keep]).float()
        return F.cross_entropy(logits, target[keep], reduction="sum"), keep.sum()

    @torch.no_grad()
    def generate(self, pixels, input_ids, max_new_tokens, eos_token_id):
        return self.llm.generate(
            inputs_embeds=self.embed(pixels, input_ids), attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
            eos_token_id=eos_token_id, pad_token_id=eos_token_id,
        )
