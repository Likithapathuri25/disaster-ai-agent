"""
DisasterIntelligenceAgent
--------------------------
A late-fusion multimodal agent that combines:
  - a fine-tuned RoBERTa branch (social media / tweet text)
  - a fine-tuned ViT branch (satellite imagery)

into a single disaster-severity assessment. This is the "Multimodal
Transformer" component of the project: it takes the two transformer
encoders' outputs (softmax confidence over their respective classes)
and fuses them with a simple weighted-attention-style combination.

If a fine-tuned checkpoint isn't found (e.g. you haven't run the
training scripts yet), the agent gracefully falls back to the public
pretrained checkpoint so the Streamlit demo still runs end-to-end.
"""

import os
import torch
import torch.nn.functional as F
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    ViTImageProcessor,
    ViTForImageClassification,
)

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class DisasterIntelligenceAgent:
    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ---------------- Text branch (RoBERTa) ----------------
        text_path = config.TEXT_MODEL_OUT_DIR
        if not os.path.isdir(text_path):
            print(f"[Agent] No fine-tuned text model at {text_path}. "
                  f"Falling back to base '{config.TEXT_MODEL_NAME}' (untrained head).")
            text_path = config.TEXT_MODEL_NAME

        self.text_tokenizer = RobertaTokenizerFast.from_pretrained(text_path)
        self.text_model = RobertaForSequenceClassification.from_pretrained(
            text_path, num_labels=2
        ).to(self.device).eval()

        # ---------------- Image branch (ViT) ----------------
        image_path = config.IMAGE_MODEL_OUT_DIR
        if not os.path.isdir(image_path):
            print(f"[Agent] No fine-tuned image model at {image_path}. "
                  f"Falling back to base '{config.IMAGE_MODEL_NAME}' (untrained head).")
            image_path = config.IMAGE_MODEL_NAME

        self.image_processor = ViTImageProcessor.from_pretrained(image_path)
        self.image_model = ViTForImageClassification.from_pretrained(
            image_path, num_labels=2, ignore_mismatched_sizes=True
        ).to(self.device).eval()

        # Fusion weights: how much to trust each modality.
        # Tunable — defaults assume both branches are reasonably reliable.
        self.text_weight = 0.5
        self.image_weight = 0.5

    # ------------------------------------------------------------
    @torch.no_grad()
    def predict_text(self, text: str):
        """Returns dict with disaster probability + label from tweet text."""
        enc = self.text_tokenizer(
            text, truncation=True, padding="max_length",
            max_length=config.TEXT_MAX_LEN, return_tensors="pt"
        ).to(self.device)
        logits = self.text_model(**enc).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return {
            "not_disaster_prob": float(probs[0]),
            "disaster_prob": float(probs[1]),
            "label": "Disaster-related" if probs[1] > 0.5 else "Not disaster-related",
        }

    @torch.no_grad()
    def predict_image(self, pil_image):
        """Returns dict with damage probability + label from satellite image."""
        pixel_values = self.image_processor(images=pil_image, return_tensors="pt")[
            "pixel_values"
        ].to(self.device)
        logits = self.image_model(pixel_values=pixel_values).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return {
            "no_damage_prob": float(probs[0]),
            "damage_prob": float(probs[1]),
            "label": "Damage detected" if probs[1] > 0.5 else "No significant damage",
        }

    # ------------------------------------------------------------
    def fuse(self, text_result: dict, image_result: dict):
        """
        Combines the two branch outputs into one overall disaster-severity
        score. This weighted combination is the 'multimodal transformer
        fusion head' of the agent.
        """
        combined_score = (
            self.text_weight * text_result["disaster_prob"]
            + self.image_weight * image_result["damage_prob"]
        )

        if combined_score >= 0.7:
            severity = "HIGH — likely active disaster with visible damage"
        elif combined_score >= 0.4:
            severity = "MODERATE — some disaster signals present"
        else:
            severity = "LOW — little evidence of an active disaster"

        return {
            "combined_score": round(float(combined_score), 4),
            "severity": severity,
        }

    def predict(self, text: str = None, pil_image=None):
        """
        Full agent pipeline. Either or both inputs can be provided;
        missing modalities are simply excluded from fusion.
        """
        text_result = self.predict_text(text) if text else None
        image_result = self.predict_image(pil_image) if pil_image is not None else None

        if text_result and image_result:
            fusion = self.fuse(text_result, image_result)
        elif text_result:
            fusion = {
                "combined_score": round(text_result["disaster_prob"], 4),
                "severity": "Based on text only — upload a satellite image for full assessment",
            }
        elif image_result:
            fusion = {
                "combined_score": round(image_result["damage_prob"], 4),
                "severity": "Based on image only — add tweet text for full assessment",
            }
        else:
            fusion = {"combined_score": 0.0, "severity": "No input provided"}

        return {
            "text_result": text_result,
            "image_result": image_result,
            "fusion": fusion,
        }
