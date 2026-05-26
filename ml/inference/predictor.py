"""
Clean inference wrapper for fake news detection.
Used by the FastAPI backend's InferenceService.
"""

import torch # type: ignore
from pathlib import Path

from ml.models.bert_classifier import BERTClassifier
from ml.utils.text_processor import TextProcessor

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DEFAULT_WEIGHTS = WEIGHTS_DIR / "model_weights.pt"

LABELS = {0: "True", 1: "Fake"}


class FakeNewsPredictor:
    """
    Loads the BERT classifier weights and exposes a clean predict() interface.
    Designed to be instantiated once at application startup.
    """

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS, device: str | None = None):
        self.device = torch.device( # type: ignore
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.processor = TextProcessor()
        self.model = BERTClassifier()
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device),
            strict=False,
        )
        self.model.to(self.device)
        self.model.eval()  # Critical: disable dropout during inference

    def predict(self, text: str) -> dict:
        """
        Run inference on a single news headline/article.

        Args:
            text: Raw news text string.

        Returns:
            dict with 'prediction' ("Fake" | "True") and 'confidence' (0–1).
        """
        encoded = self.processor.encode_single(text)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.exp(logits)  # LogSoftmax → probabilities

        confidence, predicted_class = torch.max(probabilities, dim=1)
        label = LABELS[predicted_class.item()] # type: ignore

        return {
            "prediction": label,
            "confidence": round(confidence.item(), 4),
        }
