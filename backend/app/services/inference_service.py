"""
InferenceService — loads BOTH .pt model versions at startup.
Routes call predict(text, model_version) to choose v1 or v2.
"""

import logging
from pathlib import Path

from backend.app.core.config import settings
from ml.inference.predictor import FakeNewsPredictor

log = logging.getLogger(__name__)

MODEL_META = {
    "v1": {
        "name": "BERT Classifier v1",
        "description": "First trained model (c1_fakenews_weights.pt). Baseline fine-tune.",
        "weights_file": "model_weights.pt",
    },
    "v2": {
        "name": "BERT Classifier v2",
        "description": "Retrained model (c2_new_model_weights.pt). Improved validation loss.",
        "weights_file": "model_weights_v2.pt",
    },
}


class InferenceService:
    """Holds both model versions in memory after startup."""

    def __init__(self):
        self._predictors: dict[str, FakeNewsPredictor] = {}
        self._loaded_versions: list[str] = []

    def load_all(self) -> None:
        """Load all available model versions. Called once at app startup."""
        for version, path_attr in [("v1", settings.model_v1_path), ("v2", settings.model_v2_path)]:
            weights = Path(path_attr)
            if not weights.exists():
                log.warning("Weights for %s not found at '%s' — skipping.", version, weights)
                continue
            log.info("Loading model %s from %s …", version, weights)
            self._predictors[version] = FakeNewsPredictor(weights_path=weights)
            self._loaded_versions.append(version)
            log.info("Model %s loaded successfully.", version)

        if not self._predictors:
            raise RuntimeError(
                "No model weights found. Copy .pt files to ml/weights/ and restart."
            )

    def predict(self, text: str, model_version: str = "v1") -> dict:
        predictor = self._predictors.get(model_version)
        if predictor is None:
            available = list(self._predictors.keys())
            raise ValueError(
                f"Model version '{model_version}' is not loaded. Available: {available}"
            )
        result = predictor.predict(text)
        result["model_version"] = model_version
        return result

    def list_models(self) -> list[dict]:
        models = []
        for version, meta in MODEL_META.items():
            models.append({
                "version": version,
                "name": meta["name"],
                "description": meta["description"],
                "weights_file": meta["weights_file"],
                "is_loaded": version in self._predictors,
            })
        return models


# Module-level singleton
inference_service = InferenceService()
