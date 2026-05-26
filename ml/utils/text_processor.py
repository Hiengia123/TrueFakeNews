"""
Text preprocessing and tokenization utilities for fake news detection.
"""

from transformers import BertTokenizerFast # type: ignore

MAX_LENGTH = 15  # Max title word length (see histogram analysis in notebooks)


class TextProcessor:
    """Wraps BERT tokenization with project-specific settings."""

    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = MAX_LENGTH):
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.max_length = max_length

    def encode(self, texts: list[str]) -> dict:
        """
        Tokenize a list of texts and return tensors ready for the model.

        Returns:
            dict with 'input_ids' and 'attention_mask' as PyTorch tensors.
        """
        import torch

        encoded = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    def encode_single(self, text: str) -> dict:
        """Tokenize a single string."""
        return self.encode([text])
