"""
Training script for the BERT fake news classifier.
Extracted from x1_FakeNewDetection.ipynb.

Usage:
    python -m ml.training.train
"""

import argparse
import logging
from pathlib import Path

import numpy as np # type: ignore
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from transformers import AdamW, BertTokenizerFast # type: ignore

from ml.models.bert_classifier import BERTClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT
WEIGHTS_DIR = ROOT / "ml" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
MAX_LENGTH = 15
BATCH_SIZE = 32
EPOCHS = 2
LR = 1e-5
RANDOM_STATE = 2018


def load_data() -> pd.DataFrame:
    true_df = pd.read_csv(DATA_DIR / "a1_True.csv")
    fake_df = pd.read_csv(DATA_DIR / "a2_Fake.csv")

    true_df["Target"] = "True"
    fake_df["Target"] = "Fake"

    label_map = {"Fake": 1, "True": 0}
    true_df["label"] = true_df["Target"].map(label_map)
    fake_df["label"] = fake_df["Target"].map(label_map)

    data = pd.concat([true_df, fake_df]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    log.info("Loaded %d samples.", len(data))
    return data


def tokenize_split(data: pd.DataFrame, tokenizer: BertTokenizerFast):
    train_text, temp_text, train_labels, temp_labels = train_test_split(
        data["title"], data["label"],
        random_state=RANDOM_STATE, test_size=0.3, stratify=data["Target"]
    )
    val_text, test_text, val_labels, test_labels = train_test_split(
        temp_text, temp_labels,
        random_state=RANDOM_STATE, test_size=0.5, stratify=temp_labels
    )

    def encode(texts):
        return tokenizer.batch_encode_plus(
            texts.tolist(), max_length=MAX_LENGTH, pad_to_max_length=True, truncation=True
        )

    tok_train = encode(train_text)
    tok_val = encode(val_text)
    tok_test = encode(test_text)

    to_tensor = lambda tok, labels: (
        torch.tensor(tok["input_ids"]),
        torch.tensor(tok["attention_mask"]),
        torch.tensor(labels.tolist()),
    )

    return (
        to_tensor(tok_train, train_labels),
        to_tensor(tok_val, val_labels),
        to_tensor(tok_test, test_labels),
    )


def make_dataloader(seq, mask, y, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(seq, mask, y)
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=BATCH_SIZE)


def run_epoch(model, loader, optimizer, criterion, device, train_mode: bool) -> float:
    model.train(train_mode)
    total_loss = 0.0
    for step, batch in enumerate(loader):
        sent_id, mask, labels = [t.to(device) for t in batch]
        if train_mode:
            model.zero_grad()
        with torch.set_grad_enabled(train_mode):
            preds = model(sent_id, mask)
            loss = criterion(preds, labels)
        if train_mode:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item()
        if step % 50 == 0 and step > 0:
            log.info("  Step %d / %d — loss: %.4f", step, len(loader), loss.item())
    return total_loss / len(loader)


def evaluate_test(model, test_seq, test_mask, test_y, device):
    model.eval()
    with torch.no_grad():
        preds = model(test_seq.to(device), test_mask.to(device))
    preds_np = preds.detach().cpu().numpy()
    preds_labels = np.argmax(preds_np, axis=1)
    print(classification_report(test_y, preds_labels, target_names=["True", "Fake"]))


def main(epochs: int = EPOCHS, output_name: str = "model_weights.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Using device: %s", device)

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    data = load_data()

    (train_seq, train_mask, train_y), (val_seq, val_mask, val_y), (test_seq, test_mask, test_y) = (
        tokenize_split(data, tokenizer)
    )

    train_loader = make_dataloader(train_seq, train_mask, train_y, shuffle=True)
    val_loader = make_dataloader(val_seq, val_mask, val_y, shuffle=False)

    model = BERTClassifier().to(device)
    optimizer = AdamW(model.parameters(), lr=LR)
    criterion = nn.NLLLoss()

    best_val_loss = float("inf")
    output_path = WEIGHTS_DIR / output_name

    for epoch in range(epochs):
        log.info("Epoch %d / %d", epoch + 1, epochs)
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train_mode=True)
        val_loss = run_epoch(model, val_loader, optimizer, criterion, device, train_mode=False)

        log.info("Train loss: %.4f | Val loss: %.4f", train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path)
            log.info("Saved best weights → %s", output_path)

    # Final evaluation on test set
    model.load_state_dict(torch.load(output_path, map_location=device))
    log.info("Test set evaluation:")
    evaluate_test(model, test_seq, test_mask, test_y, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the BERT fake news classifier.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=str, default="model_weights.pt")
    args = parser.parse_args()
    main(epochs=args.epochs, output_name=args.output)
