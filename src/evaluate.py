from __future__ import annotations

import ast
from pathlib import Path
import sys

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import TrainingConfig
from src.data_utils import TextClassificationDataset
from src.model import AverageEmbeddingClassifier
from src.utils import get_device, load_json, save_json


def compute_classification_metrics(
    y_true: list[int],
    y_prob: list[float],
    threshold: float = 0.5,
) -> dict[str, float | None]:
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    y_true_array = np.asarray(y_true)
    y_prob_array = np.asarray(y_prob)
    y_pred = (y_prob_array >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_array,
        y_pred,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true_array, y_prob_array)) if len(set(y_true)) == 2 else None,
    }
    return metrics


def main() -> None:
    config = TrainingConfig()
    device = get_device()
    vocab = load_json(config.vocab_path)
    val_df = pd.read_csv(config.val_split_path)
    val_df["tokens"] = val_df["tokens"].apply(ast.literal_eval)

    val_dataset = TextClassificationDataset(val_df, vocab, config.max_length)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    model = AverageEmbeddingClassifier(
        vocab_size=len(vocab),
        embedding_dim=config.embedding_dim,
        dropout=config.dropout,
    ).to(device)
    model.load_state_dict(torch.load(config.model_path, map_location=device))
    model.eval()

    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    y_true: list[int] = []
    y_prob: list[float] = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            total_loss += loss.item() * labels.size(0)
            y_true.extend(labels.cpu().int().tolist())
            y_prob.extend(probs.cpu().tolist())

    metrics = compute_classification_metrics(y_true, y_prob)
    metrics["val_loss_without_class_weight"] = total_loss / max(len(val_dataset), 1)
    save_json(metrics, config.metrics_dir / "evaluation_metrics.json")

    print("验证集评估结果：")
    for key, value in metrics.items():
        if value is None:
            print(f"{key}: None")
        else:
            print(f"{key}: {value:.4f}")

if __name__ == "__main__":
    main()
