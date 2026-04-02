from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import TrainingConfig
from src.data_utils import TextClassificationDataset, build_vocab, load_and_clean_dataframe, split_dataframe
from src.evaluate import compute_classification_metrics
from src.model import AverageEmbeddingClassifier
from src.utils import get_device, save_json, set_seed


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, list[int], list[float]]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels: list[int] = []
    all_probs: list[float] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in tqdm(data_loader, leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits)
            total_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.detach().cpu().int().tolist())
            all_probs.extend(probs.detach().cpu().tolist())

    avg_loss = total_loss / max(len(data_loader.dataset), 1)
    return avg_loss, all_labels, all_probs


def main() -> None:
    config = TrainingConfig()
    config.ensure_dirs()
    config.save_snapshot()
    set_seed(config.random_seed)
    device = get_device()

    df = load_and_clean_dataframe(
        config.raw_data_path,
        config.text_column,
        config.label_column,
        config.positive_label,
        config.negative_label,
    )
    train_df, val_df = split_dataframe(df, config.val_size, config.random_seed)
    train_df.to_csv(config.train_split_path, index=False)
    val_df.to_csv(config.val_split_path, index=False)

    vocab = build_vocab(
        token_lists=train_df["tokens"].tolist(),
        min_freq=config.min_token_freq,
        max_vocab_size=config.max_vocab_size,
    )
    save_json(vocab, config.vocab_path)
    save_json(
        {
            "0": config.negative_label,
            "1": config.positive_label,
        },
        config.label_mapping_path,
    )

    train_dataset = TextClassificationDataset(train_df, vocab, config.max_length)
    val_dataset = TextClassificationDataset(val_df, vocab, config.max_length)
    generator = torch.Generator().manual_seed(config.random_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    model = AverageEmbeddingClassifier(
        vocab_size=len(vocab),
        embedding_dim=config.embedding_dim,
        dropout=config.dropout,
    ).to(device)

    class_counts = train_df["label_id"].value_counts().to_dict()
    negative_count = class_counts.get(0, 1)
    positive_count = class_counts.get(1, 1)
    pos_weight = torch.tensor([negative_count / max(positive_count, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict[str, object]] = []
    best_val_f1 = -1.0
    best_epoch = -1
    best_metrics: dict[str, object] = {}
    patience_counter = 0

    for epoch in range(1, config.num_epochs + 1):
        train_loss, train_labels, train_probs = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_labels, val_probs = run_epoch(model, val_loader, criterion, None, device)

        train_metrics = compute_classification_metrics(train_labels, train_probs)
        val_metrics = compute_classification_metrics(val_labels, val_probs)
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"acc={val_metrics['accuracy']:.4f} | precision={val_metrics['precision']:.4f} | "
            f"recall={val_metrics['recall']:.4f} | f1={val_metrics['f1']:.4f} | "
            f"roc_auc={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "device": str(device),
                "vocab_size": len(vocab),
                "train_size": len(train_df),
                "val_size": len(val_df),
            }
            torch.save(model.state_dict(), config.model_path)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            print(f"提前停止：验证集 F1 连续 {config.patience} 个 epoch 未提升。")
            break

    save_json(
        {
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "history": history,
        },
        config.train_metrics_path,
    )
    print(f"最优模型已保存到: {config.model_path}")
    print(f"训练指标已保存到: {config.train_metrics_path}")

if __name__ == "__main__":
    main()
