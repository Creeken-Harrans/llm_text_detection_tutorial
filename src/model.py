from __future__ import annotations

import torch
from torch import nn


class AverageEmbeddingClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, dropout: float, padding_idx: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        masked_embeddings = embedded * mask
        token_count = mask.sum(dim=1).clamp(min=1.0)
        pooled = masked_embeddings.sum(dim=1) / token_count
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).squeeze(-1)
        return logits
