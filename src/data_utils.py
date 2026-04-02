from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def simple_tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(str(text).lower())


def load_and_clean_dataframe(
    csv_path: Path,
    text_column: str,
    label_column: str,
    positive_label: str,
    negative_label: str,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df[text_column] = df[text_column].fillna("").astype(str)
    df[label_column] = df[label_column].astype("string")
    df = df.dropna(subset=[label_column]).copy()
    df[label_column] = df[label_column].str.strip().str.lower()
    allowed = {positive_label, negative_label}
    df = df[df[label_column].isin(allowed)].copy()
    df["label_id"] = (df[label_column] == positive_label).astype(int)
    df["tokens"] = df[text_column].map(simple_tokenize)
    df["word_count"] = df["tokens"].map(len)
    df["char_count"] = df[text_column].map(len)
    return df.reset_index(drop=True)


def split_dataframe(df: pd.DataFrame, val_size: float, random_seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        random_state=random_seed,
        stratify=df["label_id"],
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_vocab(
    token_lists: list[list[str]],
    min_freq: int,
    max_vocab_size: int,
) -> dict[str, int]:
    counter = Counter()
    for tokens in token_lists:
        counter.update(tokens)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.most_common():
        if freq < min_freq:
            continue
        if len(vocab) >= max_vocab_size:
            break
        vocab[token] = len(vocab)
    return vocab


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_length: int) -> tuple[list[int], list[int]]:
    ids = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens[:max_length]]
    mask = [1] * len(ids)
    if len(ids) < max_length:
        pad_count = max_length - len(ids)
        ids.extend([vocab[PAD_TOKEN]] * pad_count)
        mask.extend([0] * pad_count)
    return ids, mask


@dataclass
class TextExample:
    input_ids: list[int]
    attention_mask: list[int]
    label: int


class TextClassificationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: dict[str, int], max_length: int) -> None:
        self.examples: list[TextExample] = []
        for row in df.itertuples(index=False):
            input_ids, attention_mask = encode_tokens(row.tokens, vocab, max_length)
            self.examples.append(
                TextExample(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    label=int(row.label_id),
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        example = self.examples[idx]
        return {
            "input_ids": torch.tensor(example.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(example.attention_mask, dtype=torch.float32),
            "labels": torch.tensor(example.label, dtype=torch.float32),
        }
