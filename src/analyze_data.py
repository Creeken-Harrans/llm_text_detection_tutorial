from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import TrainingConfig
from src.utils import save_json


def main() -> None:
    config = TrainingConfig()
    config.ensure_dirs()

    raw_df = pd.read_csv(config.raw_data_path)
    clean_df = raw_df.copy()
    clean_df[config.text_column] = clean_df[config.text_column].fillna("").astype(str)
    clean_df[config.label_column] = clean_df[config.label_column].astype("string")
    clean_df = clean_df.dropna(subset=[config.label_column]).copy()
    clean_df[config.label_column] = clean_df[config.label_column].str.strip().str.lower()
    clean_df = clean_df[clean_df[config.label_column].isin([config.positive_label, config.negative_label])].copy()
    clean_df["word_count"] = clean_df[config.text_column].astype(str).str.split().map(len)
    clean_df["char_count"] = clean_df[config.text_column].astype(str).str.len()

    label_distribution = clean_df[config.label_column].value_counts().to_dict()
    summary = {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "clean_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "columns": raw_df.columns.tolist(),
        "text_column": config.text_column,
        "label_column": config.label_column,
        "missing_values_raw": {k: int(v) for k, v in raw_df.isnull().sum().to_dict().items()},
        "dropped_rows_due_to_missing_or_invalid_label": int(raw_df.shape[0] - clean_df.shape[0]),
        "label_distribution": {k: int(v) for k, v in label_distribution.items()},
        "word_count_summary": {k: float(v) for k, v in clean_df["word_count"].describe().to_dict().items()},
        "char_count_summary": {k: float(v) for k, v in clean_df["char_count"].describe().to_dict().items()},
        "sample_texts": {
            label: clean_df.loc[clean_df[config.label_column] == label, config.text_column].head(2).tolist()
            for label in sorted(label_distribution.keys())
        },
    }
    save_json(summary, config.data_summary_path)

    plt.style.use("ggplot")

    fig1, ax1 = plt.subplots(figsize=(6, 4))
    pd.Series(label_distribution).sort_index().plot(kind="bar", ax=ax1, color=["#4C72B0", "#DD8452"])
    ax1.set_title("Label Distribution")
    ax1.set_xlabel("Label")
    ax1.set_ylabel("Count")
    fig1.tight_layout()
    fig1.savefig(config.figures_dir / "label_distribution.png", dpi=200)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.hist(clean_df["word_count"], bins=20, color="#55A868", edgecolor="black")
    ax2.set_title("Word Count Distribution")
    ax2.set_xlabel("Word Count")
    ax2.set_ylabel("Frequency")
    fig2.tight_layout()
    fig2.savefig(config.figures_dir / "word_count_distribution.png", dpi=200)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    plot_data = [
        clean_df.loc[clean_df[config.label_column] == config.negative_label, "word_count"].tolist(),
        clean_df.loc[clean_df[config.label_column] == config.positive_label, "word_count"].tolist(),
    ]
    ax3.boxplot(plot_data, tick_labels=[config.negative_label, config.positive_label])
    ax3.set_title("Word Count by Label")
    ax3.set_xlabel("Label")
    ax3.set_ylabel("Word Count")
    fig3.tight_layout()
    fig3.savefig(config.figures_dir / "word_count_by_label.png", dpi=200)
    plt.close(fig3)

    print(f"数据摘要已保存到: {config.data_summary_path}")
    print(f"图表已保存到: {config.figures_dir}")

if __name__ == "__main__":
    main()
