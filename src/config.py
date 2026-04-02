from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TrainingConfig:
    project_root: Path = PROJECT_ROOT
    raw_data_path: Path = PROJECT_ROOT / "data" / "raw" / "LLM.csv"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir: Path = PROJECT_ROOT / "outputs" / "metrics"
    models_dir: Path = PROJECT_ROOT / "outputs" / "models"
    model_path: Path = PROJECT_ROOT / "outputs" / "models" / "best_model.pt"
    vocab_path: Path = PROJECT_ROOT / "outputs" / "models" / "vocab.json"
    train_metrics_path: Path = PROJECT_ROOT / "outputs" / "metrics" / "train_metrics.json"
    data_summary_path: Path = PROJECT_ROOT / "outputs" / "metrics" / "data_summary.json"
    config_snapshot_path: Path = PROJECT_ROOT / "outputs" / "models" / "config_snapshot.json"
    train_split_path: Path = PROJECT_ROOT / "data" / "processed" / "train.csv"
    val_split_path: Path = PROJECT_ROOT / "data" / "processed" / "val.csv"
    label_mapping_path: Path = PROJECT_ROOT / "outputs" / "models" / "label_mapping.json"
    random_seed: int = 42
    val_size: float = 0.2
    min_token_freq: int = 1
    max_vocab_size: int = 5000
    max_length: int = 32
    embedding_dim: int = 64
    batch_size: int = 64
    num_epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    patience: int = 4
    num_workers: int = 0
    positive_label: str = "ai"
    negative_label: str = "student"
    text_column: str = "Text"
    label_column: str = "Label"

    def ensure_dirs(self) -> None:
        for path in [
            self.processed_dir,
            self.figures_dir,
            self.metrics_dir,
            self.models_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def to_json_dict(self) -> dict:
        payload = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in payload.items()}

    def save_snapshot(self) -> None:
        self.ensure_dirs()
        with self.config_snapshot_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_json_dict(), f, ensure_ascii=False, indent=2)
