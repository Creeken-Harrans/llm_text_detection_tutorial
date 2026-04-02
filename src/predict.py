from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

import torch

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import TrainingConfig
from src.data_utils import encode_tokens, simple_tokenize
from src.model import AverageEmbeddingClassifier
from src.utils import get_device, load_json


def load_model_and_artifacts(config: TrainingConfig) -> tuple[AverageEmbeddingClassifier, dict[str, int], dict[str, str], torch.device]:
    device = get_device()
    vocab = load_json(config.vocab_path)
    label_mapping = load_json(config.label_mapping_path)
    model = AverageEmbeddingClassifier(
        vocab_size=len(vocab),
        embedding_dim=config.embedding_dim,
        dropout=config.dropout,
    ).to(device)
    state_dict = torch.load(config.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab, label_mapping, device


def predict_text(text: str) -> dict[str, float | str]:
    config = TrainingConfig()
    model, vocab, label_mapping, device = load_model_and_artifacts(config)
    tokens = simple_tokenize(text)
    input_ids, attention_mask = encode_tokens(tokens, vocab, config.max_length)

    with torch.no_grad():
        logits = model(
            input_ids=torch.tensor([input_ids], dtype=torch.long, device=device),
            attention_mask=torch.tensor([attention_mask], dtype=torch.float32, device=device),
        )
        prob_ai = torch.sigmoid(logits).item()

    pred_label_id = "1" if prob_ai >= 0.5 else "0"
    pred_label = label_mapping[pred_label_id]
    readable_label = "更像 AI 生成文本" if pred_label == config.positive_label else "更像学生文本"
    return {
        "predicted_label": pred_label,
        "readable_prediction": readable_label,
        "probability_ai": float(prob_ai),
        "probability_student": float(1 - prob_ai),
    }


def main() -> None:
    parser = ArgumentParser(description="对输入文本进行 AI / 学生文本二分类预测")
    parser.add_argument("--text", required=True, help="待预测文本")
    args = parser.parse_args()

    result = predict_text(args.text)
    print(f"预测结果: {result['readable_prediction']}")
    print(f"AI 概率: {result['probability_ai']:.4f}")
    print(f"学生概率: {result['probability_student']:.4f}")

if __name__ == "__main__":
    main()
