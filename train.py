"""Standalone training script delegating to src.dataset_preparation, src.training, and src.evaluation."""

from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.dataset_preparation import prepare_dataset
from src.evaluation import evaluate_model
from src.training import train_and_compare_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset, train SVM & Random Forest, and evaluate.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror augmentation.")
    parser.add_argument("--no-grid-search", action="store_true", help="Skip GridSearchCV.")
    args = parser.parse_args()

    cfg = load_config()
    prep_rep = prepare_dataset(cfg, use_mirror_augmentation=not args.no_mirror)
    print("Dataset prepared:", json.dumps(prep_rep, indent=2))

    train_rep = train_and_compare_models(cfg, use_grid_search=not args.no_grid_search)
    print("Training complete. Best model:", train_rep["best_model_name"], train_rep["best_metrics"])

    eval_rep = evaluate_model(cfg)
    print(f"Evaluation accuracy={eval_rep['accuracy']:.4f} | weighted F1={eval_rep['f1_weighted']:.4f}")


if __name__ == "__main__":
    main()
