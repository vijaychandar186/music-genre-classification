import pickle
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate(
    data_dir: str = "data/processed",
    models_dir: str = "models",
    output_dir: str = "data/results",
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    X_test = np.load(f"{data_dir}/X_test.npy")
    y_test = cast(pd.Series, pd.read_csv(f"{data_dir}/y_test.csv").squeeze())
    genres = sorted(y_test.unique())

    results = []

    for model_path in sorted(Path(models_dir).glob("*.pkl")):
        name = model_path.stem
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        logger.info(f"{name}: test accuracy = {acc:.4f}")
        results.append({"model": name, "test_accuracy": acc})

        cm = confusion_matrix(y_test, y_pred, labels=genres)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=genres, yticklabels=genres, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name} — Confusion Matrix (acc={acc:.3f})")
        fig.tight_layout()
        fig.savefig(f"{output_dir}/{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)

        report = classification_report(y_test, y_pred, labels=genres, output_dict=True)
        per_genre = {g: f"{report[g]['recall']:.3f}" for g in genres if g in report}
        logger.info(f"Per-genre recall: {per_genre}")

    results_df = pd.DataFrame(results).sort_values("test_accuracy", ascending=False)
    results_df.to_csv(f"{output_dir}/test_results.csv", index=False)
    logger.info(f"\n{results_df.to_string(index=False)}")


if __name__ == "__main__":
    evaluate()
