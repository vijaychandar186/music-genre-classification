import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from typing import cast
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC

MODELS: dict = {
    "linear_svm": LinearSVC(C=1.0, max_iter=5000, random_state=42),
    "svm_rbf": SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
    "logistic_regression": LogisticRegression(
        C=1.0, max_iter=1000, random_state=42
    ),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "neural_network": MLPClassifier(
        hidden_layer_sizes=(256, 128), alpha=1e-4, max_iter=500, random_state=42
    ),
}


def train(data_dir: str = "data/processed", output_dir: str = "models") -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    X_train = np.load(f"{data_dir}/X_train.npy")
    X_val = np.load(f"{data_dir}/X_val.npy")
    y_train = cast(pd.Series, pd.read_csv(f"{data_dir}/y_train.csv").squeeze())
    y_val = cast(pd.Series, pd.read_csv(f"{data_dir}/y_val.csv").squeeze())

    X_cv = np.vstack([X_train, X_val])
    y_cv = cast(pd.Series, pd.concat([y_train, y_val], ignore_index=True))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for name, model in MODELS.items():
        logger.info(f"Training {name}...")
        scores = cross_val_score(model, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
        logger.info(f"{name}: CV {scores.mean():.4f} ± {scores.std():.4f}")
        results.append({"model": name, "cv_mean": scores.mean(), "cv_std": scores.std()})

        model.fit(X_cv, y_cv)
        with open(f"{output_dir}/{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    results_df = pd.DataFrame(results).sort_values("cv_mean", ascending=False)
    results_df.to_csv(f"{output_dir}/cv_results.csv", index=False)
    logger.info(f"\n{results_df.to_string(index=False)}")


if __name__ == "__main__":
    train()
