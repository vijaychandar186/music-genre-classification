import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_features(path: str = "data/features.csv") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    X = df.drop(columns=["genre", "file"])
    y = df["genre"]
    return X, y


def preprocess(
    features_path: str = "data/features.csv",
    output_dir: str = "data/processed",
    use_pca: bool = False,
    n_pca_components: int = 50,
    use_forward_selection: bool = False,
    n_selected_features: int = 50,
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    X, y = load_features(features_path)
    logger.info(f"Loaded {len(X)} samples, {X.shape[1]} features, {y.nunique()} genres")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    with open(f"{output_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    if use_pca:
        pca = PCA(n_components=n_pca_components, random_state=42)
        X_train_s = pca.fit_transform(X_train_s)
        X_val_s = pca.transform(X_val_s)
        X_test_s = pca.transform(X_test_s)
        logger.info(
            f"PCA → {X_train_s.shape[1]} components, "
            f"{pca.explained_variance_ratio_.sum():.2%} variance retained"
        )
        with open(f"{output_dir}/pca.pkl", "wb") as f:
            pickle.dump(pca, f)

    elif use_forward_selection:
        base = LogisticRegression(max_iter=1000, random_state=42)
        sfs = SequentialFeatureSelector(
            base, n_features_to_select=n_selected_features, direction="forward", n_jobs=-1
        )
        X_train_s = sfs.fit_transform(X_train_s, y_train)
        X_val_s = sfs.transform(X_val_s)
        X_test_s = sfs.transform(X_test_s)
        logger.info(f"Forward selection → {X_train_s.shape[1]} features")
        with open(f"{output_dir}/sfs.pkl", "wb") as f:
            pickle.dump(sfs, f)

    np.save(f"{output_dir}/X_train.npy", X_train_s)
    np.save(f"{output_dir}/X_val.npy", X_val_s)
    np.save(f"{output_dir}/X_test.npy", X_test_s)
    pd.Series(y_train.values).to_csv(f"{output_dir}/y_train.csv", index=False)
    pd.Series(y_val.values).to_csv(f"{output_dir}/y_val.csv", index=False)
    pd.Series(y_test.values).to_csv(f"{output_dir}/y_test.csv", index=False)

    logger.info(f"Split → train={len(X_train_s)}, val={len(X_val_s)}, test={len(X_test_s)}")


if __name__ == "__main__":
    preprocess()
