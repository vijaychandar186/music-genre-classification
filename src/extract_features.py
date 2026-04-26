import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from loguru import logger


def extract_features(audio_path: str, sr: int = 22050) -> dict[str, float]:
    y, _ = librosa.load(audio_path, sr=sr, duration=30)
    features: dict[str, float] = {}

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i, coeff in enumerate(mfccs):
        features[f"mfcc_{i}_mean"] = float(np.mean(coeff))
        features[f"mfcc_{i}_std"] = float(np.std(coeff))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features["spectral_centroid_mean"] = float(np.mean(centroid))
    features["spectral_centroid_std"] = float(np.std(centroid))

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
    features["spectral_bandwidth_std"] = float(np.std(bandwidth))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features["spectral_rolloff_mean"] = float(np.mean(rolloff))
    features["spectral_rolloff_std"] = float(np.std(rolloff))

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    for i, c in enumerate(chroma):
        features[f"chroma_{i}_mean"] = float(np.mean(c))
        features[f"chroma_{i}_std"] = float(np.std(c))

    zcr = librosa.feature.zero_crossing_rate(y)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    return features


def _load_fma_genre_map(metadata_dir: str) -> dict[int, str]:
    tracks = pd.read_csv(
        f"{metadata_dir}/tracks.csv", index_col=0, header=[0, 1]
    )
    small = tracks[tracks["set"]["subset"] == "small"]
    return dict(small["track"]["genre_top"].dropna().astype(str).items())  # type: ignore[no-any-return]


def extract_fma(
    data_dir: str = "data/fma_small",
    metadata_dir: str = "data/fma_metadata",
    output_path: str = "data/fma_features.csv",
) -> None:
    genre_map = _load_fma_genre_map(metadata_dir)
    rows: list[dict[str, float | str]] = []

    for audio_file in sorted(Path(data_dir).rglob("*.mp3")):
        track_id = int(audio_file.stem)
        if track_id not in genre_map:
            continue
        genre = genre_map[track_id]
        logger.info(f"Processing {audio_file.name} ({genre})")
        try:
            row: dict[str, float | str] = dict(extract_features(str(audio_file)))
            row["genre"] = genre
            row["file"] = audio_file.name
            rows.append(row)
        except Exception as e:
            logger.warning(f"Skipped {audio_file.name}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} FMA tracks → {output_path}")


def extract_gtzan(
    data_dir: str = "data/gtzan/genres",
    output_path: str = "data/gtzan_features.csv",
) -> None:
    rows: list[dict[str, float | str]] = []

    for audio_file in sorted(Path(data_dir).rglob("*.wav")):
        genre = audio_file.parent.name
        logger.info(f"Processing {audio_file.name} ({genre})")
        try:
            row: dict[str, float | str] = dict(extract_features(str(audio_file)))
            row["genre"] = genre
            row["file"] = audio_file.name
            rows.append(row)
        except Exception as e:
            logger.warning(f"Skipped {audio_file.name}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} GTZAN tracks → {output_path}")


if __name__ == "__main__":
    extract_gtzan()
    extract_fma()