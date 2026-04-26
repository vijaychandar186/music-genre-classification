# Music Genre Classification

Multi-class music genre classifier using classical ML on audio features extracted with LibROSA.

## Datasets

| Dataset | Genres | Tracks | Format |
|---|---|---|---|
| [FMA Small](https://github.com/mdeff/fma) | 8 | 7,994 | MP3, 30s |
| [GTZAN](https://huggingface.co/datasets/marsyas/gtzan) | 10 | 999 | WAV, 30s |

Raw audio lives in `data/fma_small/` and `data/gtzan/genres/` (tracked via Git LFS).

## Results

### GTZAN (10 genres, 999 tracks)

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| SVM (RBF kernel) | 74.4% | **75.3%** |
| Neural Network (2 hidden layers) | 74.8% | **75.3%** |
| Logistic Regression | 67.8% | 71.3% |
| Linear SVM | 65.5% | 66.7% |
| KNN | 64.9% | 61.3% |

Hardest genres: disco, rock (~40–60% recall). Best: classical, jazz (80–93%).

### FMA Small (8 genres, 7,994 tracks)

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| SVM (RBF kernel) | 52.3% | **58.0%** |
| Neural Network (2 hidden layers) | 47.9% | 53.8% |
| KNN | 44.6% | 48.3% |
| Linear SVM | 46.3% | 47.9% |
| Logistic Regression | 46.9% | 47.8% |

Lower accuracy expected — FMA has 8× more tracks with significant genre overlap (Experimental/Instrumental). Hardest: Pop (34% recall). SVM RBF wins both datasets.

## Notebooks

Self-contained notebooks with features embedded as base64 — no audio files or librosa needed:

| Notebook | Dataset |
|---|---|
| [notebooks/gtzan_genre_classification.ipynb](notebooks/gtzan_genre_classification.ipynb) | GTZAN |
| [notebooks/fma_genre_classification.ipynb](notebooks/fma_genre_classification.ipynb) | FMA Small |

Only requires: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`.

## Pipeline

```
src/extract_features.py  →  data/{gtzan,fma}_features.csv
src/preprocess.py        →  data/{gtzan,fma}_processed/
src/train.py             →  models/{gtzan,fma}/
src/evaluate.py          →  data/{gtzan,fma}_results/
```

## Quickstart

```bash
# Install dependencies
uv sync

# Full pipeline for a dataset (gtzan or fma)
just run gtzan
just run fma

# Or step by step
just extract gtzan
just preprocess gtzan
just train gtzan
just evaluate gtzan
```

## Features (74 per track)

- **MFCCs** — 20 coefficients × mean + std = 40
- **Chroma** — 12 pitch classes × mean + std = 24
- **Spectral** — centroid, bandwidth, rolloff × mean + std = 6
- **Zero-crossing rate** — mean + std = 2
- **RMS energy** — mean + std = 2

## Project Structure

```
music-genre-classification/
├── src/
│   ├── extract_features.py   # LibROSA feature extraction
│   ├── preprocess.py         # Normalization + train/val/test split
│   ├── train.py              # 5-fold CV training
│   └── evaluate.py           # Test set evaluation + confusion matrices
├── data/
│   ├── fma_small/            # FMA audio (Git LFS)
│   ├── fma_metadata/         # FMA track/genre metadata CSVs
│   ├── gtzan/genres/         # GTZAN audio (Git LFS)
│   ├── {gtzan,fma}_features.csv
│   ├── {gtzan,fma}_processed/
│   └── {gtzan,fma}_results/
├── models/{gtzan,fma}/       # Trained model pickles
├── notebooks/                # Self-contained notebooks (base64 data embedded)
├── reference/                # Research papers
├── tests/
├── main.py                   # CLI entry point
└── pyproject.toml
```

## References

- Defferrard et al., [FMA: A Dataset For Music Analysis](https://arxiv.org/abs/1612.01840), 2016
- Tzanetakis & Cook, Musical genre classification of audio signals, 2002
- [LibROSA](https://librosa.org/doc/latest/index.html)
- [scikit-learn](https://scikit-learn.org)
