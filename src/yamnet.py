"""Frozen YAMNet embeddings with a logistic-regression head.

Each trimmed 8 kHz clip is resampled to 16 kHz and passed through the published
YAMNet graph. The graph stays frozen. Frame embeddings are averaged to one
1024-d vector. A logistic head is fit on each training fold, and its ``C`` is
chosen on the inner 20% holdout. The test clips score that choice and do not
pick it.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.dataset import Recording, VadConfig, load_audio, trim_silence
from src.evaluate import _f1_report, make_splits
from src.features import recording_token
from src.models import LABELS, inner_split

HUB_URL = "https://tfhub.dev/google/yamnet/1"
SOURCE_RATE = 8000
YAMNET_RATE = 16000
EMBEDDING_DIM = 1024
INNER_FRACTION = 0.2
C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
REFERENCE_C = 1.0


def resample_for_yamnet(waveform: NDArray[np.floating]) -> NDArray[np.float32]:
    """Upsample an 8 kHz waveform to 16 kHz and clip it to [-1, 1]."""

    signal = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if signal.size == 0:
        signal = np.zeros(1, dtype=np.float64)
    converted = resample_poly(signal, YAMNET_RATE // SOURCE_RATE, 1)
    converted = np.clip(converted, -1.0, 1.0)
    return np.ascontiguousarray(converted, dtype=np.float32)


def mean_embedding(frames: NDArray[np.floating]) -> NDArray[np.float64]:
    """Average YAMNet frame embeddings to one 1024-d vector."""

    matrix = np.asarray(frames, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Expected frame embeddings (*, {EMBEDDING_DIM}), got {matrix.shape}.")
    if matrix.shape[0] == 0:
        return np.zeros(EMBEDDING_DIM, dtype=np.float64)
    return np.mean(matrix, axis=0)


def _config_hash(vad_config: VadConfig) -> str:
    payload = {
        "hub": HUB_URL,
        "pool": "mean",
        "source_rate": SOURCE_RATE,
        "yamnet_rate": YAMNET_RATE,
        "vad": asdict(vad_config),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _load_cached(
    cache_path: Path,
    recordings: list[Recording],
    vad_config: VadConfig,
) -> NDArray[np.float64] | None:
    path = Path(cache_path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["config_hash"]) != _config_hash(vad_config):
            return None
        tokens = [str(token) for token in data["tokens"]]
        expected = [recording_token(recording) for recording in recordings]
        if tokens != expected:
            return None
        embeddings = np.asarray(data["embeddings"], dtype=np.float64)
    if embeddings.shape != (len(recordings), EMBEDDING_DIM):
        return None
    return embeddings


def _save_cache(
    cache_path: Path,
    embeddings: NDArray[np.float64],
    recordings: list[Recording],
    vad_config: VadConfig,
) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        tokens=np.asarray([recording_token(recording) for recording in recordings]),
        config_hash=np.asarray(_config_hash(vad_config)),
    )


def _load_yamnet():
    """Load the published graph after giving TensorFlow the CPU count."""

    threads = os.cpu_count() or 1
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = str(threads)
    import tensorflow as tf
    import tensorflow_hub as hub

    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    except RuntimeError:
        pass
    return hub.load(HUB_URL)


def _embed_clip(model, waveform: NDArray[np.float32]) -> NDArray[np.float64]:
    import tensorflow as tf

    tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)
    _scores, embeddings, _spectrogram = model(tensor)
    return mean_embedding(np.asarray(embeddings.numpy(), dtype=np.float64))


def prepare_embeddings(
    recordings: list[Recording],
    cache_path: Path,
    vad_config: VadConfig | None = None,
) -> NDArray[np.float64]:
    """Load cached mean embeddings, or trim, resample, and store them."""

    activity = vad_config or VadConfig()
    cached = _load_cached(cache_path, recordings, activity)
    if cached is not None:
        print(f"Loaded {len(cached)} YAMNet embeddings from {cache_path}")
        return cached
    model = _load_yamnet()
    embeddings = np.empty((len(recordings), EMBEDDING_DIM), dtype=np.float64)
    for index, recording in enumerate(tqdm(recordings, desc="yamnet")):
        audio = load_audio(recording.path, target_sr=activity.sample_rate)
        trimmed = trim_silence(audio, activity)
        embeddings[index] = _embed_clip(model, resample_for_yamnet(trimmed))
    _save_cache(cache_path, embeddings, recordings, activity)
    print(f"Saved YAMNet embeddings to {cache_path}")
    return embeddings


def _fit_predict(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.str_],
    test_x: NDArray[np.float64],
    penalty: float,
    seed: int,
) -> NDArray[np.str_]:
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train_x)
    scaled_test = scaler.transform(test_x)
    classifier = LogisticRegression(
        C=penalty,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    classifier.fit(scaled_train, train_y)
    return np.asarray(classifier.predict(scaled_test), dtype=str)


def _prefer_reference(penalty: float, inner_accuracy: float) -> tuple[float, float]:
    """Rank by inner accuracy, and keep C=1 when that accuracy ties."""

    reference_bonus = 1.0 if penalty == REFERENCE_C else 0.0
    return (inner_accuracy, reference_bonus)


def _accuracy(predicted: NDArray[np.str_], truth: NDArray[np.str_]) -> float:
    return float(np.mean(predicted == truth))


def _mean_std(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {"mean": float(array.mean()), "std": std, "folds": [float(value) for value in values]}


def smoke_yamnet() -> None:
    """Check the 8 kHz to 16 kHz length and mean pooling. Does not load YAMNet."""

    source = np.zeros(SOURCE_RATE, dtype=np.float64)
    converted = resample_for_yamnet(source)
    if converted.shape != (YAMNET_RATE,) or converted.dtype != np.float32:
        raise AssertionError(
            f"Resampled shape {converted.shape} dtype {converted.dtype} "
            f"is not {(YAMNET_RATE,)} float32."
        )
    if float(np.max(np.abs(converted))) > 1.0:
        raise AssertionError("Resampled waveform left [-1, 1].")
    frames = np.ones((3, EMBEDDING_DIM), dtype=np.float64)
    pooled = mean_embedding(frames)
    if pooled.shape != (EMBEDDING_DIM,) or not np.allclose(pooled, 1.0):
        raise AssertionError(f"Mean embedding shape {pooled.shape} did not average to 1.")


def run_yamnet(
    recordings: list[Recording],
    cache_path: Path,
    results_dir: Path,
    seed: int,
) -> dict[str, object]:
    """Embed every clip once, then choose logistic ``C`` inside each training fold."""

    embeddings = prepare_embeddings(recordings, cache_path)
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    folds = make_splits(labels, groups=None, group_by_cat=False, seed=seed)
    by_c: dict[float, list[dict[str, object]]] = {penalty: [] for penalty in C_GRID}
    selected_rows: list[dict[str, object]] = []
    selected_predicted: list[str] = []
    selected_truth: list[str] = []

    for fold_index, (train_idx, test_idx) in enumerate(folds):
        print(f"\n=== YAMNet fold {fold_index + 1}/{len(folds)} ===")
        train_x = embeddings[train_idx]
        train_y = labels[train_idx]
        test_x = embeddings[test_idx]
        test_y = labels[test_idx]
        inner_train, inner_val = inner_split(train_y, INNER_FRACTION, seed + fold_index)
        scored: list[tuple[float, dict[str, object]]] = []
        for penalty in C_GRID:
            inner_predicted = _fit_predict(
                train_x[inner_train],
                train_y[inner_train],
                train_x[inner_val],
                penalty,
                seed + fold_index,
            )
            test_predicted = _fit_predict(
                train_x,
                train_y,
                test_x,
                penalty,
                seed + fold_index,
            )
            result = {
                "C": penalty,
                "inner_accuracy": _accuracy(inner_predicted, train_y[inner_val]),
                "test_accuracy": _accuracy(test_predicted, test_y),
                "predicted": test_predicted,
                "truth": test_y,
            }
            by_c[penalty].append(result)
            scored.append((penalty, result))
            print(
                f"  C={penalty:g}"
                f"  inner {100.0 * float(result['inner_accuracy']):.2f}%"
                f"  test {100.0 * float(result['test_accuracy']):.2f}%"
            )
        chosen_c, chosen = max(
            scored,
            key=lambda item: _prefer_reference(item[0], float(item[1]["inner_accuracy"])),
        )
        print(f"  chose C: {chosen_c:g}")
        predicted = chosen["predicted"]
        assert isinstance(predicted, np.ndarray)
        selected_rows.append(
            {
                "fold": fold_index,
                "C": chosen_c,
                "inner_accuracy": chosen["inner_accuracy"],
                "test_accuracy": chosen["test_accuracy"],
            }
        )
        selected_predicted.extend(str(label) for label in predicted)
        selected_truth.extend(str(label) for label in test_y)

    rows = []
    for penalty in C_GRID:
        results = by_c[penalty]
        predicted: list[str] = []
        truth: list[str] = []
        for result in results:
            predicted.extend(str(label) for label in result["predicted"])
            truth.extend(str(label) for label in result["truth"])
        report = _f1_report(truth, predicted)
        rows.append(
            {
                "C": penalty,
                "inner_accuracy": _mean_std([float(result["inner_accuracy"]) for result in results]),
                "test_accuracy": _mean_std([float(result["test_accuracy"]) for result in results]),
                "macro_f1": float(report["macro_f1"]),
                "per_class_f1": {
                    label: float(report["per_class"][label]["f1"]) for label in LABELS
                },
            }
        )

    selected_report = _f1_report(selected_truth, selected_predicted)
    majority = np.full(len(selected_truth), "I", dtype=str)
    majority_report = _f1_report(selected_truth, list(majority))
    default_row = next(row for row in rows if row["C"] == REFERENCE_C)
    summary: dict[str, object] = {
        "seed": seed,
        "split": "StratifiedKFold(n_splits=10, shuffle=True, random_state=42)",
        "selection": "inner 20% of each training fold; test clips do not pick the winner",
        "model": "frozen YAMNet mean embedding + logistic regression",
        "hub": HUB_URL,
        "reference_C": REFERENCE_C,
        "C_grid": list(C_GRID),
        "screens": rows,
        "default_C": default_row,
        "selected_folds": selected_rows,
        "selected": {
            "test_accuracy": _mean_std([float(row["test_accuracy"]) for row in selected_rows]),
            "macro_f1": float(selected_report["macro_f1"]),
            "per_class_f1": {
                label: float(selected_report["per_class"][label]["f1"]) for label in LABELS
            },
        },
        "majority": {
            "label": "I",
            "test_accuracy": float(np.mean(np.asarray(selected_truth) == "I")),
            "macro_f1": float(majority_report["macro_f1"]),
        },
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    selected = summary["selected"]
    assert isinstance(selected, dict)
    accuracy = selected["test_accuracy"]
    assert isinstance(accuracy, dict)
    print(f"\nWrote {summary_path}")
    print(
        "Selected YAMNet "
        f"{100.0 * float(accuracy['mean']):.2f}% ± {100.0 * float(accuracy['std']):.2f}  "
        f"macro-F1 {float(selected['macro_f1']):.2f}%"
    )
    return summary
