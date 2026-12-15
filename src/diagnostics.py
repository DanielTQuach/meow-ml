"""Out-of-fold mistakes and inference timing for the five reported models.

The settings are the ones already chosen in the report. This module does not
search them again. Each clip is scored once on the shared stratified 10-fold
split. Prediction time is the call that turns prepared inputs into labels.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.cnn import (
    CnnCell,
    _band_stats,
    _cell_seed,
    _encode,
    _fit_epochs,
    _new_model,
    _predict,
    _scale,
)
from src.dataset import (
    TARGET_SAMPLE_RATE,
    Recording,
    VadConfig,
    load_audio,
    trim_silence,
)
from src.evaluate import make_splits, scale_sequences
from src.features import FeatureConfig, FeatureExtractor, pipeline_hash, save_feature_cache
from src.models import (
    LABELS,
    DAGHMM,
    ClassSpecificHMM,
    ModelConfig,
    UtteranceRbfSVM,
    inner_split,
)
from src.spectrogram import prepare_spectrograms
from src.yamnet import _embed_clip, _load_yamnet, _save_cache, resample_for_yamnet

EXAMPLE_LIMIT = 5


def _elapsed(action):
    started = time.perf_counter()
    value = action()
    return value, time.perf_counter() - started


def _timing(seconds: float, n_clips: int) -> dict[str, float]:
    return {
        "seconds": seconds,
        "ms_per_clip": 1000.0 * seconds / n_clips,
        "n_clips": n_clips,
    }


def _load_fold_rows(path: Path, key: str) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload[key]
    if not isinstance(rows, list) or len(rows) != 10:
        raise ValueError(f"{path} does not contain 10 {key} rows.")
    ordered = sorted(rows, key=lambda row: int(row["fold"]))
    return ordered


def _cnn_cell(row: dict[str, object]) -> CnnCell:
    return CnnCell(
        blocks=int(row["blocks"]),
        kernel=int(row["kernel"]),
        n_mels=int(row["n_mels"]),
        optimizer=str(row["optimizer"]),
        lr=float(row["lr"]),
        dropout=float(row["dropout"]),
        mask=bool(row["mask"]),
    )


def _fit_cnn(
    train_specs: NDArray[np.floating],
    train_labels: NDArray[np.str_],
    cell: CnnCell,
    seed: int,
) -> tuple[torch.nn.Module, NDArray[np.float64], NDArray[np.float64]]:
    """Train one saved CNN cell and return the refit plus its band stats."""

    inner_train, inner_val = inner_split(train_labels, 0.2, seed)
    inner_x = train_specs[inner_train]
    mean, std = _band_stats(inner_x)
    selector = _new_model(cell, seed)
    best_epoch, _inner_accuracy = _fit_epochs(
        selector,
        _scale(inner_x, mean, std),
        _encode(train_labels[inner_train]),
        _scale(train_specs[inner_val], mean, std),
        _encode(train_labels[inner_val]),
        cell,
        seed,
        epoch_limit=None,
    )
    full_mean, full_std = _band_stats(train_specs)
    refit = _new_model(cell, seed)
    _fit_epochs(
        refit,
        _scale(train_specs, full_mean, full_std),
        _encode(train_labels),
        None,
        None,
        cell,
        seed,
        epoch_limit=max(1, best_epoch),
    )
    return refit, full_mean, full_std


def _fit_logistic(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.str_],
    penalty: float,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_x)
    classifier = LogisticRegression(
        C=penalty,
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    classifier.fit(scaled, train_y)
    return scaler, classifier


def _clip_row(
    recording: Recording,
    true_label: str,
    predicted_label: str,
    trimmed_seconds: float,
) -> dict[str, object]:
    return {
        "filename": recording.filename,
        "cat_id": recording.cat_id,
        "breed": recording.breed,
        "true": true_label,
        "predicted": predicted_label,
        "trimmed_seconds": trimmed_seconds,
    }


def _summarize_errors(
    recordings: list[Recording],
    indices: list[int],
    truth: list[str],
    predicted: list[str],
    durations: list[float],
) -> dict[str, object]:
    label_index = {label: index for index, label in enumerate(LABELS)}
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    correct_seconds: list[float] = []
    incorrect_seconds: list[float] = []
    error_breeds = {"MC": 0, "EU": 0}
    buckets: dict[tuple[str, str], list[dict[str, object]]] = {}
    for index, true_label, predicted_label in zip(indices, truth, predicted):
        recording = recordings[index]
        seconds = durations[index]
        matrix[label_index[true_label], label_index[predicted_label]] += 1
        row = _clip_row(recording, true_label, predicted_label, seconds)
        if true_label == predicted_label:
            correct_seconds.append(seconds)
        else:
            incorrect_seconds.append(seconds)
            error_breeds[recording.breed] = error_breeds.get(recording.breed, 0) + 1
            buckets.setdefault((true_label, predicted_label), []).append(row)
    examples: list[dict[str, object]] = []
    for key in sorted(buckets):
        chosen = sorted(buckets[key], key=lambda item: str(item["filename"]))[:EXAMPLE_LIMIT]
        examples.extend(chosen)

    def _mean(values: list[float]) -> float | None:
        if not values:
            return None
        return float(np.mean(values))

    return {
        "labels": list(LABELS),
        "confusion": matrix.tolist(),
        "n_errors": len(incorrect_seconds),
        "n_correct": len(correct_seconds),
        "mean_trimmed_seconds": {
            "correct": _mean(correct_seconds),
            "incorrect": _mean(incorrect_seconds),
        },
        "error_breeds": error_breeds,
        "examples": examples,
    }


def _trimmed_waveforms(
    recordings: list[Recording],
    vad_config: VadConfig,
) -> tuple[list[NDArray[np.float64]], list[float]]:
    waveforms: list[NDArray[np.float64]] = []
    durations: list[float] = []
    for recording in tqdm(recordings, desc="trim"):
        audio = load_audio(recording.path, target_sr=vad_config.sample_rate)
        trimmed = trim_silence(audio, vad_config)
        waveforms.append(trimmed)
        durations.append(float(trimmed.size) / vad_config.sample_rate)
    return waveforms, durations


def _extract_features(
    waveforms: list[NDArray[np.float64]],
    recordings: list[Recording],
    cache_path: Path,
    feature_config: FeatureConfig,
    vad_config: VadConfig,
) -> tuple[list[NDArray[np.float64]], float]:
    extractor = FeatureExtractor(feature_config)
    sequences: list[NDArray[np.float64]] = []
    started = time.perf_counter()
    for waveform in waveforms:
        sequences.append(extractor.transform(waveform))
    seconds = time.perf_counter() - started
    save_feature_cache(
        cache_path,
        sequences,
        recordings,
        pipeline_hash(feature_config, vad_config),
    )
    return sequences, seconds


def _embed_yamnet(
    waveforms: list[NDArray[np.float64]],
    recordings: list[Recording],
    cache_path: Path,
    vad_config: VadConfig,
) -> tuple[NDArray[np.float64], float]:
    prepared = [resample_for_yamnet(waveform) for waveform in waveforms]
    model = _load_yamnet()
    embeddings = np.empty((len(prepared), 1024), dtype=np.float64)
    started = time.perf_counter()
    for index, waveform in enumerate(tqdm(prepared, desc="yamnet-time")):
        embeddings[index] = _embed_clip(model, waveform)
    seconds = time.perf_counter() - started
    _save_cache(cache_path, embeddings, recordings, vad_config)
    return embeddings, seconds


def run_diagnostics(
    recordings: list[Recording],
    cache_path: Path,
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Refit the reported models, save their mistakes, and time prediction."""

    vad_config = VadConfig()
    feature_config = FeatureConfig()
    results_root = results_dir.parent
    cnn_rows = _load_fold_rows(results_root / "cnn" / "summary.json", "selected_folds")
    yamnet_rows = _load_fold_rows(results_root / "yamnet" / "summary.json", "selected_folds")

    waveforms, durations = _trimmed_waveforms(recordings, vad_config)
    sequences, feature_seconds = _extract_features(
        waveforms,
        recordings,
        cache_path,
        feature_config,
        vad_config,
    )
    print(
        f"Feature front end: {feature_seconds:.2f}s "
        f"({1000.0 * feature_seconds / len(recordings):.2f} ms/clip)"
    )

    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=seed)
    hmm_config = ModelConfig(
        state_grid=(6,),
        mix_grid=(8,),
        n_iter=25,
        n_jobs=n_jobs,
        seed=seed,
        settings="paper",
    )
    svm_config = ModelConfig(
        seed=seed,
        svm_C=(10.0,),
        svm_gamma=(0.1,),
        settings="paper",
    )
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    band_counts = sorted({int(row["n_mels"]) for row in cnn_rows})
    spectrograms = {
        n_mels: prepare_spectrograms(
            recordings,
            cache_path.with_name("spectrogram_cache.npz"),
            n_mels,
            vad_config,
        )
        for n_mels in band_counts
    }
    names = ("dag_hmm", "class_specific_hmm", "rbf_svm", "cnn", "yamnet")
    store: dict[str, dict[str, list]] = {
        name: {"indices": [], "truth": [], "predicted": []} for name in names
    }
    predict_seconds = {name: 0.0 for name in names}

    for fold_index, (train_idx, test_idx) in enumerate(splits):
        print(f"\n=== Diagnostics fold {fold_index + 1}/{len(splits)} ===")
        train_sequences = [sequences[int(index)] for index in train_idx]
        test_sequences = [sequences[int(index)] for index in test_idx]
        train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        test_ids = [int(index) for index in test_idx]

        dag = DAGHMM(hmm_config).fit(train_scaled, train_labels, fold_index=fold_index)
        dag_predicted, dag_time = _elapsed(lambda: dag.predict(test_scaled))
        class_hmm = ClassSpecificHMM(hmm_config).fit(
            train_scaled, train_labels, fold_index=fold_index
        )
        hmm_predicted, hmm_time = _elapsed(lambda: class_hmm.predict(test_scaled))
        svm = UtteranceRbfSVM(svm_config).fit(train_scaled, train_labels, fold_index=fold_index)
        svm_predicted, svm_time = _elapsed(lambda: svm.predict(test_scaled))

        cell = _cnn_cell(cnn_rows[fold_index])
        band_stack = spectrograms[cell.n_mels]
        cnn_seed = _cell_seed(seed, fold_index, cell)
        network, band_mean, band_std = _fit_cnn(
            band_stack[train_idx],
            train_labels,
            cell,
            cnn_seed,
        )
        cnn_input = _scale(band_stack[test_idx], band_mean, band_std)
        cnn_predicted, cnn_time = _elapsed(lambda: _predict(network, cnn_input))

        for name, predicted, seconds in (
            ("dag_hmm", dag_predicted, dag_time),
            ("class_specific_hmm", hmm_predicted, hmm_time),
            ("rbf_svm", svm_predicted, svm_time),
            ("cnn", cnn_predicted, cnn_time),
        ):
            predict_seconds[name] += seconds
            store[name]["indices"].extend(test_ids)
            store[name]["truth"].extend(str(label) for label in test_labels)
            store[name]["predicted"].extend(str(label) for label in predicted)
        print(
            "  predict "
            f"DAG {dag_time:.3f}s  HMM {hmm_time:.3f}s  "
            f"SVM {svm_time:.3f}s  CNN {cnn_time:.3f}s"
        )

    print("Timing the frozen YAMNet pass over the trimmed clips.")
    embeddings, backbone_seconds = _embed_yamnet(
        waveforms,
        recordings,
        cache_path.with_name("yamnet_cache.npz"),
        vad_config,
    )
    for fold_index, (train_idx, test_idx) in enumerate(splits):
        penalty = float(yamnet_rows[fold_index]["C"])
        scaler, classifier = _fit_logistic(
            embeddings[train_idx],
            labels[train_idx],
            penalty,
            seed + fold_index,
        )
        test_ids = [int(index) for index in test_idx]
        predicted, seconds = _elapsed(
            lambda: np.asarray(
                classifier.predict(scaler.transform(embeddings[test_idx])),
                dtype=str,
            )
        )
        predict_seconds["yamnet"] += seconds
        store["yamnet"]["indices"].extend(test_ids)
        store["yamnet"]["truth"].extend(str(label) for label in labels[test_idx])
        store["yamnet"]["predicted"].extend(str(label) for label in predicted)

    n_clips = len(recordings)
    errors = {
        "seed": seed,
        "split": "StratifiedKFold(n_splits=10, shuffle=True, random_state=42)",
        "sample_rate": TARGET_SAMPLE_RATE,
        "settings": {
            "dag_hmm": "6 states, 8 mixtures, 25 EM iterations",
            "class_specific_hmm": "6 states, 8 mixtures, 25 EM iterations",
            "rbf_svm": {"C": 10.0, "gamma": 0.1},
            "cnn": "per-fold cell in results/cnn/summary.json selected_folds",
            "yamnet": "per-fold C in results/yamnet/summary.json selected_folds",
        },
        "models": {
            name: _summarize_errors(
                recordings,
                store[name]["indices"],
                store[name]["truth"],
                store[name]["predicted"],
                durations,
            )
            for name in names
        },
    }
    inference = {
        "n_recordings": n_clips,
        "note": (
            "Model times are prediction only, summed over the ten test folds. "
            "The feature front end is the shared MFCC and modulation extraction. "
            "The YAMNet backbone is one frozen-network pass over the trimmed clips."
        ),
        "models": {name: _timing(predict_seconds[name], n_clips) for name in names},
        "yamnet_backbone": _timing(backbone_seconds, n_clips),
        "feature_front_end": _timing(feature_seconds, n_clips),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_path = results_dir / "errors.json"
    inference_path = results_dir / "inference.json"
    errors_path.write_text(json.dumps(errors, indent=2), encoding="utf-8")
    inference_path.write_text(json.dumps(inference, indent=2), encoding="utf-8")
    print(f"\nWrote {errors_path}")
    print(f"Wrote {inference_path}")
    for name in names:
        block = inference["models"][name]
        print(f"{name}: {block['ms_per_clip']:.2f} ms/clip")
    print(f"yamnet_backbone: {inference['yamnet_backbone']['ms_per_clip']:.2f} ms/clip")
    print(f"feature_front_end: {inference['feature_front_end']['ms_per_clip']:.2f} ms/clip")
    return {"errors": errors, "inference": inference}
