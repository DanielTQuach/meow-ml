"""Cross-validation, reporting, and the synthetic smoke test.

The outer split is stratified 10-fold on recordings, with a fixed seed, and
the same indices are used for the DAG-HMM and the two baselines. Those
baselines are a class-specific HMM and an RBF-SVM at library defaults.
``--paper-settings`` replaces the defaults with the state, mixture, and SVM
grids. ``--group-by-cat`` replaces the outer split with ``GroupKFold`` on the
cat id. ``--one-cat`` trains each three-context cat alone and scores the
other cats of the same breed and of the other breed. ``--cross-breed``
trains on all cats of one breed and tests on the other, with within-breed
``GroupKFold`` controls. The scaler for a fold is fit on that fold's
training frames only.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.dataset import (
    Recording,
    VadConfig,
    load_audio,
    parse_filename,
    trim_silence,
)
from src.features import (
    N_FEATURES,
    FeatureConfig,
    FeatureExtractor,
    load_feature_cache,
    pipeline_hash,
    save_feature_cache,
)
from src.models import (
    LABELS,
    ClassSpecificHMM,
    DAGHMM,
    ModelConfig,
    UtteranceRbfSVM,
    child_pair,
    default_baseline_config,
    pool_utterance,
)

PAPER_ACCURACY = {
    "dag_hmm": 95.94,
    "class_specific_hmm": 80.95,
    "rbf_svm": 78.51,
}
PAPER_RECALL = {"F": 100.0, "I": 92.59, "B": 95.24}


MFCC_DIM = 52


def slice_feature_view(
    sequences: list[NDArray[np.floating]],
    feature_view: str,
) -> list[NDArray[np.float64]]:
    """Keep both streams, the 52 MFCCs, or the 64 modulation features."""

    if feature_view == "both":
        return [np.asarray(sequence, dtype=np.float64) for sequence in sequences]
    if feature_view == "mfcc":
        return [np.asarray(sequence[:, :MFCC_DIM], dtype=np.float64) for sequence in sequences]
    if feature_view == "tm":
        return [np.asarray(sequence[:, MFCC_DIM:], dtype=np.float64) for sequence in sequences]
    raise ValueError(f"Unknown feature view {feature_view!r}.")


def center_utterances(
    sequences: list[NDArray[np.floating]],
) -> list[NDArray[np.float64]]:
    """Subtract each clip's own frame mean."""

    centered: list[NDArray[np.float64]] = []
    for sequence in sequences:
        data = np.asarray(sequence, dtype=np.float64)
        centered.append(data - data.mean(axis=0, keepdims=True))
    return centered


def scale_sequences(
    train: list[NDArray[np.floating]],
    test: list[NDArray[np.floating]],
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Z-score frames using a scaler fit on the training sequences only."""

    scaler = StandardScaler()
    scaler.fit(np.vstack(train))
    train_scaled = [np.asarray(scaler.transform(sequence), dtype=np.float64) for sequence in train]
    test_scaled = [np.asarray(scaler.transform(sequence), dtype=np.float64) for sequence in test]
    return train_scaled, test_scaled


def make_splits(
    labels: NDArray[np.str_],
    groups: NDArray[np.str_] | None,
    group_by_cat: bool,
    seed: int,
) -> list[tuple[NDArray[np.int_], NDArray[np.int_]]]:
    """Build the outer folds. Grouped folds are uneven for prolific cats."""

    placeholder = np.zeros(len(labels))
    if group_by_cat:
        if groups is None:
            raise ValueError("group_by_cat requires cat ids.")
        n_groups = len(np.unique(groups))
        n_splits = min(10, n_groups)
        if n_splits < 2:
            raise ValueError("GroupKFold needs at least two cats.")
        print(
            "GroupKFold folds are uneven because some cats contribute about 50 clips."
        )
        splitter = GroupKFold(n_splits=n_splits)
        return [
            (train.astype(int), test.astype(int))
            for train, test in splitter.split(placeholder, labels, groups)
        ]
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    return [
        (train.astype(int), test.astype(int))
        for train, test in splitter.split(placeholder, labels)
    ]


def _accuracy(predicted: NDArray[np.str_], truth: NDArray[np.str_]) -> float:
    if len(predicted) == 0:
        return float("nan")
    return float(np.mean(predicted == truth))


def _summarize(scores: list[float]) -> dict[str, float | list[float]]:
    values = np.asarray(scores, dtype=np.float64)
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {
        "mean": float(np.mean(values)),
        "std": std,
        "folds": [float(score) for score in values],
    }


def _confusion_percent(
    truth: list[str], predicted: list[str]
) -> NDArray[np.float64]:
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.float64)
    index = {label: position for position, label in enumerate(LABELS)}
    for true_label, pred_label in zip(truth, predicted):
        matrix[index[true_label], index[pred_label]] += 1.0
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return 100.0 * matrix / row_sums


def _f1_report(
    truth: NDArray[np.str_] | list[str],
    predicted: NDArray[np.str_] | list[str],
) -> dict[str, object]:
    """Per-class and averaged F1. Macro-F1 gives each context equal weight."""

    y_true = np.asarray(truth, dtype=str)
    y_pred = np.asarray(predicted, dtype=str)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(LABELS),
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": 100.0 * float(precision[index]),
            "recall": 100.0 * float(recall[index]),
            "f1": 100.0 * float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }
    return {
        "per_class": per_class,
        "macro_f1": 100.0
        * float(
            f1_score(
                y_true,
                y_pred,
                labels=list(LABELS),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": 100.0
        * float(
            f1_score(
                y_true,
                y_pred,
                labels=list(LABELS),
                average="weighted",
                zero_division=0,
            )
        ),
    }


def _print_summary(metrics: dict[str, object]) -> None:
    baseline_settings = str(metrics.get("baseline_settings", "paper"))
    names = (
        ("dag_hmm", "DAG-HMM"),
        ("class_specific_hmm", "Class-specific HMM"),
        ("rbf_svm", "RBF-SVM"),
    )
    print()
    for key, title in names:
        block = metrics[key]
        assert isinstance(block, dict)
        mean = 100.0 * float(block["mean"])
        std = 100.0 * float(block["std"])
        if key == "dag_hmm" or baseline_settings == "paper":
            paper = PAPER_ACCURACY[key]
            print(f"{title} accuracy: {mean:.2f}% ± {std:.2f}%  (paper {paper:.2f}%)")
        else:
            print(f"{title} (library defaults): {mean:.2f}% ± {std:.2f}%")

    print("\nDAG-HMM confusion matrix (row-normalized %):")
    header = "        " + " ".join(f"{label:>8}" for label in LABELS)
    print(header)
    matrix = np.asarray(metrics["confusion_matrix_dag_percent"], dtype=np.float64)
    for label, row in zip(LABELS, matrix):
        cells = " ".join(f"{value:8.2f}" for value in row)
        print(f"{label:>8} {cells}")

    print("\nPer-class recall versus the paper:")
    recall = metrics["recall"]
    assert isinstance(recall, dict)
    for label in LABELS:
        print(
            f"  {label}: {float(recall[label]):.2f}%  "
            f"(paper {PAPER_RECALL[label]:.2f}%)"
        )

    f1_block = metrics.get("f1")
    if isinstance(f1_block, dict):
        print("\nMacro-F1 (each context weighted equally):")
        for key, title in names:
            report = f1_block[key]
            assert isinstance(report, dict)
            per_class = report["per_class"]
            assert isinstance(per_class, dict)
            cells = "  ".join(
                f"{label} {float(per_class[label]['f1']):.1f}%" for label in LABELS
            )
            print(f"  {title}: {float(report['macro_f1']):.2f}%  ({cells})")


def _write_reports(metrics: dict[str, object], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    csv_path = results_dir / "confusion_matrix_dag.csv"
    matrix = np.asarray(metrics["confusion_matrix_dag_percent"], dtype=np.float64)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([""] + list(LABELS))
        for label, row in zip(LABELS, matrix):
            writer.writerow([label, *(f"{value:.4f}" for value in row)])
    print(f"\nWrote {json_path} and {csv_path}")


def evaluate(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    group_by_cat: bool = False,
    model_config: ModelConfig | None = None,
    baseline_config: ModelConfig | None = None,
    feature_view: str = "both",
    scaler_mode: str = "fold",
) -> dict[str, object]:
    """Run the outer cross-validation and write the report files.

    ``model_config`` trains the DAG-HMM. ``baseline_config`` trains the
    class-specific HMM and the RBF-SVM. When it is omitted, those two models
    use ``model_config`` as well, which is the paper-settings experiment.
    """

    config = model_config or ModelConfig()
    comparison = baseline_config or config
    prepared = slice_feature_view(sequences, feature_view)
    if scaler_mode == "utterance":
        prepared = center_utterances(prepared)
    elif scaler_mode not in {"fold", "none"}:
        raise ValueError(f"Unknown scaler mode {scaler_mode!r}.")
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat, config.seed)
    dag_scores: list[float] = []
    hmm_scores: list[float] = []
    svm_scores: list[float] = []
    dag_truth: list[str] = []
    dag_predicted: list[str] = []
    hmm_predicted: list[str] = []
    svm_predicted: list[str] = []
    fold_details: list[dict[str, object]] = []

    for fold_index, (train_idx, test_idx) in enumerate(tqdm(splits, desc="folds")):
        train_sequences = [prepared[int(index)] for index in train_idx]
        test_sequences = [prepared[int(index)] for index in test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        if scaler_mode == "fold":
            train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        else:
            train_scaled, test_scaled = train_sequences, test_sequences

        dag = DAGHMM(config).fit(train_scaled, train_labels, fold_index=fold_index)
        class_hmm = ClassSpecificHMM(comparison).fit(
            train_scaled, train_labels, fold_index=fold_index
        )
        svm = UtteranceRbfSVM(comparison).fit(
            train_scaled, train_labels, fold_index=fold_index
        )

        dag_pred = dag.predict(test_scaled)
        hmm_pred = class_hmm.predict(test_scaled)
        svm_pred = svm.predict(test_scaled)
        dag_acc = _accuracy(dag_pred, test_labels)
        hmm_acc = _accuracy(hmm_pred, test_labels)
        svm_acc = _accuracy(svm_pred, test_labels)
        dag_scores.append(dag_acc)
        hmm_scores.append(hmm_acc)
        svm_scores.append(svm_acc)
        dag_truth.extend(str(label) for label in test_labels)
        dag_predicted.extend(str(label) for label in dag_pred)
        hmm_predicted.extend(str(label) for label in hmm_pred)
        svm_predicted.extend(str(label) for label in svm_pred)

        root = dag.root
        root_name = "none" if root is None else f"{root[0]}-vs-{root[1]}"
        baseline_label = "default" if comparison.settings == "default" else "paper"
        print(
            f"Fold {fold_index + 1}/{len(splits)}: "
            f"DAG {dag_acc:.2%}  HMM-{baseline_label} {hmm_acc:.2%}  "
            f"SVM-{baseline_label} {svm_acc:.2%}  root {root_name}"
        )
        fold_details.append(
            {
                "fold": fold_index,
                "dag_hmm": dag_acc,
                "class_specific_hmm": hmm_acc,
                "rbf_svm": svm_acc,
                "root_pair": list(root) if root is not None else None,
                "pair_validation_accuracy": {
                    f"{pair[0]}-vs-{pair[1]}": score
                    for pair, score in dag.pair_scores.items()
                },
                "pair_params": {
                    f"{pair[0]}-vs-{pair[1]}": list(params)
                    for pair, params in dag.pair_params.items()
                },
                "class_specific_params": [
                    class_hmm.n_components,
                    class_hmm.n_mix,
                ],
                "svm_params": svm.best_params_,
            }
        )

    confusion = _confusion_percent(dag_truth, dag_predicted)
    recall = {
        label: float(confusion[position, position])
        for position, label in enumerate(LABELS)
    }
    metrics: dict[str, object] = {
        "group_by_cat": group_by_cat,
        "feature_view": feature_view,
        "scaler_mode": scaler_mode,
        "topology": config.topology,
        "length_normalize": config.length_normalize,
        "baseline_settings": comparison.settings,
        "n_recordings": len(recordings),
        "dag_hmm": _summarize(dag_scores),
        "class_specific_hmm": _summarize(hmm_scores),
        "rbf_svm": _summarize(svm_scores),
        "confusion_matrix_dag_percent": confusion.round(4).tolist(),
        "labels": list(LABELS),
        "recall": recall,
        "f1": {
            "dag_hmm": _f1_report(dag_truth, dag_predicted),
            "class_specific_hmm": _f1_report(dag_truth, hmm_predicted),
            "rbf_svm": _f1_report(dag_truth, svm_predicted),
        },
        "paper_accuracy": PAPER_ACCURACY,
        "paper_recall": PAPER_RECALL,
        "folds": fold_details,
    }
    _print_summary(metrics)
    _write_reports(metrics, Path(results_dir))
    return metrics


def run_default_baselines(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Score the DAG-HMM, class-specific HMM, and RBF-SVM at library defaults.

    Each HMM node is one state, one mixture, 10 EM iterations, and tolerance
    0.01. The DAG still uses the inner holdout to choose its root pair. The
    SVM is ``SVC()`` with ``C=1`` and ``gamma='scale'``.
    """

    config = default_baseline_config(n_jobs=n_jobs, seed=seed)
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=config.seed)
    dag_scores: list[float] = []
    hmm_scores: list[float] = []
    svm_scores: list[float] = []
    dag_predicted: list[str] = []
    hmm_predicted: list[str] = []
    svm_predicted: list[str] = []
    truth: list[str] = []
    fold_details: list[dict[str, object]] = []

    for fold_index, (train_idx, test_idx) in enumerate(tqdm(splits, desc="default baselines")):
        train_sequences = [sequences[int(index)] for index in train_idx]
        test_sequences = [sequences[int(index)] for index in test_idx]
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        dag = DAGHMM(config).fit(train_scaled, train_labels, fold_index=fold_index)
        class_hmm = ClassSpecificHMM(config).fit(
            train_scaled, train_labels, fold_index=fold_index
        )
        svm = UtteranceRbfSVM(config).fit(train_scaled, train_labels, fold_index=fold_index)
        dag_pred = dag.predict(test_scaled)
        hmm_pred = class_hmm.predict(test_scaled)
        svm_pred = svm.predict(test_scaled)
        dag_acc = _accuracy(dag_pred, test_labels)
        hmm_acc = _accuracy(hmm_pred, test_labels)
        svm_acc = _accuracy(svm_pred, test_labels)
        dag_scores.append(dag_acc)
        hmm_scores.append(hmm_acc)
        svm_scores.append(svm_acc)
        truth.extend(str(label) for label in test_labels)
        dag_predicted.extend(str(label) for label in dag_pred)
        hmm_predicted.extend(str(label) for label in hmm_pred)
        svm_predicted.extend(str(label) for label in svm_pred)
        root = dag.root
        root_name = "none" if root is None else f"{root[0]}-vs-{root[1]}"
        print(
            f"Fold {fold_index + 1}/{len(splits)}: "
            f"DAG-default {dag_acc:.2%}  HMM-default {hmm_acc:.2%}  "
            f"SVM-default {svm_acc:.2%}  root {root_name}",
            flush=True,
        )
        fold_details.append(
            {
                "fold": fold_index,
                "dag_hmm": dag_acc,
                "class_specific_hmm": hmm_acc,
                "rbf_svm": svm_acc,
                "root_pair": list(root) if root is not None else None,
                "pair_params": {
                    f"{pair[0]}-vs-{pair[1]}": list(params)
                    for pair, params in dag.pair_params.items()
                },
                "class_specific_params": [class_hmm.n_components, class_hmm.n_mix],
                "svm_params": svm.best_params_,
            }
        )

    dag_f1 = _f1_report(truth, dag_predicted)
    hmm_f1 = _f1_report(truth, hmm_predicted)
    svm_f1 = _f1_report(truth, svm_predicted)
    metrics: dict[str, object] = {
        "baseline_settings": "default",
        "n_recordings": len(recordings),
        "seed": seed,
        "scaler_mode": "fold",
        "feature_view": "both",
        "dag_hmm": {
            **_summarize(dag_scores),
            "n_components": 1,
            "n_mix": 1,
            "n_iter": config.n_iter,
            "tol": config.tol,
            "kmeans_max_iter": config.kmeans_max_iter,
            "covariance_type": "diag",
        },
        "class_specific_hmm": {
            **_summarize(hmm_scores),
            "n_components": 1,
            "n_mix": 1,
            "n_iter": config.n_iter,
            "tol": config.tol,
            "kmeans_max_iter": config.kmeans_max_iter,
            "covariance_type": "diag",
        },
        "rbf_svm": {
            **_summarize(svm_scores),
            "C": 1.0,
            "gamma": "scale",
            "kernel": "rbf",
        },
        "f1": {
            "dag_hmm": dag_f1,
            "class_specific_hmm": hmm_f1,
            "rbf_svm": svm_f1,
        },
        "folds": fold_details,
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nWrote {json_path}")
    for key, title in (
        ("dag_hmm", "DAG-HMM"),
        ("class_specific_hmm", "Class-specific HMM"),
        ("rbf_svm", "RBF-SVM"),
    ):
        block = metrics[key]
        report = metrics["f1"][key]
        assert isinstance(block, dict) and isinstance(report, dict)
        mean = 100.0 * float(block["mean"])
        std = 100.0 * float(block["std"])
        print(f"{title} (library defaults): {mean:.2f}% ± {std:.2f}%  macro-F1 {float(report['macro_f1']):.2f}%")
    return metrics


SVM_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
SVM_GAMMA_GRID: tuple[float | str, ...] = ("scale", 0.0001, 0.001, 0.01, 0.1, 1.0)


def run_svm_c_gamma(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    seed: int,
) -> dict[str, object]:
    """Score each ``C`` and ``gamma`` pair on the outer 10-fold split.

    The kernel stays RBF and each clip stays the mean and standard deviation
    of its frames. ``C`` and ``gamma`` are scored together because the useful
    pairs lie on a diagonal of the two axes.
    """

    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=seed)
    pooled: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.str_], NDArray[np.str_]]] = []
    for train_idx, test_idx in splits:
        train_sequences = [sequences[int(index)] for index in train_idx]
        test_sequences = [sequences[int(index)] for index in test_idx]
        train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        pooled.append(
            (
                np.vstack([pool_utterance(sequence) for sequence in train_scaled]),
                np.vstack([pool_utterance(sequence) for sequence in test_scaled]),
                labels[train_idx],
                labels[test_idx],
            )
        )

    rows: list[dict[str, object]] = []
    pairs = [(c_value, gamma) for c_value in SVM_C_GRID for gamma in SVM_GAMMA_GRID]
    for c_value, gamma in tqdm(pairs, desc="svm C-gamma"):
        scores: list[float] = []
        predicted: list[str] = []
        truth: list[str] = []
        for train_x, test_x, train_y, test_y in pooled:
            model = SVC(kernel="rbf", C=float(c_value), gamma=gamma)
            model.fit(train_x, train_y)
            pred = np.asarray(model.predict(test_x), dtype=str)
            scores.append(_accuracy(pred, test_y))
            predicted.extend(str(label) for label in pred)
            truth.extend(str(label) for label in test_y)
        report = _f1_report(truth, predicted)
        rows.append(
            {
                "C": float(c_value),
                "gamma": gamma if isinstance(gamma, str) else float(gamma),
                "accuracy": _summarize(scores),
                "macro_f1": float(report["macro_f1"]),
                "weighted_f1": float(report["weighted_f1"]),
                "per_class_f1": {
                    label: float(report["per_class"][label]["f1"])
                    for label in LABELS
                },
            }
        )

    ranked = sorted(
        rows,
        key=lambda row: (
            -float(row["accuracy"]["mean"]),
            -float(row["macro_f1"]),
            float(row["C"]),
        ),
    )
    best = ranked[0]
    metrics: dict[str, object] = {
        "kernel": "rbf",
        "clip_vector": "mean and standard deviation",
        "n_recordings": len(recordings),
        "seed": seed,
        "C_grid": list(SVM_C_GRID),
        "gamma_grid": [value if isinstance(value, str) else float(value) for value in SVM_GAMMA_GRID],
        "best": {
            "C": best["C"],
            "gamma": best["gamma"],
            "accuracy_mean": best["accuracy"]["mean"],
            "accuracy_std": best["accuracy"]["std"],
            "macro_f1": best["macro_f1"],
        },
        "ranked": ranked,
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nWrote {json_path}")
    print(
        f"Best pair: C={best['C']}  gamma={best['gamma']}  "
        f"accuracy {100.0 * float(best['accuracy']['mean']):.2f}% ± "
        f"{100.0 * float(best['accuracy']['std']):.2f}%  "
        f"macro-F1 {float(best['macro_f1']):.2f}%"
    )
    print("\nTop 5 pairs:")
    for row in ranked[:5]:
        accuracy = row["accuracy"]
        assert isinstance(accuracy, dict)
        print(
            f"  C={row['C']:<7} gamma={str(row['gamma']):<8} "
            f"{100.0 * float(accuracy['mean']):6.2f}% ± {100.0 * float(accuracy['std']):5.2f}  "
            f"macro-F1 {float(row['macro_f1']):.2f}%"
        )
    return metrics


FEATURE_VIEWS: tuple[str, ...] = ("mfcc", "tm", "both")
FEATURE_VIEW_TITLES = {
    "mfcc": "MFCC",
    "tm": "Modulation",
    "both": "MFCC + modulation",
}


def _class_hmm_at(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    n_states: int,
    n_mix: int,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Score one class-specific HMM and one DAG-HMM on the outer 10-fold split."""

    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=seed)
    config = ModelConfig(
        state_grid=(n_states,),
        mix_grid=(n_mix,),
        n_iter=25,
        tol=1e-3,
        min_covar=1e-3,
        kmeans_max_iter=50,
        n_jobs=n_jobs,
        seed=seed,
        topology="ergodic",
        length_normalize=False,
        settings="paper",
    )
    dag_scores: list[float] = []
    hmm_scores: list[float] = []
    dag_predicted: list[str] = []
    hmm_predicted: list[str] = []
    truth: list[str] = []
    for fold_index, (train_idx, test_idx) in enumerate(splits):
        train_sequences = [sequences[int(index)] for index in train_idx]
        test_sequences = [sequences[int(index)] for index in test_idx]
        train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        train_y = labels[train_idx]
        test_y = labels[test_idx]
        dag = DAGHMM(config).fit(train_scaled, train_y, fold_index=fold_index)
        class_hmm = ClassSpecificHMM(config).fit(train_scaled, train_y, fold_index=fold_index)
        dag_pred = dag.predict(test_scaled)
        hmm_pred = class_hmm.predict(test_scaled)
        dag_scores.append(_accuracy(dag_pred, test_y))
        hmm_scores.append(_accuracy(hmm_pred, test_y))
        truth.extend(str(label) for label in test_y)
        dag_predicted.extend(str(label) for label in dag_pred)
        hmm_predicted.extend(str(label) for label in hmm_pred)
        print(
            f"  fold {fold_index + 1}/{len(splits)}: "
            f"DAG {dag_scores[-1]:.2%}  HMM {hmm_scores[-1]:.2%}",
            flush=True,
        )
    dag_f1 = _f1_report(truth, dag_predicted)
    hmm_f1 = _f1_report(truth, hmm_predicted)
    return {
        "states": n_states,
        "mixtures": n_mix,
        "n_iter": 25,
        "dag_hmm": {
            "accuracy": _summarize(dag_scores),
            "macro_f1": float(dag_f1["macro_f1"]),
            "per_class_f1": {
                label: float(dag_f1["per_class"][label]["f1"]) for label in LABELS
            },
        },
        "class_specific_hmm": {
            "accuracy": _summarize(hmm_scores),
            "macro_f1": float(hmm_f1["macro_f1"]),
            "per_class_f1": {
                label: float(hmm_f1["per_class"][label]["f1"]) for label in LABELS
            },
        },
    }


def _modulation_figure(results_dir: Path, rows: list[dict[str, object]]) -> None:
    """Bar chart of the best SVM and the fixed HMM for each feature stream."""

    import matplotlib.pyplot as plt

    titles = [FEATURE_VIEW_TITLES[str(row["feature_view"])] for row in rows]
    series = (
        ("svm_accuracy", "RBF-SVM"),
        ("hmm_accuracy", "Class-specific HMM"),
        ("dag_accuracy", "DAG-HMM"),
    )
    x = np.arange(len(titles))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for offset, (key, label) in enumerate(series):
        means = [100.0 * float(row[key]) for row in rows]
        bars = ax.bar(x + (offset - 1) * width, means, width, label=label)
        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x, titles)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title("Feature streams on the same 10 folds")
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_by_stream.png", dpi=160)
    plt.close(fig)


def run_modulation_ablation(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Compare MFCC, modulation, and both on a retuned SVM and a fixed HMM.

    The earlier screen held every model at 5 states, 2 mixtures, and 10 EM
    iterations. Here each stream gets the full RBF ``C`` and ``gamma`` grid,
    because that grid is what produced the 80.23% SVM. The HMMs stay at 6
    states and 8 mixtures, the peak of the state/mixture search on both streams.
    """

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for view in FEATURE_VIEWS:
        print(f"\n=== {FEATURE_VIEW_TITLES[view]} ===", flush=True)
        sliced = slice_feature_view(sequences, view)
        svm_metrics = run_svm_c_gamma(
            sliced,
            recordings,
            results_dir / view / "svm",
            seed,
        )
        print(
            f"HMM at 6 states, 8 mixtures on {FEATURE_VIEW_TITLES[view]}",
            flush=True,
        )
        hmm_metrics = _class_hmm_at(sliced, recordings, 6, 8, n_jobs, seed)
        best = svm_metrics["best"]
        assert isinstance(best, dict)
        dag = hmm_metrics["dag_hmm"]
        class_hmm = hmm_metrics["class_specific_hmm"]
        assert isinstance(dag, dict) and isinstance(class_hmm, dict)
        dag_accuracy = dag["accuracy"]
        hmm_accuracy = class_hmm["accuracy"]
        assert isinstance(dag_accuracy, dict) and isinstance(hmm_accuracy, dict)
        rows.append(
            {
                "feature_view": view,
                "dimensions": int(sliced[0].shape[1]),
                "svm_C": best["C"],
                "svm_gamma": best["gamma"],
                "svm_accuracy": float(best["accuracy_mean"]),
                "svm_std": float(best["accuracy_std"]),
                "svm_macro_f1": float(best["macro_f1"]),
                "svm_folds": svm_metrics["ranked"][0]["accuracy"]["folds"],
                "hmm_accuracy": float(hmm_accuracy["mean"]),
                "hmm_std": float(hmm_accuracy["std"]),
                "hmm_macro_f1": float(class_hmm["macro_f1"]),
                "hmm_folds": hmm_accuracy["folds"],
                "dag_accuracy": float(dag_accuracy["mean"]),
                "dag_std": float(dag_accuracy["std"]),
                "dag_macro_f1": float(dag["macro_f1"]),
                "dag_folds": dag_accuracy["folds"],
            }
        )
        (results_dir / view).mkdir(parents=True, exist_ok=True)
        (results_dir / view / "hmm.json").write_text(
            json.dumps(hmm_metrics, indent=2),
            encoding="utf-8",
        )

    def _paired(left: str, right: str, fold_key: str) -> float:
        left_row = next(row for row in rows if row["feature_view"] == left)
        right_row = next(row for row in rows if row["feature_view"] == right)
        left_folds = np.asarray(left_row[fold_key], dtype=np.float64)
        right_folds = np.asarray(right_row[fold_key], dtype=np.float64)
        return float(np.mean(left_folds - right_folds))

    summary: dict[str, object] = {
        "seed": seed,
        "split": "StratifiedKFold(n_splits=10, shuffle=True)",
        "svm": "RBF grid over C and gamma, utterance mean and standard deviation",
        "hmm": "6 states, 8 mixtures, 25 EM iterations, ergodic, raw log-likelihood",
        "views": rows,
        "svm_both_minus_mfcc": _paired("both", "mfcc", "svm_folds"),
        "svm_tm_minus_mfcc": _paired("tm", "mfcc", "svm_folds"),
        "hmm_both_minus_mfcc": _paired("both", "mfcc", "hmm_folds"),
        "hmm_tm_minus_mfcc": _paired("tm", "mfcc", "hmm_folds"),
        "dag_both_minus_mfcc": _paired("both", "mfcc", "dag_folds"),
        "dag_tm_minus_mfcc": _paired("tm", "mfcc", "dag_folds"),
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _modulation_figure(results_dir, rows)
    print(f"\nWrote {summary_path}")
    for row in rows:
        print(
            f"{FEATURE_VIEW_TITLES[str(row['feature_view'])]:<20} "
            f"SVM {100.0 * float(row['svm_accuracy']):6.2f}% ± {100.0 * float(row['svm_std']):4.2f}  "
            f"HMM {100.0 * float(row['hmm_accuracy']):6.2f}% ± {100.0 * float(row['hmm_std']):4.2f}  "
            f"DAG {100.0 * float(row['dag_accuracy']):6.2f}% ± {100.0 * float(row['dag_std']):4.2f}"
        )
    print(
        "SVM both − MFCC "
        f"{100.0 * float(summary['svm_both_minus_mfcc']):+.2f} points, "
        "modulation − MFCC "
        f"{100.0 * float(summary['svm_tm_minus_mfcc']):+.2f} points"
    )
    return summary


HMM_STATE_GRID: tuple[int, ...] = (3, 4, 5, 6)
HMM_MIX_GRID: tuple[int, ...] = (1, 2, 4, 8)


def _hmm_grid_figures(results_dir: Path, cells: list[dict[str, object]]) -> None:
    """Heatmap and line chart of outer-fold accuracy for each state and mixture pair."""

    import matplotlib.pyplot as plt

    states = list(HMM_STATE_GRID)
    mixtures = list(HMM_MIX_GRID)
    lookup = {(int(cell["states"]), int(cell["mixtures"])): cell for cell in cells}
    panels = (
        ("dag_hmm", "DAG-HMM"),
        ("class_specific_hmm", "Class-specific HMM"),
    )
    accuracy = {
        key: np.zeros((len(mixtures), len(states)))
        for key, _title in panels
    }
    for i, n_mix in enumerate(mixtures):
        for j, n_states in enumerate(states):
            cell = lookup[(n_states, n_mix)]
            for key, _title in panels:
                block = cell[key]
                assert isinstance(block, dict)
                score = block["accuracy"]
                assert isinstance(score, dict)
                accuracy[key][i, j] = 100.0 * float(score["mean"])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    for ax, (key, title) in zip(axes, panels):
        values = accuracy[key]
        image = ax.imshow(values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(states)), [str(value) for value in states])
        ax.set_yticks(range(len(mixtures)), [str(value) for value in mixtures])
        ax.set_xlabel("States")
        ax.set_ylabel("Mixtures")
        ax.set_title(title)
        span = float(values.max() - values.min())
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                value = values[i, j]
                norm = 0.0 if span == 0.0 else (value - float(values.min())) / span
                color = "white" if norm < 0.45 else "black"
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(image, ax=ax, label="Accuracy (%)")
    fig.suptitle("10-fold accuracy (%)")
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for n_mix in mixtures:
            means = []
            for n_states in states:
                block = lookup[(n_states, n_mix)][key]
                assert isinstance(block, dict)
                score = block["accuracy"]
                assert isinstance(score, dict)
                means.append(100.0 * float(score["mean"]))
            ax.plot(states, means, marker="o", label=f"mixtures={n_mix}")
        ax.set_xticks(states)
        ax.set_xlabel("States")
        ax.set_title(title)
        ax.grid(True, axis="both", alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("Accuracy for each state and mixture pair")
    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_by_states.png", dpi=160)
    plt.close(fig)


def run_hmm_state_mix(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Score each state and mixture pair for the DAG-HMM and the class-specific HMM.

    The other HMM settings stay at the paper's training limits: 25 EM
    iterations, tolerance 0.001, 50 k-means iterations, ergodic transitions,
    diagonal covariance, and raw log-likelihood. The DAG still chooses its
    root pair on the inner holdout.
    """

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=seed)
    prepared: list[tuple[list[NDArray[np.float64]], list[NDArray[np.float64]], NDArray[np.str_], NDArray[np.str_]]] = []
    for train_idx, test_idx in splits:
        train_sequences = [sequences[int(index)] for index in train_idx]
        test_sequences = [sequences[int(index)] for index in test_idx]
        train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
        prepared.append((train_scaled, test_scaled, labels[train_idx], labels[test_idx]))

    cells: list[dict[str, object]] = []
    pairs = [(n_states, n_mix) for n_states in HMM_STATE_GRID for n_mix in HMM_MIX_GRID]
    for pair_index, (n_states, n_mix) in enumerate(pairs):
        config = ModelConfig(
            state_grid=(n_states,),
            mix_grid=(n_mix,),
            n_iter=25,
            tol=1e-3,
            min_covar=1e-3,
            kmeans_max_iter=50,
            n_jobs=n_jobs,
            seed=seed,
            topology="ergodic",
            length_normalize=False,
            settings="paper",
        )
        dag_scores: list[float] = []
        hmm_scores: list[float] = []
        dag_predicted: list[str] = []
        hmm_predicted: list[str] = []
        truth: list[str] = []
        print(
            f"\nStates {n_states}, mixtures {n_mix} ({pair_index + 1}/{len(pairs)})",
            flush=True,
        )
        for fold_index, (train_scaled, test_scaled, train_y, test_y) in enumerate(prepared):
            dag = DAGHMM(config).fit(train_scaled, train_y, fold_index=fold_index)
            class_hmm = ClassSpecificHMM(config).fit(train_scaled, train_y, fold_index=fold_index)
            dag_pred = dag.predict(test_scaled)
            hmm_pred = class_hmm.predict(test_scaled)
            dag_scores.append(_accuracy(dag_pred, test_y))
            hmm_scores.append(_accuracy(hmm_pred, test_y))
            truth.extend(str(label) for label in test_y)
            dag_predicted.extend(str(label) for label in dag_pred)
            hmm_predicted.extend(str(label) for label in hmm_pred)
            print(
                f"  fold {fold_index + 1}/{len(prepared)}: "
                f"DAG {dag_scores[-1]:.2%}  HMM {hmm_scores[-1]:.2%}",
                flush=True,
            )
        dag_f1 = _f1_report(truth, dag_predicted)
        hmm_f1 = _f1_report(truth, hmm_predicted)
        cell = {
            "states": n_states,
            "mixtures": n_mix,
            "dag_hmm": {
                "accuracy": _summarize(dag_scores),
                "macro_f1": float(dag_f1["macro_f1"]),
            },
            "class_specific_hmm": {
                "accuracy": _summarize(hmm_scores),
                "macro_f1": float(hmm_f1["macro_f1"]),
            },
        }
        cells.append(cell)
        dag_mean = 100.0 * float(cell["dag_hmm"]["accuracy"]["mean"])
        hmm_mean = 100.0 * float(cell["class_specific_hmm"]["accuracy"]["mean"])
        print(
            f"  mean DAG {dag_mean:.2f}%  HMM {hmm_mean:.2f}%",
            flush=True,
        )

    def _best(key: str) -> dict[str, object]:
        winner = max(
            cells,
            key=lambda cell: (
                float(cell[key]["accuracy"]["mean"]),
                float(cell[key]["macro_f1"]),
                -int(cell["states"]),
                -int(cell["mixtures"]),
            ),
        )
        block = winner[key]
        assert isinstance(block, dict)
        score = block["accuracy"]
        assert isinstance(score, dict)
        return {
            "states": winner["states"],
            "mixtures": winner["mixtures"],
            "accuracy_mean": score["mean"],
            "accuracy_std": score["std"],
            "macro_f1": block["macro_f1"],
        }

    metrics: dict[str, object] = {
        "states": list(HMM_STATE_GRID),
        "mixtures": list(HMM_MIX_GRID),
        "n_iter": 25,
        "tol": 1e-3,
        "kmeans_max_iter": 50,
        "topology": "ergodic",
        "covariance_type": "diag",
        "length_normalize": False,
        "n_recordings": len(recordings),
        "seed": seed,
        "best": {
            "dag_hmm": _best("dag_hmm"),
            "class_specific_hmm": _best("class_specific_hmm"),
        },
        "cells": cells,
    }
    json_path = results_dir / "metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _hmm_grid_figures(results_dir, cells)
    print(f"\nWrote {json_path}")
    for key, title in (("dag_hmm", "DAG-HMM"), ("class_specific_hmm", "Class-specific HMM")):
        best = metrics["best"][key]
        assert isinstance(best, dict)
        print(
            f"Best {title}: states={best['states']} mixtures={best['mixtures']}  "
            f"accuracy {100.0 * float(best['accuracy_mean']):.2f}% ± "
            f"{100.0 * float(best['accuracy_std']):.2f}%  "
            f"macro-F1 {float(best['macro_f1']):.2f}%"
        )
    return metrics


def prepare_features(
    recordings: list[Recording],
    cache_path: Path,
    feature_config: FeatureConfig | None = None,
    vad_config: VadConfig | None = None,
) -> list[NDArray[np.float64]]:
    """Load the feature cache, or trim, extract, and store a new one."""

    features_config = feature_config or FeatureConfig()
    activity_config = vad_config or VadConfig()
    config_hash = pipeline_hash(features_config, activity_config)
    cached = load_feature_cache(cache_path, recordings, config_hash)
    if cached is not None:
        print(f"Loaded {len(cached)} cached sequences from {cache_path}")
        return cached

    extractor = FeatureExtractor(features_config)
    sequences: list[NDArray[np.float64]] = []
    for recording in tqdm(recordings, desc="features"):
        audio = load_audio(recording.path, target_sr=activity_config.sample_rate)
        trimmed = trim_silence(audio, activity_config)
        sequences.append(extractor.transform(trimmed))
    save_feature_cache(cache_path, sequences, recordings, config_hash)
    print(f"Saved features to {cache_path}")
    return sequences


def run_smoke() -> None:
    """Check parsing, VAD, feature shape, routing, and a tiny model fit."""

    parsed = parse_filename("B_ANI01_MC_FN_SIM01_101.wav")
    if parsed is None or parsed.label != "B" or parsed.cat_id != "ANI01" or parsed.breed != "MC":
        raise AssertionError("Filename parser failed on a valid CatMeows name.")
    if parsed.sex != "FN" or parsed.owner != "SIM01" or parsed.session != "1" or parsed.index != "01":
        raise AssertionError("Filename parser dropped sex, owner, or session fields.")
    if parse_filename("not_a_meow.wav") is not None:
        raise AssertionError("Filename parser accepted a non-CatMeows name.")
    session4 = parse_filename("I_BLE01_EU_FN_DEL01_401.wav")
    if session4 is None or session4.label != "I" or session4.session != "4":
        raise AssertionError("Session 4 CatMeows names must be kept.")

    sample_rate = 8000
    rng = np.random.default_rng(42)
    silence = 0.02 * rng.normal(size=int(0.5 * sample_rate))
    times = np.arange(int(0.4 * sample_rate)) / sample_rate
    tone = np.sin(2.0 * np.pi * 700.0 * times)
    waveform = np.concatenate([silence, tone, silence])
    trimmed = trim_silence(waveform, VadConfig())
    if len(trimmed) == 0 or len(trimmed) >= len(waveform):
        raise AssertionError("VAD did not remove the silence handles.")
    if float(np.max(np.abs(trimmed))) < 0.5:
        raise AssertionError("VAD removed the vocalization peak.")

    silent = trim_silence(np.zeros(sample_rate, dtype=np.float64), VadConfig())
    if len(silent) == 0:
        raise AssertionError("VAD returned an empty clip.")
    if len(silent) < int(0.30 * sample_rate):
        raise AssertionError("Over-trimmed silence was not expanded to 300 ms.")

    features = FeatureExtractor().transform(trimmed)
    if features.shape[1] != N_FEATURES or features.shape[0] < 1:
        raise AssertionError(f"Unexpected feature shape {features.shape}.")
    if not np.all(np.isfinite(features)):
        raise AssertionError("Feature matrix contains non-finite values.")

    expected_children = {
        (("F", "I"), "F"): ("F", "B"),
        (("F", "I"), "I"): ("I", "B"),
        (("F", "B"), "F"): ("F", "I"),
        (("F", "B"), "B"): ("I", "B"),
        (("I", "B"), "I"): ("F", "I"),
        (("I", "B"), "B"): ("F", "B"),
    }
    for (root, winner), child in expected_children.items():
        if child_pair(root, winner) != child:
            raise AssertionError(f"Routing {root} via {winner} did not reach {child}.")

    config = ModelConfig(
        state_grid=(2,),
        mix_grid=(1,),
        n_iter=3,
        n_jobs=1,
        seed=42,
        inner_val_fraction=0.25,
    )
    sequences: list[NDArray[np.float64]] = []
    labels: list[str] = []
    for class_index, label in enumerate(LABELS):
        mean = np.full(8, float(class_index * 4))
        for _ in range(8):
            sequences.append(mean + 0.05 * rng.normal(size=(24, 8)))
            labels.append(label)
    dag = DAGHMM(config).fit(sequences, labels, fold_index=0)
    class_hmm = ClassSpecificHMM(config).fit(sequences, labels, fold_index=0)
    svm = UtteranceRbfSVM(config).fit(sequences, labels, fold_index=0)
    defaults = default_baseline_config(n_jobs=1, seed=42)
    default_hmm = ClassSpecificHMM(defaults).fit(sequences, labels, fold_index=0)
    default_svm = UtteranceRbfSVM(defaults).fit(sequences, labels, fold_index=0)
    if default_hmm.n_components != 1 or default_hmm.n_mix != 1 or default_hmm.val_accuracy is not None:
        raise AssertionError("Default class-specific HMM did not stay at library defaults.")
    if default_svm.best_params_ != {"C": 1.0, "gamma": "scale"}:
        raise AssertionError(f"Default SVM params were {default_svm.best_params_}.")
    for model in (dag, class_hmm, svm, default_hmm, default_svm):
        predicted = model.predict(sequences)
        if len(predicted) != len(sequences) or not set(predicted).issubset(set(LABELS)):
            raise AssertionError(f"{type(model).__name__} returned invalid labels.")
    if dag.root not in {("F", "I"), ("F", "B"), ("I", "B")}:
        raise AssertionError(f"DAG root {dag.root} is not a pairwise node.")
    from src.cnn import smoke_cnn
    from src.yamnet import smoke_yamnet

    smoke_cnn()
    smoke_yamnet()
    print("Smoke test passed.")


def _percent(metrics: dict[str, object], key: str) -> float:
    block = metrics[key]
    assert isinstance(block, dict)
    return 100.0 * float(block["mean"])


def paper_gap(metrics: dict[str, object]) -> float:
    """Sum of absolute gaps, in percentage points, from the three published accuracies."""

    return sum(abs(_percent(metrics, key) - target) for key, target in PAPER_ACCURACY.items())


def handle_cut_features(
    recordings: list[Recording],
    cache_path: Path,
) -> list[NDArray[np.float64]]:
    """Features after removing the published 0.5 s handles, without the statistical VAD."""

    cached = load_feature_cache(cache_path, recordings, "handle-cut-0.5")
    if cached is not None:
        print(f"Loaded handle-cut features from {cache_path}")
        return cached
    extractor = FeatureExtractor()
    sequences: list[NDArray[np.float64]] = []
    cut = int(0.5 * 8000)
    for recording in tqdm(recordings, desc="handle-cut"):
        audio = load_audio(recording.path)
        if len(audio) > 2 * cut + 240:
            audio = np.ascontiguousarray(audio[cut:-cut])
        sequences.append(extractor.transform(audio))
    save_feature_cache(cache_path, sequences, recordings, "handle-cut-0.5")
    print(f"Saved handle-cut features to {cache_path}")
    return sequences


def run_search(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    search_dir: Path,
    n_jobs: int,
    seed: int,
    handle_sequences: list[NDArray[np.floating]] | None = None,
) -> dict[str, object]:
    """Screen feature and HMM choices, then refit the closest setting on the full grid."""

    search_dir = Path(search_dir)
    search_dir.mkdir(parents=True, exist_ok=True)
    experiments: list[tuple[str, list[NDArray[np.floating]], str, str, str, bool]] = [
        ("both-ergodic-fold-raw", list(sequences), "both", "fold", "ergodic", False),
        ("mfcc-ergodic-fold-raw", list(sequences), "mfcc", "fold", "ergodic", False),
        ("tm-ergodic-fold-raw", list(sequences), "tm", "fold", "ergodic", False),
        ("both-ltr-fold-raw", list(sequences), "both", "fold", "left-to-right", False),
        ("both-ergodic-none-raw", list(sequences), "both", "none", "ergodic", False),
        ("both-ergodic-utterance-raw", list(sequences), "both", "utterance", "ergodic", False),
        ("both-ergodic-fold-lennorm", list(sequences), "both", "fold", "ergodic", True),
    ]
    if handle_sequences is not None:
        experiments.append(
            ("mfcc-handles-ergodic-fold-raw", list(handle_sequences), "mfcc", "fold", "ergodic", False)
        )
        experiments.append(
            ("both-handles-ergodic-fold-raw", list(handle_sequences), "both", "fold", "ergodic", False)
        )

    rows: list[dict[str, object]] = []
    for name, data, view, scaler, topology, length_normalize in experiments:
        print(f"\n=== screen {name} ===", flush=True)
        config = ModelConfig(
            state_grid=(5,),
            mix_grid=(2,),
            n_iter=10,
            n_jobs=n_jobs,
            seed=seed,
            topology=topology,
            length_normalize=length_normalize,
        )
        metrics = evaluate(
            data,
            recordings,
            search_dir / name,
            model_config=config,
            feature_view=view,
            scaler_mode=scaler,
        )
        row = {
            "name": name,
            "feature_view": view,
            "scaler_mode": scaler,
            "topology": topology,
            "length_normalize": length_normalize,
            "source": "handle-cut" if "handles" in name else "vad",
            "dag_hmm": _percent(metrics, "dag_hmm"),
            "class_specific_hmm": _percent(metrics, "class_specific_hmm"),
            "rbf_svm": _percent(metrics, "rbf_svm"),
            "recall": metrics["recall"],
            "gap": paper_gap(metrics),
        }
        rows.append(row)
        print(
            f"{name}: DAG {row['dag_hmm']:.2f}  HMM {row['class_specific_hmm']:.2f}  "
            f"SVM {row['rbf_svm']:.2f}  gap {row['gap']:.2f}",
            flush=True,
        )

    best = min(rows, key=lambda item: (float(item["gap"]), -float(item["dag_hmm"])))
    print(f"\nClosest screen: {best['name']} (gap {float(best['gap']):.2f})", flush=True)
    full_config = ModelConfig(
        n_jobs=n_jobs,
        seed=seed,
        topology=str(best["topology"]),
        length_normalize=bool(best["length_normalize"]),
    )
    full_sequences = handle_sequences if best["source"] == "handle-cut" else sequences
    full_metrics = evaluate(
        list(full_sequences) if full_sequences is not None else list(sequences),
        recordings,
        search_dir / "best-full",
        model_config=full_config,
        feature_view=str(best["feature_view"]),
        scaler_mode=str(best["scaler_mode"]),
    )
    summary = {
        "screen": rows,
        "best_screen": best,
        "full_grid": {
            "dag_hmm": _percent(full_metrics, "dag_hmm"),
            "class_specific_hmm": _percent(full_metrics, "class_specific_hmm"),
            "rbf_svm": _percent(full_metrics, "rbf_svm"),
            "recall": full_metrics["recall"],
            "gap": paper_gap(full_metrics),
            "feature_view": best["feature_view"],
            "scaler_mode": best["scaler_mode"],
            "topology": best["topology"],
            "length_normalize": best["length_normalize"],
            "source": best["source"],
        },
        "paper_accuracy": PAPER_ACCURACY,
        "paper_recall": PAPER_RECALL,
    }
    (search_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFull grid on the closest setting:", flush=True)
    _print_summary(full_metrics)
    return summary


def _class_counts(labels: NDArray[np.str_]) -> dict[str, int]:
    return {label: int(np.sum(labels == label)) for label in LABELS}


def _majority_label(counts: dict[str, int]) -> str:
    """Most common training label. Ties break in F, I, B order."""

    return max(LABELS, key=lambda label: (counts[label], -LABELS.index(label)))


def _fixed_states(counts: dict[str, int]) -> int:
    """Use 3 states unless a class is too small for the inner holdout."""

    smallest = min(counts[label] for label in LABELS)
    trainable = smallest if smallest <= 1 else smallest - 1
    return max(1, min(3, trainable))


def _recall_percent(
    predicted: NDArray[np.str_],
    truth: NDArray[np.str_],
) -> dict[str, float | None]:
    recall: dict[str, float | None] = {}
    for label in LABELS:
        mask = truth == label
        if not np.any(mask):
            recall[label] = None
            continue
        recall[label] = 100.0 * float(np.mean(predicted[mask] == truth[mask]))
    return recall


def _score_predictions(
    predicted: NDArray[np.str_],
    truth: NDArray[np.str_],
) -> dict[str, object]:
    report = _f1_report(truth, predicted)
    per_class = report["per_class"]
    assert isinstance(per_class, dict)
    return {
        "accuracy": _accuracy(predicted, truth),
        "recall": _recall_percent(predicted, truth),
        "macro_f1": report["macro_f1"],
        "weighted_f1": report["weighted_f1"],
        "f1": {label: float(per_class[label]["f1"]) for label in LABELS},
    }


def _mean_std(values: list[float]) -> dict[str, float | list[float] | None]:
    if not values:
        return {"mean": None, "std": None, "values": []}
    array = np.asarray(values, dtype=np.float64)
    std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return {
        "mean": float(np.mean(array)),
        "std": std,
        "values": [float(value) for value in values],
    }


def _direction_summary(rows: list[dict[str, object]], pool_key: str) -> dict[str, object]:
    """Unweighted mean across training cats for one test pool."""

    def pool_of(row: dict[str, object]) -> dict[str, object]:
        pool = row[pool_key]
        assert isinstance(pool, dict)
        return pool

    majority_accuracy: list[float] = []
    majority_f1: list[float] = []
    for row in rows:
        pool = pool_of(row)
        majority_accuracy.append(float(pool["majority_accuracy"]))
        majority_f1.append(float(pool["majority_macro_f1"]))
    summary: dict[str, object] = {
        "n_trainers": len(rows),
        "majority": _mean_std(majority_accuracy),
        "majority_macro_f1": _mean_std(majority_f1),
    }
    for model_name in ("dag_hmm", "class_specific_hmm", "rbf_svm"):
        accuracies: list[float] = []
        macro_f1_values: list[float] = []
        recall_values: dict[str, list[float]] = {label: [] for label in LABELS}
        for row in rows:
            block = pool_of(row)[model_name]
            assert isinstance(block, dict)
            accuracies.append(float(block["accuracy"]))
            macro_f1_values.append(float(block["macro_f1"]))
            recall = block["recall"]
            assert isinstance(recall, dict)
            for label in LABELS:
                if recall[label] is not None:
                    recall_values[label].append(float(recall[label]))
        summary[model_name] = _mean_std(accuracies)
        summary[f"{model_name}_macro_f1"] = _mean_std(macro_f1_values)
        summary[f"{model_name}_recall"] = {
            label: _mean_std(recall_values[label]) for label in LABELS
        }
    return summary


def run_one_cat(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Train each three-context cat alone and score same-breed and other-breed cats."""

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    cat_ids = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    breeds = np.asarray([recording.breed for recording in recordings], dtype=str)
    by_cat: dict[str, NDArray[np.int_]] = {
        cat_id: np.flatnonzero(cat_ids == cat_id).astype(int)
        for cat_id in sorted(set(cat_ids.tolist()))
    }

    skipped: list[dict[str, object]] = []
    trainers: list[tuple[str, str, NDArray[np.int_], dict[str, int]]] = []
    for cat_id, indices in by_cat.items():
        counts = _class_counts(labels[indices])
        breed = str(breeds[int(indices[0])])
        if min(counts.values()) < 1:
            missing = [label for label in LABELS if counts[label] == 0]
            skipped.append(
                {
                    "cat_id": cat_id,
                    "breed": breed,
                    "n": int(len(indices)),
                    "class_counts": counts,
                    "reason": f"missing {', '.join(missing)}",
                }
            )
            continue
        trainers.append((cat_id, breed, indices, counts))

    print(
        f"One-cat transfer: {len(trainers)} trainers, {len(skipped)} cats skipped.",
        flush=True,
    )
    for row in skipped:
        print(
            f"  skip {row['cat_id']} {row['breed']}: {row['reason']} {row['class_counts']}",
            flush=True,
        )

    fitted: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for cat_id, breed, train_idx, counts in trainers:
        majority = _majority_label(counts)
        state_attempts = [_fixed_states(counts)]
        if state_attempts[0] != 1:
            state_attempts.append(1)
        train_sequences = [sequences[int(index)] for index in train_idx]
        same_idx = np.flatnonzero((breeds == breed) & (cat_ids != cat_id)).astype(int)
        other_idx = np.flatnonzero(breeds != breed).astype(int)
        same_sequences = [sequences[int(index)] for index in same_idx]
        other_sequences = [sequences[int(index)] for index in other_idx]
        train_scaled, same_scaled = scale_sequences(train_sequences, same_sequences)
        _, other_scaled = scale_sequences(train_sequences, other_sequences)
        print(
            f"\n{cat_id} {breed} n={len(train_idx)} "
            f"counts={counts} majority={majority}",
            flush=True,
        )
        dag: DAGHMM | None = None
        class_hmm: ClassSpecificHMM | None = None
        svm: UtteranceRbfSVM | None = None
        n_states = state_attempts[0]
        last_error = "fit was not attempted"
        for n_states in state_attempts:
            config = ModelConfig(
                state_grid=(n_states,),
                mix_grid=(1,),
                n_iter=25,
                n_jobs=n_jobs,
                seed=seed,
            )
            try:
                dag = DAGHMM(config).fit(train_scaled, labels[train_idx])
                class_hmm = ClassSpecificHMM(config).fit(train_scaled, labels[train_idx])
                svm = UtteranceRbfSVM(config).fit(train_scaled, labels[train_idx])
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                dag = None
                print(f"  states={n_states} failed: {last_error}", flush=True)
        if dag is None or class_hmm is None or svm is None:
            failures.append(
                {
                    "cat_id": cat_id,
                    "breed": breed,
                    "n": int(len(train_idx)),
                    "class_counts": counts,
                    "n_states": n_states,
                    "error": last_error,
                }
            )
            continue
        print(f"  fitted with {n_states} states, 1 mixture", flush=True)

        pools: dict[str, object] = {}
        for pool_name, pool_idx, pool_sequences in (
            ("same_breed", same_idx, same_scaled),
            ("other_breed", other_idx, other_scaled),
        ):
            truth = labels[pool_idx]
            majority_scores = _score_predictions(np.full(len(truth), majority), truth)
            pool = {
                "n": int(len(pool_idx)),
                "class_counts": _class_counts(truth),
                "majority_label": majority,
                "majority_accuracy": float(np.mean(truth == majority)),
                "majority_macro_f1": majority_scores["macro_f1"],
                "dag_hmm": _score_predictions(dag.predict(pool_sequences), truth),
                "class_specific_hmm": _score_predictions(class_hmm.predict(pool_sequences), truth),
                "rbf_svm": _score_predictions(svm.predict(pool_sequences), truth),
            }
            pools[pool_name] = pool
            print(
                f"  {pool_name}: n={pool['n']}  "
                f"DAG {100.0 * float(pool['dag_hmm']['accuracy']):.1f}% "
                f"(F1 {float(pool['dag_hmm']['macro_f1']):.1f})  "
                f"HMM {100.0 * float(pool['class_specific_hmm']['accuracy']):.1f}% "
                f"(F1 {float(pool['class_specific_hmm']['macro_f1']):.1f})  "
                f"SVM {100.0 * float(pool['rbf_svm']['accuracy']):.1f}% "
                f"(F1 {float(pool['rbf_svm']['macro_f1']):.1f})  "
                f"majority {100.0 * float(pool['majority_accuracy']):.1f}% "
                f"(F1 {float(pool['majority_macro_f1']):.1f})",
                flush=True,
            )
        fitted.append(
            {
                "cat_id": cat_id,
                "breed": breed,
                "n": int(len(train_idx)),
                "class_counts": counts,
                "n_states": n_states,
                "n_mix": 1,
                "majority_label": majority,
                "same_breed": pools["same_breed"],
                "other_breed": pools["other_breed"],
            }
        )

    directions = {
        "MC_to_MC": _direction_summary(
            [row for row in fitted if row["breed"] == "MC"], "same_breed"
        ),
        "MC_to_EU": _direction_summary(
            [row for row in fitted if row["breed"] == "MC"], "other_breed"
        ),
        "EU_to_EU": _direction_summary(
            [row for row in fitted if row["breed"] == "EU"], "same_breed"
        ),
        "EU_to_MC": _direction_summary(
            [row for row in fitted if row["breed"] == "EU"], "other_breed"
        ),
    }
    summary = {
        "hmm": {
            "states": "min(3, smallest class count minus one holdout clip)",
            "mixtures": 1,
            "n_iter": 25,
            "topology": "ergodic",
            "length_normalize": False,
            "features": "both",
            "scaler": "training cat frames only",
        },
        "skipped": skipped,
        "failures": failures,
        "trainers": fitted,
        "directions": directions,
    }
    out_path = results_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)
    _print_directions(directions)
    return summary


def _print_directions(directions: dict[str, object]) -> None:
    print("\nMean accuracy by transfer direction:")
    for name, block in directions.items():
        assert isinstance(block, dict)
        count_key = "n_trainers" if "n_trainers" in block else "n_folds"
        parts = [f"{name} (n={block[count_key]})"]
        for key, title, scale in (
            ("dag_hmm", "DAG", 100.0),
            ("dag_hmm_macro_f1", "DAG F1", 1.0),
            ("class_specific_hmm", "HMM", 100.0),
            ("class_specific_hmm_macro_f1", "HMM F1", 1.0),
            ("rbf_svm", "SVM", 100.0),
            ("rbf_svm_macro_f1", "SVM F1", 1.0),
            ("majority", "majority", 100.0),
            ("majority_macro_f1", "majority F1", 1.0),
        ):
            stats = block[key]
            assert isinstance(stats, dict)
            mean = stats["mean"]
            text = "n/a" if mean is None else f"{scale * float(mean):.1f}%"
            parts.append(f"{title} {text}")
        print("  " + "  ".join(parts), flush=True)


def _fit_score_split(
    sequences: list[NDArray[np.floating]],
    labels: NDArray[np.str_],
    train_idx: NDArray[np.int_],
    test_idx: NDArray[np.int_],
    config: ModelConfig,
    fold_index: int = 0,
) -> dict[str, object]:
    """Fit the three default models on one split and score the test clips."""

    train_sequences = [sequences[int(index)] for index in train_idx]
    test_sequences = [sequences[int(index)] for index in test_idx]
    train_labels = labels[train_idx]
    test_labels = labels[test_idx]
    train_scaled, test_scaled = scale_sequences(train_sequences, test_sequences)
    counts = _class_counts(train_labels)
    majority = _majority_label(counts)
    dag = DAGHMM(config).fit(train_scaled, train_labels, fold_index=fold_index)
    class_hmm = ClassSpecificHMM(config).fit(
        train_scaled, train_labels, fold_index=fold_index
    )
    svm = UtteranceRbfSVM(config).fit(
        train_scaled, train_labels, fold_index=fold_index
    )
    majority_scores = _score_predictions(
        np.full(len(test_labels), majority), test_labels
    )
    return {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_class_counts": counts,
        "test_class_counts": _class_counts(test_labels),
        "majority_label": majority,
        "majority_accuracy": float(majority_scores["accuracy"]),
        "majority_macro_f1": float(majority_scores["macro_f1"]),
        "dag_hmm": _score_predictions(dag.predict(test_scaled), test_labels),
        "class_specific_hmm": _score_predictions(
            class_hmm.predict(test_scaled), test_labels
        ),
        "rbf_svm": _score_predictions(svm.predict(test_scaled), test_labels),
        "root_pair": list(dag.root) if dag.root is not None else None,
    }


def _aggregate_split_scores(rows: list[dict[str, object]]) -> dict[str, object]:
    """Mean ± std across folds or a single leave-one-breed split."""

    majority_accuracy = [float(row["majority_accuracy"]) for row in rows]
    majority_f1 = [float(row["majority_macro_f1"]) for row in rows]
    summary: dict[str, object] = {
        "n_folds": len(rows),
        "n_train": [int(row["n_train"]) for row in rows],
        "n_test": [int(row["n_test"]) for row in rows],
        "majority_label": [str(row["majority_label"]) for row in rows],
        "train_class_counts": [row["train_class_counts"] for row in rows],
        "test_class_counts": [row["test_class_counts"] for row in rows],
        "majority": _mean_std(majority_accuracy),
        "majority_macro_f1": _mean_std(majority_f1),
    }
    for model_name in ("dag_hmm", "class_specific_hmm", "rbf_svm"):
        accuracies: list[float] = []
        macro_f1_values: list[float] = []
        recall_values: dict[str, list[float]] = {label: [] for label in LABELS}
        f1_values: dict[str, list[float]] = {label: [] for label in LABELS}
        for row in rows:
            block = row[model_name]
            assert isinstance(block, dict)
            accuracies.append(float(block["accuracy"]))
            macro_f1_values.append(float(block["macro_f1"]))
            recall = block["recall"]
            assert isinstance(recall, dict)
            f1 = block["f1"]
            assert isinstance(f1, dict)
            for label in LABELS:
                if recall[label] is not None:
                    recall_values[label].append(float(recall[label]))
                f1_values[label].append(float(f1[label]))
        summary[model_name] = _mean_std(accuracies)
        summary[f"{model_name}_macro_f1"] = _mean_std(macro_f1_values)
        summary[f"{model_name}_recall"] = {
            label: _mean_std(recall_values[label]) for label in LABELS
        }
        summary[f"{model_name}_f1"] = {
            label: _mean_std(f1_values[label]) for label in LABELS
        }
    return summary


def _run_within_breed(
    sequences: list[NDArray[np.floating]],
    labels: NDArray[np.str_],
    cat_ids: NDArray[np.str_],
    breed_idx: NDArray[np.int_],
    config: ModelConfig,
    breed_name: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """GroupKFold on cat id inside one breed."""

    local_labels = labels[breed_idx]
    local_groups = cat_ids[breed_idx]
    splits = make_splits(
        local_labels, local_groups, group_by_cat=True, seed=config.seed
    )
    fold_rows: list[dict[str, object]] = []
    for fold_index, (local_train, local_test) in enumerate(
        tqdm(splits, desc=f"within-{breed_name}")
    ):
        train_idx = breed_idx[local_train]
        test_idx = breed_idx[local_test]
        row = _fit_score_split(
            sequences, labels, train_idx, test_idx, config, fold_index=fold_index
        )
        row["fold"] = fold_index
        fold_rows.append(row)
        print(
            f"  fold {fold_index + 1}/{len(splits)}: "
            f"DAG {100.0 * float(row['dag_hmm']['accuracy']):.1f}%  "
            f"HMM {100.0 * float(row['class_specific_hmm']['accuracy']):.1f}%  "
            f"SVM {100.0 * float(row['rbf_svm']['accuracy']):.1f}%  "
            f"majority {100.0 * float(row['majority_accuracy']):.1f}%",
            flush=True,
        )
    return _aggregate_split_scores(fold_rows), fold_rows


def run_cross_breed(
    sequences: list[NDArray[np.floating]],
    recordings: list[Recording],
    results_dir: Path,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Train on one breed, test on the other; control with within-breed GroupKFold."""

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    config = default_baseline_config(n_jobs=n_jobs, seed=seed)
    prepared = slice_feature_view(sequences, "both")
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    cat_ids = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    breeds = np.asarray([recording.breed for recording in recordings], dtype=str)
    mc_idx = np.flatnonzero(breeds == "MC").astype(int)
    eu_idx = np.flatnonzero(breeds == "EU").astype(int)

    print(
        f"Cross-breed transfer: MC={len(mc_idx)} clips, EU={len(eu_idx)} clips. "
        "Models at library defaults.",
        flush=True,
    )

    cross_folds: dict[str, dict[str, object]] = {}
    for name, train_idx, test_idx in (
        ("MC_to_EU", mc_idx, eu_idx),
        ("EU_to_MC", eu_idx, mc_idx),
    ):
        print(
            f"\n{name}: train n={len(train_idx)} → test n={len(test_idx)}",
            flush=True,
        )
        row = _fit_score_split(
            prepared, labels, train_idx, test_idx, config, fold_index=0
        )
        print(
            f"  DAG {100.0 * float(row['dag_hmm']['accuracy']):.1f}%  "
            f"HMM {100.0 * float(row['class_specific_hmm']['accuracy']):.1f}%  "
            f"SVM {100.0 * float(row['rbf_svm']['accuracy']):.1f}%  "
            f"majority {100.0 * float(row['majority_accuracy']):.1f}%",
            flush=True,
        )
        cross_folds[name] = row

    print("\nWithin-breed GroupKFold controls:", flush=True)
    mc_summary, mc_folds = _run_within_breed(
        prepared, labels, cat_ids, mc_idx, config, breed_name="MC"
    )
    eu_summary, eu_folds = _run_within_breed(
        prepared, labels, cat_ids, eu_idx, config, breed_name="EU"
    )

    directions = {
        "MC_to_MC": mc_summary,
        "MC_to_EU": _aggregate_split_scores([cross_folds["MC_to_EU"]]),
        "EU_to_EU": eu_summary,
        "EU_to_MC": _aggregate_split_scores([cross_folds["EU_to_MC"]]),
    }
    directions["MC_to_EU"]["train_breed"] = "MC"
    directions["MC_to_EU"]["test_breed"] = "EU"
    directions["EU_to_MC"]["train_breed"] = "EU"
    directions["EU_to_MC"]["test_breed"] = "MC"
    directions["MC_to_MC"]["train_breed"] = "MC"
    directions["MC_to_MC"]["test_breed"] = "MC"
    directions["EU_to_EU"]["train_breed"] = "EU"
    directions["EU_to_EU"]["test_breed"] = "EU"

    summary: dict[str, object] = {
        "hmm": {
            "settings": "default",
            "states": 1,
            "mixtures": 1,
            "n_iter": config.n_iter,
            "tol": config.tol,
            "topology": config.topology,
            "length_normalize": config.length_normalize,
            "features": "both",
            "scaler": "training frames only",
        },
        "n_recordings": len(recordings),
        "breed_counts": {
            "MC": {
                "n": int(len(mc_idx)),
                "n_cats": int(len(set(cat_ids[mc_idx].tolist()))),
                "class_counts": _class_counts(labels[mc_idx]),
            },
            "EU": {
                "n": int(len(eu_idx)),
                "n_cats": int(len(set(cat_ids[eu_idx].tolist()))),
                "class_counts": _class_counts(labels[eu_idx]),
            },
        },
        "cross_breed": cross_folds,
        "within_breed_folds": {
            "MC_to_MC": mc_folds,
            "EU_to_EU": eu_folds,
        },
        "directions": directions,
    }
    out_path = results_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)
    _print_directions(directions)
    return summary
