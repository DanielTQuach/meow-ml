"""Bar charts for result JSON files that do not already have a PNG.

The SVM, HMM, and modulation runs save their own figures. This module draws
the remaining ones from the files already written under ``results/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCREEN_TITLES = {
    "both-ergodic-fold-raw": "Both",
    "mfcc-ergodic-fold-raw": "MFCC",
    "tm-ergodic-fold-raw": "Modulation",
    "both-ltr-fold-raw": "Left-to-right",
    "both-ergodic-none-raw": "No scaling",
    "both-ergodic-utterance-raw": "Utterance scale",
    "both-ergodic-fold-lennorm": "Length norm.",
    "mfcc-handles-ergodic-fold-raw": "MFCC, handle cut",
    "both-handles-ergodic-fold-raw": "Both, handle cut",
}

DIRECTION_TITLES = {
    "MC_to_MC": "Maine Coon to\nother Maine Coons",
    "MC_to_EU": "Maine Coon\nto European",
    "EU_to_EU": "European to\nother Europeans",
    "EU_to_MC": "European to\nMaine Coon",
}

CROSS_BREED_TITLES = {
    "MC_to_MC": "Maine Coon to\nheld-out Maine Coons",
    "MC_to_EU": "Maine Coon\nto European",
    "EU_to_EU": "European to\nheld-out Europeans",
    "EU_to_MC": "European to\nMaine Coon",
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(value: object) -> float:
    return 100.0 * float(value)


def _draw_grouped_bars(
    ax: plt.Axes,
    labels: list[str],
    series: list[tuple[str, list[float]]],
    title: str,
    rotate: float = 0.0,
    label_size: int = 8,
    ylabel: str | None = "Accuracy (%)",
    show_legend: bool = True,
) -> float:
    """Draw grouped bars on an existing axes and return the peak bar height."""

    x = np.arange(len(labels))
    width = 0.8 / max(len(series), 1)
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * width
    peak = 0.0
    for offset, (name, values) in zip(offsets, series):
        bars = ax.bar(x + offset, values, width, label=name)
        for bar, value in zip(bars, values):
            peak = max(peak, value)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.2,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=label_size,
            )
    ax.set_xticks(x, labels, rotation=rotate, ha="right" if rotate else "center")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(100.0, peak + 8.0))
    ax.grid(True, axis="y", alpha=0.3)
    if show_legend and len(series) > 1:
        ax.legend(frameon=False)
    ax.set_title(title)
    return peak


def _grouped_bars(
    path: Path,
    labels: list[str],
    series: list[tuple[str, list[float]]],
    title: str,
    figsize: tuple[float, float] = (8.2, 4.4),
    rotate: float = 0.0,
    label_size: int = 8,
) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    _draw_grouped_bars(ax, labels, series, title, rotate=rotate, label_size=label_size)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _cnn_screens_figure(path: Path, screens: dict[str, list[dict]]) -> None:
    """One 2x2 panel for the CNN block, kernel, band, and optimizer screens."""

    panels = (
        ("blocks", "Block count"),
        ("kernel", "Kernel size"),
        ("bands", "Mel bands"),
        ("optimizer", "Optimizer"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), sharey=True)
    for ax, (key, title) in zip(axes.ravel(), panels):
        labels, inner, test = _screen_pair(screens[key], key)
        if key == "optimizer":
            labels = [label.capitalize() for label in labels]
        _draw_grouped_bars(
            ax,
            labels,
            [("Inner split", inner), ("Test", test)],
            title,
            label_size=7,
            ylabel="Accuracy (%)" if ax in axes[:, 0] else None,
            show_legend=False,
        )
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.08, right=0.98, hspace=0.35, wspace=0.18)
    fig.suptitle("CNN one-factor screens", y=0.97)
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _screen_pair(rows: list[dict], key: str) -> tuple[list[str], list[float], list[float]]:
    def _sort_key(row: dict) -> tuple[int, float, str]:
        text = str(row["value"])
        try:
            return (0, float(text), text)
        except ValueError:
            return (1, 0.0, text)

    ordered = sorted(rows, key=_sort_key)
    labels = [str(row["value"]) for row in ordered]
    inner = [_percent(row["inner_accuracy"]["mean"]) for row in ordered]
    test = [_percent(row["test_accuracy"]["mean"]) for row in ordered]
    return labels, inner, test


def render_saved_figures(results_dir: Path | None = None) -> list[Path]:
    """Write the missing result PNGs and return their paths."""

    root = Path(results_dir or "results")
    written: list[Path] = []

    defaults = _load(root / "default-baselines" / "metrics.json")
    majority = 100.0 * 221.0 / float(defaults["n_recordings"])
    path = root / "default-baselines" / "accuracy.png"
    _grouped_bars(
        path,
        ["Majority", "DAG-HMM", "Class HMM", "RBF-SVM"],
        [
            (
                "Accuracy",
                [
                    majority,
                    _percent(defaults["dag_hmm"]["mean"]),
                    _percent(defaults["class_specific_hmm"]["mean"]),
                    _percent(defaults["rbf_svm"]["mean"]),
                ],
            )
        ],
        "Library defaults on the same 10 folds",
    )
    written.append(path)

    paper = _load(root / "metrics.json")
    published = paper["paper_accuracy"]
    path = root / "accuracy_vs_paper.png"
    _grouped_bars(
        path,
        ["DAG-HMM", "Class HMM", "RBF-SVM"],
        [
            (
                "This run",
                [
                    _percent(paper["dag_hmm"]["mean"]),
                    _percent(paper["class_specific_hmm"]["mean"]),
                    _percent(paper["rbf_svm"]["mean"]),
                ],
            ),
            (
                "Paper",
                [
                    float(published["dag_hmm"]),
                    float(published["class_specific_hmm"]),
                    float(published["rbf_svm"]),
                ],
            ),
        ],
        "Paper-settings accuracy against the published numbers",
    )
    written.append(path)

    search = _load(root / "search" / "summary.json")
    screens = search["screen"]
    path = root / "search" / "accuracy_by_screen.png"
    _grouped_bars(
        path,
        [SCREEN_TITLES[str(row["name"])] for row in screens],
        [
            ("DAG-HMM", [float(row["dag_hmm"]) for row in screens]),
            ("Class-specific HMM", [float(row["class_specific_hmm"]) for row in screens]),
            ("RBF-SVM", [float(row["rbf_svm"]) for row in screens]),
        ],
        "Nine-setting screen, HMM held at 5 states and 2 mixtures",
        figsize=(14.5, 5.0),
        rotate=20.0,
        label_size=7,
    )
    written.append(path)

    directions = _load(root / "one-cat" / "summary.json")["directions"]
    order = ["MC_to_MC", "MC_to_EU", "EU_to_EU", "EU_to_MC"]
    path = root / "one-cat" / "accuracy_by_direction.png"
    _grouped_bars(
        path,
        [DIRECTION_TITLES[name] for name in order],
        [
            ("DAG-HMM", [_percent(directions[name]["dag_hmm"]["mean"]) for name in order]),
            (
                "Class HMM",
                [_percent(directions[name]["class_specific_hmm"]["mean"]) for name in order],
            ),
            ("RBF-SVM", [_percent(directions[name]["rbf_svm"]["mean"]) for name in order]),
            ("Majority", [_percent(directions[name]["majority"]["mean"]) for name in order]),
        ],
        "One-cat accuracy by breed direction",
        figsize=(11.0, 4.8),
    )
    written.append(path)

    cross = _load(root / "cross-breed" / "summary.json")["directions"]
    path = root / "cross-breed" / "accuracy_by_direction.png"
    _grouped_bars(
        path,
        [CROSS_BREED_TITLES[name] for name in order],
        [
            ("DAG-HMM", [_percent(cross[name]["dag_hmm"]["mean"]) for name in order]),
            (
                "Class HMM",
                [_percent(cross[name]["class_specific_hmm"]["mean"]) for name in order],
            ),
            ("RBF-SVM", [_percent(cross[name]["rbf_svm"]["mean"]) for name in order]),
            ("Majority", [_percent(cross[name]["majority"]["mean"]) for name in order]),
        ],
        "Cross-breed accuracy by direction",
        figsize=(11.0, 4.8),
    )
    written.append(path)

    cnn = _load(root / "cnn" / "summary.json")["screens"]
    path = root / "cnn" / "accuracy_by_screen.png"
    _cnn_screens_figure(path, cnn)
    written.append(path)
    for stale in (
        "accuracy_by_blocks.png",
        "accuracy_by_kernel.png",
        "accuracy_by_bands.png",
        "accuracy_by_optimizer.png",
    ):
        old = root / "cnn" / stale
        if old.exists():
            old.unlink()

    from src.evaluate import _modulation_figure

    modulation = _load(root / "modulation" / "summary.json")
    views = modulation["views"]
    assert isinstance(views, list)
    _modulation_figure(root / "modulation", views)
    written.append(root / "modulation" / "accuracy_by_stream.png")

    yamnet = _load(root / "yamnet" / "summary.json")["screens"]
    ordered = sorted(yamnet, key=lambda row: float(row["C"]))
    path = root / "yamnet" / "accuracy_by_c.png"
    _grouped_bars(
        path,
        [f"{float(row['C']):g}" for row in ordered],
        [
            ("Inner split", [_percent(row["inner_accuracy"]["mean"]) for row in ordered]),
            ("Test", [_percent(row["test_accuracy"]["mean"]) for row in ordered]),
        ],
        "YAMNet logistic C",
    )
    written.append(path)
    return written


if __name__ == "__main__":
    for figure in render_saved_figures():
        print(figure)
