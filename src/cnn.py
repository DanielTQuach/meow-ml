"""Log-mel convolutional network with one-factor screens, then a training search.

The reference network is 3 blocks, 3x3 kernels, 64 mel bands, and Adam at
learning rate 0.001 with dropout 0.5 and no masking. Each outer fold's inner
20% holdout then chooses, in order, the block count, the kernel, the band
count, and the optimizer. Learning rate, dropout, and masking are crossed only
on that chosen network. The held-out clips score every option and do not pick
the winner.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import Recording
from src.models import LABELS, inner_split
from src.spectrogram import TARGET_FRAMES, prepare_spectrograms

BAND_COUNTS: tuple[int, ...] = (23, 64, 128)
BLOCK_COUNTS: tuple[int, ...] = (2, 3, 4)
KERNELS: tuple[int, ...] = (3, 5)
MAX_EPOCHS = 30
PATIENCE = 5
BATCH_SIZE = 16
INNER_FRACTION = 0.2
REFERENCE_BLOCKS = 3
REFERENCE_KERNEL = 3
REFERENCE_BANDS = 64
REFERENCE_DROPOUT = 0.5
REFERENCE_LR = 1e-3


@dataclass(frozen=True)
class CnnCell:
    """One network and the training settings that go with it."""

    blocks: int
    kernel: int
    n_mels: int
    optimizer: str
    lr: float
    dropout: float
    mask: bool

    def replace(self, **changes: object) -> CnnCell:
        data = {
            "blocks": self.blocks,
            "kernel": self.kernel,
            "n_mels": self.n_mels,
            "optimizer": self.optimizer,
            "lr": self.lr,
            "dropout": self.dropout,
            "mask": self.mask,
        }
        data.update(changes)
        return CnnCell(**data)


def reference_cell() -> CnnCell:
    """Starting network before any screen changes a setting."""

    return CnnCell(
        blocks=REFERENCE_BLOCKS,
        kernel=REFERENCE_KERNEL,
        n_mels=REFERENCE_BANDS,
        optimizer="adam",
        lr=REFERENCE_LR,
        dropout=REFERENCE_DROPOUT,
        mask=False,
    )


def filter_counts(n_blocks: int) -> tuple[int, ...]:
    """Double the filters at each block and stop at 128."""

    schedule = (32, 64, 128, 128)
    if n_blocks < 1 or n_blocks > len(schedule):
        raise ValueError(f"Block count must be 1..{len(schedule)}, got {n_blocks}.")
    return schedule[:n_blocks]


def learning_rates(optimizer: str) -> tuple[float, float]:
    """Usual rate and the lower rate for the optimizer the screen kept."""

    if optimizer == "adam":
        return (1e-3, 3e-4)
    if optimizer == "sgd":
        return (1e-2, 1e-3)
    raise ValueError(f"Unknown optimizer {optimizer!r}.")


class SmallCNN(nn.Module):
    """A stack of conv-batchnorm-ReLU-pool blocks, then a linear classifier."""

    def __init__(self, n_blocks: int, kernel: int, dropout: float) -> None:
        super().__init__()
        if kernel not in (3, 5):
            raise ValueError(f"Kernel must be 3 or 5, got {kernel}.")
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in filter_counts(n_blocks):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_channels, len(LABELS))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.features(inputs)
        pooled = self.pool(hidden).flatten(1)
        return self.classifier(self.dropout(pooled))


def _spec_augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Zero up to two time strips and two frequency strips."""

    augmented = batch.clone()
    n_freq = augmented.shape[-2]
    n_time = augmented.shape[-1]
    for _ in range(2):
        freq_width = int(torch.randint(0, 9, (1,), generator=generator).item())
        if freq_width > 0 and freq_width < n_freq:
            start = int(torch.randint(0, n_freq - freq_width + 1, (1,), generator=generator).item())
            augmented[..., start : start + freq_width, :] = 0
        time_width = int(torch.randint(0, 17, (1,), generator=generator).item())
        if time_width > 0 and time_width < n_time:
            start = int(torch.randint(0, n_time - time_width + 1, (1,), generator=generator).item())
            augmented[..., start : start + time_width] = 0
    return augmented


def _band_stats(specs: NDArray[np.floating]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    data = np.asarray(specs, dtype=np.float64)
    mean = data.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(data.std(axis=(0, 2), keepdims=True), 1e-6)
    return mean, std


def _scale(specs: NDArray[np.floating], mean: NDArray[np.float64], std: NDArray[np.float64]) -> NDArray[np.float32]:
    scaled = (np.asarray(specs, dtype=np.float64) - mean) / std
    return np.ascontiguousarray(scaled[:, None, :, :], dtype=np.float32)


def _encode(labels: NDArray[np.str_]) -> NDArray[np.int64]:
    index = {label: position for position, label in enumerate(LABELS)}
    return np.asarray([index[str(label)] for label in labels], dtype=np.int64)


def _decode(encoded: NDArray[np.int64]) -> NDArray[np.str_]:
    return np.asarray([LABELS[int(index)] for index in encoded], dtype=str)


def _loader(specs: NDArray[np.float32], encoded: NDArray[np.int64], shuffle: bool, seed: int) -> DataLoader:
    tensor_x = torch.from_numpy(specs)
    tensor_y = torch.from_numpy(encoded)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(tensor_x, tensor_y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def _accuracy_tensors(predicted: torch.Tensor, truth: torch.Tensor) -> float:
    return float((predicted == truth).to(dtype=torch.float32).mean().item())


def _make_optimizer(model: nn.Module, name: str, lr: float) -> torch.optim.Optimizer:
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer {name!r}.")


def _predict(model: nn.Module, specs: NDArray[np.float32]) -> NDArray[np.str_]:
    model.eval()
    batches: list[NDArray[np.int64]] = []
    loader = DataLoader(TensorDataset(torch.from_numpy(specs)), batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for (batch,) in loader:
            logits = model(batch)
            batches.append(logits.argmax(dim=1).cpu().numpy())
    return _decode(np.concatenate(batches))


def _fit_epochs(
    model: nn.Module,
    train_x: NDArray[np.float32],
    train_y: NDArray[np.int64],
    val_x: NDArray[np.float32] | None,
    val_y: NDArray[np.int64] | None,
    cell: CnnCell,
    seed: int,
    epoch_limit: int | None,
) -> tuple[int, float]:
    """Train until early stopping, or for exactly ``epoch_limit`` epochs.

    Returns the 1-based epoch with the best inner accuracy, and that accuracy.
    A refit with no validation returns ``epoch_limit`` and ``nan``.
    """

    torch.manual_seed(seed)
    optimizer = _make_optimizer(model, cell.optimizer, cell.lr)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = _loader(train_x, train_y, shuffle=True, seed=seed)
    limit = MAX_EPOCHS if epoch_limit is None else epoch_limit
    best_accuracy = -1.0
    best_epoch = 1
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    stale = 0
    val_tensor = None if val_x is None else torch.from_numpy(val_x)
    val_labels = None if val_y is None else torch.from_numpy(val_y)

    for epoch in range(1, limit + 1):
        model.train()
        for batch_x, batch_y in loader:
            inputs = _spec_augment(batch_x, generator) if cell.mask else batch_x
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), batch_y)
            loss.backward()
            optimizer.step()
        if val_tensor is None or val_labels is None:
            continue
        model.eval()
        with torch.no_grad():
            predicted = model(val_tensor).argmax(dim=1)
            accuracy = _accuracy_tensors(predicted, val_labels)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if val_tensor is not None:
        model.load_state_dict(best_state)
    return best_epoch, best_accuracy


def _new_model(cell: CnnCell, seed: int) -> SmallCNN:
    torch.manual_seed(seed)
    model = SmallCNN(cell.blocks, cell.kernel, cell.dropout)
    return model


def _train_and_score(
    train_specs: NDArray[np.floating],
    train_labels: NDArray[np.str_],
    test_specs: NDArray[np.floating],
    cell: CnnCell,
    seed: int,
) -> dict[str, object]:
    """Select the epoch on the inner split, refit, and score the test clips."""

    inner_train, inner_val = inner_split(train_labels, INNER_FRACTION, seed)
    inner_x = train_specs[inner_train]
    mean, std = _band_stats(inner_x)
    inner_train_x = _scale(inner_x, mean, std)
    inner_val_x = _scale(train_specs[inner_val], mean, std)
    inner_train_y = _encode(train_labels[inner_train])
    inner_val_y = _encode(train_labels[inner_val])
    selector = _new_model(cell, seed)
    best_epoch, inner_accuracy = _fit_epochs(
        selector,
        inner_train_x,
        inner_train_y,
        inner_val_x,
        inner_val_y,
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
    predicted = _predict(refit, _scale(test_specs, full_mean, full_std))
    return {
        "inner_accuracy": float(inner_accuracy),
        "epochs": int(max(1, best_epoch)),
        "predicted": predicted,
    }


def _prefer_reference(cell: CnnCell, inner_accuracy: float) -> tuple[float, int, int, int, int, int, int, int]:
    """Rank by inner accuracy, then by closeness to the reference cell."""

    return (
        inner_accuracy,
        -abs(cell.blocks - REFERENCE_BLOCKS),
        -abs(cell.kernel - REFERENCE_KERNEL),
        -abs(cell.n_mels - REFERENCE_BANDS),
        int(cell.optimizer == "adam"),
        -abs(cell.lr - (REFERENCE_LR if cell.optimizer == "adam" else 1e-2)),
        int(cell.dropout == REFERENCE_DROPOUT),
        int(not cell.mask),
    )


def _choose(scored: list[tuple[CnnCell, dict[str, object]]]) -> CnnCell:
    return max(scored, key=lambda item: _prefer_reference(item[0], float(item[1]["inner_accuracy"])))[0]


def _cell_seed(seed: int, fold_index: int, cell: CnnCell) -> int:
    mask_bit = 1 if cell.mask else 0
    packed = (
        fold_index * 100_000
        + cell.blocks * 10_000
        + cell.kernel * 1_000
        + cell.n_mels
        + int(cell.lr * 10_000)
        + int(cell.dropout * 100)
        + mask_bit
        + (17 if cell.optimizer == "sgd" else 0)
    )
    return seed + packed


def smoke_cnn() -> None:
    """Check the fixed log-mel grid and a forward pass without the corpus."""

    from src.spectrogram import SpectrogramConfig, log_mel

    sample_rate = 8000
    times = np.arange(int(0.4 * sample_rate)) / sample_rate
    tone = np.sin(2.0 * np.pi * 700.0 * times)
    grid = log_mel(tone, SpectrogramConfig())
    if grid.shape != (64, TARGET_FRAMES):
        raise AssertionError(f"Log-mel shape {grid.shape} is not {(64, TARGET_FRAMES)}.")
    if not np.all(np.isfinite(grid)):
        raise AssertionError("Log-mel grid contains non-finite values.")
    model = SmallCNN(n_blocks=3, kernel=3, dropout=0.5)
    model.eval()
    logits = model(torch.from_numpy(grid[None, None, :, :].astype(np.float32)))
    if tuple(logits.shape) != (1, 3):
        raise AssertionError(f"CNN logits shape {tuple(logits.shape)} is not (1, 3).")
    wide = SmallCNN(n_blocks=4, kernel=5, dropout=0.3)
    wide_logits = wide(torch.zeros(2, 1, 23, TARGET_FRAMES))
    if tuple(wide_logits.shape) != (2, 3):
        raise AssertionError(f"Wide CNN logits shape {tuple(wide_logits.shape)} is not (2, 3).")


def _mean_std(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return {"mean": float(array.mean()), "std": std, "folds": [float(value) for value in values]}


def _row(
    name: str,
    value: object,
    results: list[dict[str, object]],
    f1_report,
) -> dict[str, object]:
    predicted: list[str] = []
    truth: list[str] = []
    for result in results:
        predicted.extend(str(label) for label in result["predicted"])
        truth.extend(str(label) for label in result["truth"])
    report = f1_report(truth, predicted)
    return {
        "name": name,
        "value": value,
        "inner_accuracy": _mean_std([float(result["inner_accuracy"]) for result in results]),
        "test_accuracy": _mean_std([float(result["test_accuracy"]) for result in results]),
        "macro_f1": float(report["macro_f1"]),
        "per_class_f1": {
            label: float(report["per_class"][label]["f1"]) for label in LABELS
        },
    }


def run_cnn(
    recordings: list[Recording],
    cache_path: Path,
    results_dir: Path,
    seed: int,
) -> dict[str, object]:
    """Run the one-factor screens and the training search on the 10 folds."""

    from src.dataset import VadConfig
    from src.evaluate import _accuracy, _f1_report, make_splits

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    labels = np.asarray([recording.label for recording in recordings], dtype=str)
    groups = np.asarray([recording.cat_id for recording in recordings], dtype=str)
    splits = make_splits(labels, groups, group_by_cat=False, seed=seed)
    stacks = {
        n_mels: prepare_spectrograms(recordings, cache_path, n_mels, VadConfig())
        for n_mels in BAND_COUNTS
    }
    screen_names = ("blocks", "kernel", "bands", "optimizer", "training")
    collected: dict[str, dict[str, list[dict[str, object]]]] = {
        name: {} for name in screen_names
    }
    selected_rows: list[dict[str, object]] = []
    selected_predicted: list[str] = []
    selected_truth: list[str] = []

    for fold_index, (train_idx, test_idx) in enumerate(splits):
        print(f"\n=== CNN fold {fold_index + 1}/{len(splits)} ===", flush=True)
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        memo: dict[CnnCell, dict[str, object]] = {}

        def score(cell: CnnCell) -> dict[str, object]:
            cached = memo.get(cell)
            if cached is not None:
                return cached
            print(
                f"  blocks={cell.blocks} kernel={cell.kernel} bands={cell.n_mels} "
                f"{cell.optimizer} lr={cell.lr} dropout={cell.dropout} mask={cell.mask}",
                flush=True,
            )
            trained = _train_and_score(
                stacks[cell.n_mels][train_idx],
                train_labels,
                stacks[cell.n_mels][test_idx],
                cell,
                _cell_seed(seed, fold_index, cell),
            )
            predicted = trained["predicted"]
            assert isinstance(predicted, np.ndarray)
            record = {
                "inner_accuracy": trained["inner_accuracy"],
                "epochs": trained["epochs"],
                "test_accuracy": _accuracy(predicted, test_labels),
                "predicted": predicted,
                "truth": test_labels,
            }
            memo[cell] = record
            print(
                f"    inner {float(record['inner_accuracy']):.2%}  "
                f"test {float(record['test_accuracy']):.2%}  epochs {record['epochs']}",
                flush=True,
            )
            return record

        def keep(screen: str, cells: list[CnnCell]) -> CnnCell:
            scored = [(cell, score(cell)) for cell in cells]
            winner = _choose(scored)
            for cell, result in scored:
                key = _option_key(screen, cell)
                collected[screen].setdefault(key, []).append(result)
            print(f"  chose {screen}: {_option_key(screen, winner)}", flush=True)
            return winner

        chosen = keep(
            "blocks",
            [reference_cell().replace(blocks=n_blocks) for n_blocks in BLOCK_COUNTS],
        )
        chosen = keep(
            "kernel",
            [chosen.replace(kernel=kernel) for kernel in KERNELS],
        )
        chosen = keep(
            "bands",
            [chosen.replace(n_mels=n_mels) for n_mels in BAND_COUNTS],
        )
        high_lr, low_lr = learning_rates(chosen.optimizer)
        optimizer_cells = [
            chosen.replace(optimizer="adam", lr=learning_rates("adam")[0]),
            chosen.replace(optimizer="sgd", lr=learning_rates("sgd")[0]),
        ]
        chosen = keep("optimizer", optimizer_cells)
        high_lr, low_lr = learning_rates(chosen.optimizer)
        training_cells = [
            chosen.replace(lr=lr, dropout=dropout, mask=mask)
            for lr in (high_lr, low_lr)
            for dropout in (0.5, 0.3)
            for mask in (False, True)
        ]
        chosen = keep("training", training_cells)
        winner_result = memo[chosen]
        predicted = winner_result["predicted"]
        assert isinstance(predicted, np.ndarray)
        selected_rows.append(
            {
                "fold": fold_index,
                "blocks": chosen.blocks,
                "kernel": chosen.kernel,
                "n_mels": chosen.n_mels,
                "optimizer": chosen.optimizer,
                "lr": chosen.lr,
                "dropout": chosen.dropout,
                "mask": chosen.mask,
                "inner_accuracy": winner_result["inner_accuracy"],
                "test_accuracy": winner_result["test_accuracy"],
                "epochs": winner_result["epochs"],
            }
        )
        selected_predicted.extend(str(label) for label in predicted)
        selected_truth.extend(str(label) for label in test_labels)

    screens: dict[str, list[dict[str, object]]] = {}
    for screen, groups_by_key in collected.items():
        rows = []
        for key, results in groups_by_key.items():
            value: object = key
            rows.append(_row(screen, value, results, _f1_report))
        rows.sort(key=lambda row: -float(row["inner_accuracy"]["mean"]))
        screens[screen] = rows

    selected_report = _f1_report(selected_truth, selected_predicted)
    majority = np.full(len(selected_truth), "I", dtype=str)
    majority_report = _f1_report(selected_truth, list(majority))
    summary: dict[str, object] = {
        "seed": seed,
        "split": "StratifiedKFold(n_splits=10, shuffle=True)",
        "selection": "inner 20% of each training fold; test clips do not pick the winner",
        "reference": {
            "blocks": REFERENCE_BLOCKS,
            "kernel": REFERENCE_KERNEL,
            "n_mels": REFERENCE_BANDS,
            "optimizer": "adam",
            "lr": REFERENCE_LR,
            "dropout": REFERENCE_DROPOUT,
            "mask": False,
        },
        "screens": screens,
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
        "Selected CNN "
        f"{100.0 * float(accuracy['mean']):.2f}% ± {100.0 * float(accuracy['std']):.2f}  "
        f"macro-F1 {float(selected['macro_f1']):.2f}%"
    )
    return summary


def _option_key(screen: str, cell: CnnCell) -> str:
    if screen == "blocks":
        return str(cell.blocks)
    if screen == "kernel":
        return str(cell.kernel)
    if screen == "bands":
        return str(cell.n_mels)
    if screen == "optimizer":
        return cell.optimizer
    high, _low = learning_rates(cell.optimizer)
    slot = "high" if cell.lr == high else "low"
    mask = "on" if cell.mask else "off"
    return f"{cell.optimizer}|{slot}|{cell.dropout}|{mask}"
