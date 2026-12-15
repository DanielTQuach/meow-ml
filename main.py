"""Command-line entry point for the CatMeows DAG-HMM replication.

Environment variables that control BLAS threads are set before NumPy is
imported. Each GMM-HMM fit is already a small Python job, so one BLAS thread
per process keeps the Ryzen 7600X from oversubscribing its 6 cores.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path

from src.diagnostics import run_diagnostics
from src.dataset import (
    SEED,
    VadConfig,
    discover,
    download_catmeows,
    missing_data_message,
)
from src.cnn import run_cnn
from src.yamnet import run_yamnet
from src.evaluate import (
    evaluate,
    handle_cut_features,
    prepare_features,
    run_default_baselines,
    run_modulation_ablation,
    run_one_cat,
    run_cross_breed,
    run_search,
    run_hmm_state_mix,
    run_smoke,
    run_svm_c_gamma,
)
from src.features import FeatureConfig
from src.models import ModelConfig, default_baseline_config, quick_model_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replicate Ntalampiras et al. (2019) cat-vocalization classification "
            "on the public CatMeows corpus."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory of CatMeows wav files (default: data/raw).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data/features_cache.npz"),
        help="Feature cache path (default: data/features_cache.npz).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for metrics.json and the confusion matrix.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download dataset.zip from Zenodo into --data-dir before training.",
    )
    parser.add_argument(
        "--group-by-cat",
        action="store_true",
        help="Evaluate with GroupKFold on cat id instead of stratified recording folds.",
    )
    parser.add_argument(
        "--one-cat",
        action="store_true",
        help=(
            "Train each cat that has all three contexts by itself, then score "
            "same-breed and other-breed cats."
        ),
    )
    parser.add_argument(
        "--cross-breed",
        action="store_true",
        help=(
            "Train on all cats of one breed and test on the other, with "
            "within-breed GroupKFold controls. Writes to <results-dir>/cross-breed."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Use a reduced state/mixture grid and 10 EM iterations for the "
            "DAG-HMM and for --paper-settings."
        ),
    )
    parser.add_argument(
        "--hmm-grid",
        action="store_true",
        help=(
            "Score the DAG-HMM and class-specific HMM over states and mixtures. "
            "Writes to <results-dir>/hmm-state-mix."
        ),
    )
    parser.add_argument(
        "--svm-grid",
        action="store_true",
        help=(
            "Score the RBF-SVM over a joint C and gamma grid. "
            "Writes to <results-dir>/svm-c-gamma."
        ),
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help=(
            "Fit the DAG-HMM, class-specific HMM, and RBF-SVM at library defaults. "
            "Writes to <results-dir>/default-baselines."
        ),
    )
    parser.add_argument(
        "--paper-settings",
        action="store_true",
        help=(
            "Extra experiment: fit the class-specific HMM and RBF-SVM on the "
            "state, mixture, and SVM grids instead of library defaults. "
            "Writes to <results-dir>/paper-settings."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run synthetic checks and exit without the corpus.",
    )
    parser.add_argument(
        "--yamnet",
        action="store_true",
        help=(
            "Embed trimmed clips with frozen YAMNet and fit a logistic head. "
            "C is chosen on the inner 20% of each training fold. "
            "Writes to <results-dir>/yamnet."
        ),
    )
    parser.add_argument(
        "--cnn",
        action="store_true",
        help=(
            "Train a log-mel convolutional network. One-factor screens choose "
            "blocks, kernel, mel bands, and optimizer, then learning rate, "
            "dropout, and masking. Writes to <results-dir>/cnn."
        ),
    )
    parser.add_argument(
        "--modulation",
        action="store_true",
        help=(
            "Compare MFCC, modulation, and both streams. Retunes the RBF-SVM "
            "on each stream and scores the HMMs at 6 states and 8 mixtures. "
            "Writes to <results-dir>/modulation."
        ),
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help=(
            "Refit the reported models on the shared 10 folds, save out-of-fold "
            "mistakes, and time prediction. Writes to <results-dir>/diagnostics."
        ),
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help=(
            "Screen feature streams, HMM topology, scaling, and length-normalized "
            "likelihoods, then refit the closest setting on the full grid."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=6,
        help="Parallel GMM-HMM fits. Use 6 on a Ryzen 7600X (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for the outer split and model initialization.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.n_jobs < 1:
        print("--n-jobs must be at least 1.", file=sys.stderr)
        return 2
    if args.smoke:
        run_smoke()
        return 0

    if args.download:
        download_catmeows(args.data_dir)

    recordings, skipped = discover(args.data_dir)
    if skipped:
        print(f"Skipped {len(skipped)} wav files that do not match the CatMeows pattern.")
    if not recordings:
        print(missing_data_message(args.data_dir), file=sys.stderr)
        return 1

    counts = {label: 0 for label in ("F", "I", "B")}
    for recording in recordings:
        counts[recording.label] = counts.get(recording.label, 0) + 1
    print(
        f"Found {len(recordings)} recordings "
        f"(F={counts.get('F', 0)}, I={counts.get('I', 0)}, B={counts.get('B', 0)})."
    )

    if args.yamnet:
        run_yamnet(
            recordings,
            cache_path=args.cache.with_name("yamnet_cache.npz"),
            results_dir=args.results_dir / "yamnet",
            seed=args.seed,
        )
        return 0

    if args.cnn:
        run_cnn(
            recordings,
            cache_path=args.cache.with_name("spectrogram_cache.npz"),
            results_dir=args.results_dir / "cnn",
            seed=args.seed,
        )
        return 0

    if args.diagnostics:
        run_diagnostics(
            recordings,
            cache_path=args.cache,
            results_dir=args.results_dir / "diagnostics",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    sequences = prepare_features(
        recordings,
        args.cache,
        feature_config=FeatureConfig(),
        vad_config=VadConfig(),
    )
    if args.one_cat:
        run_one_cat(
            sequences,
            recordings,
            results_dir=args.results_dir / "one-cat",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    if args.cross_breed:
        run_cross_breed(
            sequences,
            recordings,
            results_dir=args.results_dir / "cross-breed",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    if args.hmm_grid:
        run_hmm_state_mix(
            sequences,
            recordings,
            results_dir=args.results_dir / "hmm-state-mix",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    if args.svm_grid:
        run_svm_c_gamma(
            sequences,
            recordings,
            results_dir=args.results_dir / "svm-c-gamma",
            seed=args.seed,
        )
        return 0

    if args.baselines_only:
        run_default_baselines(
            sequences,
            recordings,
            results_dir=args.results_dir / "default-baselines",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    if args.modulation:
        run_modulation_ablation(
            sequences,
            recordings,
            results_dir=args.results_dir / "modulation",
            n_jobs=args.n_jobs,
            seed=args.seed,
        )
        return 0

    if args.search:
        handle_sequences = handle_cut_features(
            recordings, args.cache.with_name("features_cache_handles.npz")
        )
        run_search(
            sequences,
            recordings,
            search_dir=args.results_dir / "search",
            n_jobs=args.n_jobs,
            seed=args.seed,
            handle_sequences=handle_sequences,
        )
        return 0

    if args.quick:
        model_config = quick_model_config(n_jobs=args.n_jobs, seed=args.seed)
    else:
        model_config = ModelConfig(n_jobs=args.n_jobs, seed=args.seed)
    if args.paper_settings:
        results_dir = args.results_dir / "paper-settings"
        baseline_config = model_config
    else:
        results_dir = args.results_dir
        baseline_config = default_baseline_config(n_jobs=args.n_jobs, seed=args.seed)
    evaluate(
        sequences,
        recordings,
        results_dir=results_dir,
        group_by_cat=args.group_by_cat,
        model_config=model_config,
        baseline_config=baseline_config,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
