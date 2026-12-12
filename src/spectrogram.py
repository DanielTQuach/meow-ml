"""Fixed-length log-mel spectrograms for the convolutional network.

Each trimmed clip is center-cropped or center-padded to 2 seconds, then framed
at 25 ms with a 10 ms hop. The mel matrix reuses the HTK filterbank from the
MFCC front end. The top frequency stays at 4 kHz because the files are 8 kHz.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from src.dataset import Recording, VadConfig, load_audio, trim_silence
from src.features import htk_mel_filterbank, recording_token

SAMPLE_RATE = 8000
FRAME_LENGTH = 200
HOP_LENGTH = 80
N_FFT = 512
TARGET_SAMPLES = 16000
FMIN_HZ = 0.0
FMAX_HZ = 4000.0
LOG_EPS = 1e-10


def frame_count_for(n_samples: int) -> int:
    """Number of frames in a waveform of ``n_samples`` at the CNN hop."""

    if n_samples < FRAME_LENGTH:
        return 1
    return 1 + (n_samples - FRAME_LENGTH) // HOP_LENGTH


TARGET_FRAMES = frame_count_for(TARGET_SAMPLES)


@dataclass(frozen=True)
class SpectrogramConfig:
    """Constants for one cached log-mel grid."""

    n_mels: int = 64
    sample_rate: int = SAMPLE_RATE
    frame_length: int = FRAME_LENGTH
    hop_length: int = HOP_LENGTH
    n_fft: int = N_FFT
    target_samples: int = TARGET_SAMPLES
    fmin_hz: float = FMIN_HZ
    fmax_hz: float = FMAX_HZ
    log_eps: float = LOG_EPS

    def hash(self, vad_config: VadConfig) -> str:
        payload = {"spectrogram": asdict(self), "vad": asdict(vad_config)}
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


def fit_length(waveform: NDArray[np.floating], target_samples: int) -> NDArray[np.float64]:
    """Center-crop or center-pad a waveform to ``target_samples``."""

    signal = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if signal.size == target_samples:
        return signal
    if signal.size > target_samples:
        start = (signal.size - target_samples) // 2
        return np.ascontiguousarray(signal[start : start + target_samples])
    pad = target_samples - signal.size
    left = pad // 2
    return np.pad(signal, (left, pad - left))


def _power_spectrogram(waveform: NDArray[np.float64], config: SpectrogramConfig) -> NDArray[np.float64]:
    window = np.hamming(config.frame_length).astype(np.float64)
    n_frames = frame_count_for(waveform.size)
    n_bins = config.n_fft // 2 + 1
    power = np.empty((n_bins, n_frames), dtype=np.float64)
    for index in range(n_frames):
        start = index * config.hop_length
        frame = waveform[start : start + config.frame_length]
        if frame.size < config.frame_length:
            padded = np.zeros(config.frame_length, dtype=np.float64)
            padded[: frame.size] = frame
            frame = padded
        spectrum = np.fft.rfft(frame * window, n=config.n_fft)
        power[:, index] = spectrum.real**2 + spectrum.imag**2
    return power


def log_mel(waveform: NDArray[np.floating], config: SpectrogramConfig | None = None) -> NDArray[np.float64]:
    """Return a ``(n_mels, frames)`` log-mel spectrogram at the fixed length."""

    settings = config or SpectrogramConfig()
    fitted = fit_length(waveform, settings.target_samples)
    power = _power_spectrogram(fitted, settings)
    mel_bank = htk_mel_filterbank(
        settings.sample_rate,
        settings.n_fft,
        settings.n_mels,
        settings.fmin_hz,
        settings.fmax_hz,
    )
    mel = mel_bank @ power
    logged = np.log(np.maximum(mel, 0.0) + settings.log_eps)
    if logged.shape != (settings.n_mels, TARGET_FRAMES):
        raise RuntimeError(f"Expected log-mel {(settings.n_mels, TARGET_FRAMES)}, got {logged.shape}.")
    return logged


def _cache_path(cache_path: Path, n_mels: int) -> Path:
    path = Path(cache_path)
    return path.with_name(f"{path.stem}_m{n_mels}{path.suffix}")


def load_spectrogram_cache(
    cache_path: Path,
    recordings: list[Recording],
    config: SpectrogramConfig,
    vad_config: VadConfig,
) -> NDArray[np.float64] | None:
    """Load ``(clips, mels, frames)`` when the hash and file list still match."""

    path = _cache_path(cache_path, config.n_mels)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["config_hash"]) != config.hash(vad_config):
            return None
        tokens = [str(token) for token in data["tokens"]]
        expected = [recording_token(recording) for recording in recordings]
        if tokens != expected:
            return None
        specs = np.asarray(data["specs"], dtype=np.float64)
    if specs.shape != (len(recordings), config.n_mels, TARGET_FRAMES):
        return None
    return specs


def save_spectrogram_cache(
    cache_path: Path,
    specs: NDArray[np.float64],
    recordings: list[Recording],
    config: SpectrogramConfig,
    vad_config: VadConfig,
) -> None:
    path = _cache_path(cache_path, config.n_mels)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        specs=np.asarray(specs, dtype=np.float32),
        tokens=np.asarray([recording_token(recording) for recording in recordings]),
        config_hash=np.asarray(config.hash(vad_config)),
    )


def prepare_spectrograms(
    recordings: list[Recording],
    cache_path: Path,
    n_mels: int,
    vad_config: VadConfig | None = None,
) -> NDArray[np.float64]:
    """Load a cached log-mel stack, or trim, extract, and store one."""

    activity = vad_config or VadConfig()
    config = SpectrogramConfig(n_mels=n_mels)
    cached = load_spectrogram_cache(cache_path, recordings, config, activity)
    if cached is not None:
        print(f"Loaded {len(cached)} {n_mels}-band spectrograms from {_cache_path(cache_path, n_mels)}")
        return cached
    specs = np.empty((len(recordings), n_mels, TARGET_FRAMES), dtype=np.float64)
    for index, recording in enumerate(tqdm(recordings, desc=f"mel-{n_mels}")):
        audio = load_audio(recording.path, target_sr=activity.sample_rate)
        trimmed = trim_silence(audio, activity)
        specs[index] = log_mel(trimmed, config)
    save_spectrogram_cache(cache_path, specs, recordings, config, activity)
    print(f"Saved {n_mels}-band spectrograms to {_cache_path(cache_path, n_mels)}")
    return specs
