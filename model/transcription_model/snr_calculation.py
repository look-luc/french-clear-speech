import math

import numpy as np
import torch


def compute_rms(x: np.ndarray | torch.Tensor, eps: float = 1e-12) -> float:
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()

    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    mean_sq = float(np.mean(np.square(arr)))
    return math.sqrt(max(mean_sq, eps))

def compute_snr_db(
    signal: np.ndarray | torch.Tensor,
    noise: np.ndarray | torch.Tensor,
) -> float:
    sig_rms = compute_rms(signal)
    noise_rms = compute_rms(noise)
    if noise_rms <= 1e-12:
        return float("inf")
    return 20.0 * math.log10(max(sig_rms, 1e-12) / noise_rms)

def apply_snr_noise_waveform(
    waveform_16k: np.ndarray,
    target_snr_db: float,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """Injects zero-mean Gaussian noise onto a 1D waveform to achieve target_snr_db."""
    if rng is None:
        rng = np.random.default_rng(seed)

    sig = np.asarray(waveform_16k, dtype=np.float32)
    sig_rms = compute_rms(sig)
    if sig_rms <= 1e-12:
        return sig.copy(), float("nan")

    noise_std = sig_rms * (10.0 ** (-float(target_snr_db) / 20.0))
    noise = rng.normal(loc=0.0, scale=noise_std, size=sig.shape).astype(np.float32)
    degraded = sig + noise
    actual_snr = compute_snr_db(sig, noise)
    return degraded, actual_snr

def apply_snr_to_audio_collection(
    audio_data: np.ndarray | list[np.ndarray] | dict[str, np.ndarray],
    target_snr_db: float | None,
    seed: int | None = 42,
):
    """Applies target_snr_db per 1D waveform across a single array, list, or dict."""
    if target_snr_db is None:
        return audio_data

    rng = np.random.default_rng(seed)

    if isinstance(audio_data, dict):
        return {
            name: apply_snr_noise_waveform(wf, target_snr_db, rng=rng)[0]
            for name, wf in audio_data.items()
        }

    if isinstance(audio_data, list):
        return [
            apply_snr_noise_waveform(wf, target_snr_db, rng=rng)[0]
            for wf in audio_data
        ]

    arr = np.asarray(audio_data, dtype=np.float32)
    if arr.ndim == 1:
        noisy_wf, _ = apply_snr_noise_waveform(arr, target_snr_db, rng=rng)
        return noisy_wf

    # For 2D batch arrays (batch, samples), apply per utterance along axis 0
    return np.stack(
        [apply_snr_noise_waveform(wf, target_snr_db, rng=rng)[0] for wf in arr],
        axis=0,
    )
