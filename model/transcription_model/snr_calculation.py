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

def compute_snr_db(signal: np.ndarray | torch.Tensor, noise: np.ndarray | torch.Tensor) -> float:
    sig_rms = compute_rms(signal)
    noise_rms = compute_rms(noise)
    if noise_rms <= 1e-12:
        return float("inf")
    return 20.0 * math.log10(max(sig_rms, 1e-12) / noise_rms)

def apply_snr_noise_waveform(
    waveform_16k: np.ndarray,
    target_snr_db: float,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Injects zero-mean Gaussian noise onto a 1D waveform to achieve target_snr_db."""
    rng = np.random.default_rng(seed)
    sig = np.asarray(waveform_16k, dtype=np.float32)
    sig_rms = compute_rms(sig)
    if sig_rms <= 1e-12:
        return sig.copy(), float("nan")

    noise_std = sig_rms * (10.0 ** (-target_snr_db / 20.0))
    noise = rng.normal(loc=0.0, scale=noise_std, size=sig.shape).astype(np.float32)
    degraded = sig + noise
    actual_snr = compute_snr_db(sig, noise)
    return degraded, actual_snr
