"""Fast HPSS (Harmonic-Percussive Source Separation) & sharp transient onset extraction."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, stft


@dataclass
class OnsetFeatures:
    env_sr: float
    kick_env: np.ndarray           # 35–140 Hz smoothed kick energy
    kick_onset: np.ndarray         # Sharp low-end onset
    perc_flux: np.ndarray          # Sharp HPSS full-band percussive transient flux (zero sub-tail lag)
    combined_onset: np.ndarray     # High-contrast onset curve for tempo & offset
    first_sound_ms: float          # First significant audible transient (ms)
    waveform_peaks: list[float]    # Downsampled waveform amplitude for visualization


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mx = np.max(np.abs(x))
    return x / mx if mx > 1e-12 else x


def _local_adaptive_threshold(x: np.ndarray, win_frames: int) -> np.ndarray:
    """Subtract local moving average so only crisp transient peaks remain above zero."""
    if win_frames < 3:
        return np.maximum(0.0, x)
    kernel = np.ones(win_frames, dtype=np.float64) / float(win_frames)
    local_mean = np.convolve(x, kernel, mode="same")
    return np.maximum(0.0, x - local_mean * 1.15)


def detect_first_significant_sound_ms(audio: np.ndarray, sr: int) -> float:
    """Detect the first significant audible transient in milliseconds."""
    win = max(1, int(0.004 * sr))  # 4ms RMS window
    rms = np.sqrt(np.convolve(audio ** 2, np.ones(win) / win, mode="same"))
    peak_rms = float(np.max(rms))
    if peak_rms <= 1e-12:
        return 0.0

    # Find first point reaching 4% of peak RMS, then walk back to true attack start (~0.8%)
    idx = np.where(rms >= peak_rms * 0.04)[0]
    if idx.size == 0:
        return 0.0
    first_idx = int(idx[0])
    low_thresh = peak_rms * 0.008
    while first_idx > 0 and rms[first_idx] > low_thresh:
        first_idx -= 1
    return round(first_idx * 1000.0 / sr, 1)


def extract_onset_features(audio: np.ndarray, sr: int, target_env_sr: float = 500.0) -> OnsetFeatures:
    """Extract sharp HPSS percussive spectral flux + kick onset without sub-bass tail lag."""
    # 1. Low-frequency kick band (35–140 Hz)
    sos_kick = butter(4, [35.0 / (sr / 2.0), 140.0 / (sr / 2.0)], btype="band", output="sos")
    kick_sig = sosfiltfilt(sos_kick, audio)

    win_samples = max(1, int(0.010 * sr))
    kick_energy = np.convolve(kick_sig ** 2, np.ones(win_samples) / win_samples, mode="same")

    ds_factor = max(1, int(round(sr / target_env_sr)))
    kick_env = kick_energy[::ds_factor]
    env_sr = sr / float(ds_factor)

    # Raw positive derivative (no noise-boosting log1p(100*x))
    raw_kick_onset = np.maximum(0.0, np.diff(kick_env, prepend=kick_env[0]))
    kick_onset = _normalize(_local_adaptive_threshold(raw_kick_onset, int(0.18 * env_sr)))

    # 2. Fast HPSS on 22.05kHz STFT with fine 5.8ms hop (nperseg=512, hop=128) for exact attack timing
    audio_half = audio[::2]
    sr_half = sr / 2.0
    nperseg = 512
    noverlap = 384  # hop = 128 (~5.8 ms)
    f, t, Zxx = stft(audio_half, fs=sr_half, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(Zxx).astype(np.float32)

    # Mild log compression for HPSS separation
    log_mag = np.log1p(5.0 * mag)

    # Horizontal median -> harmonic; Vertical median -> percussive
    H = median_filter(log_mag, size=(1, 13))
    P = median_filter(log_mag, size=(11, 1))
    eps = np.float32(1e-10)
    perc_mask = (P * P) / (H * H + P * P + eps)
    perc_spec = log_mag * perc_mask

    # Emphasize transient punch bands (kick punch 60-250Hz, snare/attack 250-3kHz, click 3k-9kHz)
    weights = np.ones_like(f, dtype=np.float32)
    weights[(f >= 60) & (f <= 250)] = 1.8
    weights[(f > 250) & (f <= 3000)] = 1.4
    weights[(f > 3000) & (f <= 9000)] = 1.2
    weighted_perc = perc_spec * weights[:, None]

    # SuperFlux positive spectral difference
    prev_max = np.maximum(weighted_perc[:, :-1], np.roll(weighted_perc[:, :-1], 1, axis=1))
    diff_spec = np.maximum(0.0, weighted_perc[:, 1:] - prev_max)
    raw_flux = np.sum(diff_spec, axis=0).astype(np.float64)
    raw_flux = np.concatenate([[0.0], raw_flux])

    # Interpolate onto env_sr timeline and apply adaptive local threshold to keep crisp spikes
    t_env = np.arange(len(kick_onset)) / env_sr
    # Shift by -hop/2 so flux aligns to rising transient edge rather than frame center
    t_aligned = np.maximum(0.0, t - (128.0 / sr_half) * 0.5)
    perc_interp = np.interp(t_env, t_aligned, raw_flux)
    perc_flux = _normalize(_local_adaptive_threshold(perc_interp, int(0.16 * env_sr)))

    # 3. Combined onset: prioritize sharp perc_flux (zero sub-tail lag) + subtle kick reinforcement
    combined = _normalize(0.75 * perc_flux + 0.25 * kick_onset)

    # 4. First significant audible transient
    first_sound_ms = detect_first_significant_sound_ms(audio, sr)

    # 5. Downsampled waveform envelope (~1200 points) for HTML report canvas
    n_vis = 1200
    chunk = max(1, len(audio) // n_vis)
    trimmed = audio[: chunk * n_vis].reshape(n_vis, chunk)
    wf_peaks = np.max(np.abs(trimmed), axis=1)
    waveform_peaks = [round(float(v), 4) for v in wf_peaks]

    return OnsetFeatures(
        env_sr=env_sr,
        kick_env=_normalize(kick_env),
        kick_onset=kick_onset,
        perc_flux=perc_flux,
        combined_onset=combined,
        first_sound_ms=first_sound_ms,
        waveform_peaks=waveform_peaks,
    )
