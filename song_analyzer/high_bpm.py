"""High-BPM Analysis Engine (200–3000 BPM) for Speedcore / Splittercore / Extratone / Hybrid Gimmick tracks.

Zero new dependencies — pure NumPy + SciPy DSP:
  1. Native 44.1 kHz decoding (no 22.05 kHz downsampling) to preserve sub-millisecond kick transients.
  2. Dual-band sub-ms RMS + transient envelopes (hop=32, ~0.7256 ms / 1378.125 Hz):
     - Mid band: 60–4000 Hz (kick body + click).
     - High band: 4000–12000 Hz (hi-hat / sharp click transients surviving supersaw brickwall limiting;
       auto-skipped if sample rate is insufficient or high-band energy is negligible).
  3. Fast dual-scale modulation spectrum scan (n_fft=16384 for sliding windows):
     - Primary 2.0 s window (hop 0.5 s) across [min_bpm, max_bpm], picking higher-SNR band per window.
     - Agile 1.0 s short window (hop 0.25 s) across [900, max_bpm] to catch 2–4 s Extratone bursts.
  4. Long-baseline full-segment BPM refinement + 1/2x / 1x / 2x pulse fill-rate disambiguation +
     sub-millisecond phase-folding offset estimation -> standard osu! TimingPoints.
  5. Quality gating, single-pass residual re-check on high-p85 (>120 ms) non-silent V2 bad segments
     (no recursion, min 1.5 s, strict p85 <= 35 ms acceptance), strict non-overlapping timeline,
     monotonic redlines, and explicit low_confidence / short break tagging.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt

from .audio_io import AudioInfo, load_audio
from .tempo_v2 import TempoSegment, TimingPoint, VariableTempoResult, tag_same_pulse_layers


HIGH_BPM_HOP = 32
HIGH_BPM_DEFAULT_SR = 44100
DEFAULT_WIN_NFFT = 16384
_HANN_CACHE: dict[int, np.ndarray] = {}


def _get_hann(n: int) -> np.ndarray:
    w = _HANN_CACHE.get(n)
    if w is None:
        w = np.hanning(n)
        if len(_HANN_CACHE) < 16:
            _HANN_CACHE[n] = w
    return w


def _fast_median_1d(a: np.ndarray) -> float:
    """Bit-identical to float(np.median(a)) for 1D arrays without _ureduce dispatch overhead."""
    n = a.size
    if n == 0:
        return 0.0
    mid = n // 2
    if n & 1:
        return float(np.partition(a, mid)[mid])
    p = np.partition(a, (mid - 1, mid))
    return 0.5 * (float(p[mid - 1]) + float(p[mid]))


def _fast_p99_1d(a: np.ndarray) -> float:
    """Bit-identical to float(np.percentile(a, 99)) for 1D arrays without _ureduce dispatch overhead."""
    n = a.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(a[0])
    pos = 0.99 * (n - 1)
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    if lo == hi:
        return float(np.partition(a, lo)[lo])
    p = np.partition(a, (lo, hi))
    return float(p[lo]) + frac * (float(p[hi]) - float(p[lo]))


@dataclass
class HighBpmSegment:
    start_sec: float
    end_sec: float
    bpm: float
    snr: float
    offset_ms: float
    p85_ms: float = 0.0
    beat_count: int = 0
    fill_rate: float = 0.0
    band: str = "mid"  # "mid" (60-4000Hz) or "high" (4000-12000Hz)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HighBpmResult:
    min_bpm: float
    max_bpm: float
    env_sr: float
    segments: list[HighBpmSegment]
    timing_points: list[TimingPoint]
    window_times_sec: list[float]
    window_bpms: list[float]
    window_snrs: list[float]
    peak_bpm: float
    dominant_bpm: float
    notes: list[str]
    high_band_active: bool = False

    def to_dict(self) -> dict:
        return {
            "min_bpm": self.min_bpm,
            "max_bpm": self.max_bpm,
            "env_sr": round(self.env_sr, 4),
            "high_band_active": self.high_band_active,
            "segments": [s.to_dict() for s in self.segments],
            "timing_points": [tp.to_dict() for tp in self.timing_points],
            "window_times_sec": self.window_times_sec,
            "window_bpms": self.window_bpms,
            "window_snrs": self.window_snrs,
            "peak_bpm": self.peak_bpm,
            "dominant_bpm": self.dominant_bpm,
            "notes": self.notes,
        }


def _band_subms_envelope(
    y: np.ndarray,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    hop: int = HIGH_BPM_HOP,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Compute (mod_env, transient_env, env_sr, raw_band_rms, rms_norm, diff_norm) for a single frequency band."""
    nyq = sr * 0.5
    lo = max(20.0, lo_hz) / nyq
    hi = min(0.95, hi_hz / nyq)
    sos = butter(4, [lo, hi], btype="band", output="sos")

    if len(y) > 30:
        y_filt = sosfiltfilt(sos, y)
    else:
        y_filt = y

    raw_band_rms = float(np.sqrt(np.mean(y_filt * y_filt))) if y_filt.size else 0.0
    rect = np.abs(y_filt)
    n_frames = len(rect) // hop
    env_sr = sr / float(hop)
    if n_frames < 8:
        empty = np.zeros(max(1, n_frames), dtype=np.float64)
        return empty, empty, env_sr, raw_band_rms, empty, empty

    frames = rect[: n_frames * hop].reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames * frames, axis=1))
    diff_env = np.maximum(0.0, np.diff(rms_env, prepend=rms_env[0]))

    rms_scale = float(np.percentile(rms_env, 99)) + 1e-12
    diff_scale = float(np.percentile(diff_env, 99)) + 1e-12
    rms_norm = rms_env / rms_scale
    diff_norm = diff_env / diff_scale

    mod_env = 0.35 * rms_norm + 0.65 * diff_norm
    transient_env = 0.15 * rms_norm + 0.85 * diff_norm
    return mod_env, transient_env, env_sr, raw_band_rms, rms_norm, diff_norm


def compute_subms_envelope(
    audio: np.ndarray,
    sr: int = HIGH_BPM_DEFAULT_SR,
    hop: int = HIGH_BPM_HOP,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract primary 60–4000 Hz sub-millisecond modulation & transient envelopes."""
    y = np.asarray(audio, dtype=np.float64)
    mod_env, tr_env, env_sr, _, _, _ = _band_subms_envelope(y, sr, 60.0, 4000.0, hop=hop)
    return mod_env, tr_env, env_sr


def _compute_three_band_energy_curve(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop: int = 4096,
) -> dict:
    """Compute lightweight 3-band spectral power prefix sums: sub (60-180Hz), mid (180-4000Hz), hi (4000-12000Hz)."""
    sig = np.asarray(y, dtype=np.float32)
    if sig.size < n_fft:
        z = np.zeros(1, dtype=np.float64)
        return {"sub_cs": z, "mid_cs": z, "hi_cs": z, "n_frames": 0, "frame_sr": sr / float(hop)}

    n_frames = 1 + (sig.size - n_fft) // hop
    stride = sig.strides[0]
    frames = np.lib.stride_tricks.as_strided(sig, shape=(n_frames, n_fft), strides=(hop * stride, stride))
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    m_sub = (freqs >= 60.0) & (freqs < 180.0)
    m_mid = (freqs >= 180.0) & (freqs < 4000.0)
    hi_top = min(12000.0, sr * 0.48)
    m_hi = (freqs >= 4000.0) & (freqs <= hi_top)

    e_sub = np.sum(spec[:, m_sub], axis=1, dtype=np.float64) if np.any(m_sub) else np.zeros(n_frames, dtype=np.float64)
    e_mid = np.sum(spec[:, m_mid], axis=1, dtype=np.float64) if np.any(m_mid) else np.zeros(n_frames, dtype=np.float64)
    e_hi = np.sum(spec[:, m_hi], axis=1, dtype=np.float64) if np.any(m_hi) else np.zeros(n_frames, dtype=np.float64)

    return {
        "sub_cs": np.concatenate(([0.0], np.cumsum(e_sub))),
        "mid_cs": np.concatenate(([0.0], np.cumsum(e_mid))),
        "hi_cs": np.concatenate(([0.0], np.cumsum(e_hi))),
        "n_frames": n_frames,
        "frame_sr": sr / float(hop),
    }


def _window_has_broadband_percussion(
    band3: Optional[dict],
    t0: float,
    t1: float,
    sub_mid_min: float = 0.12,
    hi_mid_min: float = 0.02,
) -> bool:
    """Reject pure mid-band drumless melody/pad windows (sub/mid < 0.12 AND hi/mid < 0.02)."""
    if not band3:
        return True
    n_frames = int(band3.get("n_frames", 0))
    frame_sr = float(band3.get("frame_sr", 0.0))
    if n_frames <= 0 or frame_sr <= 0.0:
        return True

    i0 = max(0, min(n_frames - 1, int(math.ceil(t0 * frame_sr))))
    i1 = max(i0 + 1, min(n_frames, int(math.floor(t1 * frame_sr))))
    mid_e = float(band3["mid_cs"][i1] - band3["mid_cs"][i0])
    if mid_e <= 1e-12:
        return False
    sub_e = float(band3["sub_cs"][i1] - band3["sub_cs"][i0])
    hi_e = float(band3["hi_cs"][i1] - band3["hi_cs"][i0])
    return (sub_e / mid_e >= sub_mid_min) or (hi_e / mid_e >= hi_mid_min)


def probe_midband_modulation(
    y: np.ndarray,
    sr: int = HIGH_BPM_DEFAULT_SR,
    n_fft: int = DEFAULT_WIN_NFFT,
) -> dict:
    """Lightweight pre-probe (~50–150 ms) on already-decoded mono audio to detect ultra-high-BPM modulation.

    Bandpass filters 180–4000 Hz -> hop=64 short-frame RMS + positive-diff envelope ->
    1–70 Hz (60–4200 BPM) modulation spectrum (n_fft=16384) across active 4s windows.
    Applies 3-band broadband percussion gating and requires >=2 clustered windows (±6%) to prevent single-window hijack.

    Returns:
        {"mid_top_bpm": float, "mid_top_snr": float, "elapsed_ms": float}
    """
    t_start = time.perf_counter()
    sig = np.asarray(y, dtype=np.float32)
    if sig.size < sr * 2:
        return {"mid_top_bpm": 0.0, "mid_top_snr": 0.0, "elapsed_ms": 0.0}

    nyq = sr * 0.5
    lo = max(20.0, 180.0) / nyq
    hi = min(0.95, 4000.0 / nyq)
    sos = butter(4, [lo, hi], btype="band", output="sos")
    y_filt = sosfilt(sos, sig)
    band3 = _compute_three_band_energy_curve(sig, sr)

    hop = 64
    n_frames = len(y_filt) // hop
    env_sr = sr / float(hop)
    if n_frames < 128:
        return {"mid_top_bpm": 0.0, "mid_top_snr": 0.0, "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1)}

    frames = np.abs(y_filt[: n_frames * hop]).reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float64)
    diff_env = np.maximum(0.0, np.diff(rms_env, prepend=rms_env[0]))
    rms_scale = float(np.percentile(rms_env, 99)) + 1e-12
    diff_scale = float(np.percentile(diff_env, 99)) + 1e-12
    env = 0.35 * (rms_env / rms_scale) + 0.65 * (diff_env / diff_scale)

    global_rms = float(np.sqrt(np.mean(env * env))) + 1e-12
    win_n = min(len(env), max(256, int(round(4.0 * env_sr))))
    hop_n = max(128, int(round(2.0 * env_sr)))
    hann = np.hanning(win_n)

    fft_len = max(n_fft, 1 << int(math.ceil(math.log2(max(2, win_n * 2)))))
    df = env_sr / float(fft_len)
    i_lo = max(1, int(math.floor(1.0 / df)))
    i_hi = min(fft_len // 2 - 1, int(math.ceil(70.0 / df)))
    low_hi_idx = min(i_hi, int(math.ceil(6.0 / df)))  # 60–360 BPM normal beat band

    high_hits: list[tuple[float, float]] = []  # (bpm, snr) for strong >= 700 BPM dominant peaks
    normal_hits: list[tuple[float, float]] = []

    pos = 0
    while pos + win_n <= len(env):
        seg = env[pos : pos + win_n]
        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if seg_rms >= global_rms * 0.35:
            t0 = pos / env_sr
            t1 = (pos + win_n) / env_sr
            x = (seg - float(np.mean(seg))) * hann
            mag = np.abs(np.fft.rfft(x, n=fft_len))
            band = mag[i_lo : i_hi + 1]
            noise_floor = float(np.median(band)) + 1e-12
            pk_rel = int(np.argmax(band))
            pk_idx = i_lo + pk_rel
            pk_val = float(mag[pk_idx])
            snr = pk_val / noise_floor
            pk_freq = _parabolic_peak_freq(mag, pk_idx, df)
            pk_bpm = pk_freq * 60.0

            low_peak = float(np.max(mag[i_lo : low_hi_idx + 1])) + 1e-12
            if pk_bpm >= 700.0 and snr >= 8.0 and pk_val >= low_peak * 1.15:
                if _window_has_broadband_percussion(band3, t0, t1):
                    high_hits.append((pk_bpm, snr))
            elif snr >= 4.0:
                normal_hits.append((pk_bpm, snr))
        pos += hop_n

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    # Require >= 2 frequency-clustered windows (±6% tolerance) to prevent single-window hijacking
    clustered_high_hits: list[tuple[float, float]] = []
    if len(high_hits) >= 2:
        for bpm_i, snr_i in high_hits:
            if sum(1 for b, _ in high_hits if abs(b - bpm_i) / max(1.0, bpm_i) <= 0.06) >= 2:
                clustered_high_hits.append((bpm_i, snr_i))

    if clustered_high_hits:
        best_bpm, best_snr = max(clustered_high_hits, key=lambda item: item[1])
        return {"mid_top_bpm": round(best_bpm, 2), "mid_top_snr": round(best_snr, 2), "elapsed_ms": elapsed_ms}
    if normal_hits:
        best_bpm, best_snr = max(normal_hits, key=lambda item: item[1])
        return {"mid_top_bpm": round(best_bpm, 2), "mid_top_snr": round(best_snr, 2), "elapsed_ms": elapsed_ms}
    return {"mid_top_bpm": 0.0, "mid_top_snr": 0.0, "elapsed_ms": elapsed_ms}


def compute_dual_band_envelopes(
    audio: np.ndarray,
    sr: int = HIGH_BPM_DEFAULT_SR,
    hop: int = HIGH_BPM_HOP,
) -> dict:
    """Compute dual-band sub-ms envelopes: mid (60–4000 Hz) + high (4000–12000 Hz, if valid)."""
    y = np.asarray(audio, dtype=np.float64)
    mid_mod, mid_tr, env_sr, mid_rms, mid_rms_env, mid_diff_env = _band_subms_envelope(
        y, sr, 60.0, 4000.0, hop=hop
    )

    hi_mod: Optional[np.ndarray] = None
    hi_tr: Optional[np.ndarray] = None
    hi_rms_env: Optional[np.ndarray] = None
    hi_diff_env: Optional[np.ndarray] = None
    # High band requires Nyquist > 12.6 kHz (sr >= 26000) and meaningful high-frequency energy
    if sr >= 26000:
        cand_mod, cand_tr, _, hi_rms, cand_rms_env, cand_diff_env = _band_subms_envelope(
            y, sr, 4000.0, 12000.0, hop=hop
        )
        if mid_rms > 1e-9 and (hi_rms / mid_rms) >= 0.015:
            hi_mod = cand_mod
            hi_tr = cand_tr
            hi_rms_env = cand_rms_env
            hi_diff_env = cand_diff_env

    band3 = _compute_three_band_energy_curve(y, sr)

    return {
        "mid_mod": mid_mod,
        "mid_tr": mid_tr,
        "mid_rms": mid_rms_env,
        "mid_diff": mid_diff_env,
        "hi_mod": hi_mod,
        "hi_tr": hi_tr,
        "hi_rms": hi_rms_env,
        "hi_diff": hi_diff_env,
        "band3": band3,
        "env_sr": env_sr,
        "high_band_active": hi_mod is not None,
    }


def _parabolic_peak_freq(mag: np.ndarray, pk_idx: int, df: float) -> float:
    """3-point parabolic interpolation around FFT bin pk_idx."""
    if pk_idx <= 0 or pk_idx >= len(mag) - 1:
        return pk_idx * df
    y_l = float(mag[pk_idx - 1])
    y_c = float(mag[pk_idx])
    y_r = float(mag[pk_idx + 1])
    denom = y_l - 2.0 * y_c + y_r
    if abs(denom) <= 1e-12:
        delta = 0.0
    else:
        delta = 0.5 * (y_l - y_r) / denom
        delta = max(-0.5, min(0.5, delta))
    return (pk_idx + delta) * df


def _local_peak_in_band(mag: np.ndarray, center_idx: int, radius: int = 3) -> tuple[int, float]:
    lo = max(1, center_idx - radius)
    hi = min(len(mag) - 1, center_idx + radius + 1)
    if hi <= lo:
        return center_idx, float(mag[min(len(mag) - 1, max(0, center_idx))])
    rel = int(np.argmax(mag[lo:hi]))
    idx = lo + rel
    return idx, float(mag[idx])


def _estimate_window_bpm(
    seg: np.ndarray,
    env_sr: float,
    min_bpm: float,
    max_bpm: float,
    n_fft: int = DEFAULT_WIN_NFFT,
) -> tuple[float, float, bool]:
    """Estimate BPM and SNR for a single modulation-envelope window."""
    n = len(seg)
    if n < 32:
        return 0.0, 0.0, False

    x = (seg - float(np.mean(seg))) * _get_hann(n)
    fft_len = max(n_fft, 1 << int(math.ceil(math.log2(max(2, n * 2)))))
    mag = np.abs(np.fft.rfft(x, n=fft_len))
    df = env_sr / float(fft_len)

    f_lo = max(0.5, min_bpm / 60.0)
    f_hi = min(env_sr * 0.45, max_bpm / 60.0)
    i_lo = max(1, int(math.floor(f_lo / df)))
    i_hi = min(len(mag) - 2, int(math.ceil(f_hi / df)))
    if i_hi <= i_lo + 4:
        return 0.0, 0.0, False

    band_mag = mag[i_lo : i_hi + 1]
    band_len = len(band_mag)
    global_noise_floor = _fast_median_1d(band_mag) + 1e-12

    # Split [min_bpm, max_bpm] into BAND_COUNT=4 equal sub-bands and take min(local_median, global_median)
    # so 2000+ BPM high-frequency roll-off is not penalized while 900-1600 BPM bands are never over-penalized.
    BAND_COUNT = 4
    edges = np.linspace(i_lo, i_hi + 1, BAND_COUNT + 1, dtype=np.int32)
    sub_floors: list[float] = []
    for b_idx in range(BAND_COUNT):
        s_i = int(edges[b_idx])
        e_i = int(edges[b_idx + 1])
        if e_i > s_i:
            local_med = _fast_median_1d(mag[s_i:e_i]) + 1e-12
            sub_floors.append(min(local_med, global_noise_floor))
        else:
            sub_floors.append(global_noise_floor)

    def _local_noise_floor(bin_idx: int) -> float:
        rel = max(0, min(band_len - 1, bin_idx - i_lo))
        b_idx = min(BAND_COUNT - 1, (rel * BAND_COUNT) // max(1, band_len))
        return sub_floors[b_idx]

    bins = np.arange(i_lo, i_hi + 1, dtype=np.int32)
    b2 = np.minimum(len(mag) - 1, bins * 2)
    b3 = np.minimum(len(mag) - 1, bins * 3)
    m1 = mag[bins]
    m2 = mag[b2]
    m3 = mag[b3]
    hps_score = m1 * (1.0 + 0.30 * np.minimum(1.5, m2 / (m1 + 1e-12)) + 0.18 * np.minimum(1.5, m3 / (m1 + 1e-12)))

    rel_pk = int(np.argmax(hps_score))
    pk_idx = i_lo + rel_pk
    pk_val = float(mag[pk_idx])

    for div in (2, 3):
        sub_center = int(round(pk_idx / float(div)))
        if sub_center >= i_lo:
            sub_idx, sub_val = _local_peak_in_band(mag, sub_center, radius=max(2, int(round(0.08 / df))))
            sub_snr = sub_val / _local_noise_floor(sub_idx)
            if div == 2 and sub_val >= 0.48 * pk_val and sub_snr >= 4.5:
                pk_idx = sub_idx
                pk_val = sub_val
                break
            if div == 3 and sub_val >= 0.52 * pk_val and sub_snr >= 4.5:
                _, two_thirds_val = _local_peak_in_band(
                    mag, int(round(sub_idx * 2)), radius=max(2, int(round(0.08 / df)))
                )
                if two_thirds_val >= 0.35 * pk_val:
                    pk_idx = sub_idx
                    pk_val = sub_val
                    break

    snr = pk_val / _local_noise_floor(pk_idx)
    exact_freq = _parabolic_peak_freq(mag, pk_idx, df)
    exact_bpm = exact_freq * 60.0

    low_hi_hz = min(f_lo, 4.8)
    if low_hi_hz > 1.2 and exact_freq > low_hi_hz:
        l_lo = max(1, int(math.floor(1.0 / df)))
        l_hi = min(i_lo, int(math.ceil(low_hi_hz / df)))
        if l_hi > l_lo + 2:
            low_band = mag[l_lo : l_hi + 1]
            low_pk_rel = int(np.argmax(low_band))
            low_pk_idx = l_lo + low_pk_rel
            low_pk_val = float(mag[low_pk_idx])
            low_freq = _parabolic_peak_freq(mag, low_pk_idx, df)
            if low_freq >= 1.0:
                ratio = exact_freq / low_freq
                nearest_int = round(ratio)
                is_harmonic_of_low = (2 <= nearest_int <= 8) and (abs(ratio - nearest_int) / nearest_int < 0.04)
                if is_harmonic_of_low and pk_val < low_pk_val * 1.15:
                    return round(exact_bpm, 2), round(snr, 2), False
                if low_pk_val > pk_val * 1.85:
                    return round(exact_bpm, 2), round(snr, 2), False

    return round(exact_bpm, 2), round(snr, 2), True


def _is_percussive_window(
    mod_seg: Optional[np.ndarray],
    global_mod_rms: float,
    rms_seg: Optional[np.ndarray] = None,
    diff_seg: Optional[np.ndarray] = None,
    global_diff_rms: float = 0.0,
    energy_ratio_min: float = 0.35,
    has_broadband: bool = True,
) -> bool:
    """Filter out quiet or drumless piano/vocal/synth pad interludes whose pitch beating mimics 1500–3000 BPM."""
    if not has_broadband:
        return False
    if mod_seg is None or len(mod_seg) < 32:
        return False
    mod_rms = float(np.sqrt(np.mean(mod_seg * mod_seg)))
    if mod_rms < global_mod_rms * energy_ratio_min:
        return False

    if diff_seg is not None and len(diff_seg) == len(mod_seg):
        diff_rms = float(np.sqrt(np.mean(diff_seg * diff_seg)))
        if global_diff_rms > 1e-12 and diff_rms < global_diff_rms * 0.30:
            return False
        diff_crest = _fast_p99_1d(diff_seg) / (diff_rms + 1e-12)
        if diff_crest < 2.80:
            return False
        if rms_seg is not None and len(rms_seg) == len(mod_seg):
            rms_mean = float(np.mean(rms_seg)) + 1e-12
            rms_mod_depth = float(np.std(rms_seg)) / rms_mean
            if rms_mod_depth < 0.35:
                return False
    else:
        mod_crest = _fast_p99_1d(mod_seg) / (mod_rms + 1e-12)
        if mod_crest < 2.40:
            return False

    return True


def _estimate_dual_band_window(
    mid_seg: Optional[np.ndarray],
    hi_seg: Optional[np.ndarray],
    env_sr: float,
    min_bpm: float,
    max_bpm: float,
    n_fft: int = DEFAULT_WIN_NFFT,
) -> tuple[float, float, bool, str]:
    """Compare mid (60-4000Hz) and high (4000-12000Hz) modulation spectra; pick higher-SNR valid result."""
    has_mid = mid_seg is not None and len(mid_seg) >= 32
    has_hi = hi_seg is not None and len(hi_seg) >= 32
    if not has_mid and not has_hi:
        return 0.0, 0.0, False, "mid"
    if not has_mid:
        h_bpm, h_snr, h_ok = _estimate_window_bpm(hi_seg, env_sr, min_bpm, max_bpm, n_fft=n_fft)
        return h_bpm, h_snr, h_ok, "high"

    m_bpm, m_snr, m_ok = _estimate_window_bpm(mid_seg, env_sr, min_bpm, max_bpm, n_fft=n_fft)
    if not has_hi:
        return m_bpm, m_snr, m_ok, "mid"

    h_bpm, h_snr, h_ok = _estimate_window_bpm(hi_seg, env_sr, min_bpm, max_bpm, n_fft=n_fft)
    if h_ok and (not m_ok or h_snr > m_snr):
        return h_bpm, h_snr, True, "high"
    return m_bpm, m_snr, m_ok, "mid"


def _phase_fold_stats(
    transient_env: np.ndarray,
    env_sr: float,
    start_sec: float,
    end_sec: float,
    bpm: float,
    sharpness_only: bool = False,
) -> tuple[float, float, int, float, float]:
    """Compute (offset_ms, p85_ms, beat_count, fill_rate, comb_sharpness) via sub-ms phase folding."""
    i0 = max(0, int(round(start_sec * env_sr)))
    i1 = min(len(transient_env), int(round(end_sec * env_sr)))
    seg = transient_env[i0:i1]
    period_sec = 60.0 / max(1.0, bpm)
    beat_count = max(1, int(round((end_sec - start_sec) / period_sec)))

    if len(seg) < 8:
        return round(start_sec * 1000.0, 2), 0.0, beat_count, 0.0, 0.0

    t_frames = (i0 + np.arange(len(seg), dtype=np.float64) + 0.5) / env_sr
    n_bins = int(np.clip(round(period_sec * env_sr * 2.0), 32, 512))
    bin_idx = np.floor(((t_frames % period_sec) / period_sec) * n_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    phase_hist = np.bincount(bin_idx, weights=np.maximum(0.0, seg), minlength=n_bins).astype(np.float64)

    sigma_sec = min(0.0012, period_sec * 0.06)
    sigma_bins = max(0.6, (sigma_sec / period_sec) * n_bins)
    rad = min(n_bins // 4, max(2, int(math.ceil(3.0 * sigma_bins))))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / sigma_bins) ** 2)
    kern /= float(np.sum(kern))
    padded = np.concatenate([phase_hist[-rad:], phase_hist, phase_hist[:rad]])
    smooth_hist = np.convolve(padded, kern, mode="valid")

    pk = int(np.argmax(smooth_hist))
    y_l = float(smooth_hist[(pk - 1) % n_bins])
    y_c = float(smooth_hist[pk])
    y_r = float(smooth_hist[(pk + 1) % n_bins])
    denom = y_l - 2.0 * y_c + y_r
    delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
    delta = max(-0.5, min(0.5, delta))

    mean_h = float(np.mean(smooth_hist)) + 1e-12
    comb_sharpness = y_c / mean_h

    if sharpness_only:
        return 0.0, 0.0, beat_count, 0.0, comb_sharpness

    phase_frac = ((pk + 0.5 + delta) % n_bins) / float(n_bins)
    phase_sec = phase_frac * period_sec

    k0 = math.ceil((start_sec - phase_sec) / period_sec)
    aligned_start = max(0.0, k0 * period_sec + phase_sec)
    offset_ms = round(aligned_start * 1000.0, 2)

    nz = seg[seg > 0]
    p85_ms = 0.0
    fill_rate = 0.0
    if nz.size >= 8:
        slot_thresh = float(np.median(seg) + 0.35 * np.std(seg))
        n_slots = max(1, int(math.floor((end_sec - aligned_start) / period_sec)) + 1)
        half_tol_frames = max(1, int(round(0.25 * period_sec * env_sr)))
        local_max = maximum_filter1d(seg, size=2 * half_tol_frames + 1, mode="constant", cval=-np.inf)
        t_beats = aligned_start + np.arange(n_slots, dtype=np.float64) * period_sec
        valid_t = t_beats <= end_sec
        c_idx = np.rint(t_beats[valid_t] * env_sr).astype(np.int64) - i0
        in_bounds = (c_idx >= 0) & (c_idx < len(seg))
        hits = int(np.count_nonzero(local_max[c_idx[in_bounds]] >= slot_thresh))
        fill_rate = round(hits / float(max(1, n_slots)), 3)

        pk_thresh = float(np.percentile(nz, 70))
        min_dist = max(1, int(round(period_sec * env_sr * 0.55)))
        peaks, _ = find_peaks(seg, height=pk_thresh, distance=min_dist)
        if len(peaks) >= 4:
            pk_times = t_frames[peaks]
            phase_err = ((pk_times - aligned_start + 0.5 * period_sec) % period_sec) - 0.5 * period_sec
            p85_ms = round(float(np.percentile(np.abs(phase_err) * 1000.0, 85)), 2)

    return offset_ms, p85_ms, beat_count, fill_rate, comb_sharpness


def _refine_segment_bpm_long_baseline(
    mod_env: np.ndarray,
    transient_env: np.ndarray,
    env_sr: float,
    start_sec: float,
    end_sec: float,
    rough_bpm: float,
    min_bpm: float,
    max_bpm: float,
) -> tuple[float, float, float, int, float]:
    """Long-baseline full-segment BPM refinement + 1/2x / 1x / 2x pulse fill-rate disambiguation."""
    i0 = max(0, int(round(start_sec * env_sr)))
    i1 = min(len(mod_env), int(round(end_sec * env_sr)))
    seg = mod_env[i0:i1]

    if len(seg) < int(0.8 * env_sr):
        off, p85, cnt, fill, _ = _phase_fold_stats(transient_env, env_sr, start_sec, end_sec, rough_bpm)
        return round(rough_bpm, 2), off, p85, cnt, fill

    x = (seg - float(np.mean(seg))) * np.hanning(len(seg))
    n_fft = max(65536, 1 << int(math.ceil(math.log2(len(x) * 4))))
    mag = np.abs(np.fft.rfft(x, n=n_fft))
    df = env_sr / float(n_fft)

    def _fft_peak_near(target_bpm: float, tol: float = 0.045) -> tuple[float, float]:
        f_c = target_bpm / 60.0
        b_lo = max(1, int(math.floor(f_c * (1.0 - tol) / df)))
        b_hi = min(len(mag) - 2, int(math.ceil(f_c * (1.0 + tol) / df)))
        if b_hi <= b_lo:
            return target_bpm, 0.0
        pk = b_lo + int(np.argmax(mag[b_lo : b_hi + 1]))
        return _parabolic_peak_freq(mag, pk, df) * 60.0, float(mag[pk])

    base_bpm, base_mag = _fft_peak_near(rough_bpm, tol=0.045)
    base_off, base_p85, base_cnt, base_fill, base_sharp = _phase_fold_stats(
        transient_env, env_sr, start_sec, end_sec, base_bpm
    )

    chosen_bpm = base_bpm
    chosen_mag = base_mag
    chosen_sharp = base_sharp

    for mult in (0.5, 2.0):
        cand_target = base_bpm * mult
        if not (min_bpm <= cand_target <= max_bpm):
            continue
        c_bpm, c_mag = _fft_peak_near(cand_target, tol=0.03)
        _, _, _, c_fill, c_sharp = _phase_fold_stats(transient_env, env_sr, start_sec, end_sec, c_bpm)
        if mult == 2.0:
            if c_fill >= 0.85 and c_mag >= 0.65 * base_mag and c_sharp >= base_sharp * 0.92:
                chosen_bpm, chosen_mag, chosen_sharp = c_bpm, c_mag, c_sharp
        else:
            if base_fill < 0.58 and c_fill >= 0.80 and c_mag >= 0.50 * base_mag:
                chosen_bpm, chosen_mag, chosen_sharp = c_bpm, c_mag, c_sharp

    if (end_sec - start_sec) >= 1.5:
        grid = np.linspace(chosen_bpm * 0.988, chosen_bpm * 1.012, 25)
        best_score = -1.0
        best_b = chosen_bpm
        for g_bpm in grid:
            _, _, _, _, g_sharp = _phase_fold_stats(
                transient_env, env_sr, start_sec, end_sec, float(g_bpm), sharpness_only=True
            )
            g_bin = int(round((g_bpm / 60.0) / df))
            g_mag = float(mag[min(len(mag) - 1, max(1, g_bin))])
            mag_norm = g_mag / (chosen_mag + 1e-12)
            score = g_sharp * (0.55 + 0.45 * min(1.2, mag_norm))
            if score > best_score:
                best_score = score
                best_b = float(g_bpm)
        if abs(best_b - chosen_bpm) / max(1.0, chosen_bpm) <= 0.015:
            chosen_bpm = best_b

    nearest_int = round(chosen_bpm)
    if abs(chosen_bpm - nearest_int) <= 0.15:
        chosen_bpm = float(nearest_int)
    else:
        chosen_bpm = round(chosen_bpm, 2)

    final_off, final_p85, final_cnt, final_fill, _ = _phase_fold_stats(
        transient_env, env_sr, start_sec, end_sec, chosen_bpm
    )
    return chosen_bpm, final_off, final_p85, final_cnt, final_fill


def _passes_high_bpm_quality_gate(seg: HighBpmSegment) -> bool:
    """Quality gate to reject noisy transition segments (high p85 / poor periodic lock)."""
    period_ms = 60000.0 / max(1.0, seg.bpm)
    rel_p85 = seg.p85_ms / period_ms

    if seg.bpm < 300.0:
        return True
    if seg.bpm < 700.0:
        return seg.p85_ms <= 38.0 and rel_p85 <= 0.35 and seg.snr >= 7.0
    if seg.bpm < 900.0:
        return seg.p85_ms <= 32.0 and rel_p85 <= 0.40 and seg.snr >= 7.5
    return rel_p85 <= 0.45 and seg.snr >= 5.0


def _enforce_non_overlapping_high_segments(segments: list[HighBpmSegment]) -> list[HighBpmSegment]:
    """Ensure HighBpmSegment list is strictly sorted and non-overlapping."""
    if len(segments) <= 1:
        return list(segments)

    segs = sorted(segments, key=lambda s: (s.start_sec, -s.snr))
    cleaned: list[HighBpmSegment] = []

    for curr in segs:
        if not cleaned:
            cleaned.append(curr)
            continue
        prev = cleaned[-1]
        if prev.end_sec <= curr.start_sec:
            cleaned.append(curr)
            continue

        if curr.end_sec <= prev.end_sec:
            if curr.snr > prev.snr * 1.15:
                cleaned[-1] = curr
            continue

        if curr.snr > prev.snr * 1.25:
            cut = curr.start_sec
        elif prev.snr > curr.snr * 1.25:
            cut = prev.end_sec
        else:
            cut = round(0.5 * (prev.end_sec + curr.start_sec), 2)

        prev.end_sec = round(cut, 2)
        curr.start_sec = round(cut, 2)

        period_ms = 60000.0 / max(1.0, curr.bpm)
        if curr.offset_ms < curr.start_sec * 1000.0 - 1.0:
            k = math.ceil((curr.start_sec * 1000.0 - curr.offset_ms) / period_ms)
            curr.offset_ms = round(curr.offset_ms + k * period_ms, 2)

        if prev.end_sec - prev.start_sec < 0.75:
            cleaned[-1] = curr
        elif curr.end_sec - curr.start_sec >= 0.75:
            cleaned.append(curr)

    return cleaned


def _enforce_non_overlapping_v2_segments(segments: list[TempoSegment]) -> list[TempoSegment]:
    """Ensure fused V2 TempoSegment list is strictly sorted and non-overlapping."""
    if len(segments) <= 1:
        return list(segments)

    segs = sorted(segments, key=lambda s: (s.start_sec, 0 if s.segment_type == "high_bpm" else 1))
    cleaned: list[TempoSegment] = []

    for curr in segs:
        if not cleaned:
            cleaned.append(curr)
            continue
        prev = cleaned[-1]
        if prev.end_sec <= curr.start_sec:
            cleaned.append(curr)
            continue

        if curr.end_sec <= prev.end_sec:
            if curr.segment_type == "high_bpm" and prev.segment_type != "high_bpm":
                cleaned[-1] = curr
            continue

        if prev.segment_type == "high_bpm" and curr.segment_type != "high_bpm":
            cut = prev.end_sec
        elif curr.segment_type == "high_bpm" and prev.segment_type != "high_bpm":
            cut = curr.start_sec
        else:
            cut = round(0.5 * (prev.end_sec + curr.start_sec), 2)

        prev.end_sec = round(cut, 2)
        curr.start_sec = round(cut, 2)

        period_ms = 60000.0 / max(1.0, curr.mean_bpm)
        if curr.offset_ms < curr.start_sec * 1000.0 - 1.0:
            k = math.ceil((curr.start_sec * 1000.0 - curr.offset_ms) / period_ms)
            curr.offset_ms = round(curr.offset_ms + k * period_ms, 2)

        if prev.end_sec - prev.start_sec < 0.5:
            cleaned[-1] = curr
        elif curr.end_sec - curr.start_sec >= 0.5:
            cleaned.append(curr)

    return cleaned


def _group_raw_hits(
    raw_hits: list[tuple[float, float, float, float, str]],
    hop_sec: float,
    merge_tol: float,
) -> list[dict]:
    grouped: list[dict] = []
    for t0, t1, bpm, snr, band in raw_hits:
        if grouped:
            prev = grouped[-1]
            prev_bpm = float(np.median(prev["bpms"]))
            gap = t0 - prev["end_sec"]
            dev = abs(bpm - prev_bpm) / max(1.0, prev_bpm)
            if gap <= hop_sec * 1.5 and dev < merge_tol:
                prev["end_sec"] = max(prev["end_sec"], t1)
                prev["bpms"].append(bpm)
                prev["snrs"].append(snr)
                prev["bands"].append(band)
                continue
        grouped.append({
            "start_sec": t0,
            "end_sec": t1,
            "bpms": [bpm],
            "snrs": [snr],
            "bands": [band],
        })
    return grouped


def _pick_band_envelopes(dual: dict, bands: list[str]) -> tuple[np.ndarray, np.ndarray, str]:
    hi_votes = sum(1 for b in bands if b == "high")
    if dual["hi_mod"] is not None and hi_votes > len(bands) / 2.0:
        return dual["hi_mod"], dual["hi_tr"], "high"
    return dual["mid_mod"], dual["mid_tr"], "mid"


def analyze_high_bpm(
    audio_path: Optional[str] = None,
    *,
    audio: Optional[np.ndarray] = None,
    sr: int = HIGH_BPM_DEFAULT_SR,
    audio_info: Optional[AudioInfo] = None,
    dual_envelopes: Optional[dict] = None,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
    win_sec: float = 2.0,
    hop_sec: float = 0.5,
    n_fft: int = DEFAULT_WIN_NFFT,
    snr_threshold: float = 6.5,
    merge_tol: float = 0.03,
) -> HighBpmResult:
    """Run the 200–3000 BPM dual-band High-BPM modulation-spectrum engine."""
    if dual_envelopes is None:
        if audio is None:
            if not audio_path:
                raise ValueError("必须提供 audio_path 或已解码的 audio 波形。")
            audio, sr, audio_info = load_audio(audio_path, target_sr=HIGH_BPM_DEFAULT_SR)
        dual_envelopes = compute_dual_band_envelopes(audio, sr=sr, hop=HIGH_BPM_HOP)

    mid_mod = dual_envelopes["mid_mod"]
    hi_mod = dual_envelopes["hi_mod"]
    mid_rms_env = dual_envelopes.get("mid_rms")
    mid_diff_env = dual_envelopes.get("mid_diff")
    hi_rms_env = dual_envelopes.get("hi_rms")
    hi_diff_env = dual_envelopes.get("hi_diff")
    band3 = dual_envelopes.get("band3")
    if band3 is None and audio is not None:
        band3 = _compute_three_band_energy_curve(audio, sr)
    env_sr = dual_envelopes["env_sr"]
    high_band_active = bool(dual_envelopes["high_band_active"])

    n_env = len(mid_mod)
    duration = float(audio_info.duration) if audio_info is not None else n_env / float(env_sr)
    min_bpm = max(60.0, float(min_bpm))
    max_bpm = max(min_bpm + 10.0, min(6000.0, float(max_bpm)))

    mid_global_rms = float(np.sqrt(np.mean(mid_mod * mid_mod))) + 1e-12
    hi_global_rms = float(np.sqrt(np.mean(hi_mod * hi_mod))) + 1e-12 if hi_mod is not None else 1e-12
    mid_global_diff_rms = (
        float(np.sqrt(np.mean(mid_diff_env * mid_diff_env))) + 1e-12 if mid_diff_env is not None else 0.0
    )
    hi_global_diff_rms = (
        float(np.sqrt(np.mean(hi_diff_env * hi_diff_env))) + 1e-12 if hi_diff_env is not None else 0.0
    )

    # Pass 1: Primary 2.0s sliding window (n_fft=16384), dual-band higher-SNR selection
    win_n = max(64, int(round(win_sec * env_sr)))
    hop_n = max(16, int(round(hop_sec * env_sr)))

    win_times: list[float] = []
    win_bpms: list[float] = []
    win_snrs: list[float] = []
    raw_hits: list[tuple[float, float, float, float, str]] = []

    pos = 0
    while pos + int(win_n * 0.5) < n_env:
        end = min(n_env, pos + win_n)
        m_seg = mid_mod[pos:end]
        h_seg = hi_mod[pos:end] if hi_mod is not None else None
        m_r_seg = mid_rms_env[pos:end] if mid_rms_env is not None else None
        m_d_seg = mid_diff_env[pos:end] if mid_diff_env is not None else None
        h_r_seg = hi_rms_env[pos:end] if hi_rms_env is not None else None
        h_d_seg = hi_diff_env[pos:end] if hi_diff_env is not None else None
        t0 = pos / env_sr
        t1 = min(duration, end / env_sr)
        t_mid = 0.5 * (t0 + t1)

        has_broadband = _window_has_broadband_percussion(band3, t0, t1)
        m_pass = _is_percussive_window(
            m_seg,
            mid_global_rms,
            m_r_seg,
            m_d_seg,
            mid_global_diff_rms,
            energy_ratio_min=0.35,
            has_broadband=has_broadband,
        )
        h_pass = _is_percussive_window(
            h_seg,
            hi_global_rms,
            h_r_seg,
            h_d_seg,
            hi_global_diff_rms,
            energy_ratio_min=0.35,
            has_broadband=has_broadband,
        )
        if len(m_seg) < int(1.0 * env_sr) or (not m_pass and not h_pass):
            win_times.append(round(t_mid, 2))
            win_bpms.append(0.0)
            win_snrs.append(0.0)
            pos += hop_n
            continue

        bpm, snr, is_valid, band = _estimate_dual_band_window(
            m_seg if m_pass else None,
            h_seg if h_pass else None,
            env_sr,
            min_bpm,
            max_bpm,
            n_fft=n_fft,
        )
        win_times.append(round(t_mid, 2))
        win_bpms.append(bpm if is_valid else 0.0)
        win_snrs.append(snr if is_valid else 0.0)

        if is_valid and snr >= snr_threshold and min_bpm <= bpm <= max_bpm:
            raw_hits.append((t0, t1, bpm, snr, band))

        pos += hop_n

    grouped = [g for g in _group_raw_hits(raw_hits, hop_sec, merge_tol) if (g["end_sec"] - g["start_sec"]) >= 1.5]

    # Pass 2: Agile 1.0s short-window (hop 0.25s, n_fft=16384) dual-band scan for >= 900 BPM bursts
    if max_bpm >= 900.0:
        short_min_bpm = max(900.0, min_bpm)
        s_win_sec = 1.0
        s_hop_sec = 0.25
        s_win_n = max(64, int(round(s_win_sec * env_sr)))
        s_hop_n = max(16, int(round(s_hop_sec * env_sr)))
        short_snr_thresh = max(4.8, snr_threshold * 0.77)

        short_hits: list[tuple[float, float, float, float, str]] = []
        s_pos = 0
        while s_pos + s_win_n <= n_env:
            s_end = s_pos + s_win_n
            m_seg = mid_mod[s_pos:s_end]
            h_seg = hi_mod[s_pos:s_end] if hi_mod is not None else None
            m_r_seg = mid_rms_env[s_pos:s_end] if mid_rms_env is not None else None
            m_d_seg = mid_diff_env[s_pos:s_end] if mid_diff_env is not None else None
            h_r_seg = hi_rms_env[s_pos:s_end] if hi_rms_env is not None else None
            h_d_seg = hi_diff_env[s_pos:s_end] if hi_diff_env is not None else None
            s_t0 = s_pos / env_sr
            s_t1 = min(duration, s_end / env_sr)
            s_has_broadband = _window_has_broadband_percussion(band3, s_t0, s_t1)
            m_pass = _is_percussive_window(
                m_seg,
                mid_global_rms,
                m_r_seg,
                m_d_seg,
                mid_global_diff_rms,
                energy_ratio_min=0.35,
                has_broadband=s_has_broadband,
            )
            h_pass = _is_percussive_window(
                h_seg,
                hi_global_rms,
                h_r_seg,
                h_d_seg,
                hi_global_diff_rms,
                energy_ratio_min=0.35,
                has_broadband=s_has_broadband,
            )
            if m_pass or h_pass:
                s_bpm, s_snr, s_valid, s_band = _estimate_dual_band_window(
                    m_seg if m_pass else None,
                    h_seg if h_pass else None,
                    env_sr,
                    short_min_bpm,
                    max_bpm,
                    n_fft=n_fft,
                )
                if s_valid and s_snr >= short_snr_thresh and short_min_bpm <= s_bpm <= max_bpm:
                    short_hits.append(
                        (s_pos / env_sr, min(duration, s_end / env_sr), s_bpm, s_snr, s_band)
                    )
            s_pos += s_hop_n

        short_grouped = _group_raw_hits(short_hits, s_hop_sec, merge_tol=0.04)
        for sg in short_grouped:
            if (sg["end_sec"] - sg["start_sec"]) < 1.0:
                continue
            if len(sg["snrs"]) < 2 and max(sg["snrs"]) < 5.2:
                continue
            covered = any(
                float(np.median(g["bpms"])) >= 900.0
                and not (sg["end_sec"] <= g["start_sec"] + 0.2 or sg["start_sec"] >= g["end_sec"] - 0.2)
                for g in grouped
            )
            if not covered:
                grouped.append(sg)

    grouped.sort(key=lambda g: g["start_sec"])

    raw_segments: list[HighBpmSegment] = []
    for g in grouped:
        rough_bpm = float(np.median(g["bpms"]))
        use_mod, use_tr, win_band = _pick_band_envelopes(dual_envelopes, g["bands"])
        refined_bpm, offset_ms, p85_ms, beat_count, fill_rate = _refine_segment_bpm_long_baseline(
            use_mod, use_tr, env_sr, g["start_sec"], g["end_sec"], rough_bpm, min_bpm, max_bpm
        )
        peak_snr = round(float(max(g["snrs"])), 2)
        mean_snr = round(float(np.mean(g["snrs"])), 2)
        eff_snr = round(0.6 * mean_snr + 0.4 * peak_snr, 2)
        raw_segments.append(
            HighBpmSegment(
                start_sec=round(g["start_sec"], 2),
                end_sec=round(g["end_sec"], 2),
                bpm=refined_bpm,
                snr=eff_snr,
                offset_ms=offset_ms,
                p85_ms=p85_ms,
                beat_count=beat_count,
                fill_rate=fill_rate,
                band=win_band,
            )
        )

    segments = _enforce_non_overlapping_high_segments(raw_segments)

    timing_points: list[TimingPoint] = []
    for seg_obj in segments:
        bl_ms = 60000.0 / max(1.0, seg_obj.bpm)
        if timing_points and seg_obj.offset_ms <= timing_points[-1].time_ms:
            continue
        timing_points.append(
            TimingPoint(
                time_ms=seg_obj.offset_ms,
                bpm=seg_obj.bpm,
                beat_length_ms=round(bl_ms, 6),
                osu_line=f"{int(round(seg_obj.offset_ms))},{bl_ms:.6f},4,1,0,100,1,0",
            )
        )

    qualified_hi = [s for s in segments if s.bpm >= 300.0 and _passes_high_bpm_quality_gate(s)]
    peak_bpm = max((s.bpm for s in qualified_hi), default=max((s.bpm for s in segments), default=0.0))
    if qualified_hi:
        dominant_bpm = max(qualified_hi, key=lambda s: s.end_sec - s.start_sec).bpm
    elif segments:
        dominant_bpm = max(segments, key=lambda s: s.end_sec - s.start_sec).bpm
    else:
        dominant_bpm = 0.0

    notes: list[str] = []
    band_tag = "双频带 60–4000Hz + 4000–12000Hz" if high_band_active else "单频带 60–4000Hz"
    if qualified_hi:
        seg_desc = " · ".join(
            f"{s.start_sec:.1f}s–{s.end_sec:.1f}s ({s.bpm:g} BPM, {s.band}, SNR {s.snr:.1f}, p85 {s.p85_ms:.1f}ms)"
            for s in qualified_hi[:6]
        )
        notes.append(
            f"高速调制谱引擎（{band_tag}，{min_bpm:g}–{max_bpm:g} BPM，帧率 {env_sr:.1f} Hz）："
            f"检出 {len(qualified_hi)} 段通过质量门控的 ≥300 BPM 高速脉冲（峰值 {peak_bpm:g} BPM）：{seg_desc}。"
        )
    else:
        notes.append(
            f"高速调制谱引擎（{band_tag}，{min_bpm:g}–{max_bpm:g} BPM）未检出通过质量门控的 ≥300 BPM 超高速段，已回退保留常规 V2 测速结果。"
        )

    return HighBpmResult(
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        env_sr=env_sr,
        segments=segments,
        timing_points=timing_points,
        window_times_sec=win_times,
        window_bpms=win_bpms,
        window_snrs=win_snrs,
        peak_bpm=peak_bpm,
        dominant_bpm=dominant_bpm,
        notes=notes,
        high_band_active=high_band_active,
    )


def _residual_recheck_bad_segment(
    seg: TempoSegment,
    dual: dict,
    min_bpm: float,
    max_bpm: float,
    snr_relaxed: float = 4.0,
) -> list[HighBpmSegment]:
    """Single-pass (non-recursive) residual high-BPM re-check on a high-p85 (>120ms) non-silent V2 segment.

    Only returns candidates that satisfy: duration >= 1.5s, bpm >= 300, and p85_ms <= 35.0ms.
    """
    dur = seg.end_sec - seg.start_sec
    if dur < 1.5:
        return []

    mid_mod = dual["mid_mod"]
    hi_mod = dual["hi_mod"]
    band3 = dual.get("band3")
    env_sr = dual["env_sr"]
    total_dur = len(mid_mod) / float(env_sr)
    i0 = max(0, int(round(seg.start_sec * env_sr)))
    i1 = min(len(mid_mod), int(round(seg.end_sec * env_sr)))
    if i1 - i0 < int(1.5 * env_sr):
        return []

    mid_global_rms = float(np.sqrt(np.mean(mid_mod * mid_mod))) + 1e-12
    hi_global_rms = float(np.sqrt(np.mean(hi_mod * hi_mod))) + 1e-12 if hi_mod is not None else 1e-12
    seg_rms = float(np.sqrt(np.mean(mid_mod[i0:i1] * mid_mod[i0:i1])))
    if seg_rms < mid_global_rms * 0.35:
        return []  # Quiet/silent section, do not force high-BPM
    if seg.start_sec >= total_dur - 15.0 and seg_rms < mid_global_rms * 0.55:
        return []  # End-of-track low-energy fade-out outro (last 15s)

    search_lo = max(300.0, float(min_bpm))
    search_hi = max(search_lo + 10.0, float(max_bpm))
    win_s = min(2.0, dur)
    hop_s = 0.5
    win_n = max(64, int(round(win_s * env_sr)))
    hop_n = max(16, int(round(hop_s * env_sr)))

    hits: list[tuple[float, float, float, float, str]] = []
    pos = i0
    while pos + int(win_n * 0.75) <= i1:
        end = min(i1, pos + win_n)
        t0 = pos / env_sr
        t1 = end / env_sr
        if not _window_has_broadband_percussion(band3, t0, t1):
            pos += hop_n
            continue

        m_sub = mid_mod[pos:end]
        h_sub = hi_mod[pos:end] if hi_mod is not None else None
        m_sub_rms = float(np.sqrt(np.mean(m_sub * m_sub)))
        h_sub_rms = float(np.sqrt(np.mean(h_sub * h_sub))) if h_sub is not None else 0.0
        min_ratio = 0.55 if t0 >= total_dur - 15.0 else 0.35
        m_ok = m_sub_rms >= mid_global_rms * min_ratio
        h_ok = h_sub is not None and h_sub_rms >= hi_global_rms * min_ratio
        if not m_ok and not h_ok:
            pos += hop_n
            continue

        bpm, snr, ok, band = _estimate_dual_band_window(
            m_sub if m_ok else None,
            h_sub if h_ok else None,
            env_sr,
            search_lo,
            search_hi,
            n_fft=DEFAULT_WIN_NFFT,
        )
        if ok and snr >= snr_relaxed and search_lo <= bpm <= search_hi:
            hits.append((t0, t1, bpm, snr, band))
        pos += hop_n

    if not hits:
        return []

    grouped = _group_raw_hits(hits, hop_s, merge_tol=0.04)
    accepted: list[HighBpmSegment] = []
    for g in grouped:
        if (g["end_sec"] - g["start_sec"]) < 1.5:
            continue
        rough_bpm = float(np.median(g["bpms"]))
        use_mod, use_tr, win_band = _pick_band_envelopes(dual, g["bands"])
        refined_bpm, offset_ms, p85_ms, beat_count, fill_rate = _refine_segment_bpm_long_baseline(
            use_mod, use_tr, env_sr, g["start_sec"], g["end_sec"], rough_bpm, search_lo, search_hi
        )
        # Strict acceptance gate: p85 <= 35ms and bpm >= 300
        if refined_bpm >= 300.0 and p85_ms <= 35.0:
            accepted.append(
                HighBpmSegment(
                    start_sec=round(g["start_sec"], 2),
                    end_sec=round(g["end_sec"], 2),
                    bpm=refined_bpm,
                    snr=round(float(np.mean(g["snrs"])), 2),
                    offset_ms=offset_ms,
                    p85_ms=p85_ms,
                    beat_count=beat_count,
                    fill_rate=fill_rate,
                    band=win_band,
                )
            )

    return _enforce_non_overlapping_high_segments(accepted)


def _carve_and_insert_overrides(
    base_segments: list[TempoSegment],
    override_segs: list[HighBpmSegment],
) -> list[TempoSegment]:
    carved: list[TempoSegment] = list(base_segments)
    for hs in override_segs:
        next_base: list[TempoSegment] = []
        for bs in carved:
            if bs.end_sec <= hs.start_sec + 0.02 or bs.start_sec >= hs.end_sec - 0.02:
                next_base.append(bs)
                continue
            if bs.start_sec < hs.start_sec - 0.8:
                left_dur = hs.start_sec - bs.start_sec
                left_beats = max(1, int(round(left_dur * bs.mean_bpm / 60.0)))
                next_base.append(
                    TempoSegment(
                        start_sec=round(bs.start_sec, 2),
                        end_sec=round(hs.start_sec, 2),
                        start_bpm=bs.start_bpm,
                        end_bpm=bs.mean_bpm if bs.segment_type == "constant" else bs.end_bpm,
                        mean_bpm=bs.mean_bpm,
                        offset_ms=bs.offset_ms,
                        segment_type=bs.segment_type,
                        beat_count=left_beats,
                        p85_ms=bs.p85_ms,
                        low_confidence=bs.low_confidence,
                    )
                )
            if bs.end_sec > hs.end_sec + 0.8:
                right_dur = bs.end_sec - hs.end_sec
                right_beats = max(1, int(round(right_dur * bs.mean_bpm / 60.0)))
                period = 60.0 / max(1.0, bs.mean_bpm)
                phase_sec = (bs.offset_ms / 1000.0) % period
                k_r = math.ceil((hs.end_sec - phase_sec) / period)
                right_off_ms = round(max(hs.end_sec, k_r * period + phase_sec) * 1000.0, 1)
                next_base.append(
                    TempoSegment(
                        start_sec=round(hs.end_sec, 2),
                        end_sec=round(bs.end_sec, 2),
                        start_bpm=bs.mean_bpm if bs.segment_type == "constant" else bs.start_bpm,
                        end_bpm=bs.end_bpm,
                        mean_bpm=bs.mean_bpm,
                        offset_ms=right_off_ms,
                        segment_type=bs.segment_type,
                        beat_count=right_beats,
                        p85_ms=bs.p85_ms,
                        low_confidence=bs.low_confidence,
                    )
                )
        carved = next_base

    fused: list[TempoSegment] = list(carved)
    for hs in override_segs:
        fused.append(
            TempoSegment(
                start_sec=hs.start_sec,
                end_sec=hs.end_sec,
                start_bpm=hs.bpm,
                end_bpm=hs.bpm,
                mean_bpm=hs.bpm,
                offset_ms=hs.offset_ms,
                segment_type="high_bpm",
                beat_count=hs.beat_count,
                p85_ms=hs.p85_ms,
                low_confidence=False,
            )
        )
    return _enforce_non_overlapping_v2_segments(fused)


def _tag_breaks_and_low_confidence(segments: list[TempoSegment]) -> tuple[int, int]:
    """Explicitly tag short isolated breaks between similar high-BPM segments and p85 > 120ms low-confidence segments."""
    break_count = 0
    low_conf_count = 0

    for i in range(1, len(segments) - 1):
        prev = segments[i - 1]
        curr = segments[i]
        nxt = segments[i + 1]
        dur = curr.end_sec - curr.start_sec
        if curr.segment_type != "high_bpm" and dur < 2.0 and curr.beat_count <= 4:
            both_high = (
                (prev.segment_type == "high_bpm" or prev.mean_bpm >= 300.0)
                and (nxt.segment_type == "high_bpm" or nxt.mean_bpm >= 300.0)
            )
            similar_bpm = abs(prev.mean_bpm - nxt.mean_bpm) / max(1.0, prev.mean_bpm) <= 0.08
            if both_high and similar_bpm:
                curr.segment_type = "break"
                curr.low_confidence = False
                break_count += 1

    for seg in segments:
        if seg.segment_type != "break" and seg.p85_ms > 120.0:
            seg.low_confidence = True
            low_conf_count += 1

    return break_count, low_conf_count


def _synthesize_segment_beats(start_sec: float, end_sec: float, offset_ms: float, bpm: float) -> tuple[list[float], list[float]]:
    """Generate beat timestamps and instantaneous BPMs for a constant/high-BPM segment."""
    period = 60.0 / max(1.0, bpm)
    t = max(start_sec, offset_ms / 1000.0)
    if t > start_sec + period:
        k = math.floor((t - start_sec) / period)
        t = max(0.0, t - k * period)
    times: list[float] = []
    while t <= end_sec + 1e-4:
        times.append(round(t, 4))
        t += period
    bpms = [round(bpm, 2)] * max(0, len(times) - 1)
    return times, bpms


_POWER2_PULSE_RATIOS: tuple[float, ...] = (1.0 / 8.0, 1.0 / 4.0, 1.0 / 2.0, 1.0, 2.0, 4.0, 8.0)


def equivalent_conventional_bpm(bpm: float) -> tuple[Optional[int], Optional[float]]:
    """Return (divisor, equivalent_bpm) in 110-280 BPM range for ultra-high BPM (>=300), else (None, None)."""
    if bpm < 300.0:
        return None, None
    for div in (2, 4, 8, 16):
        eq = bpm / float(div)
        if 110.0 <= eq <= 280.0:
            return div, round(eq, 1)
    return None, None


def _is_power2_pulse_family(bpm_a: float, bpm_b: float, tol: float = 0.035) -> bool:
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return False
    ratio = bpm_b / bpm_a
    return any(abs(ratio - r) / r <= tol for r in _POWER2_PULSE_RATIOS)


def merge_same_pulse_segments(
    segments: list[TempoSegment],
    tol: float = 0.035,
) -> tuple[list[TempoSegment], list[str]]:
    """Merge adjacent reliable steady/high_bpm segments belonging to the same power-of-2 pulse family (×2/÷2/×4/÷4/×8/÷8).

    Prefers the highest-frequency / dominant high-BPM pulse layer in each merged group as the representative BPM,
    and records equivalent conventional layer notes (e.g. `2022 BPM (÷8 = 252.8)`).
    """
    if len(segments) <= 1:
        return list(segments), []

    merged: list[TempoSegment] = []
    notes: list[str] = []

    def _is_mergeable(s: TempoSegment) -> bool:
        return (
            s.segment_type in ("constant", "high_bpm")
            and not getattr(s, "low_confidence", False)
            and s.p85_ms <= 120.0
            and s.mean_bpm > 0.0
        )

    i = 0
    n = len(segments)
    while i < n:
        curr = segments[i]
        if not _is_mergeable(curr):
            merged.append(curr)
            i += 1
            continue

        group = [curr]
        j = i + 1
        while j < n:
            nxt = segments[j]
            if not _is_mergeable(nxt):
                break
            # Check gap <= 2.5s and same power-of-2 pulse family with the group's anchor
            if (nxt.start_sec - group[-1].end_sec) <= 2.5 and _is_power2_pulse_family(group[0].mean_bpm, nxt.mean_bpm, tol=tol):
                group.append(nxt)
                j += 1
            else:
                break

        if len(group) == 1:
            merged.append(curr)
        else:
            # Prefer highest-frequency / dominant high-BPM layer as representative BPM
            high_candidates = [s for s in group if s.segment_type == "high_bpm" or s.mean_bpm >= 300.0]
            pool = high_candidates if high_candidates else group
            # Group similar BPMs inside pool and pick highest-BPM layer that has meaningful duration
            rep_seg = max(pool, key=lambda s: (round(s.mean_bpm, -1), s.end_sec - s.start_sec))
            rep_bpm = round(float(rep_seg.mean_bpm), 2)
            start_sec = round(float(group[0].start_sec), 2)
            end_sec = round(float(group[-1].end_sec), 2)
            dur = max(0.1, end_sec - start_sec)
            beat_count = max(1, int(round(dur * rep_bpm / 60.0)))
            med_p85 = round(float(np.median([s.p85_ms for s in group])), 2)
            seg_type = "high_bpm" if rep_bpm >= 300.0 else "constant"

            merged.append(
                TempoSegment(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    start_bpm=rep_bpm,
                    end_bpm=rep_bpm,
                    mean_bpm=rep_bpm,
                    offset_ms=round(float(group[0].offset_ms), 2),
                    segment_type=seg_type,
                    beat_count=beat_count,
                    p85_ms=med_p85,
                    low_confidence=False,
                )
            )
            div, eq_bpm = equivalent_conventional_bpm(rep_bpm)
            eq_txt = f"（等效 ÷{div} = {eq_bpm:g} BPM）" if (div and eq_bpm) else ""
            notes.append(
                f"同脉冲主线合并：{start_sec:.1f}s–{end_sec:.1f}s（{len(group)} 段同族拍层归并为 {rep_bpm:g} BPM{eq_txt}）。"
            )
        i = j

    return merged, notes


def _fix_folded_ritardando_before_high_bpm(
    segments: list[TempoSegment],
    dual_envelopes: Optional[dict] = None,
) -> list[str]:
    """Fix false V2 `ritardando` caused by 240 BPM ceiling half-octave folding right before a >= 600 BPM segment."""
    notes: list[str] = []
    if len(segments) < 2:
        return notes

    mid_mod = dual_envelopes.get("mid_mod") if dual_envelopes else None
    env_sr = float(dual_envelopes.get("env_sr", 0.0)) if dual_envelopes else 0.0

    for i, curr in enumerate(segments):
        if curr.segment_type != "ritardando":
            continue
        # Find next non-break segment within 2.0s gap
        nxt = None
        for k in range(i + 1, len(segments)):
            cand = segments[k]
            if cand.segment_type == "break":
                continue
            if (cand.start_sec - curr.end_sec) <= 2.0:
                nxt = cand
            break
        if nxt is None or nxt.segment_type != "high_bpm" or nxt.mean_bpm < 600.0:
            continue

        # Evidence 1: Half-octave folding signature (e.g., 200 -> 125 where 125 * 2 = 250 > 200)
        folded_sig = (curr.end_bpm * 2.0) > curr.start_bpm

        # Evidence 2: High-BPM modulation envelope shows second half faster than first half in 200-1500 BPM
        env_accel = False
        if not folded_sig and mid_mod is not None and env_sr > 0.0 and (curr.end_sec - curr.start_sec) >= 2.0:
            s0 = max(0, int(round(curr.start_sec * env_sr)))
            s1 = min(len(mid_mod), int(round(curr.end_sec * env_sr)))
            sm = (s0 + s1) // 2
            if (sm - s0) >= 64 and (s1 - sm) >= 64:
                b1, snr1, ok1 = _estimate_window_bpm(mid_mod[s0:sm], env_sr, 200.0, 1500.0)
                b2, snr2, ok2 = _estimate_window_bpm(mid_mod[sm:s1], env_sr, 200.0, 1500.0)
                if ok1 and ok2 and snr1 >= 4.0 and snr2 >= 4.0 and b2 > b1 * 1.05:
                    env_accel = True

        if folded_sig or env_accel:
            old_start = round(float(curr.start_bpm), 1)
            new_end = round(float(nxt.mean_bpm), 1)
            curr.segment_type = "accelerando"
            curr.start_bpm = old_start
            curr.end_bpm = new_end
            curr.mean_bpm = round(0.5 * (old_start + new_end), 2)
            notes.append(
                f"折叠加速修正：{curr.start_sec:.1f}s–{curr.end_sec:.1f}s 原标为 ritardando（240 BPM 上限半倍频折叠），"
                f"已修正为 accelerando（~{old_start:g} → {new_end:g} BPM；粗测加速过渡段，具体档位建议人工核对）。"
            )

    return notes


def _build_timing_points_from_segments(
    segments: list[TempoSegment],
    base_tps: list[TimingPoint],
    override_min_bpm: float = 300.0,
    include_low_confidence: bool = False,
) -> list[TimingPoint]:
    def _is_low_conf(seg: TempoSegment) -> bool:
        return bool(getattr(seg, "low_confidence", False)) or (seg.segment_type != "break" and seg.p85_ms > 120.0)

    source_segs = segments if include_low_confidence else [s for s in segments if not _is_low_conf(s)]
    if not source_segs:
        source_segs = list(segments)

    fused_tps: list[TimingPoint] = []
    for seg in source_segs:
        if seg.segment_type == "high_bpm":
            bl = 60000.0 / max(1.0, seg.mean_bpm)
            fused_tps.append(
                TimingPoint(
                    time_ms=round(seg.offset_ms, 2),
                    bpm=seg.mean_bpm,
                    beat_length_ms=round(bl, 6),
                    osu_line=f"{int(round(seg.offset_ms))},{bl:.6f},4,1,0,100,1,0",
                )
            )
        else:
            s_lo_ms = seg.start_sec * 1000.0 - 50.0
            s_hi_ms = seg.end_sec * 1000.0 - 20.0
            in_tps = [tp for tp in base_tps if s_lo_ms <= tp.time_ms <= s_hi_ms]
            if in_tps:
                if in_tps[0].time_ms > seg.start_sec * 1000.0 + 400.0:
                    bl = 60000.0 / max(1.0, seg.mean_bpm)
                    fused_tps.append(
                        TimingPoint(
                            time_ms=round(seg.offset_ms, 1),
                            bpm=seg.mean_bpm,
                            beat_length_ms=round(bl, 6),
                            osu_line=f"{int(round(seg.offset_ms))},{bl:.6f},4,1,0,100,1,0",
                        )
                    )
                fused_tps.extend(in_tps)
            else:
                bl = 60000.0 / max(1.0, seg.mean_bpm)
                fused_tps.append(
                    TimingPoint(
                        time_ms=round(seg.offset_ms, 1),
                        bpm=seg.mean_bpm,
                        beat_length_ms=round(bl, 6),
                        osu_line=f"{int(round(seg.offset_ms))},{bl:.6f},4,1,0,100,1,0",
                    )
                )

    fused_tps.sort(key=lambda tp: tp.time_ms)
    dedup_tps: list[TimingPoint] = []
    for tp in fused_tps:
        if dedup_tps and tp.time_ms <= dedup_tps[-1].time_ms + 5.0:
            if tp.bpm >= override_min_bpm and dedup_tps[-1].bpm < override_min_bpm:
                dedup_tps[-1] = tp
            continue
        dedup_tps.append(tp)
    return dedup_tps


def fuse_high_bpm_into_v2(
    base_v2: Optional[VariableTempoResult],
    high_res: HighBpmResult,
    duration: float,
    override_min_bpm: float = 300.0,
    dual_envelopes: Optional[dict] = None,
) -> VariableTempoResult:
    """Fuse quality-gated >= 300 BPM segments into V2, run single-pass residual re-check on p85 > 120ms bad segments,
    enforce strict non-overlapping timeline, and tag breaks & low-confidence segments."""
    override_segs = [
        s for s in high_res.segments
        if s.bpm >= override_min_bpm and _passes_high_bpm_quality_gate(s)
    ]
    override_segs = _enforce_non_overlapping_high_segments(override_segs)

    if not override_segs and base_v2 is None:
        override_segs = _enforce_non_overlapping_high_segments(list(high_res.segments))

    base_segs = list(base_v2.segments) if (base_v2 and base_v2.segments) else []
    fused_segments = _carve_and_insert_overrides(base_segs, override_segs) if override_segs else _enforce_non_overlapping_v2_segments(base_segs)

    # Single-pass residual re-check on high-p85 (> 120 ms) non-silent V2 segments (no recursion)
    residual_recovered: list[HighBpmSegment] = []
    if dual_envelopes is not None:
        for seg in list(fused_segments):
            if seg.segment_type != "high_bpm" and seg.p85_ms > 120.0 and (seg.end_sec - seg.start_sec) >= 1.5:
                rec = _residual_recheck_bad_segment(
                    seg,
                    dual_envelopes,
                    min_bpm=max(override_min_bpm, high_res.min_bpm),
                    max_bpm=high_res.max_bpm,
                    snr_relaxed=4.0,
                )
                residual_recovered.extend(rec)

        if residual_recovered:
            residual_recovered = _enforce_non_overlapping_high_segments(residual_recovered)
            fused_segments = _carve_and_insert_overrides(fused_segments, residual_recovered)
            override_segs = _enforce_non_overlapping_high_segments(override_segs + residual_recovered)

    # Explicit tagging for short isolated breaks, low-confidence (p85 > 120ms), folded ritardando fix, and same-pulse layers
    break_count, low_conf_count = _tag_breaks_and_low_confidence(fused_segments)
    folded_rit_notes = _fix_folded_ritardando_before_high_bpm(fused_segments, dual_envelopes=dual_envelopes)
    same_pulse_count = tag_same_pulse_layers(fused_segments)

    if not override_segs:
        if base_v2 is not None:
            notes = list(base_v2.notes) + list(high_res.notes)
            if low_conf_count:
                notes.append(f"低置信度提示：共 {low_conf_count} 段 p85 > 120ms（已标为不可靠/需人工复核）。")
            return VariableTempoResult(
                is_variable=base_v2.is_variable,
                tempo_mode=base_v2.tempo_mode,
                bpm_min=base_v2.bpm_min,
                bpm_max=base_v2.bpm_max,
                bpm_median=base_v2.bpm_median,
                segments=fused_segments,
                timing_points=list(base_v2.timing_points),
                beat_times_sec=list(base_v2.beat_times_sec),
                beat_bpms=list(base_v2.beat_bpms),
                viterbi_times_sec=list(base_v2.viterbi_times_sec),
                viterbi_bpms=list(base_v2.viterbi_bpms),
                ramp_model=base_v2.ramp_model,
                backend=f"{base_v2.backend} + high_bpm_scan",
                notes=notes,
            )
        return VariableTempoResult(
            is_variable=False,
            tempo_mode="恒速",
            bpm_min=0.0,
            bpm_max=0.0,
            bpm_median=0.0,
            segments=[],
            timing_points=[],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="high_bpm_mod_fft",
            notes=list(high_res.notes),
        )

    # Rebuild unified TimingPoints chronologically with strictly monotonic time_ms
    # Default mainline_tps filters out low_confidence=True segments; raw_tps keeps all for optional HTML inspection.
    base_tps = list(base_v2.timing_points) if base_v2 else []
    raw_segments = list(fused_segments)
    raw_tps = _build_timing_points_from_segments(
        raw_segments, base_tps, override_min_bpm=override_min_bpm, include_low_confidence=True
    )

    # Default mainline output: merge adjacent same-pulse-family (×2/÷2/×4/÷4/×8/÷8) segments into clean mainline
    merged_segments, merge_notes = merge_same_pulse_segments(raw_segments)
    if len(merged_segments) < len(raw_segments):
        tag_same_pulse_layers(merged_segments)
        mainline_segments = merged_segments
        mainline_tps = _build_timing_points_from_segments(
            mainline_segments, base_tps, override_min_bpm=override_min_bpm, include_low_confidence=False
        )
    else:
        mainline_segments = raw_segments
        mainline_tps = _build_timing_points_from_segments(
            mainline_segments, base_tps, override_min_bpm=override_min_bpm, include_low_confidence=False
        )
        raw_segments = []
        if len(mainline_tps) == len(raw_tps):
            raw_tps = []

    dedup_tps = mainline_tps
    fused_segments = mainline_segments

    # Rebuild continuous curve (viterbi_times_sec / viterbi_bpms)
    v_times: list[float] = []
    v_bpms: list[float] = []
    if base_v2 and base_v2.viterbi_times_sec:
        for t, b in zip(base_v2.viterbi_times_sec, base_v2.viterbi_bpms):
            matched_hs = next((hs for hs in override_segs if hs.start_sec <= t <= hs.end_sec), None)
            v_times.append(round(float(t), 2))
            v_bpms.append(round(float(matched_hs.bpm if matched_hs else b), 2))
    else:
        t_cur = 0.0
        while t_cur <= duration + 1e-6:
            matched_seg = next((s for s in fused_segments if s.start_sec <= t_cur <= s.end_sec), None)
            if matched_seg:
                v_times.append(round(t_cur, 2))
                v_bpms.append(round(float(matched_seg.mean_bpm), 2))
            t_cur += 0.5

    # Rebuild beat_times_sec & beat_bpms
    beat_times: list[float] = []
    beat_bpms: list[float] = []
    base_bt = np.asarray(base_v2.beat_times_sec, dtype=np.float64) if (base_v2 and base_v2.beat_times_sec) else np.array([], dtype=np.float64)
    base_bb = np.asarray(base_v2.beat_bpms, dtype=np.float64) if (base_v2 and base_v2.beat_bpms) else np.array([], dtype=np.float64)

    for seg in fused_segments:
        if seg.segment_type == "high_bpm":
            seg_t, seg_b = _synthesize_segment_beats(seg.start_sec, seg.end_sec, seg.offset_ms, seg.mean_bpm)
            beat_times.extend(seg_t)
            beat_bpms.extend(seg_b)
        else:
            if base_bt.size > 0:
                mask = (base_bt >= seg.start_sec - 0.02) & (base_bt <= seg.end_sec + 0.02)
                idxs = np.where(mask)[0]
                for idx in idxs:
                    beat_times.append(round(float(base_bt[idx]), 4))
                    if idx < base_bb.size:
                        beat_bpms.append(round(float(base_bb[idx]), 2))
                    else:
                        beat_bpms.append(round(float(seg.mean_bpm), 2))
            else:
                seg_t, seg_b = _synthesize_segment_beats(seg.start_sec, seg.end_sec, seg.offset_ms, seg.mean_bpm)
                beat_times.extend(seg_t)
                beat_bpms.extend(seg_b)

    if len(beat_bpms) > len(beat_times):
        beat_bpms = beat_bpms[: len(beat_times)]

    seg_bpms = [s.mean_bpm for s in fused_segments]
    bpm_min = round(min(seg_bpms), 2) if seg_bpms else 0.0
    bpm_max = round(max(seg_bpms), 2) if seg_bpms else 0.0
    bpm_median = round(float(np.median(v_bpms)), 2) if v_bpms else round(float(np.median(seg_bpms)), 2)

    has_normal = any(s.segment_type not in ("high_bpm", "break") for s in fused_segments)
    if has_normal:
        tempo_mode = "高速混合变速 (High-BPM Hybrid)"
        is_variable = True
    elif len(fused_segments) > 1:
        tempo_mode = "超高速阶梯变速 (High-BPM Variable)"
        is_variable = True
    else:
        tempo_mode = "超高速恒速 (High-BPM)"
        is_variable = True

    notes: list[str] = []
    notes.extend(high_res.notes)
    notes.extend(folded_rit_notes)
    if raw_segments:
        notes.append(
            f"同脉冲合并主线：已将 {len(raw_segments)} 段原始细分收敛为 {len(fused_segments)} 段主线分段 / {len(dedup_tps)} 条红线"
            "（原始细分已保留在 `raw_segments`，HTML 核验台默认勾选合并，可一键取消查看全部细分）。"
        )
        notes.extend(merge_notes)
    if residual_recovered:
        rec_desc = " · ".join(
            f"{r.start_sec:.1f}s–{r.end_sec:.1f}s ({r.bpm:g} BPM, {r.band}, p85 {r.p85_ms:.1f}ms)"
            for r in residual_recovered
        )
        notes.append(f"残差复检救回 {len(residual_recovered)} 段高 p85 坏段为高速段：{rec_desc}。")
    if base_v2:
        notes.append(
            f"混合曲融合：保留常规 V2 基底段落（{sum(1 for s in fused_segments if s.segment_type not in ('high_bpm', 'break'))} 段），"
            f"精确覆盖 {len(override_segs)} 段通过质量门控的 ≥{override_min_bpm:g} BPM 超高速段，共生成 {len(dedup_tps)} 条严格单调递增红线。"
        )
    if break_count:
        notes.append(f"停顿过渡标注：检出 {break_count} 处夹在相近高速段间的极短低速断点（已标为 `停顿过渡`，制谱时勿误当变速红线）。")
    if same_pulse_count:
        notes.append(f"同脉冲拍层标注：识别出 {same_pulse_count} 处相邻整倍拍层切换（如 `同脉冲 ×4` / `同脉冲 ÷8`），可在 HTML 导出区按需勾选「合并同脉冲拍层」。")
    if low_conf_count:
        notes.append(
            f"低置信度标注：共 {low_conf_count} 段 `p85 > 120ms`（保留在分段表与时间轴作人工复核警示，默认导出红线已自动剔除）。"
        )
    if base_v2:
        notes.extend(base_v2.notes)

    return VariableTempoResult(
        is_variable=is_variable,
        tempo_mode=tempo_mode,
        bpm_min=bpm_min,
        bpm_max=bpm_max,
        bpm_median=bpm_median,
        segments=fused_segments,
        timing_points=dedup_tps,
        beat_times_sec=beat_times,
        beat_bpms=beat_bpms,
        viterbi_times_sec=v_times,
        viterbi_bpms=v_bpms,
        ramp_model=None,
        backend="high_bpm_dual_band + dp_tempogram" if base_v2 else "high_bpm_dual_band",
        notes=notes,
        raw_segments=raw_segments,
        raw_timing_points=raw_tps,
    )
