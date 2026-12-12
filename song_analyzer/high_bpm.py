"""High-BPM Analysis Engine (200–3000 BPM) for Speedcore / Splittercore / Extratone / Hybrid Gimmick tracks.

Zero new dependencies — pure NumPy + SciPy DSP:
  1. Native 44.1 kHz decoding (no 22.05 kHz downsampling) to preserve sub-millisecond kick transients.
  2. 60–4000 Hz zero-phase Butterworth bandpass -> full-wave rectification -> hop=32 RMS envelope
     (~0.7256 ms resolution, 1378.125 Hz frame rate) + 1st-order positive difference transient boost.
  3. Sliding-window (2.0 s, hop 0.5 s) zero-padded rFFT (n_fft = 65536) modulation spectrum with
     Harmonic Product / subharmonic verification + 3-point parabolic interpolation (±0.1 BPM).
  4. Segment merging (< 3% BPM deviation), full-segment BPM refinement, and sub-millisecond
     phase-folding offset estimation -> standard osu! TimingPoints.
  5. Hybrid fusion into V2 VariableTempoResult so normal sections (< 300 BPM) and ultra-high-BPM
     sections (>= 300 BPM) coexist cleanly in segments, redlines, curve plots, and 4-engine exports.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Optional

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .audio_io import AudioInfo, load_audio
from .tempo_v2 import TempoSegment, TimingPoint, VariableTempoResult


HIGH_BPM_HOP = 32
HIGH_BPM_DEFAULT_SR = 44100


@dataclass
class HighBpmSegment:
    start_sec: float
    end_sec: float
    bpm: float
    snr: float
    offset_ms: float
    p85_ms: float = 0.0
    beat_count: int = 0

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

    def to_dict(self) -> dict:
        return {
            "min_bpm": self.min_bpm,
            "max_bpm": self.max_bpm,
            "env_sr": round(self.env_sr, 4),
            "segments": [s.to_dict() for s in self.segments],
            "timing_points": [tp.to_dict() for tp in self.timing_points],
            "window_times_sec": self.window_times_sec,
            "window_bpms": self.window_bpms,
            "window_snrs": self.window_snrs,
            "peak_bpm": self.peak_bpm,
            "dominant_bpm": self.dominant_bpm,
            "notes": self.notes,
        }


def compute_subms_envelope(
    audio: np.ndarray,
    sr: int = HIGH_BPM_DEFAULT_SR,
    hop: int = HIGH_BPM_HOP,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract sub-millisecond modulation & transient envelopes at sr/hop (~1378.125 Hz for 44100/32).

    Returns:
        (mod_env, transient_env, env_sr)
        - mod_env: blended RMS + positive-diff envelope for clean modulation spectrum peaks
        - transient_env: positive-diff-weighted envelope for crisp phase-folding offset estimation
        - env_sr: exact envelope frame rate (Hz)
    """
    y = np.asarray(audio, dtype=np.float64)
    nyq = sr * 0.5
    lo = max(20.0, 60.0) / nyq
    hi = min(0.95, 4000.0 / nyq)
    sos = butter(4, [lo, hi], btype="band", output="sos")

    # Zero-phase filtering prevents group-delay offset shift
    if len(y) > 30:
        y_filt = sosfiltfilt(sos, y)
    else:
        y_filt = y

    rect = np.abs(y_filt)
    n_frames = len(rect) // hop
    if n_frames < 8:
        empty = np.zeros(max(1, n_frames), dtype=np.float64)
        return empty, empty, sr / float(hop)

    frames = rect[: n_frames * hop].reshape(n_frames, hop)
    rms_env = np.sqrt(np.mean(frames * frames, axis=1))

    # First-order positive difference enhances percussive attack transients
    diff_env = np.maximum(0.0, np.diff(rms_env, prepend=rms_env[0]))

    rms_scale = float(np.percentile(rms_env, 99)) + 1e-12
    diff_scale = float(np.percentile(diff_env, 99)) + 1e-12
    rms_norm = rms_env / rms_scale
    diff_norm = diff_env / diff_scale

    mod_env = 0.35 * rms_norm + 0.65 * diff_norm
    transient_env = 0.15 * rms_norm + 0.85 * diff_norm
    env_sr = sr / float(hop)
    return mod_env, transient_env, env_sr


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
    n_fft: int = 65536,
) -> tuple[float, float, bool]:
    """Estimate BPM and SNR for a single modulation-envelope window.

    Uses zero-padded rFFT (n_fft=65536), harmonic product reinforcement, subharmonic checks
    (to reject 2x/3x harmonic lock without collapsing true Extratone pulses to 1/8), and
    low-band overtone rejection (so normal 120–180 BPM kick harmonics are not mistaken for
    300+ BPM Speedcore).

    Returns:
        (bpm, snr, is_valid_high_bpm)
    """
    n = len(seg)
    if n < 32:
        return 0.0, 0.0, False

    x = (seg - float(np.mean(seg))) * np.hanning(n)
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
    noise_floor = float(np.median(band_mag)) + 1e-12

    # Harmonic-reinforced score (HPS-style geometric boost at 2f and 3f)
    # Periodic kick trains have clear 2f and 3f harmonics; tonal artifacts do not.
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

    # Guard against locking onto 2x or 3x harmonic of a true fundamental inside [f_lo, f_hi]
    for div in (2, 3):
        sub_center = int(round(pk_idx / float(div)))
        if sub_center >= i_lo:
            sub_idx, sub_val = _local_peak_in_band(mag, sub_center, radius=max(2, int(round(0.08 / df))))
            sub_snr = sub_val / noise_floor
            if div == 2 and sub_val >= 0.48 * pk_val and sub_snr >= 5.0:
                pk_idx = sub_idx
                pk_val = sub_val
                break
            if div == 3 and sub_val >= 0.52 * pk_val and sub_snr >= 5.0:
                two_thirds_idx, two_thirds_val = _local_peak_in_band(
                    mag, int(round(sub_idx * 2)), radius=max(2, int(round(0.08 / df)))
                )
                if two_thirds_val >= 0.35 * pk_val:
                    pk_idx = sub_idx
                    pk_val = sub_val
                    break

    snr = pk_val / noise_floor
    exact_freq = _parabolic_peak_freq(mag, pk_idx, df)
    exact_bpm = exact_freq * 60.0

    # Low-band fundamental check: if a normal-tempo beat in [1.0 Hz, min(f_lo, 4.8 Hz)] (60–288 BPM)
    # is stronger and exact_freq is an integer multiple (2x..8x) of it, reject as a harmonic overtone.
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
                # Also reject if low normal beat overwhelmingly dominates (> 1.8x) regardless of harmonic ratio
                if low_pk_val > pk_val * 1.85:
                    return round(exact_bpm, 2), round(snr, 2), False

    return round(exact_bpm, 2), round(snr, 2), True


def _refine_segment_bpm(
    mod_env: np.ndarray,
    env_sr: float,
    start_sec: float,
    end_sec: float,
    rough_bpm: float,
) -> float:
    """Refine BPM over the full segment span using zero-padded rFFT + parabolic interpolation."""
    i0 = max(0, int(round(start_sec * env_sr)))
    i1 = min(len(mod_env), int(round(end_sec * env_sr)))
    seg = mod_env[i0:i1]
    if len(seg) < int(1.2 * env_sr):
        return rough_bpm

    x = (seg - float(np.mean(seg))) * np.hanning(len(seg))
    n_fft = max(65536, 1 << int(math.ceil(math.log2(len(x) * 4))))
    mag = np.abs(np.fft.rfft(x, n=n_fft))
    df = env_sr / float(n_fft)

    f_center = rough_bpm / 60.0
    f_lo = max(0.5, f_center * 0.96)
    f_hi = min(env_sr * 0.45, f_center * 1.04)
    b_lo = max(1, int(math.floor(f_lo / df)))
    b_hi = min(len(mag) - 2, int(math.ceil(f_hi / df)))
    if b_hi <= b_lo:
        return rough_bpm

    pk_idx = b_lo + int(np.argmax(mag[b_lo : b_hi + 1]))
    exact_bpm = _parabolic_peak_freq(mag, pk_idx, df) * 60.0

    # Snap cleanly to integer BPM if within 0.12 BPM
    nearest_int = round(exact_bpm)
    if abs(exact_bpm - nearest_int) <= 0.12:
        return float(nearest_int)
    return round(exact_bpm, 2)


def _estimate_segment_offset_phase_fold(
    transient_env: np.ndarray,
    env_sr: float,
    start_sec: float,
    end_sec: float,
    bpm: float,
) -> tuple[float, float, int]:
    """Compute exact millisecond offset and p85 residual via sub-ms phase folding on the 0.7256ms envelope."""
    i0 = max(0, int(round(start_sec * env_sr)))
    i1 = min(len(transient_env), int(round(end_sec * env_sr)))
    seg = transient_env[i0:i1]
    period_sec = 60.0 / max(1.0, bpm)
    beat_count = max(1, int(round((end_sec - start_sec) / period_sec)))

    if len(seg) < 8:
        return round(start_sec * 1000.0, 2), 0.0, beat_count

    # Frame center timestamps in seconds
    t_frames = (i0 + np.arange(len(seg), dtype=np.float64) + 0.5) / env_sr

    # Sub-millisecond phase bins across one beat period
    n_bins = int(np.clip(round(period_sec * env_sr * 2.0), 32, 512))
    bin_idx = np.floor(((t_frames % period_sec) / period_sec) * n_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    phase_hist = np.zeros(n_bins, dtype=np.float64)
    np.add.at(phase_hist, bin_idx, np.maximum(0.0, seg))

    # Circular Gaussian smoothing (~1.0 ms or 6% of period, whichever is smaller)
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

    phase_frac = ((pk + 0.5 + delta) % n_bins) / float(n_bins)
    phase_sec = phase_frac * period_sec

    # Anchor to the first beat >= start_sec (or closest within 0.25 period before start_sec)
    k0 = math.ceil((start_sec - phase_sec) / period_sec)
    aligned_start = max(0.0, k0 * period_sec + phase_sec)
    offset_ms = round(aligned_start * 1000.0, 2)

    # Estimate p85 residual (ms) using strong transient peaks inside this segment
    nz = seg[seg > 0]
    p85_ms = 0.0
    if nz.size >= 8:
        thresh = float(np.percentile(nz, 70))
        min_dist = max(1, int(round(period_sec * env_sr * 0.55)))
        peaks, _ = find_peaks(seg, height=thresh, distance=min_dist)
        if len(peaks) >= 4:
            pk_times = t_frames[peaks]
            phase_err = ((pk_times - aligned_start + 0.5 * period_sec) % period_sec) - 0.5 * period_sec
            p85_ms = round(float(np.percentile(np.abs(phase_err) * 1000.0, 85)), 2)

    return offset_ms, p85_ms, beat_count


def analyze_high_bpm(
    audio_path: Optional[str] = None,
    *,
    audio: Optional[np.ndarray] = None,
    sr: int = HIGH_BPM_DEFAULT_SR,
    audio_info: Optional[AudioInfo] = None,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
    win_sec: float = 2.0,
    hop_sec: float = 0.5,
    n_fft: int = 65536,
    snr_threshold: float = 6.5,
    merge_tol: float = 0.03,
) -> HighBpmResult:
    """Run the 200–3000 BPM High-BPM modulation-spectrum engine.

    Either `audio_path` or (`audio`, `sr`) must be provided.
    When `audio_path` is passed without `audio`, loads audio at native 44100 Hz.
    """
    if audio is None:
        if not audio_path:
            raise ValueError("必须提供 audio_path 或已解码的 audio 波形。")
        audio, sr, audio_info = load_audio(audio_path, target_sr=HIGH_BPM_DEFAULT_SR)

    duration = float(audio_info.duration) if audio_info is not None else len(audio) / float(sr)
    min_bpm = max(60.0, float(min_bpm))
    max_bpm = max(min_bpm + 10.0, min(6000.0, float(max_bpm)))

    mod_env, transient_env, env_sr = compute_subms_envelope(audio, sr=sr, hop=HIGH_BPM_HOP)
    n_env = len(mod_env)

    win_n = max(64, int(round(win_sec * env_sr)))
    hop_n = max(16, int(round(hop_sec * env_sr)))
    global_rms = float(np.sqrt(np.mean(mod_env * mod_env))) + 1e-12

    win_times: list[float] = []
    win_bpms: list[float] = []
    win_snrs: list[float] = []
    raw_hits: list[tuple[float, float, float, float]] = []  # (t0, t1, bpm, snr)

    pos = 0
    while pos + int(win_n * 0.5) < n_env:
        end = min(n_env, pos + win_n)
        seg = mod_env[pos:end]
        t0 = pos / env_sr
        t1 = min(duration, end / env_sr)
        t_mid = 0.5 * (t0 + t1)

        seg_rms = float(np.sqrt(np.mean(seg * seg)))
        if len(seg) < int(1.0 * env_sr) or seg_rms < global_rms * 0.20:
            win_times.append(round(t_mid, 2))
            win_bpms.append(0.0)
            win_snrs.append(0.0)
            pos += hop_n
            continue

        bpm, snr, is_valid = _estimate_window_bpm(seg, env_sr, min_bpm, max_bpm, n_fft=n_fft)
        win_times.append(round(t_mid, 2))
        win_bpms.append(bpm if is_valid else 0.0)
        win_snrs.append(snr if is_valid else 0.0)

        if is_valid and snr >= snr_threshold and min_bpm <= bpm <= max_bpm:
            raw_hits.append((t0, t1, bpm, snr))

        pos += hop_n

    # Merge adjacent high-confidence windows with BPM deviation < 3%
    grouped: list[dict] = []
    for t0, t1, bpm, snr in raw_hits:
        if grouped:
            prev = grouped[-1]
            prev_bpm = float(np.median(prev["bpms"]))
            gap = t0 - prev["end_sec"]
            dev = abs(bpm - prev_bpm) / max(1.0, prev_bpm)
            if gap <= hop_sec * 1.5 and dev < merge_tol:
                prev["end_sec"] = max(prev["end_sec"], t1)
                prev["bpms"].append(bpm)
                prev["snrs"].append(snr)
                continue
        grouped.append({
            "start_sec": t0,
            "end_sec": t1,
            "bpms": [bpm],
            "snrs": [snr],
        })

    # Filter out single-window glitches when there are longer segments or duration < 1.5s
    segments: list[HighBpmSegment] = []
    timing_points: list[TimingPoint] = []
    for g in grouped:
        dur_g = g["end_sec"] - g["start_sec"]
        if dur_g < 1.5:
            continue
        rough_bpm = float(np.median(g["bpms"]))
        refined_bpm = _refine_segment_bpm(mod_env, env_sr, g["start_sec"], g["end_sec"], rough_bpm)
        mean_snr = round(float(np.mean(g["snrs"])), 2)
        offset_ms, p85_ms, beat_count = _estimate_segment_offset_phase_fold(
            transient_env, env_sr, g["start_sec"], g["end_sec"], refined_bpm
        )
        seg_obj = HighBpmSegment(
            start_sec=round(g["start_sec"], 2),
            end_sec=round(g["end_sec"], 2),
            bpm=refined_bpm,
            snr=mean_snr,
            offset_ms=offset_ms,
            p85_ms=p85_ms,
            beat_count=beat_count,
        )
        segments.append(seg_obj)
        bl_ms = 60000.0 / max(1.0, refined_bpm)
        timing_points.append(
            TimingPoint(
                time_ms=offset_ms,
                bpm=refined_bpm,
                beat_length_ms=round(bl_ms, 6),
                osu_line=f"{int(round(offset_ms))},{bl_ms:.6f},4,1,0,100,1,0",
            )
        )

    peak_bpm = max((s.bpm for s in segments), default=0.0)
    if segments:
        longest = max(segments, key=lambda s: s.end_sec - s.start_sec)
        dominant_bpm = longest.bpm
    else:
        dominant_bpm = 0.0

    notes: list[str] = []
    if segments:
        seg_desc = " · ".join(
            f"{s.start_sec:.1f}s–{s.end_sec:.1f}s ({s.bpm:g} BPM, SNR {s.snr:.1f}, offset {s.offset_ms:.1f}ms)"
            for s in segments[:6]
        )
        notes.append(
            f"高速调制谱引擎（{min_bpm:g}–{max_bpm:g} BPM, 帧率 {env_sr:.1f} Hz / 0.73ms）："
            f"检出 {len(segments)} 段高置信度高速脉冲（峰值 {peak_bpm:g} BPM）：{seg_desc}。"
        )
    else:
        notes.append(
            f"高速调制谱引擎（{min_bpm:g}–{max_bpm:g} BPM）未检出高置信度超高速段，已回退保留常规 V2 测速结果。"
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
    )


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


def fuse_high_bpm_into_v2(
    base_v2: Optional[VariableTempoResult],
    high_res: HighBpmResult,
    duration: float,
    override_min_bpm: float = 300.0,
) -> VariableTempoResult:
    """Fuse high-confidence >= 300 BPM segments into regular V2 VariableTempoResult.

    - Normal sections retain their regular V2 segments & TimingPoints.
    - High-confidence >= 300 BPM segments cleanly split/override overlapping base segments.
    - If base_v2 is None or no base segments remain, builds a complete VariableTempoResult
      directly from the high-BPM segments.
    """
    override_segs = [s for s in high_res.segments if s.bpm >= override_min_bpm]

    # If no >= 300 BPM segments were found, but base_v2 is missing, use all detected high_res segments
    if not override_segs and base_v2 is None:
        override_segs = list(high_res.segments)

    if not override_segs:
        if base_v2 is not None:
            return VariableTempoResult(
                is_variable=base_v2.is_variable,
                tempo_mode=base_v2.tempo_mode,
                bpm_min=base_v2.bpm_min,
                bpm_max=base_v2.bpm_max,
                bpm_median=base_v2.bpm_median,
                segments=list(base_v2.segments),
                timing_points=list(base_v2.timing_points),
                beat_times_sec=list(base_v2.beat_times_sec),
                beat_bpms=list(base_v2.beat_bpms),
                viterbi_times_sec=list(base_v2.viterbi_times_sec),
                viterbi_bpms=list(base_v2.viterbi_bpms),
                ramp_model=base_v2.ramp_model,
                backend=f"{base_v2.backend} + high_bpm_scan",
                notes=list(base_v2.notes) + list(high_res.notes),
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

    # Start with base segments (copy) and carve out intervals occupied by override_segs
    carved_base: list[TempoSegment] = list(base_v2.segments) if (base_v2 and base_v2.segments) else []
    for hs in override_segs:
        next_base: list[TempoSegment] = []
        for bs in carved_base:
            # No overlap
            if bs.end_sec <= hs.start_sec + 0.05 or bs.start_sec >= hs.end_sec - 0.05:
                next_base.append(bs)
                continue
            # Left remainder
            if bs.start_sec < hs.start_sec - 1.0:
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
                    )
                )
            # Right remainder
            if bs.end_sec > hs.end_sec + 1.0:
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
                    )
                )
        carved_base = next_base

    # Convert override high-BPM segments into TempoSegment
    fused_segments: list[TempoSegment] = list(carved_base)
    for hs in override_segs:
        fused_segments.append(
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
            )
        )
    fused_segments.sort(key=lambda s: s.start_sec)

    # Rebuild unified TimingPoints chronologically
    base_tps = list(base_v2.timing_points) if base_v2 else []
    fused_tps: list[TimingPoint] = []
    for seg in fused_segments:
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
            # Keep base timing points inside this normal segment, or emit segment boundary redline
            s_lo_ms = seg.start_sec * 1000.0 - 80.0
            s_hi_ms = seg.end_sec * 1000.0 - 40.0
            in_tps = [tp for tp in base_tps if s_lo_ms <= tp.time_ms <= s_hi_ms]
            if in_tps:
                # Ensure the start of a post-high-BPM resumed segment has a redline near seg.offset_ms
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
    # Deduplicate redlines within 5 ms
    dedup_tps: list[TimingPoint] = []
    for tp in fused_tps:
        if dedup_tps and abs(tp.time_ms - dedup_tps[-1].time_ms) < 5.0:
            dedup_tps[-1] = tp
        else:
            dedup_tps.append(tp)

    # Rebuild continuous curve (viterbi_times_sec / viterbi_bpms) at 0.5s grid so HTML curveCanvas renders smoothly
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

    # Rebuild beat_times_sec & beat_bpms: keep base DP beats in normal sections, synthesize high-BPM beats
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

    # Ensure beat_bpms aligns with beat_times length (len == len(beat_times) - 1 or len(beat_times))
    if len(beat_bpms) > len(beat_times):
        beat_bpms = beat_bpms[: len(beat_times)]

    seg_bpms = [s.mean_bpm for s in fused_segments]
    bpm_min = round(min(seg_bpms), 2) if seg_bpms else 0.0
    bpm_max = round(max(seg_bpms), 2) if seg_bpms else 0.0
    bpm_median = round(float(np.median(v_bpms)), 2) if v_bpms else round(float(np.median(seg_bpms)), 2)

    has_normal = any(s.segment_type != "high_bpm" for s in fused_segments)
    if has_normal:
        tempo_mode = "高速混合变速 (High-BPM Hybrid)"
        is_variable = True
    elif len(fused_segments) > 1:
        tempo_mode = "超高速阶梯变速 (High-BPM Variable)"
        is_variable = True
    else:
        tempo_mode = "超高速恒速 (High-BPM)"
        is_variable = True  # Keep V2 mode active in HTML workbench so high-BPM timing points & segments display

    notes: list[str] = []
    notes.extend(high_res.notes)
    if base_v2:
        notes.append(
            f"混合曲融合：保留常规 V2 基底段落（{sum(1 for s in fused_segments if s.segment_type != 'high_bpm')} 段），"
            f"精确覆盖 {len(override_segs)} 段 ≥{override_min_bpm:g} BPM 超高速段，共生成 {len(dedup_tps)} 条红线。"
        )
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
        backend="high_bpm_mod_fft + dp_tempogram" if base_v2 else "high_bpm_mod_fft",
        notes=notes,
    )
