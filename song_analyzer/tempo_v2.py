"""V2.1 Variable Tempo Engine:
Local Tempogram + Viterbi Path + Adaptive Linear/Exponential Ramp Extrapolation (Two-Pass DP) + Segmenter.

Zero deep-learning dependencies required for the default pure-DSP backend (`dp_tempogram`),
while keeping an optional `beat_this` hook for neural beat tracking when installed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional
import numpy as np
from scipy.stats import theilslopes

from .audio_io import AudioInfo
from .hpss import OnsetFeatures


@dataclass
class TempoSegment:
    start_sec: float
    end_sec: float
    start_bpm: float
    end_bpm: float
    mean_bpm: float
    offset_ms: float
    segment_type: str  # "constant", "accelerando", "ritardando", "unmetered", "high_bpm", "break"
    beat_count: int
    p85_ms: float
    low_confidence: bool = False
    same_pulse_as_prev: bool = False
    pulse_ratio_label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


_PULSE_RATIO_TABLE: list[tuple[float, str]] = [
    (1.0 / 8.0, "同脉冲 ÷8"),
    (1.0 / 4.0, "同脉冲 ÷4"),
    (1.0 / 3.0, "同脉冲 ÷3"),
    (1.0 / 2.0, "同脉冲 ÷2"),
    (2.0 / 3.0, "同脉冲 ×2/3"),
    (3.0 / 4.0, "同脉冲 ×3/4"),
    (4.0 / 3.0, "同脉冲 ×4/3"),
    (3.0 / 2.0, "同脉冲 ×3/2"),
    (2.0, "同脉冲 ×2"),
    (3.0, "同脉冲 ×3"),
    (4.0, "同脉冲 ×4"),
    (8.0, "同脉冲 ×8"),
]


def tag_same_pulse_layers(segments: list[TempoSegment], tol: float = 0.025) -> int:
    """Detect simple integer/rational pulse-layer switches between adjacent reliable segments."""
    tagged = 0
    for seg in segments:
        seg.same_pulse_as_prev = False
        seg.pulse_ratio_label = ""
    for i in range(1, len(segments)):
        prev = segments[i - 1]
        curr = segments[i]
        if prev.segment_type == "break" or curr.segment_type == "break":
            continue
        if prev.low_confidence or curr.low_confidence or prev.p85_ms > 120.0 or curr.p85_ms > 120.0:
            continue
        if prev.mean_bpm <= 0.0 or curr.mean_bpm <= 0.0:
            continue
        ratio = curr.mean_bpm / prev.mean_bpm
        for target, label in _PULSE_RATIO_TABLE:
            if abs(ratio - target) / target <= tol:
                curr.same_pulse_as_prev = True
                curr.pulse_ratio_label = label
                tagged += 1
                break
    return tagged


@dataclass
class TimingPoint:
    time_ms: float
    bpm: float
    beat_length_ms: float
    osu_line: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RampModelFit:
    model_type: str      # "exponential" (constant dBPM/beat) or "linear" (constant dBPM/sec)
    r2: float
    start_sec: float
    end_sec: float
    start_bpm: float
    end_bpm: float
    rate_desc: str       # human-readable rate description

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VariableTempoResult:
    is_variable: bool
    tempo_mode: str              # "恒速", "阶梯变速", "连续渐变速 (Accelerando)", "连续渐慢 (Ritardando)", "复合变速"
    bpm_min: float
    bpm_max: float
    bpm_median: float
    segments: list[TempoSegment]
    timing_points: list[TimingPoint]
    beat_times_sec: list[float]
    beat_bpms: list[float]
    viterbi_times_sec: list[float]
    viterbi_bpms: list[float]
    ramp_model: Optional[RampModelFit]
    backend: str
    notes: list[str]
    raw_segments: list[TempoSegment] = field(default_factory=list)
    raw_timing_points: list[TimingPoint] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "is_variable": self.is_variable,
            "tempo_mode": self.tempo_mode,
            "bpm_min": self.bpm_min,
            "bpm_max": self.bpm_max,
            "bpm_median": self.bpm_median,
            "segments": [s.to_dict() for s in self.segments],
            "timing_points": [tp.to_dict() for tp in self.timing_points],
            "beat_times_sec": self.beat_times_sec,
            "beat_bpms": self.beat_bpms,
            "viterbi_times_sec": self.viterbi_times_sec,
            "viterbi_bpms": self.viterbi_bpms,
            "ramp_model": self.ramp_model.to_dict() if self.ramp_model else None,
            "backend": self.backend,
            "notes": self.notes,
        }
        if self.raw_segments:
            d["raw_segments"] = [s.to_dict() for s in self.raw_segments]
        if self.raw_timing_points:
            d["raw_timing_points"] = [tp.to_dict() for tp in self.raw_timing_points]
        return d


def _compute_local_tempogram(
    onset: np.ndarray,
    env_sr: float,
    duration: float,
    bpm_min: float = 65.0,
    bpm_max: float = 320.0,
    bpm_step: float = 1.0,
    win_sec: float = 5.0,
    hop_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute harmonic-enhanced local autocorrelation tempogram S[time_idx, bpm_idx]."""
    ds = max(1, int(round(env_sr / 200.0)))
    sig = onset[::ds]
    sr = env_sr / float(ds)

    bpms = np.arange(bpm_min, bpm_max + 1e-6, bpm_step, dtype=np.float64)
    lags1_f = sr * 60.0 / bpms
    lags2_f = lags1_f * 2.0

    log_prior = -0.08 * ((np.log2(bpms / 155.0)) ** 2)
    prior = np.exp(log_prior)

    win_n = int(round(win_sec * sr))
    hop_n = max(1, int(round(hop_sec * sr)))
    n_total = len(sig)

    times: list[float] = []
    rows: list[np.ndarray] = []
    energies: list[float] = []

    max_lag = int(np.ceil(np.max(lags2_f))) + 3
    nfft = 1 << int(np.ceil(np.log2(win_n + max_lag)))

    start = 0
    while start + int(win_n * 0.4) < n_total:
        end = min(n_total, start + win_n)
        seg = sig[start:end]
        center_t = (start + end) * 0.5 / sr
        energy = float(np.sqrt(np.mean(seg ** 2)))
        energies.append(energy)
        times.append(center_t)

        if len(seg) < int(2.5 * sr) or energy < 1e-6:
            rows.append(np.zeros(len(bpms), dtype=np.float64))
            start += hop_n
            continue

        x = seg - np.mean(seg)
        denom = float(np.dot(x, x)) + 1e-12
        fx = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(fx * np.conj(fx), n=nfft)[: len(seg)] / denom
        ac = np.maximum(0.0, ac)

        n_seg = len(ac)
        valid1 = lags1_f < (n_seg - 2)
        l1_0 = np.floor(lags1_f[valid1]).astype(np.int32)
        f1 = lags1_f[valid1] - l1_0
        c1_vals = (1.0 - f1) * ac[l1_0] + f1 * ac[l1_0 + 1]

        c2_vals = np.copy(c1_vals)
        l2_sub = lags2_f[valid1]
        valid2 = l2_sub < (n_seg - 2)
        if np.any(valid2):
            l2_0 = np.floor(l2_sub[valid2]).astype(np.int32)
            f2 = l2_sub[valid2] - l2_0
            c2_vals[valid2] = (1.0 - f2) * ac[l2_0] + f2 * ac[l2_0 + 1]

        scores = np.zeros(len(bpms), dtype=np.float64)
        scores[valid1] = (0.62 * c1_vals + 0.38 * c2_vals) * prior[valid1]

        mx = float(np.max(scores))
        if mx > 1e-6:
            scores = scores / mx
        rows.append(scores)
        start += hop_n

    return (
        np.array(times, dtype=np.float64),
        bpms,
        np.vstack(rows) if rows else np.zeros((0, len(bpms))),
        np.array(energies, dtype=np.float64),
    )


def _viterbi_tempo_path(
    times: np.ndarray,
    bpms: np.ndarray,
    S: np.ndarray,
    energies: np.ndarray,
) -> np.ndarray:
    """Find globally optimal smooth/piecewise-smooth tempo trajectory b*(t) using Viterbi DP."""
    T, B = S.shape
    if T == 0:
        return np.array([], dtype=np.float64)

    global_e = float(np.median(energies[energies > 0])) if np.any(energies > 0) else 1.0
    weights = np.clip((energies / (global_e * 0.45 + 1e-12)) ** 1.5, 0.04, 1.0)

    log_b = np.log2(bpms)
    diff = np.abs(log_b[:, None] - log_b[None, :])

    step_cap = 1.65
    trans_cost = np.minimum(step_cap, 22.0 * (diff ** 2) + 1.8 * diff)
    harmonic_mask = (
        (np.abs(diff - 1.0) < 0.04)
        | (np.abs(diff - np.log2(1.5)) < 0.035)
        | (np.abs(diff - np.log2(4.0 / 3.0)) < 0.03)
    )
    trans_cost = np.where(harmonic_mask, trans_cost + 0.45, trans_cost)

    dp = np.zeros((T, B), dtype=np.float64)
    back = np.zeros((T, B), dtype=np.int32)

    dp[0] = weights[0] * S[0]
    for t in range(1, T):
        cand = dp[t - 1][:, None] - trans_cost
        best_prev = np.argmax(cand, axis=0)
        back[t] = best_prev
        dp[t] = cand[best_prev, np.arange(B)] + weights[t] * S[t]

    path_idx = np.zeros(T, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        path_idx[t] = back[t + 1, path_idx[t + 1]]

    return bpms[path_idx]


def _detect_audible_span(features: OnsetFeatures, duration: float) -> tuple[float, float]:
    """Estimate active audible start and end timestamps (seconds) from waveform peaks."""
    t_start = max(0.0, features.first_sound_ms / 1000.0)
    peaks = np.asarray(features.waveform_peaks, dtype=np.float64)
    if peaks.size == 0:
        return t_start, duration
    mx = float(np.max(peaks))
    if mx <= 1e-12:
        return t_start, duration
    audible = np.where(peaks >= mx * 0.012)[0]
    if audible.size == 0:
        return t_start, duration
    t_end = min(duration, (int(audible[-1]) + 1) * duration / float(peaks.size))
    return round(t_start, 2), round(max(t_start + 1.0, t_end), 2)


def _fit_and_extrapolate_ramp(
    v_times: np.ndarray,
    v_path: np.ndarray,
    energies: np.ndarray,
    t_start: float,
    t_end: float,
) -> tuple[np.ndarray, Optional[RampModelFit]]:
    """
    Two-Pass Endpoint Extrapolation:
    When high-SNR middle region exhibits a clean monotonic continuous ramp (R^2 >= 0.90),
    compare Linear (dBPM/dt = const) vs Exponential (dBPM/dbeat = const) models,
    pick the higher-R^2 law, and extrapolate smoothly to both endpoints [t_start, t_end].
    """
    if len(v_times) < 12:
        return v_path, None

    dur = float(v_times[-1])
    med_e = float(np.median(energies[energies > 0])) if np.any(energies > 0) else 0.0
    # Exclude low-energy intro/outro and window boundary margins
    margin_l = max(8.0, dur * 0.14)
    margin_r = max(5.0, dur * 0.05)
    mask = (energies >= med_e * 0.45) & (v_times >= margin_l) & (v_times <= dur - margin_r)

    if int(np.sum(mask)) < 10:
        return v_path, None

    t_mid = v_times[mask]
    b_mid = v_path[mask]

    # Must show substantial tempo span (>= 15 BPM) so steady tracks are never touched
    span = float(np.percentile(b_mid, 95) - np.percentile(b_mid, 5))
    if span < 15.0:
        return v_path, None

    # 1. Robust Theil-Sen Linear model: b(t) = a + k * t (immune to up to ~29% octave-flip outliers)
    k_lin, a_lin, _, _ = theilslopes(b_mid, t_mid)
    pred_lin = a_lin + k_lin * t_mid
    ss_tot = float(np.sum((b_mid - np.mean(b_mid)) ** 2)) + 1e-12
    r2_lin = 1.0 - float(np.sum((b_mid - pred_lin) ** 2)) / ss_tot

    # 2. Robust Theil-Sen Exponential model: log(b(t)) = log(b0) + r * t (exact law when dBPM/dbeat = const)
    r_exp, log_b0, _, _ = theilslopes(np.log(np.maximum(b_mid, 1.0)), t_mid)
    b0_exp = float(np.exp(log_b0))
    pred_exp = b0_exp * np.exp(r_exp * t_mid)
    r2_exp = 1.0 - float(np.sum((b_mid - pred_exp) ** 2)) / ss_tot

    # Reject if neither model explains the middle region cleanly (e.g. step jumps or complex SV)
    if max(r2_lin, r2_exp) < 0.85:
        return v_path, None

    # Iterative outlier trimming (1 round) for ultra-clean fit
    if r2_exp >= r2_lin:
        rel_err = np.abs(b_mid - pred_exp) / np.maximum(pred_exp, 1.0)
        inliers = rel_err < 0.06
        if int(np.sum(inliers)) >= 10:
            r_exp, log_b0 = np.polyfit(t_mid[inliers], np.log(b_mid[inliers]), 1)
            b0_exp = float(np.exp(log_b0))
            pred_exp_in = b0_exp * np.exp(r_exp * t_mid[inliers])
            ss_in = float(np.sum((b_mid[inliers] - np.mean(b_mid[inliers])) ** 2)) + 1e-12
            r2_final = 1.0 - float(np.sum((b_mid[inliers] - pred_exp_in) ** 2)) / ss_in
        else:
            r2_final = r2_exp

        refined_path = np.clip(b0_exp * np.exp(r_exp * v_times), 40.0, 400.0)
        b_start = float(b0_exp * np.exp(r_exp * t_start))
        b_end = float(b0_exp * np.exp(r_exp * t_end))
        db_per_beat = 60.0 * r_exp
        rate_desc = f"指数加速规律（每拍 {db_per_beat:+.3f} BPM / 每2拍 {2 * db_per_beat:+.3f} BPM）"
        fit = RampModelFit(
            model_type="exponential",
            r2=round(float(r2_final), 5),
            start_sec=t_start,
            end_sec=t_end,
            start_bpm=round(b_start, 2),
            end_bpm=round(b_end, 2),
            rate_desc=rate_desc,
        )
        return refined_path, fit

    # Linear model wins
    rel_err = np.abs(b_mid - pred_lin) / np.maximum(pred_lin, 1.0)
    inliers = rel_err < 0.06
    if int(np.sum(inliers)) >= 10:
        k_lin, a_lin = np.polyfit(t_mid[inliers], b_mid[inliers], 1)
        pred_lin_in = a_lin + k_lin * t_mid[inliers]
        ss_in = float(np.sum((b_mid[inliers] - np.mean(b_mid[inliers])) ** 2)) + 1e-12
        r2_final = 1.0 - float(np.sum((b_mid[inliers] - pred_lin_in) ** 2)) / ss_in
    else:
        r2_final = r2_lin

    refined_path = np.clip(a_lin + k_lin * v_times, 40.0, 400.0)
    b_start = float(a_lin + k_lin * t_start)
    b_end = float(a_lin + k_lin * t_end)
    rate_desc = f"线性变速规律（每秒 {k_lin:+.3f} BPM）"
    fit = RampModelFit(
        model_type="linear",
        r2=round(float(r2_final), 5),
        start_sec=t_start,
        end_sec=t_end,
        start_bpm=round(b_start, 2),
        end_bpm=round(b_end, 2),
        rate_desc=rate_desc,
    )
    return refined_path, fit


def _dp_beat_track_variable(
    perc_flux: np.ndarray,
    env_sr: float,
    viterbi_times: np.ndarray,
    viterbi_bpms: np.ndarray,
    t_start: float,
    t_end: float,
    tightness: float = 125.0,
) -> np.ndarray:
    """Ellis (2007) Dynamic Programming Beat Tracker guided by time-varying tempo curve T(t)."""
    ds = max(1, int(round(env_sr / 200.0)))
    onset = perc_flux[::ds].astype(np.float64)
    sr = env_sr / float(ds)
    N = len(onset)
    if N < 20 or len(viterbi_times) == 0:
        return np.array([], dtype=np.float64)

    sigma = max(0.8, 0.008 * sr)
    rad = int(np.ceil(3 * sigma))
    kx = np.arange(-rad, rad + 1)
    kern = np.exp(-0.5 * (kx / sigma) ** 2)
    kern /= np.sum(kern)
    local_score = np.convolve(onset, kern, mode="same")
    mx = float(np.max(local_score))
    if mx > 1e-12:
        local_score = local_score / mx

    # Mildly boost quiet intro/outro onsets (local AGC) so DP locks onto weak boundary hits
    win_agc = int(round(3.0 * sr))
    local_env = np.convolve(local_score, np.ones(win_agc) / win_agc, mode="same")
    agc_score = local_score / (local_env + 0.08)
    agc_score = agc_score / (float(np.max(agc_score)) + 1e-12)
    score_sig = 0.6 * local_score + 0.4 * agc_score

    frame_times = np.arange(N) / sr
    frame_bpms = np.interp(frame_times, viterbi_times, viterbi_bpms)
    frame_periods = np.clip(sr * 60.0 / frame_bpms, sr * 0.14, sr * 1.25)

    cum_score = np.zeros(N, dtype=np.float64)
    backlink = np.full(N, -1, dtype=np.int32)

    for n in range(N):
        p = frame_periods[n]
        lo = max(0, int(round(n - 1.55 * p)))
        hi = int(round(n - 0.60 * p))
        if hi <= lo:
            cum_score[n] = score_sig[n]
            continue

        prev_idx = np.arange(lo, hi)
        dt = (n - prev_idx).astype(np.float64)
        penalty = tightness * (np.log(dt / p) ** 2)
        cand = cum_score[prev_idx] - penalty
        best_rel = int(np.argmax(cand))
        best_val = float(cand[best_rel])

        if best_val > 0.0:
            cum_score[n] = score_sig[n] + best_val
            backlink[n] = int(prev_idx[best_rel])
        else:
            cum_score[n] = score_sig[n]

    end_limit = min(N - 1, int(round(t_end * sr)))
    tail_start = max(0, end_limit - int(2.5 * sr))
    end_idx = tail_start + int(np.argmax(cum_score[tail_start : end_limit + 1]))

    beats: list[int] = []
    cur = end_idx
    while cur >= 0:
        beats.append(cur)
        cur = int(backlink[cur])
    beats.reverse()

    beat_times = np.array(beats, dtype=np.float64) / sr
    # Keep beats within audible range [t_start - 0.15s, t_end + 0.15s]
    keep = (beat_times >= max(0.0, t_start - 0.15)) & (beat_times <= t_end + 0.15)
    return beat_times[keep]


def _refine_segment_bpm_autocorr(
    perc_flux: np.ndarray,
    env_sr: float,
    t0: float,
    t1: float,
    rough_bpm: float,
) -> tuple[float, float]:
    """Sub-frame parabolic autocorrelation refinement for a steady tempo segment."""
    i0 = max(0, int(round(t0 * env_sr)))
    i1 = min(len(perc_flux), int(round(t1 * env_sr)))
    if i1 - i0 < int(3.5 * env_sr) or rough_bpm < 50.0:
        return rough_bpm, 0.0
    x = perc_flux[i0:i1].astype(np.float64)
    x = x - np.mean(x)
    denom = float(np.dot(x, x)) + 1e-12
    nfft = 1 << int(np.ceil(np.log2(len(x) * 2)))
    fx = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(fx * np.conj(fx), n=nfft)[: len(x)] / denom

    bpm_lo = max(55.0, rough_bpm * 0.92)
    bpm_hi = min(380.0, rough_bpm * 1.08)
    lag_hi = min(len(ac) - 2, int(np.ceil(env_sr * 60.0 / bpm_lo)))
    lag_lo = max(2, int(np.floor(env_sr * 60.0 / bpm_hi)))
    if lag_hi <= lag_lo:
        return rough_bpm, 0.0

    sub = ac[lag_lo : lag_hi + 1]
    rel_pk = int(np.argmax(sub))
    pk = lag_lo + rel_pk
    strength = float(ac[pk])

    # 3-point parabolic interpolation around peak lag
    y_l, y_c, y_r = float(ac[pk - 1]), float(ac[pk]), float(ac[pk + 1])
    den = y_l - 2.0 * y_c + y_r
    delta = 0.5 * (y_l - y_r) / den if abs(den) > 1e-12 else 0.0
    delta = max(-0.5, min(0.5, delta))
    exact_lag = pk + delta
    refined_bpm = 60.0 * env_sr / max(1.0, exact_lag)
    return refined_bpm, strength


def _segment_and_classify_tempo(
    beat_times: np.ndarray,
    viterbi_times: np.ndarray,
    viterbi_bpms: np.ndarray,
    ramp_fit: Optional[RampModelFit],
    perc_flux: Optional[np.ndarray] = None,
    env_sr: float = 500.0,
) -> tuple[bool, str, list[TempoSegment], list[TimingPoint], list[float]]:
    """Classify tempo curve and emit macro segments + osu! TimingPoints."""
    if len(beat_times) < 8:
        return False, "恒速", [], [], []

    ibis = np.diff(beat_times)
    raw_bpms = 60.0 / np.maximum(ibis, 1e-4)

    smooth_bpms = np.copy(raw_bpms)
    for i in range(1, len(raw_bpms) - 1):
        smooth_bpms[i] = float(np.median(raw_bpms[i - 1 : i + 2]))

    bpm_med = float(np.median(smooth_bpms))
    steady_frac = float(np.mean(np.abs(smooth_bpms - bpm_med) <= max(1.8, bpm_med * 0.015)))
    viterbi_span = float(np.percentile(viterbi_bpms, 92) - np.percentile(viterbi_bpms, 8))

    if ramp_fit is None and steady_frac >= 0.84 and viterbi_span <= 3.0:
        k = np.arange(len(beat_times), dtype=np.float64)
        slope, intercept = np.polyfit(k, beat_times, 1)
        fit_bpm = round(60.0 / slope, 2)
        nearest_int = round(fit_bpm)
        snapped = float(nearest_int) if abs(fit_bpm - nearest_int) <= 0.1 else fit_bpm
        residuals_ms = np.abs(beat_times - (slope * k + intercept)) * 1000.0
        p85 = round(float(np.percentile(residuals_ms, 85)), 1)
        off_ms = round((intercept % slope) * 1000.0, 1)
        beat_len = 60000.0 / snapped
        seg = TempoSegment(
            start_sec=round(float(beat_times[0]), 2),
            end_sec=round(float(beat_times[-1]), 2),
            start_bpm=snapped,
            end_bpm=snapped,
            mean_bpm=snapped,
            offset_ms=off_ms,
            segment_type="constant",
            beat_count=len(beat_times),
            p85_ms=p85,
        )
        tp = TimingPoint(
            time_ms=off_ms,
            bpm=snapped,
            beat_length_ms=round(beat_len, 6),
            osu_line=f"{int(round(off_ms))},{beat_len:.6f},4,1,0,100,1,0",
        )
        return False, "恒速", [seg], [tp], [round(float(b), 2) for b in smooth_bpms]

    # Variable tempo
    if ramp_fit is not None:
        is_acc = ramp_fit.end_bpm > ramp_fit.start_bpm
        tag = "指数" if ramp_fit.model_type == "exponential" else "线性"
        tempo_mode = f"连续{tag}渐加速 (Accelerando)" if is_acc else f"连续{tag}渐慢 (Ritardando)"
    else:
        t_mid = beat_times[:-1]
        global_slope, global_int = np.polyfit(t_mid, smooth_bpms, 1)
        pred_linear = global_slope * t_mid + global_int
        r2_linear = 1.0 - float(np.sum((smooth_bpms - pred_linear) ** 2)) / (
            float(np.sum((smooth_bpms - np.mean(smooth_bpms)) ** 2)) + 1e-12
        )
        if r2_linear >= 0.78 and abs(global_slope) >= 0.15:
            tempo_mode = "连续渐变速 (Accelerando)" if global_slope > 0 else "连续渐慢 (Ritardando)"
        else:
            step_jumps = np.sum(np.abs(np.diff(smooth_bpms)) > 6.0)
            tempo_mode = "阶梯变速" if step_jumps >= 1 and r2_linear < 0.55 else "复合变速"

    segments: list[TempoSegment] = []
    timing_points: list[TimingPoint] = []

    if tempo_mode.startswith("连续"):
        # Use refined Viterbi/fitted curve for clean per-measure BPM values, anchored to actual DP beat times
        last_emitted_bpm = -999.0
        for i in range(0, len(beat_times) - 1, 4):
            t_here = float(beat_times[i])
            if ramp_fit is not None:
                local_bpm = float(np.interp(t_here, viterbi_times, viterbi_bpms))
            else:
                j = min(len(beat_times) - 1, i + 4)
                local_bpm = float(np.median(smooth_bpms[i:j]))
            local_bpm = round(local_bpm, 2)
            if abs(local_bpm - round(local_bpm)) <= 0.25:
                local_bpm = float(round(local_bpm))
            if abs(local_bpm - last_emitted_bpm) >= 1.0 or i == 0:
                t_ms = round(t_here * 1000.0, 1)
                bl = 60000.0 / local_bpm
                timing_points.append(
                    TimingPoint(
                        time_ms=t_ms,
                        bpm=local_bpm,
                        beat_length_ms=round(bl, 6),
                        osu_line=f"{int(round(t_ms))},{bl:.6f},4,1,0,100,1,0",
                    )
                )
                last_emitted_bpm = local_bpm

        n_chunks = min(5, max(2, int((beat_times[-1] - beat_times[0]) / 28.0)))
        edges = np.linspace(0, len(beat_times) - 1, n_chunks + 1).astype(int)
        for c in range(n_chunks):
            a, b_idx = int(edges[c]), int(edges[c + 1])
            if b_idx <= a + 2:
                continue
            seg_bt = beat_times[a : b_idx + 1]
            seg_bpms = smooth_bpms[a:b_idx]
            if ramp_fit is not None:
                s_bpm = round(float(np.interp(seg_bt[0], viterbi_times, viterbi_bpms)), 1)
                e_bpm = round(float(np.interp(seg_bt[-1], viterbi_times, viterbi_bpms)), 1)
            else:
                s_bpm = round(float(np.median(seg_bpms[: max(2, len(seg_bpms) // 5)])), 1)
                e_bpm = round(float(np.median(seg_bpms[-max(2, len(seg_bpms) // 5) :])), 1)
            m_bpm = round(float(np.mean(seg_bpms)), 1)
            stype = "accelerando" if e_bpm > s_bpm + 2.0 else ("ritardando" if e_bpm < s_bpm - 2.0 else "constant")
            # Compare each beat interval against the refined curve
            expected_bpms = np.interp(seg_bt[:-1], viterbi_times, viterbi_bpms)
            bpm_err = np.abs(seg_bpms - expected_bpms)
            ms_err = (bpm_err / np.maximum(expected_bpms, 1.0)) * (60000.0 / np.maximum(expected_bpms, 1.0))
            segments.append(
                TempoSegment(
                    start_sec=round(float(seg_bt[0]), 2),
                    end_sec=round(float(seg_bt[-1]), 2),
                    start_bpm=s_bpm,
                    end_bpm=e_bpm,
                    mean_bpm=m_bpm,
                    offset_ms=round(float(seg_bt[0]) * 1000.0, 1),
                    segment_type=stype,
                    beat_count=b_idx - a + 1,
                    p85_ms=round(float(np.percentile(ms_err, 85)), 1),
                )
            )
    else:
        boundaries = [0]
        win = 8
        i = win
        while i < len(smooth_bpms) - win:
            left_med = float(np.median(smooth_bpms[i - win : i]))
            right_med = float(np.median(smooth_bpms[i : i + win]))
            if abs(right_med - left_med) >= max(6.0, left_med * 0.055):
                if i - boundaries[-1] >= 12:
                    # Snap boundary to the sharpest local BPM jump within +/- 3 beats
                    lo_s = max(boundaries[-1] + 4, i - 3)
                    hi_s = min(len(smooth_bpms) - 4, i + 3)
                    if hi_s > lo_s:
                        jump_idx = lo_s + int(np.argmax(np.abs(np.diff(smooth_bpms[lo_s : hi_s + 1])))) + 1
                    else:
                        jump_idx = i
                    boundaries.append(jump_idx)
                    i = jump_idx + win
                    continue
            i += 1
        boundaries.append(len(smooth_bpms))

        # Post-merge pass 1: merge adjacent segments with similar median BPM (within 5%)
        merged_bounds = [boundaries[0]]
        for b_next in boundaries[1:]:
            if len(merged_bounds) >= 2:
                prev_a, prev_b = merged_bounds[-2], merged_bounds[-1]
                med_prev = float(np.median(smooth_bpms[prev_a:prev_b]))
                med_cur = float(np.median(smooth_bpms[prev_b:b_next]))
                if abs(med_cur - med_prev) <= max(4.5, med_prev * 0.05):
                    merged_bounds[-1] = b_next
                    continue
            merged_bounds.append(b_next)

        # Post-merge pass 2: absorb tiny high-jitter transition bridges between two stable segments
        clean_bounds = [merged_bounds[0]]
        idx_m = 1
        while idx_m < len(merged_bounds) - 1:
            a_m = clean_bounds[-1]
            b_m = merged_bounds[idx_m]
            c_m = merged_bounds[idx_m + 1]
            seg_len = b_m - a_m
            if seg_len <= 13 and (c_m - b_m) >= 12:
                seg_bt_chk = beat_times[a_m : b_m + 1]
                k_chk = np.arange(len(seg_bt_chk), dtype=np.float64)
                sl_c, in_c = np.polyfit(k_chk, seg_bt_chk, 1)
                p85_c = float(np.percentile(np.abs(seg_bt_chk - (sl_c * k_chk + in_c)) * 1000.0, 85))
                if p85_c > 42.0 and len(clean_bounds) >= 2:
                    # Snap boundary to sharpest jump inside this short bridge instead of keeping fake ramp
                    jump_rel = int(np.argmax(np.abs(np.diff(smooth_bpms[a_m:b_m])))) + 1 if b_m > a_m + 1 else 0
                    clean_bounds[-1] = a_m + jump_rel
                    idx_m += 1
                    continue
            clean_bounds.append(b_m)
            idx_m += 1
        clean_bounds.append(merged_bounds[-1])

        for idx in range(len(clean_bounds) - 1):
            a, b_idx = clean_bounds[idx], clean_bounds[idx + 1]
            if b_idx <= a + 2:
                continue
            seg_bt = beat_times[a : b_idx + 1]
            seg_bpms = smooth_bpms[a:b_idx]
            s_bpm = round(float(np.median(seg_bpms[: max(2, len(seg_bpms) // 4)])), 1)
            e_bpm = round(float(np.median(seg_bpms[-max(2, len(seg_bpms) // 4) :])), 1)
            m_bpm = round(float(np.median(seg_bpms)), 2)

            if abs(e_bpm - s_bpm) > max(6.0, m_bpm * 0.045):
                stype = "accelerando" if e_bpm > s_bpm else "ritardando"
            else:
                stype = "constant"
                # Sub-frame autocorrelation refinement for steady segments >= 4.5s
                if perc_flux is not None and (seg_bt[-1] - seg_bt[0]) >= 4.5:
                    ref_bpm, ac_str = _refine_segment_bpm_autocorr(
                        perc_flux, env_sr, float(seg_bt[0]), float(seg_bt[-1]), m_bpm
                    )
                    if ac_str >= 0.22:
                        m_bpm = round(ref_bpm, 2)
                        if ac_str >= 0.28 and abs(m_bpm - round(m_bpm)) <= 0.22:
                            m_bpm = float(round(m_bpm))
                        s_bpm = round(m_bpm, 1)
                        e_bpm = round(m_bpm, 1)
                if abs(m_bpm - round(m_bpm)) <= 0.2:
                    m_bpm = float(round(m_bpm))

            def _emit_constant_subseg(sub_bt: np.ndarray, bpm_val: float) -> None:
                period = 60.0 / max(1.0, bpm_val)
                phases = 2.0 * np.pi * ((sub_bt % period) / period)
                mean_angle = float(np.arctan2(np.mean(np.sin(phases)), np.mean(np.cos(phases))))
                if mean_angle < 0:
                    mean_angle += 2.0 * np.pi
                phase_sec = (mean_angle / (2.0 * np.pi)) * period
                k0 = round((float(sub_bt[0]) - phase_sec) / period)
                aligned_start = max(0.0, k0 * period + phase_sec)
                phase_diff = ((sub_bt - aligned_start + 0.5 * period) % period) - 0.5 * period
                res_ms = np.abs(phase_diff) * 1000.0
                p85_val = round(float(np.percentile(res_ms, 85)), 1)
                t_ms_val = round(aligned_start * 1000.0, 1)
                bl_val = 60000.0 / bpm_val
                segments.append(
                    TempoSegment(
                        start_sec=round(float(sub_bt[0]), 2),
                        end_sec=round(float(sub_bt[-1]), 2),
                        start_bpm=round(bpm_val, 1),
                        end_bpm=round(bpm_val, 1),
                        mean_bpm=bpm_val,
                        offset_ms=t_ms_val,
                        segment_type="constant",
                        beat_count=len(sub_bt),
                        p85_ms=p85_val,
                    )
                )
                timing_points.append(
                    TimingPoint(
                        time_ms=t_ms_val,
                        bpm=bpm_val,
                        beat_length_ms=round(bl_val, 6),
                        osu_line=f"{int(round(t_ms_val))},{bl_val:.6f},4,1,0,100,1,0",
                    )
                )

            if stype == "constant":
                # Check for same-BPM phase-reset (e.g. half-beat pause / glitch drop) when p85 > 45ms
                period = 60.0 / max(1.0, m_bpm)
                ph_all = 2.0 * np.pi * ((seg_bt % period) / period)
                ang_all = float(np.arctan2(np.mean(np.sin(ph_all)), np.mean(np.cos(ph_all))))
                if ang_all < 0:
                    ang_all += 2.0 * np.pi
                ph_sec_all = (ang_all / (2.0 * np.pi)) * period
                err_all = np.abs(((seg_bt - ph_sec_all + 0.5 * period) % period) - 0.5 * period) * 1000.0
                p85_all = float(np.percentile(err_all, 85))

                split_idx = -1
                if len(seg_bt) >= 24 and p85_all > 45.0:
                    base_err = float(np.sum(err_all)) + 1e-9
                    best_score = base_err
                    for sp in range(8, len(seg_bt) - 8):
                        ph_l, ph_r = ph_all[:sp], ph_all[sp:]
                        al = float(np.arctan2(np.mean(np.sin(ph_l)), np.mean(np.cos(ph_l))))
                        ar = float(np.arctan2(np.mean(np.sin(ph_r)), np.mean(np.cos(ph_r))))
                        al = al + 2.0 * np.pi if al < 0 else al
                        ar = ar + 2.0 * np.pi if ar < 0 else ar
                        pl = (al / (2.0 * np.pi)) * period
                        pr = (ar / (2.0 * np.pi)) * period
                        jump_ms = abs(((pr - pl + 0.5 * period) % period) - 0.5 * period) * 1000.0
                        if jump_ms < 55.0:
                            continue
                        el = np.abs(((seg_bt[:sp] - pl + 0.5 * period) % period) - 0.5 * period) * 1000.0
                        er = np.abs(((seg_bt[sp:] - pr + 0.5 * period) % period) - 0.5 * period) * 1000.0
                        tot_e = float(np.sum(el) + np.sum(er))
                        if tot_e < best_score:
                            best_score = tot_e
                            split_idx = sp
                    if split_idx > 0 and best_score > base_err * 0.62:
                        split_idx = -1

                if split_idx > 0:
                    _emit_constant_subseg(seg_bt[:split_idx], m_bpm)
                    _emit_constant_subseg(seg_bt[split_idx:], m_bpm)
                else:
                    _emit_constant_subseg(seg_bt, m_bpm)
            else:
                k = np.arange(len(seg_bt), dtype=np.float64)
                slope, intercept = np.polyfit(k, seg_bt, 1)
                res_ms = np.abs(seg_bt - (slope * k + intercept)) * 1000.0
                t_ms = round(float(seg_bt[0]) * 1000.0, 1)
                bl = 60000.0 / m_bpm
                segments.append(
                    TempoSegment(
                        start_sec=round(float(seg_bt[0]), 2),
                        end_sec=round(float(seg_bt[-1]), 2),
                        start_bpm=s_bpm,
                        end_bpm=e_bpm,
                        mean_bpm=m_bpm,
                        offset_ms=t_ms,
                        segment_type=stype,
                        beat_count=len(seg_bt),
                        p85_ms=round(float(np.percentile(res_ms, 85)), 1),
                    )
                )
                timing_points.append(
                    TimingPoint(
                        time_ms=t_ms,
                        bpm=m_bpm,
                        beat_length_ms=round(bl, 6),
                        osu_line=f"{int(round(t_ms))},{bl:.6f},4,1,0,100,1,0",
                    )
                )

    return True, tempo_mode, segments, timing_points, [round(float(b), 2) for b in smooth_bpms]


def analyze_variable_tempo_v2(
    features: OnsetFeatures,
    audio_info: AudioInfo,
    backend: str = "dp_tempogram",
) -> VariableTempoResult:
    """
    V2.1 Variable Tempo Pipeline:
      1. Pass 1: Local Tempogram (65–320 BPM) + Viterbi trajectory.
      2. Model Selection & Endpoint Extrapolation: Fit Linear vs Exponential ramp on high-SNR middle
         region; if R^2 >= 0.90, extrapolate to audible endpoints [t_start, t_end] to eliminate edge smearing.
      3. Pass 2: Time-varying DP beat tracker guided by refined curve + local AGC for weak intro/outro hits.
      4. Segment classification & osu! TimingPoints generation.
    """
    if backend != "dp_tempogram":
        raise NotImplementedError(f"暂未安装外部后端 `{backend}`，请使用默认纯算法后端 `dp_tempogram`。")

    t_start, t_end = _detect_audible_span(features, audio_info.duration)
    v_times, bpms, S, energies = _compute_local_tempogram(
        features.combined_onset, features.env_sr, audio_info.duration
    )
    raw_v_path = _viterbi_tempo_path(v_times, bpms, S, energies)

    # Two-pass adaptive ramp fit & endpoint extrapolation
    refined_path, ramp_fit = _fit_and_extrapolate_ramp(v_times, raw_v_path, energies, t_start, t_end)

    # Ensure endpoints [t_start, t_end] are included in the curve passed to DP & visualization
    if ramp_fit is not None:
        ext_times = np.concatenate([[t_start], v_times[(v_times > t_start) & (v_times < t_end)], [t_end]])
        if ramp_fit.model_type == "exponential":
            r = np.log(ramp_fit.end_bpm / max(1.0, ramp_fit.start_bpm)) / max(0.1, t_end - t_start)
            ext_bpms = ramp_fit.start_bpm * np.exp(r * (ext_times - t_start))
        else:
            k = (ramp_fit.end_bpm - ramp_fit.start_bpm) / max(0.1, t_end - t_start)
            ext_bpms = ramp_fit.start_bpm + k * (ext_times - t_start)
    else:
        ext_times, ext_bpms = v_times, refined_path

    beat_times = _dp_beat_track_variable(
        features.perc_flux, features.env_sr, ext_times, ext_bpms, t_start, t_end
    )

    is_var, mode, segments, timing_points, beat_bpms = _segment_and_classify_tempo(
        beat_times, ext_times, ext_bpms, ramp_fit, perc_flux=features.perc_flux, env_sr=features.env_sr
    )
    if segments:
        for seg in segments:
            if seg.segment_type != "break" and seg.p85_ms > 120.0:
                seg.low_confidence = True
        tag_same_pulse_layers(segments)

    if ramp_fit is not None:
        bpm_min = round(min(ramp_fit.start_bpm, ramp_fit.end_bpm), 1)
        bpm_max = round(max(ramp_fit.start_bpm, ramp_fit.end_bpm), 1)
    else:
        bpm_min = round(float(np.min(beat_bpms)), 1) if beat_bpms else round(float(np.min(ext_bpms)), 1)
        bpm_max = round(float(np.max(beat_bpms)), 1) if beat_bpms else round(float(np.max(ext_bpms)), 1)
    bpm_med = round(float(np.median(beat_bpms)), 1) if beat_bpms else round(float(np.median(ext_bpms)), 1)

    notes: list[str] = []
    if is_var:
        notes.append(
            f"V2.1 变速追踪判定为「{mode}」，有效发声区间（{t_start:.2f}s–{t_end:.2f}s）速度跨度 "
            f"{bpm_min:g}–{bpm_max:g} BPM（中位数 {bpm_med:g} BPM），共追踪 {len(beat_times)} 个拍点，生成 {len(timing_points)} 条 osu! 红线。"
        )
        if ramp_fit is not None:
            notes.append(
                f"两阶段外推精修已启用：{ramp_fit.rate_desc}，中段拟合 R² = {ramp_fit.r2:.5f}，"
                f"有效发声端点外推为 {ramp_fit.start_bpm:.1f} → {ramp_fit.end_bpm:.1f} BPM（消除了前奏与尾奏滑窗边界缩水）。"
            )
    else:
        notes.append(f"V2.1 逐拍追踪验证全曲为「恒速」（中位数 {bpm_med:g} BPM，共追踪 {len(beat_times)} 拍），可直接采用 V1 高精度单红线。")

    return VariableTempoResult(
        is_variable=is_var,
        tempo_mode=mode,
        bpm_min=bpm_min,
        bpm_max=bpm_max,
        bpm_median=bpm_med,
        segments=segments,
        timing_points=timing_points,
        beat_times_sec=[round(float(t), 4) for t in beat_times],
        beat_bpms=beat_bpms,
        viterbi_times_sec=[round(float(t), 2) for t in ext_times],
        viterbi_bpms=[round(float(b), 1) for b in ext_bpms],
        ramp_model=ramp_fit,
        backend=backend,
        notes=notes,
    )
