"""V1 Core BPM Engine: Sharp HPSS transient onset, octave disambiguation, attack-edge offset, and stability timeline."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import numpy as np
from scipy.signal import find_peaks

from .audio_io import AudioInfo
from .hpss import OnsetFeatures


@dataclass
class BpmCandidate:
    bpm: float
    snapped_bpm: float
    relation: str
    offset_ms: float
    first_onset_diff_ms: float
    alignment_ratio: float
    autocorr_strength: float
    beat_coverage: float
    p85_ms: float
    score: float
    is_recommended: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TimelinePoint:
    time_sec: float
    local_bpm: Optional[float]
    alignment: float
    energy: float
    status: str  # "steady", "variant", "break", "drift"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BpmAnalysisResult:
    recommended_bpm: float
    measured_bpm: float
    offset_ms: float
    first_sound_ms: float
    verdict: str            # "同速", "同速（有拍感变体）", "疑似变速"
    confidence: str         # "高", "中", "低"
    p85_ms: float
    alignment_ratio: float
    steady_coverage_pct: float
    osu_timing_point: str
    candidates: list[BpmCandidate]
    timeline: list[TimelinePoint]
    notes: list[str]
    audio_info: dict
    waveform_peaks: list[float]

    def to_dict(self) -> dict:
        return {
            "recommended_bpm": self.recommended_bpm,
            "measured_bpm": self.measured_bpm,
            "offset_ms": self.offset_ms,
            "first_sound_ms": self.first_sound_ms,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "p85_ms": self.p85_ms,
            "alignment_ratio": self.alignment_ratio,
            "steady_coverage_pct": self.steady_coverage_pct,
            "osu_timing_point": self.osu_timing_point,
            "candidates": [c.to_dict() for c in self.candidates],
            "timeline": [p.to_dict() for p in self.timeline],
            "notes": self.notes,
            "audio_info": self.audio_info,
            "waveform_peaks": self.waveform_peaks,
        }


def _fft_autocorr_normalized(x: np.ndarray) -> np.ndarray:
    """O(N log N) normalized autocorrelation via rfft -> |X|^2 -> irfft."""
    n = len(x)
    if n < 32:
        return np.zeros(0, dtype=np.float64)
    xc = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    if denom <= 1e-12:
        return np.zeros(n, dtype=np.float64)
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(xc, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    return ac / denom


def _kick_autocorr_124(
    kick_onset: np.ndarray,
    env_sr: float,
    bpm: float,
    ac_curve: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Compute normalized autocorrelation at 1-beat, 2-beat, and 4-beat lags via O(N log N) FFT."""
    n = len(kick_onset)
    if n < 32 or bpm <= 0.0:
        return 0.0, 0.0
    lag1 = int(round(env_sr * 60.0 / bpm))
    if lag1 <= 0 or lag1 >= n // 2:
        return 0.0, 0.0

    ac = ac_curve if ac_curve is not None else _fft_autocorr_normalized(kick_onset)
    if ac.size <= lag1:
        return 0.0, 0.0

    def _peak_lag(target_lag: int, tol: int) -> float:
        if target_lag >= ac.size:
            return 0.0
        lo = max(1, target_lag - tol)
        hi = min(ac.size, target_lag + tol + 1)
        return max(0.0, float(np.max(ac[lo:hi])))

    ac1 = _peak_lag(lag1, 1)
    ac2 = _peak_lag(lag1 * 2, 2) if lag1 * 2 < ac.size else ac1
    ac4 = _peak_lag(lag1 * 4, 3) if lag1 * 4 < ac.size else ac2
    return ac1, (ac1 + ac2 + ac4) / 3.0


def _autocorr_at_bpm(onset: np.ndarray, env_sr: float, bpm: float) -> float:
    """Normalized autocorrelation at lag corresponding to bpm (averaged over 1x and 2x beat lags)."""
    n = len(onset)
    x = onset - np.mean(onset)
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.0

    lag1 = int(round(env_sr * 60.0 / bpm))
    if lag1 <= 0 or lag1 >= n // 2:
        return 0.0

    best1 = 0.0
    for dl in (-1, 0, 1):
        l = lag1 + dl
        if 0 < l < n:
            val = float(np.dot(x[:-l], x[l:])) / denom
            if val > best1:
                best1 = val

    lag2 = lag1 * 2
    best2 = best1
    if lag2 < n:
        best2 = 0.0
        for dl in (-2, -1, 0, 1, 2):
            l = lag2 + dl
            if 0 < l < n:
                val = float(np.dot(x[:-l], x[l:])) / denom
                if val > best2:
                    best2 = val

    return max(0.0, 0.65 * best1 + 0.35 * best2)


def _find_best_phase_and_alignment(
    onset: np.ndarray, env_sr: float, bpm: float, bins: int = 120
) -> tuple[float, float, float]:
    """
    Fold onset curve modulo beat period into a phase histogram to find attack-edge offset.
    Returns (offset_ms, alignment_ratio, half_beat_ratio).
    """
    period_sec = 60.0 / bpm
    t = np.arange(len(onset)) / env_sr
    phases = (t % period_sec) / period_sec
    bin_idx = np.floor(phases * bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, bins - 1)

    hist = np.bincount(bin_idx, weights=onset, minlength=bins).astype(np.float64)
    counts = np.bincount(bin_idx, minlength=bins).astype(np.float64)
    hist = hist / np.maximum(counts, 1.0)

    # Smooth circularly with narrow kernel
    kernel = np.array([0.2, 0.6, 0.2])
    padded = np.concatenate([hist[-1:], hist, hist[:1]])
    smooth = np.convolve(padded, kernel, mode="valid")

    peak_bin = int(np.argmax(smooth))
    peak_val = float(smooth[peak_bin])
    mean_val = float(np.mean(smooth))
    alignment_ratio = peak_val / mean_val if mean_val > 1e-12 else 0.0

    # Walk slightly backward to the true transient attack edge (45% of peak above baseline)
    baseline = float(np.percentile(smooth, 25))
    attack_thresh = baseline + 0.45 * (peak_val - baseline)
    edge_bin = peak_bin
    for step in range(1, max(2, int(bins * 0.035)) + 1):
        cand = (peak_bin - step) % bins
        if smooth[cand] >= attack_thresh:
            edge_bin = cand
        else:
            break

    offset_ms = (edge_bin / float(bins)) * period_sec * 1000.0

    # Half-beat energy ratio
    half_bin = (peak_bin + bins // 2) % bins
    half_window = [smooth[(half_bin + d) % bins] for d in (-2, -1, 0, 1, 2)]
    half_val = max(half_window)
    half_beat_ratio = half_val / peak_val if peak_val > 1e-12 else 0.0

    return offset_ms, alignment_ratio, half_beat_ratio


def _compute_sub16_grid_p85_ms(
    perc_flux: np.ndarray, env_sr: float, bpm: float, offset_ms: float
) -> float:
    """Compute p85 timing error (ms) of full-band onset peaks against the 1/16th-note grid (beat_period / 4)."""
    nz = perc_flux[perc_flux > 0]
    if nz.size < 20 or bpm <= 0.0:
        return 999.0
    sig_thresh = float(np.percentile(nz, 55))
    min_dist = max(1, int(round(0.03 * env_sr)))
    peaks, _ = find_peaks(perc_flux, height=sig_thresh, distance=min_dist)
    if peaks.size < 12:
        return 999.0
    sub_period_ms = (60000.0 / bpm) / 4.0
    peak_times_ms = peaks.astype(np.float64) * (1000.0 / env_sr)
    rem = (peak_times_ms - offset_ms) % sub_period_ms
    dist_ms = np.minimum(rem, sub_period_ms - rem)
    return round(float(np.percentile(dist_ms, 85)), 1)


def _compute_beat_grid_jitter(
    perc_flux: np.ndarray, env_sr: float, bpm: float, offset_ms: float
) -> tuple[float, float]:
    """
    Evaluate true grid-to-onset timing jitter (p85_ms) and active beat coverage.
    For each theoretical beat line, search +/- 25% of a beat for the strongest transient peak.
    """
    period_sec = 60.0 / bpm
    duration = len(perc_flux) / env_sr
    offset_sec = offset_ms / 1000.0

    # Active threshold based on non-zero transient distribution
    nz = perc_flux[perc_flux > 0]
    if nz.size < 20:
        return 50.0, 0.0
    sig_thresh = float(np.percentile(nz, 55))

    half_win = int(round(period_sec * 0.25 * env_sr))
    if half_win < 2:
        return 50.0, 0.0

    n_beats = int((duration - offset_sec) / period_sec)
    errors_ms: list[float] = []
    hit_count = 0
    active_beats = 0

    for k in range(max(0, n_beats)):
        bt = offset_sec + k * period_sec
        center = int(round(bt * env_sr))
        s0 = max(0, center - half_win)
        s1 = min(len(perc_flux), center + half_win + 1)
        if s1 - s0 < 3:
            continue
        seg = perc_flux[s0:s1]
        local_max = float(np.max(seg))
        if local_max < sig_thresh:
            continue

        active_beats += 1
        pk_idx = s0 + int(np.argmax(seg))
        # Refine to sub-frame peak with parabolic interpolation if interior
        if 0 < pk_idx < len(perc_flux) - 1:
            y0, y1, y2 = perc_flux[pk_idx - 1], perc_flux[pk_idx], perc_flux[pk_idx + 1]
            denom = (y0 - 2.0 * y1 + y2)
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
        else:
            delta = 0.0
        pk_time = (pk_idx + delta) / env_sr
        err = abs(pk_time - bt) * 1000.0
        errors_ms.append(err)
        if err <= 25.0:
            hit_count += 1

    if len(errors_ms) < 8:
        return 50.0, 0.0

    p85_ms = float(np.percentile(errors_ms, 85))
    coverage = hit_count / float(max(1, active_beats))
    return p85_ms, coverage


def _compute_nearest_peak_jitter(
    env: np.ndarray, env_sr: float, bpm: float, offset_ms: float
) -> tuple[float, float]:
    """
    Evaluate grid-to-onset timing jitter (p85_ms) and hit_rate by matching each theoretical beat line
    to the NEAREST valid transient peak (rather than the loudest peak in ±25% beat), preventing
    louder 1/16th syncopations (marimba/synth/snare) from hijacking true downbeat timing errors.
    """
    if env.size < 20 or bpm <= 0.0 or env_sr <= 0.0:
        return 50.0, 0.0

    nz = env[env > 0]
    if nz.size < 20:
        return 50.0, 0.0

    sig_thresh = float(np.percentile(nz, 70))
    min_dist = max(1, int(round(0.035 * env_sr)))
    peaks, _ = find_peaks(env, height=sig_thresh, distance=min_dist)
    if peaks.size < 8:
        return 50.0, 0.0

    # Vectorized 3-point parabolic sub-frame peak refinement
    n_env = len(env)
    p_idx = peaks.astype(np.int64)
    interior = (p_idx > 0) & (p_idx < n_env - 1)
    delta = np.zeros(peaks.size, dtype=np.float64)
    if np.any(interior):
        pi = p_idx[interior]
        y0 = env[pi - 1]
        y1 = env[pi]
        y2 = env[pi + 1]
        denom = y0 - 2.0 * y1 + y2
        safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        d = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / safe_denom, 0.0)
        delta[interior] = np.clip(d, -0.5, 0.5)
    peak_times = (p_idx.astype(np.float64) + delta) / float(env_sr)

    period_sec = 60.0 / bpm
    duration = n_env / float(env_sr)
    offset_sec = offset_ms / 1000.0
    n_beats = int((duration - offset_sec) / period_sec)
    if n_beats < 8:
        return 50.0, 0.0

    beat_times = offset_sec + np.arange(n_beats, dtype=np.float64) * period_sec
    max_win = min(0.12, period_sec * 0.25)

    idx_r = np.searchsorted(peak_times, beat_times, side="left")
    idx_l = np.clip(idx_r - 1, 0, peak_times.size - 1)
    idx_r_c = np.clip(idx_r, 0, peak_times.size - 1)
    dl = peak_times[idx_l] - beat_times
    dr = peak_times[idx_r_c] - beat_times
    signed_dist = np.where(np.abs(dl) <= np.abs(dr), dl, dr)

    in_win = np.abs(signed_dist) <= max_win
    signed_ms = signed_dist[in_win] * 1000.0
    if signed_ms.size < 8:
        return 50.0, 0.0

    # Remove positive systematic rise-edge (45%) -> peak-top (100%) offset bias, clamped to [0, 12] ms
    bias_ms = float(np.clip(np.median(signed_ms), 0.0, 12.0))
    corrected_abs_ms = np.abs(signed_ms - bias_ms)

    hit_rate = float(np.count_nonzero(corrected_abs_ms <= 25.0)) / float(corrected_abs_ms.size)
    if hit_rate < 0.35:
        return 50.0, 0.0

    p85_ms = float(np.percentile(corrected_abs_ms, 85))
    return p85_ms, hit_rate


def _refine_bpm_and_metrics(
    perc_flux: np.ndarray,
    onset: np.ndarray,
    env_sr: float,
    coarse_bpm: float,
    first_sound_ms: float,
    relation: str,
) -> BpmCandidate:
    """Fine-tune BPM around coarse_bpm, compute attack-edge offset, p85 error, and coverage."""
    # Coarse search on 2x downsampled envelope for speed
    onset_ds = onset[::2]
    sr_ds = env_sr / 2.0
    grid = np.linspace(coarse_bpm * 0.994, coarse_bpm * 1.006, 49)
    best_bpm = coarse_bpm
    best_align = -1.0
    for b in grid:
        _, align, _ = _find_best_phase_and_alignment(onset_ds, sr_ds, float(b), bins=96)
        if align > best_align:
            best_align = align
            best_bpm = float(b)

    # Fine search on full 500Hz perc_flux (+/- 0.08 BPM)
    fine_grid = np.linspace(best_bpm - 0.08, best_bpm + 0.08, 33)
    best_align = -1.0
    for b in fine_grid:
        _, align, _ = _find_best_phase_and_alignment(perc_flux, env_sr, float(b), bins=180)
        if align > best_align:
            best_align = align
            best_bpm = float(b)

    # Snap candidate to nearest integer / 0.5 BPM if within 0.06 BPM
    nearest_int = round(best_bpm)
    nearest_half = round(best_bpm * 2.0) / 2.0
    if abs(best_bpm - nearest_int) <= 0.06:
        snapped_bpm = float(nearest_int)
    elif abs(best_bpm - nearest_half) <= 0.04:
        snapped_bpm = float(nearest_half)
    else:
        snapped_bpm = round(best_bpm, 2)

    # Measure offset directly on crisp perc_flux (zero sub-bass tail lag!)
    offset_ms, align_ratio, _ = _find_best_phase_and_alignment(perc_flux, env_sr, snapped_bpm, bins=240)
    p85_ms, coverage = _compute_beat_grid_jitter(perc_flux, env_sr, snapped_bpm, offset_ms)
    ac = _autocorr_at_bpm(perc_flux, env_sr, best_bpm)

    # Difference relative to first significant sound
    period_ms = 60000.0 / snapped_bpm
    offset_ms = offset_ms % period_ms
    diff_first = round(first_sound_ms - offset_ms, 1)

    # Perceptual tempo prior
    prior = 1.0
    if best_bpm < 75 or best_bpm > 210:
        prior = 0.80
    elif 115 <= best_bpm <= 190:
        prior = 1.08

    jitter_bonus = max(0.25, 1.0 - (p85_ms / 40.0))
    score = align_ratio * (0.55 + 0.45 * ac) * (0.45 + 0.55 * coverage) * jitter_bonus * prior

    return BpmCandidate(
        bpm=round(best_bpm, 2),
        snapped_bpm=snapped_bpm,
        relation=relation,
        offset_ms=round(offset_ms, 1),
        first_onset_diff_ms=diff_first,
        alignment_ratio=round(align_ratio, 2),
        autocorr_strength=round(ac, 3),
        beat_coverage=round(coverage, 3),
        p85_ms=round(p85_ms, 1),
        score=round(score, 3),
    )


def _discover_base_bpm(perc_flux: np.ndarray, onset: np.ndarray, env_sr: float) -> float:
    """Find dominant pulse BPM via zero-padded FFT of sharp percussive onset."""
    sig = 0.7 * perc_flux + 0.3 * onset
    sig = sig - np.mean(sig)
    nfft = 1 << int(np.ceil(np.log2(max(len(sig) * 4, 1 << 18))))
    spec = np.abs(np.fft.rfft(sig, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / env_sr)
    bpms = freqs * 60.0

    mask = (bpms >= 65.0) & (bpms <= 215.0)
    bpms_m = bpms[mask]
    spec_m = spec[mask]

    pks, _ = find_peaks(spec_m, distance=max(10, int(len(spec_m) / 200)))
    if len(pks) == 0:
        return float(bpms_m[int(np.argmax(spec_m))])

    top_pks = pks[np.argsort(spec_m[pks])[::-1][:6]]
    best_bpm = float(bpms_m[top_pks[0]])
    best_metric = -1.0
    for idx in top_pks:
        b = float(bpms_m[idx])
        ac = _autocorr_at_bpm(perc_flux, env_sr, b)
        metric = float(spec_m[idx]) * (0.4 + 0.6 * ac)
        if metric > best_metric:
            best_metric = metric
            best_bpm = b
    return best_bpm


def _build_timeline(
    perc_flux: np.ndarray, env_sr: float, ref_bpm: float, duration: float
) -> tuple[list[TimelinePoint], str, float]:
    """Compute sliding-window tempo stability timeline and classify steady vs variant vs variable."""
    win_sec = 12.0
    step_sec = 4.0
    points: list[TimelinePoint] = []
    global_rms = float(np.sqrt(np.mean(perc_flux ** 2))) + 1e-12

    # Downsample 2x for fast timeline scanning
    sig = perc_flux[::2]
    sr = env_sr / 2.0

    t0 = 0.0
    steady_count = 0
    active_count = 0
    variant_count = 0
    drift_count = 0

    while t0 + win_sec * 0.5 < duration:
        t1 = min(duration, t0 + win_sec)
        s0 = int(t0 * sr)
        s1 = int(t1 * sr)
        seg = sig[s0:s1]
        center_t = round((t0 + t1) * 0.5, 1)

        if len(seg) < int(4.0 * sr):
            break

        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        rel_energy = seg_rms / global_rms

        if rel_energy < 0.25:
            points.append(TimelinePoint(center_t, None, 0.0, round(rel_energy, 2), "break"))
            t0 += step_sec
            continue

        # Check alignment around ref_bpm (+/- 2.5 BPM)
        search_bpms = np.linspace(ref_bpm - 2.5, ref_bpm + 2.5, 21)
        best_b = ref_bpm
        best_a = 0.0
        for b in search_bpms:
            _, a, _ = _find_best_phase_and_alignment(seg, sr, float(b), bins=72)
            if a > best_a:
                best_a = a
                best_b = float(b)

        _, a_half, _ = _find_best_phase_and_alignment(seg, sr, ref_bpm * 0.5, bins=72)
        _, a_trip, _ = _find_best_phase_and_alignment(seg, sr, ref_bpm * 0.75, bins=72)

        if best_a < 2.2:
            points.append(TimelinePoint(center_t, None, round(best_a, 2), round(rel_energy, 2), "break"))
            t0 += step_sec
            continue

        active_count += 1
        if abs(best_b - ref_bpm) <= 0.8:
            if max(a_half, a_trip) > best_a * 1.18:
                status = "variant"
                variant_count += 1
                steady_count += 1
            else:
                status = "steady"
                steady_count += 1
            local_b = round(best_b, 2)
        else:
            status = "drift"
            drift_count += 1
            local_b = round(best_b, 2)

        points.append(TimelinePoint(center_t, local_b, round(best_a, 2), round(rel_energy, 2), status))
        t0 += step_sec

    steady_pct = round(100.0 * steady_count / max(1, active_count), 1)
    if active_count == 0:
        verdict = "同速"
    elif drift_count / max(1, active_count) >= 0.22:
        verdict = "疑似变速"
    elif variant_count > 0:
        verdict = "同速（有拍感变体）"
    else:
        verdict = "同速"

    return points, verdict, steady_pct


def analyze_bpm_v1(features: OnsetFeatures, audio_info: AudioInfo) -> BpmAnalysisResult:
    """Run full V1 BPM analysis pipeline."""
    perc_flux = features.perc_flux
    onset = features.combined_onset
    env_sr = features.env_sr

    base_bpm = _discover_base_bpm(perc_flux, onset, env_sr)

    ratios = [
        ("1:2", 0.5),
        ("2:3", 2.0 / 3.0),
        ("3:4", 0.75),
        ("主读数", 1.0),
        ("4:3", 4.0 / 3.0),
        ("3:2", 1.5),
        ("2:1", 2.0),
    ]

    candidates: list[BpmCandidate] = []
    seen_bpms: list[float] = []
    for label, r in ratios:
        cand_bpm = base_bpm * r
        if not (62.0 <= cand_bpm <= 235.0):
            continue
        if any(abs(cand_bpm - s) < 1.5 for s in seen_bpms):
            continue
        seen_bpms.append(cand_bpm)
        candidates.append(
            _refine_bpm_and_metrics(
                perc_flux=perc_flux,
                onset=onset,
                env_sr=env_sr,
                coarse_bpm=cand_bpm,
                first_sound_ms=features.first_sound_ms,
                relation=label,
            )
        )

    candidates.sort(key=lambda c: c.bpm)

    # Octave disambiguation: if a candidate has a 2:1 partner with strong half-beat pulse, prefer 2:1
    best = max(candidates, key=lambda c: c.score)
    for c in candidates:
        if abs(c.bpm - best.bpm * 2.0) < 2.0 and 115.0 <= c.bpm <= 220.0:
            _, _, half_ratio = _find_best_phase_and_alignment(perc_flux, env_sr, best.bpm, bins=120)
            if half_ratio >= 0.62 and c.alignment_ratio >= best.alignment_ratio * 0.85:
                best = c
                break

    # 4:3 dotted-eighth syncopation guard: if best is in 130-200 BPM and has a 3/4 partner in 95-150 BPM
    # with significantly stronger low-frequency kick periodicity (1-beat & 1/2/4-beat mean), prefer the 3/4 partner.
    dotted_guard_note: Optional[str] = None
    if 130.0 <= best.bpm <= 200.0 and features.kick_onset.size >= 32:
        target_sub = best.bpm * 0.75
        sub_partner = next(
            (
                c for c in candidates
                if 95.0 <= c.bpm <= 150.0 and abs(c.bpm - target_sub) / target_sub <= 0.03
            ),
            None,
        )
        if sub_partner is not None:
            kick_ac = _fft_autocorr_normalized(features.kick_onset)
            sub_1, sub_mean = _kick_autocorr_124(features.kick_onset, env_sr, sub_partner.bpm, ac_curve=kick_ac)
            hi_1, hi_mean = _kick_autocorr_124(features.kick_onset, env_sr, best.bpm, ac_curve=kick_ac)
            if sub_1 >= 0.08 and sub_1 >= hi_1 * 1.25 and sub_mean >= hi_mean * 1.15:
                old_best = best
                best = sub_partner
                dotted_guard_note = (
                    f"低频底鼓周期检验已排除 4:3 附点切分陷阱（{old_best.snapped_bpm:g} BPM → {best.snapped_bpm:g} BPM；"
                    f"底鼓 1拍自相关 {sub_1:.3f} vs {hi_1:.3f}，1/2/4拍均值 {sub_mean:.3f} vs {hi_mean:.3f}）。"
                )

    best.is_recommended = True

    timeline, verdict, steady_pct = _build_timeline(perc_flux, env_sr, best.snapped_bpm, audio_info.duration)

    # Mid/high-band percussive phase_flux calibration (in-phase anti-offbeat + anti-degradation gated)
    phase_flux_note: Optional[str] = None
    if (
        features.phase_flux is not None
        and verdict != "疑似变速"
        and steady_pct >= 80.0
        and best.alignment_ratio >= 3.5
    ):
        beat_period_ms = 60000.0 / max(1.0, best.snapped_bpm)
        phase_offset_ms, phase_align, _ = _find_best_phase_and_alignment(
            features.phase_flux, env_sr, best.snapped_bpm, bins=240
        )
        phase_offset_ms = phase_offset_ms % beat_period_ms
        phase_p85_ms, phase_cov = _compute_nearest_peak_jitter(
            features.phase_flux, env_sr, best.snapped_bpm, phase_offset_ms
        )
        raw_diff_ms = abs(phase_offset_ms - best.offset_ms) % beat_period_ms
        phase_diff_ms = min(raw_diff_ms, beat_period_ms - raw_diff_ms)
        if (
            phase_diff_ms <= min(25.0, beat_period_ms * 0.12)
            and phase_align >= 3.5
            and phase_cov >= 0.45
            and phase_p85_ms < best.p85_ms
        ):
            old_p85 = best.p85_ms
            old_offset = best.offset_ms
            best.p85_ms = round(phase_p85_ms, 1)
            best.offset_ms = round(phase_offset_ms, 1)
            best.first_onset_diff_ms = round(features.first_sound_ms - best.offset_ms, 1)
            best.beat_coverage = round(max(best.beat_coverage, phase_cov), 3)
            signed_delta = (
                ((best.offset_ms - old_offset + 0.5 * beat_period_ms) % beat_period_ms)
                - 0.5 * beat_period_ms
            )
            phase_flux_note = (
                f"中高频打击乐相位包络精细校准：p85 偏差 {old_p85:.1f} ms → {best.p85_ms:.1f} ms，"
                f"偏移微调 {signed_delta:+.1f} ms（{old_offset:.1f} ms → {best.offset_ms:.1f} ms）。"
            )

    # Lazy 1/16th-note syncopation p85 calibration:
    # Triggers only when full-band whole-beat p85 > 45ms on a high-confidence steady track.
    syncopated_p85_note: Optional[str] = None
    syncopated_calibrated = False
    if (
        best.p85_ms > 45.0
        and steady_pct >= 85.0
        and best.alignment_ratio >= 6.0
        and (best.autocorr_strength >= 0.35 or dotted_guard_note is not None)
    ):
        sub16_p85_ms = _compute_sub16_grid_p85_ms(perc_flux, env_sr, best.snapped_bpm, best.offset_ms)
        beat_period_ms = 60000.0 / max(1.0, best.snapped_bpm)
        if sub16_p85_ms < 25.0 and sub16_p85_ms < (beat_period_ms / 8.0) * 0.45:
            old_p85 = best.p85_ms
            best.p85_ms = round(sub16_p85_ms, 1)
            syncopated_calibrated = True
            syncopated_p85_note = (
                f"检测到显著 1/16 切分/反拍律动，网格对齐偏差 p85 已改按 1/16 细分格测算"
                f"（{old_p85:.1f} ms → {best.p85_ms:.1f} ms）。"
            )

    if best.alignment_ratio >= 4.0 and (best.p85_ms <= 12.0 or (syncopated_calibrated and best.p85_ms < 25.0)) and steady_pct >= 80.0:
        confidence = "高"
    elif best.alignment_ratio >= 2.5 and best.p85_ms <= 22.0 and steady_pct >= 60.0:
        confidence = "中"
    else:
        confidence = "低"

    beat_len_ms = 60000.0 / best.snapped_bpm
    osu_tp = f"{int(round(best.offset_ms))},{beat_len_ms:.6f},4,1,0,100,1,0"

    notes: list[str] = []
    if dotted_guard_note:
        notes.append(dotted_guard_note)
    if phase_flux_note:
        notes.append(phase_flux_note)
    if syncopated_p85_note:
        notes.append(syncopated_p85_note)
    notes.append(
        f"推荐档位为 {best.snapped_bpm:g} BPM（实测 {best.bpm:.2f} BPM，关系：{best.relation}），"
        f"网格对齐比 {best.alignment_ratio:.2f}，自相关 {best.autocorr_strength:.3f}，p85 偏差 {best.p85_ms:.1f} ms。"
    )
    notes.append(f"全曲活跃段同速覆盖率 {steady_pct:.1f}%，判定为「{verdict}」，置信度「{confidence}」。")
    if verdict == "疑似变速":
        notes.append("检测到多处局部速度偏离主读数，建议在 V2 模块中启用逐拍变点追踪（Beat This! + PELT）做分段定速。")
    if audio_info.encoder_delay_warning:
        notes.append(f"音频格式提示（{audio_info.codec.upper()}）：{audio_info.encoder_delay_warning}。")

    return BpmAnalysisResult(
        recommended_bpm=best.snapped_bpm,
        measured_bpm=best.bpm,
        offset_ms=best.offset_ms,
        first_sound_ms=features.first_sound_ms,
        verdict=verdict,
        confidence=confidence,
        p85_ms=best.p85_ms,
        alignment_ratio=best.alignment_ratio,
        steady_coverage_pct=steady_pct,
        osu_timing_point=osu_tp,
        candidates=candidates,
        timeline=timeline,
        notes=notes,
        audio_info=audio_info.to_dict(),
        waveform_peaks=features.waveform_peaks,
    )
