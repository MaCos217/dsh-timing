"""V4 Rhythm-Game Mapping Engine:
  - Meter / Time-Signature Detection (4/4, 3/4, 6/8, 5/4, 7/8)
  - Swing / Shuffle Ratio Detection (Straight 50% vs Swing 58-67%)
  - Subdivision Distribution (1/1, 1/2, 1/4, 1/3 triplet, 1/6) + Triplet Section Warnings
  - Onset Density (NPS) Curve & High-Density Burst / Stream Detection
  - Multi-Engine Chart Timing Exporters (osu!, Phigros/RPE, Malody .mc, StepMania/Etterna .sm)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from typing import Optional
import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

from .audio_io import AudioInfo
from .bpm_v1 import BpmAnalysisResult
from .hpss import OnsetFeatures
from .tempo_v2 import VariableTempoResult


@dataclass
class SubdivisionStats:
    whole_1_1_pct: float       # Phase ~0.00
    eighth_1_2_pct: float      # Phase ~0.50
    sixteenth_1_4_pct: float   # Phase ~0.25, 0.75
    triplet_1_3_pct: float     # Phase ~0.333, 0.667
    sextuplet_1_6_pct: float   # Phase ~0.167, 0.833
    other_pct: float
    dominant_grid: str         # "1/4 直拍网格" or "1/3 三连音/摇摆网格" or "1/4 + 1/3 混合网格"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DensitySection:
    start_sec: float
    end_sec: float
    peak_nps: float
    mean_nps: float
    tag: str  # "高密度爆发 (Burst/Stream)" or "三连音/1/3细分段 (Triplet)"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StopSection:
    start_sec: float
    end_sec: float
    duration_ms: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExtratoneSection:
    start_sec: float
    end_sec: float
    peak_bpm: float
    freq_hz: float
    snr: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChartExports:
    osu_timing_points: str
    phigros_rpe_json: str
    malody_mc_json: str
    stepmania_sm: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RhythmGameResult:
    meter: str                       # e.g. "4/4", "3/4", "6/8", "5/4", "7/8"
    meter_numerator: int
    meter_confidence: float
    swing_ratio_pct: float           # ~50.0% = straight, ~60-67% = swing/shuffle
    swing_label: str                 # "直拍 (Straight)" / "轻度摇摆 (Light Swing)" / "三连音摇摆 (Shuffle/Swing)"
    subdivisions: SubdivisionStats
    mean_nps: float
    peak_nps: float
    nps_times_sec: list[float]
    nps_values: list[float]
    triplet_sections: list[DensitySection]
    burst_sections: list[DensitySection]
    extratone_sections: list[ExtratoneSection]
    max_extratone_bpm: float
    stop_sections: list[StopSection]
    band_kick: list[float]
    band_mid: list[float]
    band_high: list[float]
    chart_exports: ChartExports
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "meter": self.meter,
            "meter_numerator": self.meter_numerator,
            "meter_confidence": self.meter_confidence,
            "swing_ratio_pct": self.swing_ratio_pct,
            "swing_label": self.swing_label,
            "subdivisions": self.subdivisions.to_dict(),
            "mean_nps": self.mean_nps,
            "peak_nps": self.peak_nps,
            "nps_times_sec": self.nps_times_sec,
            "nps_values": self.nps_values,
            "triplet_sections": [s.to_dict() for s in self.triplet_sections],
            "burst_sections": [s.to_dict() for s in self.burst_sections],
            "extratone_sections": [s.to_dict() for s in self.extratone_sections],
            "max_extratone_bpm": self.max_extratone_bpm,
            "stop_sections": [s.to_dict() for s in self.stop_sections],
            "band_kick": self.band_kick,
            "band_mid": self.band_mid,
            "band_high": self.band_high,
            "chart_exports": self.chart_exports.to_dict(),
            "notes": self.notes,
        }


def _get_beat_grid(
    v1: BpmAnalysisResult, v2: Optional[VariableTempoResult], duration: float
) -> np.ndarray:
    """Return authoritative beat timestamps (seconds) from V2 if variable, else V1 steady grid."""
    if v2 and v2.is_variable and len(v2.beat_times_sec) >= 8:
        return np.asarray(v2.beat_times_sec, dtype=np.float64)
    period = 60.0 / max(1.0, v1.recommended_bpm)
    off = v1.offset_ms / 1000.0
    n = max(1, int((duration - off) / period))
    return off + np.arange(n, dtype=np.float64) * period


def _detect_meter(
    beat_times: np.ndarray,
    kick_env: np.ndarray,
    combined_onset: np.ndarray,
    env_sr: float,
) -> tuple[str, int, float]:
    """Estimate musical meter (4/4, 3/4, 6/8, 5/4, 7/8) via beat-synchronous accent periodicity."""
    if len(beat_times) < 16:
        return "4/4", 4, 0.5

    # Compute per-beat accent vector: kick + onset energy around each beat (+/- 25ms)
    half_w = max(1, int(0.025 * env_sr))
    n_env = len(combined_onset)
    accents = np.zeros(len(beat_times), dtype=np.float64)
    for i, bt in enumerate(beat_times):
        idx = int(round(bt * env_sr))
        s0 = max(0, idx - half_w)
        s1 = min(n_env, idx + half_w + 1)
        if s1 > s0:
            accents[i] = 0.55 * float(np.max(kick_env[s0:s1])) + 0.45 * float(np.max(combined_onset[s0:s1]))

    a0 = accents - np.mean(accents)
    denom = float(np.dot(a0, a0))
    if denom <= 1e-12:
        return "4/4", 4, 0.55

    # Normalized autocorrelation at beat lags 3, 4, 5, 6, 7
    def ac_lag(m: int) -> float:
        if m >= len(a0) // 2:
            return 0.0
        c1 = float(np.dot(a0[:-m], a0[m:])) / denom
        c2 = float(np.dot(a0[:-2 * m], a0[2 * m:])) / denom if 2 * m < len(a0) else c1
        return max(0.0, 0.65 * c1 + 0.35 * c2)

    raw_scores = {
        4: ac_lag(4),
        3: ac_lag(3),
        6: ac_lag(6),
        5: ac_lag(5),
        7: ac_lag(7),
    }

    # Strong musical prior for 4/4 unless 3/6 or odd meter (5/7) clearly beats 4/4
    weighted = {
        4: raw_scores[4] * 1.18 + 0.04,
        3: raw_scores[3] * 0.98,
        6: raw_scores[6] * 0.94,
        5: raw_scores[5] * 0.88,
        7: raw_scores[7] * 0.86,
    }

    best_m = max(weighted, key=lambda k: weighted[k])
    sorted_vals = sorted(weighted.values(), reverse=True)
    margin = sorted_vals[0] - sorted_vals[1]
    conf = max(0.45, min(0.98, 0.55 + margin * 3.5 + raw_scores[best_m] * 0.25))

    label_map = {4: "4/4", 3: "3/4", 6: "6/8", 5: "5/4", 7: "7/8"}
    return label_map[best_m], best_m, round(float(conf), 2)


def _analyze_subdivisions_and_swing(
    beat_times: np.ndarray,
    perc_flux: np.ndarray,
    env_sr: float,
    duration: float,
) -> tuple[SubdivisionStats, float, str, list[DensitySection]]:
    """Project all transient onsets onto beat phase [0, 1) to measure subdivisions, swing, and triplet sections."""
    nz = perc_flux[perc_flux > 0]
    if nz.size < 20 or len(beat_times) < 8:
        empty = SubdivisionStats(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, "1/4 直拍网格")
        return empty, 50.0, "直拍 (Straight)", []

    thresh = float(np.percentile(nz, 45))
    min_dist = max(1, int(0.035 * env_sr))  # 35ms minimum onset spacing (~28 NPS max)
    peaks, _ = find_peaks(perc_flux, height=thresh, distance=min_dist)
    peak_times = peaks / env_sr
    peak_amps = perc_flux[peaks]

    # Map each peak to fractional phase within its enclosing beat [beat_times[k], beat_times[k+1])
    phases: list[float] = []
    weights: list[float] = []
    times_mapped: list[float] = []

    idx_arr = np.searchsorted(beat_times, peak_times, side="right") - 1
    for p_t, p_a, k in zip(peak_times, peak_amps, idx_arr):
        if 0 <= k < len(beat_times) - 1:
            dt = beat_times[k + 1] - beat_times[k]
            if 0.14 <= dt <= 1.3:
                ph = (p_t - beat_times[k]) / dt
                phases.append(float(ph))
                weights.append(float(p_a))
                times_mapped.append(float(p_t))

    if len(phases) < 15:
        empty = SubdivisionStats(100.0, 0.0, 0.0, 0.0, 0.0, 0.0, "1/4 直拍网格")
        return empty, 50.0, "直拍 (Straight)", []

    ph_arr = np.asarray(phases, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    t_arr = np.asarray(times_mapped, dtype=np.float64)

    def _circ_dist(a: np.ndarray, target: float) -> np.ndarray:
        d = np.abs(a - target)
        return np.minimum(d, 1.0 - d)

    tol = 0.042  # +/- 4.2% of a beat
    m_1_1 = _circ_dist(ph_arr, 0.0) <= tol
    m_1_2 = (~m_1_1) & (_circ_dist(ph_arr, 0.5) <= tol)
    m_1_4 = (~m_1_1) & (~m_1_2) & ((_circ_dist(ph_arr, 0.25) <= tol) | (_circ_dist(ph_arr, 0.75) <= tol))
    m_1_3 = (~m_1_1) & (~m_1_2) & (~m_1_4) & (
        (_circ_dist(ph_arr, 1.0 / 3.0) <= tol) | (_circ_dist(ph_arr, 2.0 / 3.0) <= tol)
    )
    m_1_6 = (~m_1_1) & (~m_1_2) & (~m_1_4) & (~m_1_3) & (
        (_circ_dist(ph_arr, 1.0 / 6.0) <= tol) | (_circ_dist(ph_arr, 5.0 / 6.0) <= tol)
    )

    total_w = float(np.sum(w_arr)) + 1e-12
    p_1_1 = round(100.0 * float(np.sum(w_arr[m_1_1])) / total_w, 1)
    p_1_2 = round(100.0 * float(np.sum(w_arr[m_1_2])) / total_w, 1)
    p_1_4 = round(100.0 * float(np.sum(w_arr[m_1_4])) / total_w, 1)
    p_1_3 = round(100.0 * float(np.sum(w_arr[m_1_3])) / total_w, 1)
    p_1_6 = round(100.0 * float(np.sum(w_arr[m_1_6])) / total_w, 1)
    p_other = round(max(0.0, 100.0 - (p_1_1 + p_1_2 + p_1_4 + p_1_3 + p_1_6)), 1)

    tri_total = p_1_3 + p_1_6
    if tri_total >= p_1_4 * 1.25 and tri_total >= 12.0:
        dom_grid = "1/3 三连音/摇摆网格"
    elif tri_total >= 10.0 and p_1_4 >= 10.0:
        dom_grid = "1/4 + 1/3 混合网格"
    else:
        dom_grid = "1/4 直拍网格"

    sub_stats = SubdivisionStats(
        whole_1_1_pct=p_1_1,
        eighth_1_2_pct=p_1_2,
        sixteenth_1_4_pct=p_1_4,
        triplet_1_3_pct=p_1_3,
        sextuplet_1_6_pct=p_1_6,
        other_pct=p_other,
        dominant_grid=dom_grid,
    )

    # Swing ratio: find energy-weighted peak position in [0.44, 0.70]
    off_mask = (ph_arr >= 0.44) & (ph_arr <= 0.70)
    if int(np.sum(off_mask)) >= 12:
        bins = np.linspace(0.44, 0.70, 27)  # 1% phase bins
        hist, edges = np.histogram(ph_arr[off_mask], bins=bins, weights=w_arr[off_mask])
        best_bin = int(np.argmax(hist))
        swing_pct = round(float((edges[best_bin] + edges[best_bin + 1]) * 50.0), 1)
    else:
        swing_pct = 50.0

    if swing_pct >= 62.0:
        swing_label = "三连音摇摆 (Shuffle / Swing)"
    elif swing_pct >= 56.5:
        swing_label = "轻度摇摆 (Light Swing)"
    else:
        swing_label = "直拍 (Straight)"

    # Sliding 8s window to detect localized Triplet (1/3) sections
    triplet_secs: list[DensitySection] = []
    win_s = 8.0
    step_s = 4.0
    t0 = 0.0
    raw_trip: list[tuple[float, float, float]] = []
    while t0 + 4.0 < duration:
        t1 = min(duration, t0 + win_s)
        m_win = (t_arr >= t0) & (t_arr < t1)
        if int(np.sum(m_win)) >= 8:
            w_sub = w_arr[m_win]
            w_tri = float(np.sum(w_sub[m_1_3[m_win] | m_1_6[m_win]]))
            w_14 = float(np.sum(w_sub[m_1_4[m_win]]))
            w_tot = float(np.sum(w_sub)) + 1e-12
            if (w_tri / w_tot) >= 0.22 and w_tri > w_14 * 1.35:
                nps_local = float(np.sum(m_win)) / max(1.0, t1 - t0)
                raw_trip.append((t0, t1, nps_local))
        t0 += step_s

    for st, en, nps_l in raw_trip:
        if triplet_secs and st <= triplet_secs[-1].end_sec + 1.0:
            triplet_secs[-1].end_sec = round(en, 1)
            triplet_secs[-1].peak_nps = round(max(triplet_secs[-1].peak_nps, nps_l), 1)
        else:
            triplet_secs.append(
                DensitySection(round(st, 1), round(en, 1), round(nps_l, 1), round(nps_l, 1), "三连音/1/3细分段")
            )

    return sub_stats, swing_pct, swing_label, triplet_secs


def _analyze_nps_and_bursts(
    perc_flux: np.ndarray, env_sr: float, duration: float
) -> tuple[float, float, list[float], list[float], list[DensitySection]]:
    """Compute 2-second Onset Density (NPS) curve and flag high-density burst/stream sections."""
    nz = perc_flux[perc_flux > 0]
    if nz.size < 10:
        return 0.0, 0.0, [], [], []

    thresh = float(np.percentile(nz, 42))
    peaks, _ = find_peaks(perc_flux, height=thresh, distance=max(1, int(0.04 * env_sr)))
    peak_times = peaks / env_sr

    step = 2.0
    n_bins = max(1, int(np.ceil(duration / step)))
    times: list[float] = []
    nps_vals: list[float] = []
    for i in range(n_bins):
        t0 = i * step
        t1 = min(duration, (i + 1) * step)
        cnt = int(np.sum((peak_times >= t0) & (peak_times < t1)))
        nps = cnt / max(0.5, t1 - t0)
        times.append(round((t0 + t1) * 0.5, 1))
        nps_vals.append(round(float(nps), 2))

    arr = np.asarray(nps_vals, dtype=np.float64)
    active = arr[arr > 0.5]
    mean_nps = round(float(np.mean(active)), 2) if active.size else 0.0
    peak_nps = round(float(np.max(arr)), 2) if arr.size else 0.0

    # Dual-trigger burst threshold: relative (>=1.22x mean & p78) OR absolute (>=13.0/s for high-density tracks)
    rel_thresh = max(mean_nps * 1.22, float(np.percentile(active, 78)) if active.size else 6.0)
    burst_thresh = min(rel_thresh, 13.0) if mean_nps >= 9.5 else rel_thresh
    bursts: list[DensitySection] = []
    in_burst = False
    b_start = 0
    for i, v in enumerate(arr):
        if v >= burst_thresh and not in_burst:
            in_burst = True
            b_start = i
        elif (v < burst_thresh or i == len(arr) - 1) and in_burst:
            b_end = i if v < burst_thresh else i + 1
            dur_b = (b_end - b_start) * step
            if dur_b >= 4.0:
                seg_vals = arr[b_start:b_end]
                bursts.append(
                    DensitySection(
                        start_sec=round(b_start * step, 1),
                        end_sec=round(min(duration, b_end * step), 1),
                        peak_nps=round(float(np.max(seg_vals)), 1),
                        mean_nps=round(float(np.mean(seg_vals)), 1),
                        tag="高密度爆发段 (Burst/Stream)",
                    )
                )
            in_burst = False

    return mean_nps, peak_nps, times, nps_vals, bursts


def _build_chart_exports(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult],
    meter_num: int,
) -> ChartExports:
    """Export timing data for osu!, Phigros/RPE, Malody (.mc), and StepMania/Etterna (.sm)."""
    # Build unified list of (time_ms, bpm), auto-filtering low_confidence segments from default chart exports
    if v2 and v2.is_variable and len(v2.timing_points) > 0:
        low_conf_spans = [
            (s.start_sec * 1000.0 - 150.0, s.end_sec * 1000.0 - 50.0)
            for s in (v2.segments or [])
            if getattr(s, "low_confidence", False) or (s.segment_type != "break" and s.p85_ms > 120.0)
        ]
        if low_conf_spans:
            filtered = [
                (tp.time_ms, tp.bpm)
                for tp in v2.timing_points
                if not any(lo <= tp.time_ms <= hi for lo, hi in low_conf_spans)
            ]
            points = filtered if filtered else [(tp.time_ms, tp.bpm) for tp in v2.timing_points]
        else:
            points = [(tp.time_ms, tp.bpm) for tp in v2.timing_points]
    else:
        points = [(v1.offset_ms, v1.recommended_bpm)]

    # 1. osu! [TimingPoints]
    osu_lines = []
    for t_ms, bpm in points:
        bl = 60000.0 / max(1.0, bpm)
        osu_lines.append(f"{int(round(t_ms))},{bl:.6f},{meter_num},1,0,100,1,0")
    osu_text = "\n".join(osu_lines)

    # Convert (time_ms, bpm) to cumulative beat coordinates for Phigros / Malody / StepMania
    first_offset_sec = points[0][0] / 1000.0
    beat_coords: list[tuple[float, float]] = [(0.0, points[0][1])]
    cum_beats = 0.0
    for idx in range(1, len(points)):
        prev_t, prev_bpm = points[idx - 1]
        cur_t, cur_bpm = points[idx]
        dt_sec = max(0.0, (cur_t - prev_t) / 1000.0)
        cum_beats += dt_sec * (prev_bpm / 60.0)
        # Snap beat coordinate to nearest 1/4 beat for clean chart alignment
        snapped_beat = round(cum_beats * 4.0) / 4.0
        beat_coords.append((snapped_beat, cur_bpm))

    def _to_fraction_beat(b: float) -> list[int]:
        whole = int(np.floor(b + 1e-6))
        rem_quarters = int(round((b - whole) * 4.0))
        if rem_quarters == 4:
            whole += 1
            rem_quarters = 0
        return [whole, rem_quarters, 4]

    # 2. Phigros / RPE JSON (`bpmList` + `META.offset`)
    rpe_obj = {
        "META": {"offset": int(round(points[0][0]))},
        "BPMList": [
            {"bpm": round(bpm, 3), "startTime": _to_fraction_beat(b)}
            for b, bpm in beat_coords
        ],
    }
    rpe_json = json.dumps(rpe_obj, ensure_ascii=False, indent=2)

    # 3. Malody (.mc) `time` array
    mc_obj = {
        "time": [
            {"beat": _to_fraction_beat(b), "bpm": round(bpm, 3)}
            for b, bpm in beat_coords
        ],
        "offset_ms_note": int(round(points[0][0])),
    }
    mc_json = json.dumps(mc_obj, ensure_ascii=False, indent=2)

    # 4. StepMania / Etterna (.sm / .ssc)
    # Note: StepMania #OFFSET is negative of audio start delay (first beat time)
    sm_bpms = ",\n  ".join(f"{b:.3f}={bpm:.3f}" for b, bpm in beat_coords)
    sm_text = f"#OFFSET:{-first_offset_sec:.6f};\n#BPMS:\n  {sm_bpms};"

    return ChartExports(
        osu_timing_points=osu_text,
        phigros_rpe_json=rpe_json,
        malody_mc_json=mc_json,
        stepmania_sm=sm_text,
    )


def _detect_extratone_pulses(
    audio: Optional[np.ndarray], sr: int, duration: float
) -> tuple[list[ExtratoneSection], float]:
    """Detect ultra-high-BPM Speedcore / Extratone pulses (420–2520 BPM, 7–42 Hz) via 2kHz envelope FFT."""
    if audio is None or len(audio) < sr * 2:
        return [], 0.0
    # 1st-order high-pass (kills sub-bass 35-60Hz notes, preserves crisp Extratone kick clicks) + 200Hz block-mean envelope
    hp = np.diff(audio.astype(np.float32), prepend=audio[0])
    env_sr = 200.0
    step = max(1, int(round(sr / env_sr)))
    actual_sr = sr / float(step)
    n_blk = len(hp) // step
    env = np.mean(np.abs(hp[: n_blk * step].reshape(n_blk, step)), axis=1).astype(np.float64)
    global_rms = float(np.sqrt(np.mean(env ** 2))) + 1e-12

    win_s = 4.0
    hop_s = 2.0
    win_n = int(round(win_s * actual_sr))
    hop_n = int(round(hop_s * actual_sr))
    if win_n < 256 or len(env) < win_n:
        return [], 0.0

    hann = np.hanning(win_n)
    freqs = np.fft.rfftfreq(win_n, d=1.0 / actual_sr)
    low_mask = (freqs >= 1.5) & (freqs <= 7.5)    # 90–450 BPM normal beat range
    high_mask = (freqs >= 13.5) & (freqs <= 42.0) # 810–2520 BPM Speedcore / Extratone range
    f_sub = freqs[high_mask]

    raw_hits: list[tuple[float, float, float, float, float]] = []
    pos = 0
    while pos + win_n <= len(env):
        seg = env[pos : pos + win_n]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        if seg_rms >= global_rms * 0.45:
            x = (seg - np.mean(seg)) * hann
            full_mag = np.abs(np.fft.rfft(x))
            low_peak = float(np.max(full_mag[low_mask])) + 1e-12
            mag = full_mag[high_mask]
            med = float(np.median(mag)) + 1e-12
            pk_idx = int(np.argmax(mag))
            pk_val = float(mag[pk_idx])
            snr = pk_val / med
            dom_ratio = pk_val / low_peak
            pk_freq = float(f_sub[pk_idx])
            pk_bpm = pk_freq * 60.0
            # True Extratone pulse must dominate local high-rate spectrum AND carry >=45% of normal-beat peak energy
            if snr >= 10.0 and dom_ratio >= 1.20 and pk_bpm >= 950.0:
                t0 = pos / actual_sr
                t1 = min(duration, (pos + win_n) / actual_sr)
                raw_hits.append((t0, t1, pk_bpm, pk_freq, snr))
        pos += hop_n

    sections: list[ExtratoneSection] = []
    for t0, t1, bpm, hz, snr in raw_hits:
        if sections and t0 <= sections[-1].end_sec + 2.0 and abs(bpm - sections[-1].peak_bpm) <= max(60.0, sections[-1].peak_bpm * 0.15):
            sections[-1].end_sec = round(max(sections[-1].end_sec, t1), 1)
            if snr > sections[-1].snr:
                sections[-1].peak_bpm = round(bpm, 1)
                sections[-1].freq_hz = round(hz, 2)
                sections[-1].snr = round(snr, 1)
        else:
            sections.append(ExtratoneSection(round(t0, 1), round(t1, 1), round(bpm, 1), round(hz, 2), round(snr, 1)))

    max_bpm = max((s.peak_bpm for s in sections), default=0.0)
    return sections, round(max_bpm, 1)


def _detect_stop_gimmicks(
    audio: Optional[np.ndarray], sr: int, duration: float
) -> list[StopSection]:
    """Detect brief dramatic silences / pre-drop stops (120ms–1800ms) flanked by high-energy audio."""
    if audio is None or len(audio) < sr * 4:
        return []
    frame_s = 0.04  # 40ms frames
    hop = max(1, int(round(frame_s * sr)))
    n_f = len(audio) // hop
    if n_f < 50:
        return []
    rms = np.sqrt(np.mean(audio[: n_f * hop].reshape(n_f, hop).astype(np.float64) ** 2, axis=1))
    peak_rms = float(np.percentile(rms, 95)) + 1e-12
    quiet = rms < (peak_rms * 0.14)

    stops: list[StopSection] = []
    flank_n = int(round(1.4 / frame_s))  # 1.4s context on both sides
    i = flank_n
    while i < n_f - flank_n:
        if quiet[i]:
            j = i
            while j < n_f - flank_n and quiet[j]:
                j += 1
            dur_s = (j - i) * frame_s
            if 0.12 <= dur_s <= 1.80:
                left_e = float(np.percentile(rms[max(0, i - flank_n) : i], 80))
                right_e = float(np.percentile(rms[j : min(n_f, j + flank_n)], 80))
                if left_e >= peak_rms * 0.38 and right_e >= peak_rms * 0.42:
                    stops.append(
                        StopSection(
                            start_sec=round(i * frame_s, 2),
                            end_sec=round(min(duration, j * frame_s), 2),
                            duration_ms=int(round(dur_s * 1000.0)),
                        )
                    )
            i = j + 1
        else:
            i += 1
    return stops[:12]


def _compute_three_band_envelopes(
    audio: Optional[np.ndarray], sr: int, n_points: int = 600
) -> tuple[list[float], list[float], list[float]]:
    """Compute lightweight 3-band mapping reference envelopes (Kick 30-140Hz, Mid/Lead 300-2800Hz, High 4.5-10kHz)."""
    if audio is None or len(audio) < sr:
        return [], [], []
    y = audio[::2].astype(np.float32)  # 22.05 kHz
    sr_h = sr / 2.0
    nyq = sr_h * 0.5

    def _band_env(lo_hz: float, hi_hz: float) -> list[float]:
        sos = butter(2, [lo_hz / nyq, min(0.95, hi_hz / nyq)], btype="band", output="sos")
        filt = np.abs(sosfilt(sos, y))
        blk = max(1, len(filt) // n_points)
        m = len(filt) // blk
        env = np.mean(filt[: m * blk].reshape(m, blk), axis=1)
        mx = float(np.percentile(env, 99)) + 1e-12
        norm = np.clip(env / mx, 0.0, 1.0)
        return [round(float(v), 3) for v in norm]

    return _band_env(30.0, 140.0), _band_env(300.0, 2800.0), _band_env(4500.0, 10000.0)


def analyze_rhythm_game_v4(
    features: OnsetFeatures,
    audio_info: AudioInfo,
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult] = None,
    audio: Optional[np.ndarray] = None,
    sr: int = 44100,
) -> RhythmGameResult:
    """Run full V4 Rhythm-Game Mapping Analysis."""
    beat_times = _get_beat_grid(v1, v2, audio_info.duration)
    meter, meter_num, meter_conf = _detect_meter(
        beat_times, features.kick_env, features.combined_onset, features.env_sr
    )
    subdivisions, swing_pct, swing_label, triplet_sections = _analyze_subdivisions_and_swing(
        beat_times, features.perc_flux, features.env_sr, audio_info.duration
    )
    mean_nps, peak_nps, nps_t, nps_v, burst_sections = _analyze_nps_and_bursts(
        features.perc_flux, features.env_sr, audio_info.duration
    )
    extratone_sections, max_extratone_bpm = _detect_extratone_pulses(audio, sr, audio_info.duration)
    stop_sections = _detect_stop_gimmicks(audio, sr, audio_info.duration)
    band_kick, band_mid, band_high = _compute_three_band_envelopes(audio, sr, n_points=600)
    exports = _build_chart_exports(v1, v2, meter_num)

    notes: list[str] = []
    notes.append(
        f"V4 拍号与律动：**{meter}**（置信度 {int(meter_conf * 100)}%），摇摆感 **{swing_pct:.1f}%（{swing_label}）**，推荐制谱网格：**{subdivisions.dominant_grid}**。"
    )
    notes.append(
        f"节奏细分占比：整拍 1/1 `{subdivisions.whole_1_1_pct}%` · 八分 1/2 `{subdivisions.eighth_1_2_pct}%` · "
        f"十六分 1/4 `{subdivisions.sixteenth_1_4_pct}%` · 三连音 1/3 `{subdivisions.triplet_1_3_pct}%` · 1/6 `{subdivisions.sextuplet_1_6_pct}%`。"
    )
    notes.append(
        f"起音密度（NPS）：均值 `{mean_nps:.1f}/s`，峰值 `{peak_nps:.1f}/s`，"
        f"检测到 {len(burst_sections)} 处高密度爆发段"
        + (f"、{len(triplet_sections)} 处三连音细分段。" if triplet_sections else "。")
    )

    if extratone_sections:
        ext_str = " · ".join(f"{e.start_sec:.0f}s–{e.end_sec:.0f}s (~{e.peak_bpm:.0f} BPM / {e.freq_hz:.1f}Hz)" for e in extratone_sections[:5])
        notes.append(f"超高速脉冲预警（Speedcore / Extratone）：检测到 {len(extratone_sections)} 处 ≥950 BPM 高能脉冲（最高 ~{max_extratone_bpm:.0f} BPM）：{ext_str}。")

    if stop_sections:
        st_str = " · ".join(f"{s.start_sec:.1f}s ({s.duration_ms}ms)" for s in stop_sections[:6])
        notes.append(f"骤停 / 留白演出点：检测到 {len(stop_sections)} 处高能段间短暂停顿：{st_str}。")

    return RhythmGameResult(
        meter=meter,
        meter_numerator=meter_num,
        meter_confidence=meter_conf,
        swing_ratio_pct=swing_pct,
        swing_label=swing_label,
        subdivisions=subdivisions,
        mean_nps=mean_nps,
        peak_nps=peak_nps,
        nps_times_sec=nps_t,
        nps_values=nps_v,
        triplet_sections=triplet_sections,
        burst_sections=burst_sections,
        extratone_sections=extratone_sections,
        max_extratone_bpm=max_extratone_bpm,
        stop_sections=stop_sections,
        band_kick=band_kick,
        band_mid=band_mid,
        band_high=band_high,
        chart_exports=exports,
        notes=notes,
    )
