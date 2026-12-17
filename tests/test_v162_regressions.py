"""Regression tests for dsh-timing v1.6.2: phase_flux calibration and high-BPM zero-loss speedup."""

from __future__ import annotations

import json
import math
import os
import unittest

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import analyze_bpm_v1
from song_analyzer.high_bpm import _phase_fold_stats
from song_analyzer.hpss import OnsetFeatures, extract_onset_features


def _add_pulses(
    env: np.ndarray,
    env_sr: float,
    times_sec: np.ndarray,
    amp: float = 1.0,
    width_ms: float = 10.0,
) -> None:
    n = len(env)
    w = max(1, int(round(width_ms * 0.001 * env_sr)))
    decay = np.exp(-np.arange(w) / max(1.0, w * 0.35))
    for t in times_sec:
        idx = int(round(float(t) * env_sr))
        if 0 <= idx < n:
            e = min(n, idx + w)
            env[idx:e] += amp * decay[: e - idx]


def _make_audio_info(filename: str, duration: float, sr: int = 44100) -> AudioInfo:
    return AudioInfo(
        path=filename,
        filename=filename,
        sample_rate=sr,
        channels=2,
        duration=duration,
        codec="pcm",
        container="wav",
        bitrate_kbps=None,
        is_lossy=False,
        encoder_delay_warning=None,
    )


def _reference_phase_fold_stats(
    transient_env: np.ndarray,
    env_sr: float,
    start_sec: float,
    end_sec: float,
    bpm: float,
) -> tuple[float, float, int, float, float]:
    """Original pre-v1.6.2 _phase_fold_stats logic for bit-exact equivalence verification."""
    from scipy.signal import find_peaks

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

    phase_hist = np.zeros(n_bins, dtype=np.float64)
    np.add.at(phase_hist, bin_idx, np.maximum(0.0, seg))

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
        hits = 0
        for k in range(n_slots):
            t_beat = aligned_start + k * period_sec
            if t_beat > end_sec:
                break
            c_idx = int(round(t_beat * env_sr)) - i0
            a = max(0, c_idx - half_tol_frames)
            b = min(len(seg), c_idx + half_tol_frames + 1)
            if b > a and float(np.max(seg[a:b])) >= slot_thresh:
                hits += 1
        fill_rate = round(hits / float(max(1, n_slots)), 3)

        pk_thresh = float(np.percentile(nz, 70))
        min_dist = max(1, int(round(period_sec * env_sr * 0.55)))
        peaks, _ = find_peaks(seg, height=pk_thresh, distance=min_dist)
        if len(peaks) >= 4:
            pk_times = t_frames[peaks]
            phase_err = ((pk_times - aligned_start + 0.5 * period_sec) % period_sec) - 0.5 * period_sec
            p85_ms = round(float(np.percentile(np.abs(phase_err) * 1000.0, 85)), 2)

    return offset_ms, p85_ms, beat_count, fill_rate, comb_sharpness


class TestV162Regressions(unittest.TestCase):
    def test_version_1_6_2_sync(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.6.2")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.6.2")

    def test_steady_track_with_low_tail_calibrates_via_phase_flux_to_high_confidence(self) -> None:
        # Regular 128 BPM steady track where full-band perc_flux is smeared by low-end tail/jitter (~18ms p85 -> 中),
        # while mid/high phase_flux has crisp in-phase attacks (~2ms p85 -> 高).
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.200
        beat_times = np.arange(offset, dur - 0.5, period)

        rng = np.random.default_rng(42)
        # Jittered / smeared perc_flux: stays steady in tempo and aligned (~200ms) but p85 > 12ms
        jitter_sec = rng.choice([-0.018, 0.0, 0.018], size=len(beat_times), p=[0.25, 0.50, 0.25])
        perc = np.zeros(n, dtype=np.float64)
        _add_pulses(perc, env_sr, beat_times + jitter_sec, amp=1.0, width_ms=12.0)

        # Crisp mid/high phase_flux locked tightly to true beat grid (+3ms within in-phase gate)
        phase = np.zeros(n, dtype=np.float64)
        _add_pulses(phase, env_sr, beat_times + 0.003, amp=1.0, width_ms=6.0)

        features_no_phase = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=200.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=None,
        )
        features_with_phase = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=200.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=phase,
        )
        info = _make_audio_info("steady_low_tail.wav", dur)

        res_base = analyze_bpm_v1(features_no_phase, info)
        res_cal = analyze_bpm_v1(features_with_phase, info)

        self.assertAlmostEqual(res_cal.recommended_bpm, 128.0, delta=0.5)
        self.assertGreater(res_base.p85_ms, 12.0)
        self.assertLess(res_cal.p85_ms, res_base.p85_ms)
        self.assertLessEqual(res_cal.p85_ms, 12.0)
        self.assertEqual(res_cal.confidence, "高")
        self.assertTrue(any("中高频打击乐相位包络" in note for note in res_cal.notes))
        self.assertTrue(res_cal.osu_timing_point.startswith(f"{int(round(res_cal.offset_ms))},"))

    def test_pure_sub180hz_kick_track_does_not_degrade_and_falls_back(self) -> None:
        # Pure <180 Hz kick (low-passed at 140 Hz) -> negligible mid/high energy above 180 Hz;
        # phase_flux must not degrade p85_ms or confidence and must fall back cleanly to perc_flux.
        from scipy.signal import butter, sosfiltfilt

        sr = 22050
        dur = 20.0
        n = int(sr * dur)
        y = np.zeros(n, dtype=np.float32)
        period = 60.0 / 128.0
        klen = int(0.06 * sr)
        kt = np.arange(klen, dtype=np.float32) / sr
        kick_wave = (np.sin(2.0 * np.pi * 80.0 * kt) * np.exp(-kt / 0.018)).astype(np.float32)
        for t_b in np.arange(0.25, dur - 0.5, period):
            s = int(round(t_b * sr))
            e = min(n, s + klen)
            y[s:e] += kick_wave[: e - s]

        # Strictly band-limit below 140 Hz so >180 Hz contains only numerical floor
        sos_lp = butter(6, 140.0 / (sr * 0.5), btype="low", output="sos")
        y = sosfiltfilt(sos_lp, y).astype(np.float32)

        features = extract_onset_features(y, sr, target_env_sr=250.0)
        self.assertIsNotNone(features.phase_flux)
        self.assertEqual(len(features.phase_flux), len(features.perc_flux))

        info = _make_audio_info("pure_sub180_kick.wav", dur, sr=sr)
        res = analyze_bpm_v1(features, info)
        features_no_phase = OnsetFeatures(
            env_sr=features.env_sr,
            kick_env=features.kick_env,
            kick_onset=features.kick_onset,
            perc_flux=features.perc_flux,
            combined_onset=features.combined_onset,
            first_sound_ms=features.first_sound_ms,
            waveform_peaks=features.waveform_peaks,
            phase_flux=None,
        )
        res_base = analyze_bpm_v1(features_no_phase, info)

        self.assertAlmostEqual(res.recommended_bpm, 128.0, delta=0.5)
        self.assertLessEqual(res.p85_ms, res_base.p85_ms)
        self.assertEqual(res.confidence, res_base.confidence)
        self.assertEqual(res.confidence, "高")

    def test_offbeat_open_hihat_blocked_by_inphase_gate(self) -> None:
        # 128 BPM steady track: perc_flux on whole beats (200ms) with moderate jitter,
        # phase_flux dominated by ultra-sharp offbeat open hi-hat (+0.5 beat = +234.4ms).
        # In-phase gate MUST reject calibration and preserve downbeat offset_ms.
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.200
        beat_times = np.arange(offset, dur - 0.5, period)

        rng = np.random.default_rng(7)
        jitter = rng.choice([-0.016, 0.0, 0.016], size=len(beat_times), p=[0.25, 0.50, 0.25])
        perc = np.zeros(n, dtype=np.float64)
        _add_pulses(perc, env_sr, beat_times + jitter, amp=1.0, width_ms=10.0)

        # Ultra-sharp offbeat hi-hat strictly at +0.5 beat
        phase_offbeat = np.zeros(n, dtype=np.float64)
        _add_pulses(phase_offbeat, env_sr, beat_times + 0.5 * period, amp=1.0, width_ms=5.0)

        features_base = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=200.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=None,
        )
        features_hihat = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=200.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=phase_offbeat,
        )
        info = _make_audio_info("offbeat_hihat.wav", dur)

        res_base = analyze_bpm_v1(features_base, info)
        res_hihat = analyze_bpm_v1(features_hihat, info)

        self.assertAlmostEqual(res_hihat.offset_ms, res_base.offset_ms, delta=0.1)
        self.assertEqual(res_hihat.p85_ms, res_base.p85_ms)
        self.assertFalse(any("中高频打击乐相位包络" in note for note in res_hihat.notes))

    def test_variable_tempo_track_blocked_from_phase_flux_calibration(self) -> None:
        # Two-tempo track: first half 120 BPM, second half 138 BPM -> verdict == "疑似变速" / steady_pct < 80%.
        env_sr = 250.0
        dur = 48.0
        n = int(round(dur * env_sr))

        t1 = np.arange(0.2, 24.0, 60.0 / 120.0)
        t2 = np.arange(24.2, dur - 0.5, 60.0 / 138.0)
        all_beats = np.concatenate([t1, t2])

        perc = np.zeros(n, dtype=np.float64)
        _add_pulses(perc, env_sr, all_beats, amp=1.0, width_ms=10.0)

        # Even if phase_flux were artificially crisp on 120 BPM throughout, gate must block calibration
        phase_fake = np.zeros(n, dtype=np.float64)
        _add_pulses(phase_fake, env_sr, np.arange(0.2, dur - 0.5, 60.0 / 120.0), amp=1.0, width_ms=5.0)

        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=200.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=phase_fake,
        )
        info = _make_audio_info("variable_tempo.wav", dur)
        res = analyze_bpm_v1(features, info)

        self.assertTrue(res.verdict == "疑似变速" or res.steady_coverage_pct < 80.0)
        self.assertFalse(any("中高频打击乐相位包络" in note for note in res.notes))
        self.assertNotEqual(res.confidence, "高")

    def test_phase_fold_stats_vectorized_fill_rate_and_sharpness_only_equivalence(self) -> None:
        env_sr = 44100.0 / 32.0  # 1378.125 Hz
        dur = 12.0
        n = int(round(dur * env_sr))
        rng = np.random.default_rng(2026)

        for bpm, drop_prob in [(600.0, 0.0), (1200.0, 0.2), (2022.0, 0.35)]:
            period = 60.0 / bpm
            env = rng.uniform(0.0, 0.05, size=n)
            beat_times = np.arange(1.03, dur - 0.5, period)
            kept = beat_times[rng.random(len(beat_times)) >= drop_prob]
            _add_pulses(env, env_sr, kept, amp=1.0, width_ms=3.0)

            start_sec, end_sec = 1.0, 10.5
            ref = _reference_phase_fold_stats(env, env_sr, start_sec, end_sec, bpm)
            got = _phase_fold_stats(env, env_sr, start_sec, end_sec, bpm, sharpness_only=False)
            sharp_only = _phase_fold_stats(env, env_sr, start_sec, end_sec, bpm, sharpness_only=True)

            self.assertEqual(got[0], ref[0], f"offset_ms mismatch at {bpm} BPM")
            self.assertEqual(got[1], ref[1], f"p85_ms mismatch at {bpm} BPM")
            self.assertEqual(got[2], ref[2], f"beat_count mismatch at {bpm} BPM")
            self.assertEqual(got[3], ref[3], f"fill_rate mismatch at {bpm} BPM")
            self.assertAlmostEqual(got[4], ref[4], places=10, msg=f"comb_sharpness mismatch at {bpm} BPM")

            self.assertEqual(sharp_only[0], 0.0)
            self.assertEqual(sharp_only[1], 0.0)
            self.assertEqual(sharp_only[2], got[2])
            self.assertEqual(sharp_only[3], 0.0)
            self.assertAlmostEqual(sharp_only[4], got[4], places=12)


if __name__ == "__main__":
    unittest.main()
