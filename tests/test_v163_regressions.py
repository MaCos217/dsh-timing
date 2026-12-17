"""Regression tests for dsh-timing v1.6.3: nearest-peak jitter calibration and bit-exact HPSS/high-BPM speedup."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import (
    _compute_beat_grid_jitter,
    _compute_nearest_peak_jitter,
    analyze_bpm_v1,
)
from song_analyzer.high_bpm import _fast_median_1d, _fast_p99_1d
from song_analyzer.hpss import OnsetFeatures, _fast_median_filter_1d, extract_onset_features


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


class TestV163Regressions(unittest.TestCase):
    def test_version_1_6_4_sync(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.6.4")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.6.4")

    def test_steady_beats_with_louder_16th_syncopation_calibrated_by_nearest_peak_jitter(self) -> None:
        # Simulates Sad Machine Remix / Cheerio!:
        # True downbeats exist at every beat (amp=0.65), while louder 1/16th syncopated hits (+0.23 beat, ~108ms,
        # amp=1.0) occur on ~35% of beats inside the ±25% beat window.
        # Old argmax jitter gets hijacked by the louder 1/16th hit (p85 >> 20ms -> 中),
        # while _compute_nearest_peak_jitter locks onto the nearest downbeat peak (p85 <= 10ms -> 高).
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.250
        beat_times = np.arange(offset, dur - 0.5, period)

        perc = np.zeros(n, dtype=np.float64)
        phase = np.zeros(n, dtype=np.float64)
        # Steady downbeats on every beat
        _add_pulses(perc, env_sr, beat_times, amp=0.65, width_ms=8.0)
        _add_pulses(phase, env_sr, beat_times, amp=0.65, width_ms=6.0)
        # Louder 1/16th syncopated marimba/synth hits inside the ±25% beat window on 35% of beats
        sync_beats = beat_times[::3]
        _add_pulses(perc, env_sr, sync_beats + 0.22 * period, amp=1.0, width_ms=8.0)
        _add_pulses(phase, env_sr, sync_beats + 0.22 * period, amp=1.0, width_ms=6.0)

        # Direct unit check: argmax jitter is hijacked (>50ms), nearest-peak jitter stays tight (<=10ms)
        old_p85, _ = _compute_beat_grid_jitter(phase, env_sr, 128.0, offset * 1000.0)
        new_p85, new_cov = _compute_nearest_peak_jitter(phase, env_sr, 128.0, offset * 1000.0)
        self.assertGreater(old_p85, 50.0)
        self.assertLessEqual(new_p85, 10.0)
        self.assertGreaterEqual(new_cov, 0.90)

        # End-to-end analyze_bpm_v1 check
        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=offset * 1000.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=phase,
        )
        info = _make_audio_info("sad_machine_syncopated.wav", dur)
        res = analyze_bpm_v1(features, info)
        self.assertAlmostEqual(res.recommended_bpm, 128.0, delta=0.5)
        self.assertLessEqual(res.p85_ms, 10.0)
        self.assertEqual(res.confidence, "高")
        self.assertTrue(any("中高频打击乐相位包络" in note for note in res.notes))

    def test_pure_sub180hz_kick_falls_back_without_degradation(self) -> None:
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

        sos_lp = butter(6, 140.0 / (sr * 0.5), btype="low", output="sos")
        y = sosfiltfilt(sos_lp, y).astype(np.float32)

        features = extract_onset_features(y, sr, target_env_sr=250.0)
        info = _make_audio_info("pure_sub180_v163.wav", dur, sr=sr)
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
        self.assertEqual(res.confidence, "高")

    def test_offbeat_open_hihat_still_blocked_by_inphase_gate(self) -> None:
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.200
        beat_times = np.arange(offset, dur - 0.5, period)

        rng = np.random.default_rng(11)
        jitter = rng.choice([-0.016, 0.0, 0.016], size=len(beat_times), p=[0.25, 0.50, 0.25])
        perc = np.zeros(n, dtype=np.float64)
        _add_pulses(perc, env_sr, beat_times + jitter, amp=1.0, width_ms=10.0)

        phase_offbeat = np.zeros(n, dtype=np.float64)
        _add_pulses(phase_offbeat, env_sr, beat_times + 0.5 * period, amp=1.0, width_ms=5.0)

        info = _make_audio_info("offbeat_hihat_v163.wav", dur)
        res_base = analyze_bpm_v1(
            OnsetFeatures(env_sr, perc, perc, perc, perc, 200.0, [0.5] * 100, phase_flux=None),
            info,
        )
        res_hihat = analyze_bpm_v1(
            OnsetFeatures(env_sr, perc, perc, perc, perc, 200.0, [0.5] * 100, phase_flux=phase_offbeat),
            info,
        )

        self.assertAlmostEqual(res_hihat.offset_ms, res_base.offset_ms, delta=0.1)
        self.assertEqual(res_hihat.p85_ms, res_base.p85_ms)
        self.assertFalse(any("中高频打击乐相位包络" in note for note in res_hihat.notes))

    def test_drifting_or_random_jitter_track_stays_uncalibrated_and_not_high_confidence(self) -> None:
        # Random/drifting onsets across the track -> nearest-peak jitter must stay high and confidence != "高"
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        rng = np.random.default_rng(99)

        beat_times = np.arange(0.3, dur - 0.5, period)
        drifted = beat_times + rng.uniform(-0.09, 0.09, size=len(beat_times))
        perc = np.zeros(n, dtype=np.float64)
        _add_pulses(perc, env_sr, drifted, amp=1.0, width_ms=8.0)

        p85_near, cov_near = _compute_nearest_peak_jitter(perc, env_sr, 128.0, 300.0)
        self.assertGreater(p85_near, 25.0)

        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=perc,
            kick_onset=perc,
            perc_flux=perc,
            combined_onset=perc,
            first_sound_ms=300.0,
            waveform_peaks=[0.5] * 100,
            phase_flux=perc,
        )
        info = _make_audio_info("drifting_v163.wav", dur)
        res = analyze_bpm_v1(features, info)
        self.assertNotEqual(res.confidence, "高")
        self.assertGreater(res.p85_ms, 20.0)

    def test_fast_median_filter_and_stat_helpers_bit_exact(self) -> None:
        rng = np.random.default_rng(163)
        # Test F-contiguous array (matching scipy.signal.stft output layout)
        arr_f = np.asfortranarray(rng.random((64, 500), dtype=np.float32))
        h_ref = median_filter(arr_f, size=(1, 13))
        p_ref = median_filter(arr_f, size=(11, 1))
        h_got = _fast_median_filter_1d(arr_f, 13, axis=1)
        p_got = _fast_median_filter_1d(arr_f, 11, axis=0)
        self.assertEqual(float(np.max(np.abs(h_ref - h_got))), 0.0)
        self.assertEqual(float(np.max(np.abs(p_ref - p_got))), 0.0)

        vec_odd = rng.random(101, dtype=np.float64)
        vec_even = rng.random(100, dtype=np.float64)
        self.assertEqual(_fast_median_1d(vec_odd), float(np.median(vec_odd)))
        self.assertEqual(_fast_median_1d(vec_even), float(np.median(vec_even)))
        self.assertAlmostEqual(_fast_p99_1d(vec_odd), float(np.percentile(vec_odd, 99)), places=12)
        self.assertAlmostEqual(_fast_p99_1d(vec_even), float(np.percentile(vec_even, 99)), places=12)

    def test_nearest_peak_jitter_removes_6ms_rising_edge_to_peak_bias(self) -> None:
        # Steady peaks systematically +6 ms after the 45% rising-edge offset_ms (with ~1 ms true jitter):
        # clamped bias_ms (~6 ms in [0, 12]) must remove the systematic offset so p85_ms reflects true jitter (< 3 ms).
        env_sr = 250.0
        dur = 30.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset_sec = 0.250
        rng = np.random.default_rng(164)
        beat_times = np.arange(offset_sec, dur - 0.5, period)
        # Peaks sit at +6ms systematic attack-to-peak lag + tiny +-1ms jitter
        peak_times = beat_times + 0.006 + rng.uniform(-0.001, 0.001, size=len(beat_times))
        env = np.zeros(n, dtype=np.float64)
        _add_pulses(env, env_sr, peak_times, amp=1.0, width_ms=6.0)

        p85_ms, hit_rate = _compute_nearest_peak_jitter(env, env_sr, 128.0, offset_sec * 1000.0)
        self.assertLess(p85_ms, 3.0, f"Expected bias-corrected p85_ms < 3.0ms, got {p85_ms}")
        self.assertGreaterEqual(hit_rate, 0.95)

    def test_nearest_peak_jitter_clamps_bias_at_12ms_and_exposes_30ms_misalignment(self) -> None:
        # Large +30 ms phase misalignment: bias_ms is clamped at <= 12 ms, leaving >= 16 ms residual error
        # so true phase error is never masked.
        env_sr = 250.0
        dur = 30.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset_sec = 0.250
        beat_times = np.arange(offset_sec, dur - 0.5, period)
        env = np.zeros(n, dtype=np.float64)
        _add_pulses(env, env_sr, beat_times + 0.030, amp=1.0, width_ms=6.0)

        p85_ms, _ = _compute_nearest_peak_jitter(env, env_sr, 128.0, offset_sec * 1000.0)
        self.assertGreaterEqual(p85_ms, 15.0, f"30ms misalignment should not be masked by 12ms bias clamp, got {p85_ms}")


if __name__ == "__main__":
    unittest.main()
