"""Regression tests for dsh-timing v1.4.4 broadband gating, probe clustering, and 4-band noise floor."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.high_bpm import (
    _compute_three_band_energy_curve,
    _window_has_broadband_percussion,
    analyze_high_bpm,
    probe_midband_modulation,
)


def _synth_midband_beating(sr: int, dur: float, f0: float, beat_hz: float, amp: float = 0.6) -> np.ndarray:
    """Pure narrow-band mid (180-4000Hz) detuned two-tone beating: no sub-bass (60-180Hz) and no high (4-12kHz)."""
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    y = 0.5 * np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(2.0 * np.pi * (f0 + beat_hz) * t)
    return (amp * y).astype(np.float32)


def _synth_broadband_kicks(sr: int, dur: float, bpm: float, amp: float = 1.0, brickwall: bool = True) -> np.ndarray:
    """Real broadband percussive kick train with sub-bass body (60-180Hz) and sharp high-frequency click."""
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    period = 60.0 / bpm
    n_kicks = int(dur / period)
    klen = min(int(0.05 * sr), int(period * sr))
    kt = np.arange(klen, dtype=np.float64) / float(sr)
    freq = 75.0 + 380.0 * np.exp(-kt / 0.004)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    kick = np.sin(phase) * np.exp(-kt / min(0.016, period * 0.35))
    # Add high-frequency attack transient (6 kHz click)
    kick += 0.45 * np.exp(-kt / 0.0012) * np.sin(2.0 * np.pi * 6000.0 * kt)
    for i in range(n_kicks):
        s = int(round(i * period * sr))
        e = min(len(y), s + klen)
        y[s:e] += kick[: e - s]
    if brickwall:
        y = np.tanh(y * 3.5)
    return (amp * y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


class TestV144Regressions(unittest.TestCase):
    def test_version_1_4_4(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.4")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.4")

    def test_pure_midband_beating_blocked_in_probe_and_high_bpm(self) -> None:
        sr = 44100
        # 0-6s: normal 174 BPM broadband drop
        # 6-14s: pure mid-band detuned 50 Hz (3000 BPM) beating (no sub, no hi)
        # 14-22s: pure mid-band detuned 67.75 Hz (4065 BPM) beating (no sub, no hi)
        y_drop = _synth_broadband_kicks(sr, 6.0, 174.0, amp=1.0)
        y_beat_50 = _synth_midband_beating(sr, 8.0, f0=660.0, beat_hz=50.0, amp=0.7)
        y_beat_67 = _synth_midband_beating(sr, 8.0, f0=880.0, beat_hz=67.75, amp=0.7)
        y_all = np.concatenate([y_drop, y_beat_50, y_beat_67])

        # Verify 3-band ratio helper explicitly rejects pure mid-band windows and accepts broadband drop
        band3 = _compute_three_band_energy_curve(y_all, sr)
        self.assertTrue(_window_has_broadband_percussion(band3, 0.5, 5.5))
        self.assertFalse(_window_has_broadband_percussion(band3, 7.0, 13.0))
        self.assertFalse(_window_has_broadband_percussion(band3, 15.0, 21.0))

        # Probe must NOT return >= 700 BPM
        probe = probe_midband_modulation(y_all, sr=sr)
        self.assertLess(probe["mid_top_bpm"], 700.0, f"Pure midband beating hijacked probe: {probe}")

        # analyze_high_bpm must NOT emit any false >= 900 BPM segments inside the pure midband sections
        info = AudioInfo(
            path="midbeat.wav",
            filename="midbeat.wav",
            sample_rate=sr,
            channels=1,
            duration=22.0,
            codec="wav",
            container="wav",
            bitrate_kbps=None,
            is_lossy=False,
            encoder_delay_warning=None,
        )
        res = analyze_high_bpm(audio=y_all, sr=sr, audio_info=info, min_bpm=200.0, max_bpm=4200.0)
        false_hits = [s for s in res.segments if s.start_sec < 21.5 and s.end_sec > 7.5 and s.bpm >= 900.0]
        self.assertEqual(false_hits, [], f"Unexpected false high-BPM segments in pure midband beating: {false_hits}")

    def test_single_isolated_high_window_cannot_hijack_3min_track(self) -> None:
        sr = 44100
        # Build a 3-minute (180s) 174 BPM broadband track with ONLY 1 isolated 1.5s burst centered in [50s, 54s]
        # (triggers at most 1 single 4s Hann window in probe_midband_modulation, must NOT hijack the track)
        y_174_a = _synth_broadband_kicks(sr, 51.25, 174.0, amp=1.0)
        y_isolated = _synth_broadband_kicks(sr, 1.5, 1500.0, amp=1.0)
        y_174_b = _synth_broadband_kicks(sr, 127.25, 174.0, amp=1.0)
        y_3min = np.concatenate([y_174_a, y_isolated, y_174_b])

        probe = probe_midband_modulation(y_3min, sr=sr)
        self.assertLess(
            probe["mid_top_bpm"],
            700.0,
            f"Single isolated high-BPM window hijacked 3-min track probe: {probe}",
        )

    def test_real_broadband_1000_to_2000_bpm_extratone_still_detected(self) -> None:
        sr = 44100
        # 2022-like hybrid track: 0-8s 160 BPM, 8-16s 1011 BPM broadband extratone, 16-24s 2022 BPM broadband extratone
        y_160 = _synth_broadband_kicks(sr, 8.0, 160.0, amp=1.0)
        y_1011 = _synth_broadband_kicks(sr, 8.0, 1011.0, amp=1.0)
        y_2022 = _synth_broadband_kicks(sr, 8.0, 2022.0, amp=1.0)
        y_all = np.concatenate([y_160, y_1011, y_2022])

        # Probe must detect >= 900 BPM (clustered across multiple 4s windows)
        probe = probe_midband_modulation(y_all, sr=sr)
        self.assertGreaterEqual(probe["mid_top_bpm"], 900.0, f"Expected >= 900 BPM probe hit, got: {probe}")

        # analyze_high_bpm must detect both the ~1011 BPM and ~2022 BPM sections
        info = AudioInfo(
            path="2022_synth.wav",
            filename="2022_synth.wav",
            sample_rate=sr,
            channels=1,
            duration=24.0,
            codec="wav",
            container="wav",
            bitrate_kbps=None,
            is_lossy=False,
            encoder_delay_warning=None,
        )
        res = analyze_high_bpm(audio=y_all, sr=sr, audio_info=info, min_bpm=200.0, max_bpm=3000.0)
        has_1011 = any(abs(s.bpm - 1011.0) / 1011.0 <= 0.05 for s in res.segments)
        has_2022 = any(abs(s.bpm - 2022.0) / 2022.0 <= 0.05 for s in res.segments)
        self.assertTrue(has_1011, f"Expected ~1011 BPM segment, got: {res.segments}")
        self.assertTrue(has_2022, f"Expected ~2022 BPM segment, got: {res.segments}")


if __name__ == "__main__":
    unittest.main()
