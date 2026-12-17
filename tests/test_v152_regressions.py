"""Regression tests for dsh-timing v1.5.2 1/16th-note syncopation low-frequency kick p85 calibration."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import _compute_sub16_grid_p85_ms, analyze_bpm_v1
from song_analyzer.hpss import OnsetFeatures


def _add_pulses(env: np.ndarray, env_sr: float, times_sec: np.ndarray, amp: float = 1.0, width_ms: float = 10.0) -> None:
    n = len(env)
    w = max(1, int(round(width_ms * 0.001 * env_sr)))
    decay = np.exp(-np.arange(w) / max(1.0, w * 0.35))
    for t in times_sec:
        idx = int(round(float(t) * env_sr))
        if 0 <= idx < n:
            e = min(n, idx + w)
            env[idx:e] += amp * decay[: e - idx]


class TestV152Regressions(unittest.TestCase):
    def test_version_1_5_2(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.5.2")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.5.2")

    def test_128_bpm_syncopated_16th_melody_calibrates_p85_with_kick_to_high_confidence(self) -> None:
        # Positive case: 128 BPM steady kick + strong syncopated melody hitting exact 1/16th-note grid (+1/4 beat = 117.2ms)
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.463

        beat_times = np.arange(offset, dur - 0.5, period)
        n_beats = len(beat_times)
        intro_n = int(n_beats * 0.4)
        intro_beats = beat_times[:intro_n]
        drop_beats = beat_times[intro_n:]

        # Low-frequency kick strictly on whole beats during the drop (60% coverage >= 25%)
        kick = np.zeros(n, dtype=np.float64)
        _add_pulses(kick, env_sr, drop_beats, amp=1.0)

        # Full-band perc_flux:
        # - Intro (40%): syncopated marimba hitting exact 1/16th-note grid (+0.25 beat = +117.2ms off whole beat)
        # - Drop (60%): strong whole-beat kick at 0.0 beat so offset_ms locks to whole beat,
        #   while the 40% intro 1/16th hits push full-band whole-beat p85_ms to ~117ms (> 45ms)!
        full = np.zeros(n, dtype=np.float64)
        _add_pulses(full, env_sr, intro_beats + 0.23 * period, amp=0.95)
        _add_pulses(full, env_sr, drop_beats, amp=1.0)

        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=kick,
            kick_onset=kick,
            perc_flux=full,
            combined_onset=full,
            first_sound_ms=463.0,
            waveform_peaks=[0.5] * 100,
        )
        info = AudioInfo(
            path="cheerio_sync.ogg",
            filename="cheerio_sync.ogg",
            sample_rate=44100,
            channels=2,
            duration=dur,
            codec="vorbis",
            container="ogg",
            bitrate_kbps=192.0,
            is_lossy=True,
            encoder_delay_warning=None,
        )
        res = analyze_bpm_v1(features, info)
        self.assertAlmostEqual(res.recommended_bpm, 128.0, delta=0.5)
        self.assertLess(res.p85_ms, 35.0, f"Expected calibrated kick p85 < 35ms, got {res.p85_ms}")
        self.assertEqual(res.confidence, "高", f"Expected confidence '高', got {res.confidence} (notes={res.notes})")
        self.assertTrue(any("1/16 切分" in n for n in res.notes))

    def test_truly_offbeat_random_drift_fails_sub16_gate_and_stays_low_confidence(self) -> None:
        # Negative case: random jittered onsets (uniform +-60ms off grid) -> must NOT pass sub16_p85 < 25ms gate!
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        rng = np.random.default_rng(123)

        beat_times = np.arange(0.5, dur - 0.5, period)
        # Random uniform jitter across the entire 1/16th period (~117ms) -> sub16_p85 will be ~50ms >> 25ms
        jittered = beat_times + rng.uniform(-0.12, 0.12, size=len(beat_times))
        full = np.zeros(n, dtype=np.float64)
        _add_pulses(full, env_sr, jittered, amp=1.0)

        sub16_p85 = _compute_sub16_grid_p85_ms(full, env_sr, 128.0, 500.0)
        self.assertGreaterEqual(sub16_p85, 25.0, f"Randomly jittered track unexpectedly passed sub16 gate: {sub16_p85}")

        # Even if kick were steady, analyze_bpm_v1 must NOT calibrate p85 when full-band fails sub16 gate
        kick = np.zeros(n, dtype=np.float64)
        _add_pulses(kick, env_sr, beat_times, amp=1.0)
        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=kick,
            kick_onset=kick,
            perc_flux=full,
            combined_onset=full,
            first_sound_ms=500.0,
            waveform_peaks=[0.5] * 100,
        )
        info = AudioInfo(
            path="random_drift.wav",
            filename="random_drift.wav",
            sample_rate=44100,
            channels=2,
            duration=dur,
            codec="pcm",
            container="wav",
            bitrate_kbps=None,
            is_lossy=False,
            encoder_delay_warning=None,
        )
        res = analyze_bpm_v1(features, info)
        self.assertNotEqual(res.confidence, "高")
        self.assertFalse(any("1/16 切分" in n for n in res.notes))


if __name__ == "__main__":
    unittest.main()
