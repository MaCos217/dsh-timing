"""Regression tests for dsh-timing v1.4.5 fixes."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import song_analyzer
from song_analyzer.audio_io import _missing_ffmpeg_message, _probe_with_ffprobe
from song_analyzer.bpm_v1 import BpmAnalysisResult
from song_analyzer.cli import _reconcile_steady_octave_v2
from song_analyzer.high_bpm import (
    _estimate_window_bpm,
    _residual_recheck_bad_segment,
    compute_dual_band_envelopes,
)
from song_analyzer.tempo_v2 import TempoSegment, VariableTempoResult


def _synth_midband_beating(sr: int, dur: float, f0: float, beat_hz: float, amp: float = 0.6) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    y = 0.5 * np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(2.0 * np.pi * (f0 + beat_hz) * t)
    return (amp * y).astype(np.float32)


def _synth_broadband_kicks(sr: int, dur: float, bpm: float, amp: float = 1.0, brickwall: bool = True) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    y = np.zeros_like(t)
    period = 60.0 / bpm
    n_kicks = int(dur / period)
    klen = min(int(0.05 * sr), int(period * sr))
    kt = np.arange(klen, dtype=np.float64) / float(sr)
    freq = 75.0 + 380.0 * np.exp(-kt / 0.004)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    kick = np.sin(phase) * np.exp(-kt / min(0.016, period * 0.35))
    kick += 0.45 * np.exp(-kt / 0.0012) * np.sin(2.0 * np.pi * 6000.0 * kt)
    for i in range(n_kicks):
        s = int(round(i * period * sr))
        e = min(len(y), s + klen)
        y[s:e] += kick[: e - s]
    if brickwall:
        y = np.tanh(y * 3.5)
    return (amp * y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)


def _make_v1(bpm: float = 174.0, steady_pct: float = 100.0, align_ratio: float = 15.13) -> BpmAnalysisResult:
    return BpmAnalysisResult(
        recommended_bpm=bpm,
        measured_bpm=bpm,
        offset_ms=70.4,
        first_sound_ms=70.4,
        verdict="同速",
        confidence="高",
        p85_ms=4.2,
        alignment_ratio=align_ratio,
        steady_coverage_pct=steady_pct,
        osu_timing_point=f"70,{60000.0 / bpm:.6f},4,2,0,100,1,0",
        candidates=[],
        timeline=[],
        notes=[],
        audio_info={"duration": 315.0, "codec": "mp3", "bitrate_kbps": 320},
        waveform_peaks=[],
    )


def _make_v2(is_variable: bool, segments: list[TempoSegment], bpm_median: float = 174.0) -> VariableTempoResult:
    bpms = [s.mean_bpm for s in segments if s.mean_bpm > 0] or [bpm_median]
    return VariableTempoResult(
        is_variable=is_variable,
        tempo_mode="阶梯变速" if is_variable else "恒速",
        bpm_min=min(bpms),
        bpm_max=max(bpms),
        bpm_median=bpm_median,
        segments=segments,
        timing_points=[],
        beat_times_sec=[],
        beat_bpms=[],
        viterbi_times_sec=[],
        viterbi_bpms=[],
        ramp_model=None,
        backend="dp_tempogram",
        notes=[],
    )


class TestV145Regressions(unittest.TestCase):
    def test_version_1_4_6(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.6")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.6")

    def test_min_local_global_noise_floor_preserves_mid_high_bpm_snr(self) -> None:
        # Synthesize a 2s modulation envelope with a 1024 BPM (17.067 Hz) pulse train
        # plus dense local clutter in the 900-1600 BPM sub-band so local_median > global_median.
        env_sr = 1378.125
        n = int(round(2.0 * env_sr))
        t = np.arange(n, dtype=np.float64) / env_sr
        rng = np.random.default_rng(42)

        # Broadband white noise + elevated mid-high band clutter (15-26 Hz) + 1024 BPM signal
        sig = 0.05 * rng.standard_normal(n)
        for f_clutter in np.linspace(15.0, 26.0, 25):
            if abs(f_clutter - 1024.0 / 60.0) > 0.6:
                sig += 0.14 * np.sin(2.0 * np.pi * f_clutter * t + rng.uniform(0, 2 * np.pi))
        sig += 0.65 * np.maximum(0.0, np.cos(2.0 * np.pi * (1024.0 / 60.0) * t)) ** 4

        bpm, snr, ok = _estimate_window_bpm(sig, env_sr, min_bpm=200.0, max_bpm=3000.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(bpm, 1024.0, delta=15.0)
        # With min(local_median, global_median), SNR must remain strong (>= 12.0) despite local band clutter
        self.assertGreaterEqual(snr, 12.0, f"SNR dropped unexpectedly due to elevated local median: {snr}")

    def test_residual_recheck_blocks_pure_midband_and_outro_fadeout_but_keeps_broadband(self) -> None:
        sr = 44100
        # 0-4s: loud 174 BPM drop
        # 4-8s: pure mid-band 49 Hz (2940 BPM) beating (no sub, no hi)
        # 8-12s: real broadband 1200 BPM kicks
        # 12-15s: low-energy outro fadeout with 49 Hz beating
        y_drop = _synth_broadband_kicks(sr, 4.0, 174.0, amp=1.0)
        y_mid = _synth_midband_beating(sr, 4.0, f0=900.0, beat_hz=49.0, amp=0.7)
        y_real = _synth_broadband_kicks(sr, 4.0, 1200.0, amp=0.9)
        t_out = np.arange(int(sr * 3.0), dtype=np.float64) / float(sr)
        fade = np.linspace(0.18, 0.01, len(t_out), dtype=np.float32)
        y_outro = _synth_broadband_kicks(sr, 3.0, 2937.0, amp=1.0) * fade
        y_all = np.concatenate([y_drop, y_mid, y_real, y_outro])

        dual = compute_dual_band_envelopes(y_all, sr=sr)

        # 1. Pure mid-band beating segment [4s, 8s] must be rejected by residual recheck
        bad_mid = TempoSegment(4.0, 8.0, 174.0, 174.0, 174.0, 0.0, "constant", 12, 180.0, low_confidence=True)
        self.assertEqual(_residual_recheck_bad_segment(bad_mid, dual, 300.0, 3200.0), [])

        # 2. Low-energy outro fade-out in last 15s (< 0.55 * global_rms) must be rejected by residual recheck
        bad_outro = TempoSegment(12.0, 15.0, 174.0, 120.0, 145.0, 0.0, "ritardando", 7, 200.0, low_confidence=True)
        self.assertEqual(_residual_recheck_bad_segment(bad_outro, dual, 300.0, 3200.0), [])

        # 3. Real broadband 1200 BPM segment [8s, 12s] with full energy must still be recovered even within last 15s
        bad_real = TempoSegment(8.0, 12.0, 174.0, 174.0, 174.0, 0.0, "constant", 12, 180.0, low_confidence=True)
        recovered = _residual_recheck_bad_segment(bad_real, dual, 300.0, 3200.0)
        self.assertTrue(
            any(abs(s.bpm - 1200.0) / 1200.0 <= 0.05 for s in recovered),
            f"Expected real 1200 BPM recovery, got: {recovered}",
        )

    def test_reconcile_steady_octave_v2_folds_back_to_v1(self) -> None:
        from song_analyzer.tempo_v2 import TimingPoint

        v1 = _make_v1(bpm=174.0, steady_pct=100.0, align_ratio=15.13)

        # Case A: 87 <-> 174 constant octave variants + low_confidence outro ritardando -> fold back to v1
        v2_octave = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 174.0, 174.0, 174.0, 70.0, "constant", 174, 4.0),
                TempoSegment(60.0, 95.0, 87.0, 87.0, 87.0, 70.0, "constant", 51, 5.0),
                TempoSegment(95.0, 305.0, 174.0, 174.0, 174.0, 70.0, "constant", 609, 4.0),
                TempoSegment(305.0, 315.0, 174.0, 118.0, 145.0, 70.0, "ritardando", 24, 165.0, low_confidence=True),
            ],
            bpm_median=174.0,
        )
        v2_octave.timing_points = [
            TimingPoint(70.0, 174.0, 344.827586, "70,344.827586,4,2,0,100,1,0"),
            TimingPoint(60000.0, 87.0, 689.655172, "60000,689.655172,4,2,0,100,1,0"),
            TimingPoint(95000.0, 174.0, 344.827586, "95000,344.827586,4,2,0,100,1,0"),
            TimingPoint(305000.0, 145.0, 413.793103, "305000,413.793103,4,2,0,100,1,0"),
        ]
        v2_octave.notes = ["检测到阶梯变速，生成 6 条 osu! 红线。"]

        folded = _reconcile_steady_octave_v2(v1, v2_octave)
        self.assertTrue(folded)
        self.assertFalse(v2_octave.is_variable)
        self.assertEqual(v2_octave.tempo_mode, "恒速")
        self.assertEqual(len(v2_octave.segments), 1)
        self.assertEqual(v2_octave.segments[0].mean_bpm, 174.0)
        self.assertEqual(len(v2_octave.timing_points), 1)
        self.assertEqual(v2_octave.timing_points[0].osu_line, v1.osu_timing_point)
        self.assertFalse(any("生成 6 条" in n for n in v2_octave.notes))
        self.assertTrue(any("半拍/倍频" in n for n in v2_octave.notes))

        # Case B: Real variable tempo (174 -> 140) must NOT be folded back
        v2_real_sv = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 174.0, 174.0, 174.0, 70.0, "constant", 174, 4.0),
                TempoSegment(60.0, 120.0, 140.0, 140.0, 140.0, 70.0, "constant", 140, 4.0),
            ],
            bpm_median=157.0,
        )
        self.assertFalse(_reconcile_steady_octave_v2(v1, v2_real_sv))
        self.assertTrue(v2_real_sv.is_variable)

        # Case C: High-BPM segment present must NOT be folded back
        v2_high = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 174.0, 174.0, 174.0, 70.0, "constant", 174, 4.0),
                TempoSegment(60.0, 70.0, 1011.0, 1011.0, 1011.0, 0.0, "high_bpm", 168, 3.0),
            ],
            bpm_median=174.0,
        )
        self.assertFalse(_reconcile_steady_octave_v2(v1, v2_high))
        self.assertTrue(v2_high.is_variable)

    def test_audio_io_ogg_opus_fallback_message_and_ffmpeg_only_probe(self) -> None:
        msg = _missing_ffmpeg_message("track.ogg", "ffmpeg", RuntimeError("vorbis decode failed"))
        self.assertIn("Opus-in-OGG", msg)
        self.assertIn("stb_vorbis", msg)

        # When ffprobe is absent but ffmpeg is present, _probe_with_ffprobe should succeed with fallback metadata
        def fake_which(name: str) -> str | None:
            return "/usr/bin/ffmpeg" if name == "ffmpeg" else None

        with patch("song_analyzer.audio_io.shutil.which", side_effect=fake_which):
            info = _probe_with_ffprobe("opus_in_ogg.ogg", miniaudio_err=RuntimeError("not vorbis"))
            self.assertEqual(info.container, "ogg")
            self.assertEqual(info.codec, "opus")


if __name__ == "__main__":
    unittest.main()
