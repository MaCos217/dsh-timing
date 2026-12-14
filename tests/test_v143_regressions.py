"""Regression tests for dsh-timing v1.4.3 false-positive fixes."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import BpmAnalysisResult
from song_analyzer.cli import _is_buildup_snare_roll, format_markdown_summary, run_analysis_ex
from song_analyzer.high_bpm import analyze_high_bpm
from song_analyzer.rhythm_v4 import ChartExports, ExtratoneSection, RhythmGameResult, SubdivisionStats
from song_analyzer.style_v3 import AcousticProfile, _classify_genre_heuristic, _is_true_speedcore_or_sv
from song_analyzer.tempo_v2 import TempoSegment, VariableTempoResult


def _make_v1(
    bpm: float = 174.0,
    steady_pct: float = 100.0,
    align_ratio: float = 15.13,
    confidence: str = "高",
    duration: float = 240.0,
) -> BpmAnalysisResult:
    return BpmAnalysisResult(
        recommended_bpm=bpm,
        measured_bpm=bpm,
        offset_ms=70.4,
        first_sound_ms=70.4,
        verdict="同速",
        confidence=confidence,
        p85_ms=4.2,
        alignment_ratio=align_ratio,
        steady_coverage_pct=steady_pct,
        osu_timing_point=f"70,{60000.0 / bpm:.6f},4,2,0,100,1,0",
        candidates=[],
        timeline=[],
        notes=[],
        audio_info={"duration": duration, "codec": "mp3", "bitrate_kbps": 320},
        waveform_peaks=[],
    )


def _make_v4(extratone_sections: list[ExtratoneSection]) -> RhythmGameResult:
    max_ext = max((s.peak_bpm for s in extratone_sections), default=0.0)
    return RhythmGameResult(
        meter="4/4",
        meter_numerator=4,
        meter_confidence=0.95,
        swing_ratio_pct=50.0,
        swing_label="直拍 (Straight)",
        subdivisions=SubdivisionStats(40.0, 30.0, 25.0, 2.0, 1.0, 2.0, "1/4 直拍网格"),
        mean_nps=5.5,
        peak_nps=12.0,
        nps_times_sec=[],
        nps_values=[],
        triplet_sections=[],
        burst_sections=[],
        extratone_sections=extratone_sections,
        max_extratone_bpm=max_ext,
        stop_sections=[],
        band_kick=[],
        band_mid=[],
        band_high=[],
        chart_exports=ChartExports("70,344.827586,4,2,0,100,1,0", "{}", "{}", ""),
        notes=[],
    )


def _make_v2(
    is_variable: bool,
    segments: list[TempoSegment],
    bpm_median: float = 174.0,
) -> VariableTempoResult:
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


def _synth_kick_train(sr: int, dur: float, bpm: float, brickwall: bool = True, supersaw: float = 0.4, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(sr * dur)) / float(sr)
    y = np.zeros_like(t)
    period = 60.0 / bpm
    n_kicks = int(dur / period)
    klen = min(int(0.05 * sr), int(period * sr))
    kt = np.arange(klen) / float(sr)
    freq = 60.0 + 400.0 * np.exp(-kt / 0.004)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    kick = np.sin(phase) * np.exp(-kt / min(0.015, period * 0.35))
    kick += 0.4 * np.exp(-kt / 0.0015) * np.sin(2.0 * np.pi * 2500.0 * kt)
    for i in range(n_kicks):
        s = int(round(i * period * sr))
        e = min(len(y), s + klen)
        y[s:e] += kick[: e - s]
    if supersaw > 0.0:
        for f in (220.0, 221.3, 330.0, 440.0, 442.1, 660.0):
            y += supersaw * 0.12 * (2.0 * ((f * t) % 1.0) - 1.0)
    if brickwall:
        y = np.tanh(y * 4.0)
    return amp * y / (np.max(np.abs(y)) + 1e-9)


def _synth_drumless_pad(sr: int, dur: float, f0: float, beat_hz: float, depth: float = 0.25, amp: float = 0.42) -> np.ndarray:
    t = np.arange(int(sr * dur)) / float(sr)
    carrier = np.sin(2.0 * np.pi * f0 * t) + 0.5 * np.sin(2.0 * np.pi * (f0 * 1.5) * t)
    mod = 1.0 + depth * np.sin(2.0 * np.pi * beat_hz * t)
    y = carrier * mod
    return amp * y / (np.max(np.abs(y)) + 1e-9)


class TestV143Regressions(unittest.TestCase):
    def test_version_sync_1_4_3(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.3")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.3")

    def test_buildup_snare_roll_interception_rules(self) -> None:
        # 174 BPM steady track + 6s x8 roll (1394.7 BPM, within +-4% of 1392) -> intercepted
        v1 = _make_v1(bpm=174.0, steady_pct=100.0, align_ratio=15.13, duration=240.0)
        v4_roll = _make_v4([ExtratoneSection(108.0, 114.0, 1394.7, 23.25, 11.5)])
        is_roll, dur, peak = _is_buildup_snare_roll(v1, v4_roll, 240.0)
        self.assertTrue(is_roll)
        self.assertAlmostEqual(dur, 6.0, places=2)
        self.assertAlmostEqual(peak, 1394.7, places=1)

        # Real 2022-like track: non-harmonic peak (1011 BPM vs 160*4=640 / 160*8=1280) -> NOT intercepted
        v1_2022 = _make_v1(bpm=160.0, steady_pct=92.0, align_ratio=10.0, duration=150.0)
        v4_2022 = _make_v4([ExtratoneSection(60.0, 68.0, 1011.0, 16.85, 14.0)])
        self.assertFalse(_is_buildup_snare_roll(v1_2022, v4_2022, 150.0)[0])

        # Unsteady V1 -> NOT intercepted even if peak happens to match x8
        v1_unsteady = _make_v1(bpm=174.0, steady_pct=65.0, align_ratio=6.0, duration=240.0)
        self.assertFalse(_is_buildup_snare_roll(v1_unsteady, v4_roll, 240.0)[0])

        # Long extratone (>= 10s AND >= 5% of track) -> NOT intercepted
        v4_long = _make_v4([ExtratoneSection(40.0, 60.0, 1392.0, 23.2, 15.0)])
        self.assertFalse(_is_buildup_snare_roll(v1, v4_long, 240.0)[0])

    def test_cli_auto_routing_blocks_sad_machine_roll_and_keeps_2022_upgrade(self) -> None:
        dummy_audio = np.zeros(44100, dtype=np.float32)
        dummy_info = AudioInfo(
            path="dummy.mp3",
            filename="dummy.mp3",
            sample_rate=44100,
            channels=2,
            duration=240.0,
            codec="mp3",
            container="mp3",
            bitrate_kbps=320.0,
            is_lossy=True,
            encoder_delay_warning=None,
        )

        # Case A: 174 BPM steady + 6s x8 roll, probe < 900 -> should NOT auto-route
        v1_sad = _make_v1(bpm=174.0, steady_pct=100.0, align_ratio=15.13, duration=240.0)
        v2_steady = _make_v2(False, [TempoSegment(0.0, 240.0, 174.0, 174.0, 174.0, 70.4, "constant", 696, 4.2)], 174.0)
        v4_sad = _make_v4([ExtratoneSection(108.0, 114.0, 1394.7, 23.25, 11.5)])

        with (
            patch("song_analyzer.cli.load_audio", return_value=(dummy_audio, 44100, dummy_info)),
            patch("song_analyzer.cli.extract_onset_features", return_value=object()),
            patch("song_analyzer.cli.analyze_bpm_v1", return_value=v1_sad),
            patch("song_analyzer.cli.analyze_variable_tempo_v2", return_value=v2_steady),
            patch("song_analyzer.cli.probe_midband_modulation", return_value={"mid_top_bpm": 696.0, "mid_top_snr": 9.0, "elapsed_ms": 50.0}),
            patch("song_analyzer.cli.analyze_rhythm_game_v4", return_value=v4_sad),
            patch("song_analyzer.cli.analyze_style_v3", return_value=None),
            patch("song_analyzer.cli.analyze_audio_quality", return_value=None),
            patch("song_analyzer.cli.analyze_high_bpm") as mock_high_bpm,
        ):
            res = run_analysis_ex("dummy.mp3", enable_v2=True, enable_v3=False, enable_v4=True, auto_high_bpm=True)
            self.assertFalse(res["auto_routed_to_high_bpm"])
            self.assertIsNone(res["high_bpm"])
            self.assertEqual(res["primary_source"], "v1")
            mock_high_bpm.assert_not_called()
            self.assertTrue(any("32 分音符滚奏" in n for n in res["v4"].notes))
            summary = format_markdown_summary(
                res["v1"], v2=res["v2"], v4=res["v4"], auto_routed_to_high_bpm=res["auto_routed_to_high_bpm"]
            )
            self.assertIn("32 分音符滚奏", summary)
            self.assertNotIn("建议改用 `analyze_high_bpm`", summary)

        # Case B: 2022-like real high-BPM track (probe < 900, V4 detects 1011 BPM non-harmonic extratone) -> SHOULD auto-route
        v1_2022 = _make_v1(bpm=160.0, steady_pct=78.0, align_ratio=6.5, duration=150.0)
        v4_2022 = _make_v4([ExtratoneSection(60.0, 72.0, 1011.0, 16.85, 14.2)])
        v2_fused = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 160.0, 160.0, 160.0, 0.0, "constant", 160, 5.0),
                TempoSegment(60.0, 72.0, 1011.0, 1011.0, 1011.0, 0.0, "high_bpm", 202, 2.0),
            ],
            160.0,
        )
        with (
            patch("song_analyzer.cli.load_audio", return_value=(dummy_audio, 44100, dummy_info)),
            patch("song_analyzer.cli.extract_onset_features", return_value=object()),
            patch("song_analyzer.cli.analyze_bpm_v1", return_value=v1_2022),
            patch("song_analyzer.cli.analyze_variable_tempo_v2", return_value=v2_steady),
            patch("song_analyzer.cli.probe_midband_modulation", return_value={"mid_top_bpm": 680.0, "mid_top_snr": 7.0, "elapsed_ms": 50.0}),
            patch("song_analyzer.cli.analyze_rhythm_game_v4", return_value=v4_2022),
            patch("song_analyzer.cli.compute_dual_band_envelopes", return_value={}),
            patch("song_analyzer.cli.analyze_high_bpm", return_value=object()) as mock_high_bpm,
            patch("song_analyzer.cli.fuse_high_bpm_into_v2", return_value=v2_fused),
            patch("song_analyzer.cli.analyze_style_v3", return_value=None),
            patch("song_analyzer.cli.analyze_audio_quality", return_value=None),
        ):
            res = run_analysis_ex("dummy.mp3", enable_v2=True, enable_v3=False, enable_v4=True, auto_high_bpm=True)
            self.assertTrue(res["auto_routed_to_high_bpm"])
            self.assertEqual(res["primary_source"], "v2")
            mock_high_bpm.assert_called_once()

    def test_high_bpm_filters_drumless_pad_beating_but_keeps_real_extratone(self) -> None:
        sr = 44100
        # 0-4s: loud 174 BPM drop;
        # 4-10s: drumless vocal/piano pad with 25.5 Hz (1530 BPM) beating;
        # 10-16s: drumless pad with 51.2 Hz (3072 BPM) beating;
        # 16-20s: real 1500 BPM extratone kicks
        y_drop = _synth_kick_train(sr, 4.0, 174.0, brickwall=True, supersaw=0.5, amp=1.0)
        y_pad1 = _synth_drumless_pad(sr, 6.0, f0=880.0, beat_hz=25.5, depth=0.25, amp=0.45)
        y_pad2 = _synth_drumless_pad(sr, 6.0, f0=1100.0, beat_hz=51.2, depth=0.25, amp=0.45)
        y_ext = _synth_kick_train(sr, 4.0, 1500.0, brickwall=True, supersaw=0.4, amp=1.0)
        y_all = np.concatenate([y_drop, y_pad1, y_pad2, y_ext]).astype(np.float32)

        info = AudioInfo(
            path="synth.wav",
            filename="synth.wav",
            sample_rate=sr,
            channels=1,
            duration=20.0,
            codec="wav",
            container="wav",
            bitrate_kbps=None,
            is_lossy=False,
            encoder_delay_warning=None,
        )
        res = analyze_high_bpm(audio=y_all, sr=sr, audio_info=info, min_bpm=200.0, max_bpm=3200.0)

        # Ensure NO false high-BPM segment inside the drumless pad interludes [6.0s, 14.5s]
        pad_hits = [s for s in res.segments if s.start_sec < 14.5 and s.end_sec > 6.0 and s.bpm >= 900.0]
        self.assertEqual(pad_hits, [], f"Unexpected false high-BPM hits in drumless pad: {pad_hits}")

        # Ensure the real 1500 BPM extratone section [16s, 20s] IS detected
        ext_hits = [s for s in res.segments if s.end_sec > 16.5 and abs(s.bpm - 1500.0) / 1500.0 <= 0.05]
        self.assertTrue(len(ext_hits) >= 1, f"Expected real 1500 BPM extratone hit, got segments: {res.segments}")

    def test_style_v3_speedcore_sv_weight_logic(self) -> None:
        v1 = _make_v1(bpm=174.0)
        uk_hc_profile = AcousticProfile(
            four_on_floor_score=0.92,
            sub_bass_ratio=0.25,
            mid_vocal_ratio=0.35,
            brightness_hz=2300.0,
            spectral_flatness=0.04,
            crest_factor_db=7.5,
            tags=[],
        )

        # 1. Fake variable tempo caused only by low_confidence high-BPM segments -> must NOT trigger Speedcore-SV 2.9
        v2_low_conf = _make_v2(
            True,
            [
                TempoSegment(0.0, 49.0, 174.0, 174.0, 174.0, 70.0, "constant", 142, 4.0, low_confidence=False),
                TempoSegment(49.0, 62.5, 1529.0, 1529.0, 1529.0, 0.0, "high_bpm", 344, 150.0, low_confidence=True),
                TempoSegment(62.5, 240.0, 174.0, 174.0, 174.0, 70.0, "constant", 514, 4.0, low_confidence=False),
            ],
            bpm_median=174.0,
        )
        self.assertFalse(_is_true_speedcore_or_sv(v2_low_conf))
        preds_low = _classify_genre_heuristic(v1, v2_low_conf, uk_hc_profile)
        self.assertEqual(preds_low[0].label, "UK Hardcore / Happy Hardcore")

        # 2. Half-time / double-time switch (87 <-> 174 BPM) -> must NOT trigger Speedcore-SV 2.9
        v2_halftime = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 174.0, 174.0, 174.0, 70.0, "constant", 174, 4.0),
                TempoSegment(60.0, 90.0, 87.0, 87.0, 87.0, 70.0, "constant", 43, 5.0, same_pulse_as_prev=True, pulse_ratio_label="同脉冲 ÷2"),
                TempoSegment(90.0, 180.0, 174.0, 174.0, 174.0, 70.0, "constant", 261, 4.0, same_pulse_as_prev=True, pulse_ratio_label="同脉冲 ×2"),
            ],
            bpm_median=174.0,
        )
        self.assertFalse(_is_true_speedcore_or_sv(v2_halftime))
        preds_half = _classify_genre_heuristic(v1, v2_halftime, uk_hc_profile)
        self.assertEqual(preds_half[0].label, "UK Hardcore / Happy Hardcore")

        # 3. Real high-confidence >= 260 BPM speedcore/extratone segment -> triggers Speedcore-SV 2.9
        v2_real_high = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 174.0, 174.0, 174.0, 70.0, "constant", 174, 4.0, low_confidence=False),
                TempoSegment(60.0, 90.0, 1011.0, 1011.0, 1011.0, 0.0, "high_bpm", 505, 3.0, low_confidence=False),
            ],
            bpm_median=174.0,
        )
        self.assertTrue(_is_true_speedcore_or_sv(v2_real_high))
        preds_high = _classify_genre_heuristic(v1, v2_real_high, uk_hc_profile)
        self.assertEqual(preds_high[0].label, "Rhythm Game Electronic / Speedcore-SV")

        # 4. Real multi-segment substantial SV (140 -> 195 BPM, not octave/half) -> triggers Speedcore-SV 2.9
        v2_real_sv = _make_v2(
            True,
            [
                TempoSegment(0.0, 60.0, 140.0, 140.0, 140.0, 0.0, "constant", 140, 4.0),
                TempoSegment(60.0, 120.0, 195.0, 195.0, 195.0, 0.0, "constant", 195, 4.0),
            ],
            bpm_median=174.0,
        )
        self.assertTrue(_is_true_speedcore_or_sv(v2_real_sv))


if __name__ == "__main__":
    unittest.main()
