"""Regression tests for dsh-timing v1.4.8 soundfile auto-check and x12/x16 snare roll interception."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import BpmAnalysisResult
from song_analyzer.cli import _is_buildup_snare_roll, run_analysis_ex
from song_analyzer.rhythm_v4 import ChartExports, ExtratoneSection, RhythmGameResult, SubdivisionStats
from song_analyzer.tempo_v2 import TempoSegment, VariableTempoResult


def _make_v1(bpm: float = 175.0, steady_pct: float = 98.0, align_ratio: float = 14.5, duration: float = 140.0) -> BpmAnalysisResult:
    return BpmAnalysisResult(
        recommended_bpm=bpm,
        measured_bpm=bpm,
        offset_ms=42.0,
        first_sound_ms=42.0,
        verdict="同速",
        confidence="高",
        p85_ms=7.3,
        alignment_ratio=align_ratio,
        steady_coverage_pct=steady_pct,
        osu_timing_point=f"42,{60000.0 / bpm:.6f},4,2,0,100,1,0",
        candidates=[],
        timeline=[],
        notes=[],
        audio_info={"duration": duration, "codec": "vorbis", "bitrate_kbps": 192},
        waveform_peaks=[],
    )


def _make_v2(is_variable: bool, bpm: float = 175.0, duration: float = 140.0) -> VariableTempoResult:
    return VariableTempoResult(
        is_variable=is_variable,
        tempo_mode="阶梯变速" if is_variable else "恒速",
        bpm_min=bpm,
        bpm_max=bpm,
        bpm_median=bpm,
        segments=[TempoSegment(0.0, duration, bpm, bpm, bpm, 42.0, "constant", 408, 7.3)],
        timing_points=[],
        beat_times_sec=[],
        beat_bpms=[],
        viterbi_times_sec=[],
        viterbi_bpms=[],
        ramp_model=None,
        backend="dp_tempogram",
        notes=[],
    )


def _make_v4(extratone_sections: list[ExtratoneSection]) -> RhythmGameResult:
    return RhythmGameResult(
        meter="4/4",
        meter_numerator=4,
        meter_confidence=0.95,
        swing_ratio_pct=50.0,
        swing_label="直拍 (Straight)",
        subdivisions=SubdivisionStats(40.0, 30.0, 25.0, 2.0, 1.0, 2.0, "1/4 直拍网格"),
        mean_nps=6.0,
        peak_nps=14.0,
        nps_times_sec=[],
        nps_values=[],
        triplet_sections=[],
        burst_sections=[],
        extratone_sections=extratone_sections,
        max_extratone_bpm=max((s.peak_bpm for s in extratone_sections), default=0.0),
        stop_sections=[],
        band_kick=[],
        band_mid=[],
        band_high=[],
        chart_exports=ChartExports("42,342.857143,4,2,0,100,1,0", "{}", "{}", ""),
        notes=[],
    )


class TestV148Regressions(unittest.TestCase):
    def test_version_1_4_8_and_index_js_soundfile_check(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.8")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.8")
        with open(os.path.join(root, "index.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("import numpy, scipy, miniaudio, soundfile", js)

    def test_175_bpm_steady_with_2100_bpm_x12_roll_does_not_escalate(self) -> None:
        # Until Debut! case: 175 BPM steady V1 + steady base V2 + short ~2100 BPM (175 * 12) roll
        v1 = _make_v1(bpm=175.0, steady_pct=98.0, align_ratio=14.5, duration=140.0)
        v2_steady = _make_v2(is_variable=False, bpm=175.8, duration=140.0)
        v4_x12 = _make_v4([ExtratoneSection(62.0, 68.5, 2100.0, 35.0, 11.2)])

        is_roll, dur, peak = _is_buildup_snare_roll(v1, v4_x12, 140.0, v2=v2_steady)
        self.assertTrue(is_roll)
        self.assertAlmostEqual(dur, 6.5, places=1)
        self.assertAlmostEqual(peak, 2100.0, places=1)

        # Also check x16 (175 * 16 = 2800 BPM) with 11s roll when base V2 is steady (< 12s budget)
        v4_x16 = _make_v4([ExtratoneSection(50.0, 61.0, 2800.0, 46.67, 10.5)])
        self.assertTrue(_is_buildup_snare_roll(v1, v4_x16, 140.0, v2=v2_steady)[0])

        # End-to-end run_analysis_ex check: must NOT escalate to high_bpm
        dummy_audio = np.zeros(44100, dtype=np.float32)
        dummy_info = AudioInfo(
            path="until_debut.ogg",
            filename="until_debut.ogg",
            sample_rate=44100,
            channels=2,
            duration=140.0,
            codec="vorbis",
            container="ogg",
            bitrate_kbps=192.0,
            is_lossy=True,
            encoder_delay_warning=None,
        )
        with (
            patch("song_analyzer.cli.load_audio", return_value=(dummy_audio, 44100, dummy_info)),
            patch("song_analyzer.cli.extract_onset_features", return_value=object()),
            patch("song_analyzer.cli.analyze_bpm_v1", return_value=v1),
            patch("song_analyzer.cli.analyze_variable_tempo_v2", return_value=v2_steady),
            patch("song_analyzer.cli.probe_midband_modulation", return_value={"mid_top_bpm": 700.0, "mid_top_snr": 7.5, "elapsed_ms": 40.0}),
            patch("song_analyzer.cli.analyze_rhythm_game_v4", return_value=v4_x12),
            patch("song_analyzer.cli.analyze_style_v3", return_value=None),
            patch("song_analyzer.cli.analyze_audio_quality", return_value=None),
            patch("song_analyzer.cli.analyze_high_bpm") as mock_high_bpm,
        ):
            res = run_analysis_ex("until_debut.ogg", enable_v2=True, enable_v3=False, enable_v4=True, auto_high_bpm=True)
            self.assertFalse(res["auto_routed_to_high_bpm"])
            self.assertEqual(res["primary_source"], "v1")
            self.assertIsNone(res["high_bpm"])
            mock_high_bpm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
