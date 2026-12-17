"""Regression tests for dsh-timing v1.4.12 4:3 dotted-eighth kick guard and dual-drop EDM snare roll."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import BpmAnalysisResult, analyze_bpm_v1
from song_analyzer.cli import _is_buildup_snare_roll, _sync_steady_v2_to_v1
from song_analyzer.hpss import OnsetFeatures
from song_analyzer.rhythm_v4 import ChartExports, ExtratoneSection, RhythmGameResult, SubdivisionStats, _build_chart_exports
from song_analyzer.tempo_v2 import TempoSegment, TimingPoint, VariableTempoResult


def _make_pulse_env(env_sr: float, dur: float, bpm: float, amp: float = 1.0, width_ms: float = 12.0) -> np.ndarray:
    n = int(round(dur * env_sr))
    env = np.zeros(n, dtype=np.float64)
    period = 60.0 / bpm
    w = max(1, int(round(width_ms * 0.001 * env_sr)))
    t = 0.05
    while t < dur - 0.05:
        idx = int(round(t * env_sr))
        e = min(n, idx + w)
        env[idx:e] += amp * np.exp(-np.arange(e - idx) / max(1.0, w * 0.4))
        t += period
    return env


class TestV1412Regressions(unittest.TestCase):
    def test_version_1_5_1(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.5.1")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.5.1")

    def test_steady_v2_sync_to_v1_zero_ms_delta_with_chart_exports(self) -> None:
        v1 = BpmAnalysisResult(
            recommended_bpm=128.0,
            measured_bpm=128.0,
            offset_ms=462.9,
            first_sound_ms=462.9,
            verdict="同速",
            confidence="高",
            p85_ms=4.5,
            alignment_ratio=12.5,
            steady_coverage_pct=98.0,
            osu_timing_point="463,468.750000,4,1,0,100,1,0",
            candidates=[],
            timeline=[],
            notes=[],
            audio_info={"duration": 160.0, "codec": "vorbis", "bitrate_kbps": 192},
            waveform_peaks=[],
        )
        # V2 steady with quantized 468.0 ms offset (5 ms drift from v1.offset_ms=462.9)
        v2 = VariableTempoResult(
            is_variable=False,
            tempo_mode="恒速",
            bpm_min=128.0,
            bpm_max=128.0,
            bpm_median=128.0,
            segments=[TempoSegment(0.0, 160.0, 128.0, 128.0, 128.0, 468.0, "constant", 341, 5.0)],
            timing_points=[TimingPoint(468.0, 128.0, 468.75, "468,468.750000,4,1,0,100,1,0")],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="dp_tempogram",
            notes=[],
        )
        _sync_steady_v2_to_v1(v1, v2)
        exports = _build_chart_exports(v1, v2, meter_num=4)
        self.assertEqual(len(v2.timing_points), 1)
        self.assertAlmostEqual(v2.timing_points[0].time_ms, 462.9, places=1)
        self.assertEqual(v2.timing_points[0].osu_line, exports.osu_timing_points)

    def test_dotted_eighth_4_to_3_kick_guard_picks_128_over_170_67(self) -> None:
        # Simulate Cheerio!-style 128 BPM EDM:
        # - Full-band perc_flux / combined_onset dominated by strong 4:3 dotted-eighth melody (170.67 BPM)
        # - Low-frequency kick_onset strictly locked to 128.0 BPM four-on-the-floor
        env_sr = 500.0
        dur = 40.0
        kick_128 = _make_pulse_env(env_sr, dur, 128.0, amp=1.0)
        dotted_170 = _make_pulse_env(env_sr, dur, 128.0 * 4.0 / 3.0, amp=1.8)
        full_band = dotted_170 + 0.35 * kick_128

        features = OnsetFeatures(
            env_sr=env_sr,
            kick_env=kick_128,
            kick_onset=kick_128,
            perc_flux=full_band,
            combined_onset=full_band,
            first_sound_ms=50.0,
            waveform_peaks=[0.5] * 100,
        )
        info = AudioInfo(
            path="cheerio.ogg",
            filename="cheerio.ogg",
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
        self.assertTrue(
            any("低频底鼓周期检验已排除 4:3 附点切分陷阱" in n for n in res.notes),
            f"Expected 4:3 dotted-eighth guard note, got: {res.notes}",
        )

    def test_dual_drop_6s_plus_6s_x8_snare_roll_intercepted(self) -> None:
        # 2m40s (160s) 128 BPM EDM with two 6s x8 (1024 BPM) pre-drop snare rolls (total 12s = 7.5%)
        v1 = BpmAnalysisResult(
            recommended_bpm=128.0,
            measured_bpm=128.0,
            offset_ms=50.0,
            first_sound_ms=50.0,
            verdict="同速",
            confidence="高",
            p85_ms=5.0,
            alignment_ratio=12.5,
            steady_coverage_pct=98.0,
            osu_timing_point="50,468.750000,4,2,0,100,1,0",
            candidates=[],
            timeline=[],
            notes=[],
            audio_info={"duration": 160.0, "codec": "vorbis", "bitrate_kbps": 192},
            waveform_peaks=[],
        )
        v4 = RhythmGameResult(
            meter="4/4",
            meter_numerator=4,
            meter_confidence=0.95,
            swing_ratio_pct=50.0,
            swing_label="直拍 (Straight)",
            subdivisions=SubdivisionStats(40.0, 30.0, 25.0, 2.0, 1.0, 2.0, "1/4 直拍网格"),
            mean_nps=5.0,
            peak_nps=12.0,
            nps_times_sec=[],
            nps_values=[],
            triplet_sections=[],
            burst_sections=[],
            extratone_sections=[
                ExtratoneSection(42.0, 48.0, 1024.0, 17.07, 10.8),
                ExtratoneSection(112.0, 118.0, 1024.0, 17.07, 11.2),
            ],
            max_extratone_bpm=1024.0,
            stop_sections=[],
            band_kick=[],
            band_mid=[],
            band_high=[],
            chart_exports=ChartExports("50,468.750000,4,2,0,100,1,0", "{}", "{}", ""),
            notes=[],
        )
        is_roll, total_dur, peak = _is_buildup_snare_roll(v1, v4, 160.0, probe_mid_top_bpm=512.0)
        self.assertTrue(is_roll)
        self.assertAlmostEqual(total_dur, 12.0, places=1)
        self.assertAlmostEqual(peak, 1024.0, places=1)

        # If probe_mid_top_bpm >= 700.0 -> must NOT intercept
        self.assertFalse(_is_buildup_snare_roll(v1, v4, 160.0, probe_mid_top_bpm=720.0)[0])

        # If a single section exceeds 8.0s -> must NOT intercept
        v4_long_single = RhythmGameResult(
            **{**v4.__dict__, "extratone_sections": [ExtratoneSection(42.0, 52.0, 1024.0, 17.07, 12.0)]}
        )
        self.assertFalse(_is_buildup_snare_roll(v1, v4_long_single, 160.0, probe_mid_top_bpm=512.0)[0])


if __name__ == "__main__":
    unittest.main()
