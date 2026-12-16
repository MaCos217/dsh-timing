"""Regression tests for dsh-timing v1.4.7 OGG decoding, same-pulse mainline merge, and folded ritardando fix."""

from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

import song_analyzer
from song_analyzer import audio_io
from song_analyzer.bpm_v1 import BpmAnalysisResult
from song_analyzer.cli import format_markdown_summary
from song_analyzer.high_bpm import (
    HighBpmResult,
    HighBpmSegment,
    _fix_folded_ritardando_before_high_bpm,
    fuse_high_bpm_into_v2,
    merge_same_pulse_segments,
)
from song_analyzer.tempo_v2 import TempoSegment, TimingPoint, VariableTempoResult


def _make_v1_low_conf(bpm: float = 126.37) -> BpmAnalysisResult:
    return BpmAnalysisResult(
        recommended_bpm=bpm,
        measured_bpm=bpm,
        offset_ms=50.0,
        first_sound_ms=50.0,
        verdict="疑似变速",
        confidence="低",
        p85_ms=48.0,
        alignment_ratio=3.2,
        steady_coverage_pct=35.0,
        osu_timing_point=f"50,{60000.0 / bpm:.6f},4,2,0,100,1,0",
        candidates=[],
        timeline=[],
        notes=[],
        audio_info={"duration": 140.0, "codec": "mp3", "bitrate_kbps": 320},
        waveform_peaks=[],
    )


class TestV147Regressions(unittest.TestCase):
    def test_version_1_4_7(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.7")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.7")

    def test_miniaudio_probe_unicode_bytes_fallback_and_soundfile_opus_ogg_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ogg_path = os.path.join(td, "测试音游曲.ogg")
            with open(ogg_path, "wb") as f:
                f.write(b"OggS" + b"\x00" * 64)

            # 1. miniaudio.get_file_info fails on CJK path -> falls back to open(rb) + miniaudio.decode
            fake_decoded = types.SimpleNamespace(sample_rate=44100, nchannels=2, num_frames=44100 * 3, samples=[0.1, -0.1])
            fake_ma = types.SimpleNamespace(
                SampleFormat=types.SimpleNamespace(FLOAT32=1),
                FileFormat=types.SimpleNamespace(MP3=1, WAV=2, FLAC=3, VORBIS=4),
                get_file_info=lambda p: (_ for _ in ()).throw(RuntimeError("fopen failed on unicode path")),
                decode=lambda raw, **kw: fake_decoded,
            )
            with patch.object(audio_io, "miniaudio", fake_ma):
                info = audio_io._probe_with_miniaudio(ogg_path)
                self.assertEqual(info.sample_rate, 44100)
                self.assertEqual(info.channels, 2)
                self.assertAlmostEqual(info.duration, 3.0, places=2)
                self.assertEqual(info.container, "ogg")

            # 2. miniaudio fails completely on Opus-in-OGG -> soundfile Level-2 fallback probes & decodes cleanly
            fake_sf_info = types.SimpleNamespace(
                samplerate=48000, channels=2, duration=2.0, subtype="OPUS", format="OGG"
            )
            stereo_48k = np.column_stack([np.sin(np.linspace(0, 20, 4800)), np.sin(np.linspace(0, 20, 4800))])
            fake_sf = types.SimpleNamespace(
                info=lambda fp: fake_sf_info,
                read=lambda fp, **kw: (stereo_48k, 48000),
            )
            failing_ma = types.SimpleNamespace(
                SampleFormat=types.SimpleNamespace(FLOAT32=1),
                FileFormat=types.SimpleNamespace(MP3=1, WAV=2, FLAC=3, VORBIS=4),
                get_file_info=lambda p: (_ for _ in ()).throw(RuntimeError("not vorbis")),
                decode_file=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("not vorbis")),
                decode=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("not vorbis")),
            )
            with patch.object(audio_io, "miniaudio", failing_ma), patch.object(audio_io, "sf", fake_sf):
                audio, sr, info = audio_io.load_audio(ogg_path, target_sr=44100)
                self.assertEqual(sr, 44100)
                self.assertEqual(info.codec, "opus")
                self.assertEqual(info.container, "ogg")
                self.assertGreater(audio.size, 0)

    def test_same_pulse_mainline_merge_and_headline_override(self) -> None:
        # Simulate 2022-style adjacent power-of-2 pulse layers (252.75 / 1011 / 2022 / 1011 / 2022)
        raw_segs = [
            TempoSegment(0.0, 15.0, 252.75, 252.75, 252.75, 100.0, "constant", 63, 4.0),
            TempoSegment(15.0, 35.0, 1011.0, 1011.0, 1011.0, 15000.0, "high_bpm", 337, 2.5),
            TempoSegment(35.0, 70.0, 2022.0, 2022.0, 2022.0, 35000.0, "high_bpm", 1179, 1.8),
            TempoSegment(70.0, 90.0, 1011.0, 1011.0, 1011.0, 70000.0, "high_bpm", 337, 2.2),
            TempoSegment(90.0, 120.0, 2022.0, 2022.0, 2022.0, 90000.0, "high_bpm", 1011, 1.5),
        ]
        merged, merge_notes = merge_same_pulse_segments(raw_segs)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0].mean_bpm, 2022.0, places=1)
        self.assertEqual(merged[0].start_sec, 0.0)
        self.assertEqual(merged[0].end_sec, 120.0)
        self.assertTrue(any("÷8 = 252.8" in n for n in merge_notes))

        # Test fuse_high_bpm_into_v2 preserves raw_segments and uses merged mainline by default
        base_v2 = VariableTempoResult(
            is_variable=True,
            tempo_mode="阶梯变速",
            bpm_min=126.37,
            bpm_max=252.75,
            bpm_median=252.75,
            segments=[TempoSegment(0.0, 120.0, 252.75, 252.75, 252.75, 100.0, "constant", 505, 4.0)],
            timing_points=[TimingPoint(100.0, 252.75, 237.388724, "100,237.388724,4,1,0,100,1,0")],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="dp_tempogram",
            notes=[],
        )
        high_res = HighBpmResult(
            min_bpm=200.0,
            max_bpm=3000.0,
            env_sr=1378.125,
            segments=[
                HighBpmSegment(15.0, 35.0, 1011.0, 18.0, 15000.0, 2.5, 337, 0.95, "mid"),
                HighBpmSegment(35.0, 70.0, 2022.0, 22.0, 35000.0, 1.8, 1179, 0.96, "mid"),
                HighBpmSegment(70.0, 90.0, 1011.0, 17.0, 70000.0, 2.2, 337, 0.94, "mid"),
                HighBpmSegment(90.0, 120.0, 2022.0, 24.0, 90000.0, 1.5, 1011, 0.97, "mid"),
            ],
            timing_points=[],
            window_times_sec=[],
            window_bpms=[],
            window_snrs=[],
            peak_bpm=2022.0,
            dominant_bpm=2022.0,
            notes=[],
            high_band_active=True,
        )
        fused = fuse_high_bpm_into_v2(base_v2, high_res, duration=120.0)
        self.assertEqual(len(fused.segments), 1)
        self.assertEqual(len(fused.raw_segments), 5)
        self.assertEqual(len(fused.timing_points), 1)
        self.assertEqual(len(fused.raw_timing_points), 5)
        self.assertAlmostEqual(fused.segments[0].mean_bpm, 2022.0, places=1)

        # Summary headline must show ~2022 BPM (÷8 = 252.8 BPM), NOT low-conf V1 126.37 BPM
        v1_low = _make_v1_low_conf(126.37)
        md = format_markdown_summary(v1_low, v2=fused, auto_routed_to_high_bpm=True, probe_mid_top_bpm=2022.0)
        self.assertIn("~2022 BPM", md)
        self.assertIn("÷8 = **252.8 BPM**", md)
        first_non_quote = next(ln for ln in md.splitlines() if ln.strip() and not ln.startswith(">"))
        self.assertNotIn("126.37", first_non_quote)

    def test_folded_ritardando_before_high_bpm_fixed_to_accelerando(self) -> None:
        segs = [
            TempoSegment(0.0, 30.0, 180.0, 180.0, 180.0, 0.0, "constant", 90, 4.0),
            # 240 BPM ceiling fold: 200 -> 125 (125 * 2 = 250 > 200), right before 1371 BPM high_bpm
            TempoSegment(30.0, 40.0, 200.0, 125.0, 162.5, 30000.0, "ritardando", 27, 25.0),
            TempoSegment(40.5, 65.0, 1371.0, 1371.0, 1371.0, 40500.0, "high_bpm", 560, 2.0),
            # Genuine ritardando NOT followed by >= 600 BPM must stay ritardando
            TempoSegment(65.0, 80.0, 180.0, 120.0, 150.0, 65000.0, "ritardando", 38, 12.0),
        ]
        notes = _fix_folded_ritardando_before_high_bpm(segs)
        self.assertEqual(segs[1].segment_type, "accelerando")
        self.assertAlmostEqual(segs[1].start_bpm, 200.0, places=1)
        self.assertAlmostEqual(segs[1].end_bpm, 1371.0, places=1)
        self.assertEqual(segs[3].segment_type, "ritardando")
        self.assertTrue(any("折叠加速修正" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
