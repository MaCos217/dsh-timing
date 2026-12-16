"""Regression tests for dsh-timing v1.4.9 PyAV fallback, low-confidence export filtering, and headline_bpm."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

import song_analyzer
from song_analyzer import audio_io
from song_analyzer.bpm_v1 import BpmAnalysisResult
from song_analyzer.cli import _build_json_payload
from song_analyzer.high_bpm import (
    HighBpmResult,
    HighBpmSegment,
    _fix_folded_ritardando_before_high_bpm,
    fuse_high_bpm_into_v2,
)
from song_analyzer.rhythm_v4 import _build_chart_exports
from song_analyzer.tempo_v2 import TempoSegment, TimingPoint, VariableTempoResult


def _make_v1(bpm: float = 174.0, conf: str = "高") -> BpmAnalysisResult:
    return BpmAnalysisResult(
        recommended_bpm=bpm,
        measured_bpm=bpm,
        offset_ms=50.0,
        first_sound_ms=50.0,
        verdict="同速" if conf == "高" else "疑似变速",
        confidence=conf,
        p85_ms=4.5,
        alignment_ratio=14.0 if conf == "高" else 3.0,
        steady_coverage_pct=100.0 if conf == "高" else 35.0,
        osu_timing_point=f"50,{60000.0 / bpm:.6f},4,2,0,100,1,0",
        candidates=[],
        timeline=[],
        notes=[],
        audio_info={"duration": 140.0, "codec": "mp3", "bitrate_kbps": 320},
        waveform_peaks=[],
    )


class TestV149Regressions(unittest.TestCase):
    def test_version_1_4_11_and_core_deps_only_plus_wasm_ogg(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.4.11")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.4.11")
        self.assertIn("@wasm-audio-decoders/ogg-vorbis", pkg.get("dependencies", {}))
        with open(os.path.join(root, "index.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("const DEPS_CHECK_CODE = 'import numpy, scipy, miniaudio'", js)
        self.assertIn("@wasm-audio-decoders/ogg-vorbis", js)
        with open(os.path.join(root, "requirements.txt"), "r", encoding="utf-8") as f:
            req = f.read()
        self.assertNotIn("av>=", req)

    def test_pyav_lazy_fallback_probe_and_decode_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ogg_path = os.path.join(td, "chained_nonstandard.ogg")
            with open(ogg_path, "wb") as f:
                f.write(b"OggS" + b"\x00" * 128)

            class FakeFrame:
                def __init__(self, arr: np.ndarray) -> None:
                    self._arr = arr

                def to_ndarray(self) -> np.ndarray:
                    return self._arr

            class FakeResampler:
                def __init__(self, format: str, layout: str, rate: int) -> None:
                    assert format == "flt" and layout == "mono" and rate == 44100

                def resample(self, frame: object) -> list[FakeFrame]:
                    if frame is None:
                        return []
                    return [FakeFrame(np.linspace(-0.5, 0.5, 2205, dtype=np.float32).reshape(1, -1))]

            class FakeContainer:
                def __init__(self) -> None:
                    self.duration = 2_000_000  # 2.0s at AV_TIME_BASE=1_000_000
                    self.bit_rate = 192000
                    self.format = types.SimpleNamespace(name="ogg")
                    stream = types.SimpleNamespace(
                        rate=48000,
                        channels=2,
                        duration=None,
                        time_base=None,
                        bit_rate=192000,
                        codec_context=types.SimpleNamespace(name="opus", sample_rate=48000, channels=2),
                    )
                    self.streams = types.SimpleNamespace(audio=[stream])

                def __enter__(self) -> FakeContainer:
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

                def decode(self, stream: object) -> list[object]:
                    return [object(), object()]

            fake_av = types.SimpleNamespace(
                time_base=1_000_000,
                open=lambda p: FakeContainer(),
                AudioResampler=FakeResampler,
            )
            failing_ma = types.SimpleNamespace(
                SampleFormat=types.SimpleNamespace(FLOAT32=1),
                FileFormat=types.SimpleNamespace(MP3=1, WAV=2, FLAC=3, VORBIS=4),
                get_file_info=lambda p: (_ for _ in ()).throw(RuntimeError("unimplemented format")),
                decode_file=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unimplemented format")),
                decode=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("unimplemented format")),
            )
            with (
                patch.object(audio_io, "miniaudio", failing_ma),
                patch.dict(sys.modules, {"av": fake_av}),
            ):
                audio, sr, info = audio_io.load_audio(ogg_path, target_sr=44100)
                self.assertEqual(sr, 44100)
                self.assertEqual(info.codec, "opus")
                self.assertEqual(info.container, "ogg")
                self.assertEqual(audio.size, 4410)

    def test_low_confidence_segments_filtered_from_default_exports_and_timing_points(self) -> None:
        # V2 has 2 reliable segments + 1 low_confidence (p85=668ms) segment
        base_v2 = VariableTempoResult(
            is_variable=True,
            tempo_mode="阶梯变速",
            bpm_min=160.0,
            bpm_max=200.0,
            bpm_median=180.0,
            segments=[
                TempoSegment(0.0, 29.5, 160.0, 160.0, 160.0, 100.0, "constant", 79, 4.0, low_confidence=False),
                TempoSegment(29.5, 39.0, 190.0, 190.0, 190.0, 29500.0, "constant", 30, 668.0, low_confidence=True),
                TempoSegment(39.0, 90.0, 160.0, 160.0, 160.0, 39000.0, "constant", 136, 4.0, low_confidence=False),
            ],
            timing_points=[
                TimingPoint(100.0, 160.0, 375.0, "100,375.000000,4,1,0,100,1,0"),
                TimingPoint(29500.0, 190.0, 315.789474, "29500,315.789474,4,1,0,100,1,0"),
                TimingPoint(39000.0, 160.0, 375.0, "39000,375.000000,4,1,0,100,1,0"),
            ],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="dp_tempogram",
            notes=[],
        )
        # 1. _build_chart_exports trusts v2.timing_points 1:1 and must NOT swallow a phase-aligned redline
        #    at 39164.9ms when the preceding low_confidence segment ends at 39.26s!
        v1 = _make_v1(126.37, conf="低")
        v2_boundary = VariableTempoResult(
            is_variable=True,
            tempo_mode="高速混合变速 (High-BPM Hybrid)",
            bpm_min=160.0,
            bpm_max=2031.25,
            bpm_median=2031.25,
            segments=[
                TempoSegment(0.0, 34.01, 160.0, 160.0, 160.0, 100.0, "constant", 91, 4.0, low_confidence=False),
                TempoSegment(34.01, 39.26, 190.0, 190.0, 190.0, 34010.0, "constant", 16, 668.0, low_confidence=True),
                TempoSegment(39.26, 90.0, 2031.25, 2031.25, 2031.25, 39164.9, "high_bpm", 1718, 1.9, low_confidence=False),
            ],
            timing_points=[
                TimingPoint(100.0, 160.0, 375.0, "100,375.000000,4,1,0,100,1,0"),
                TimingPoint(39164.9, 2031.25, 29.538462, "39165,29.538462,4,1,0,100,1,0"),
            ],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="high_bpm_dual_band + dp_tempogram",
            notes=[],
        )
        exports = _build_chart_exports(v1, v2_boundary, meter_num=4)
        self.assertEqual(len(exports.osu_timing_points.splitlines()), 2)
        self.assertIn("100,", exports.osu_timing_points)
        self.assertIn("39165,", exports.osu_timing_points)

        # 2. fuse_high_bpm_into_v2 keeps low_confidence segment in v2.segments for timeline warning,
        #    but excludes it from default v2.timing_points!
        high_res = HighBpmResult(
            min_bpm=200.0,
            max_bpm=3000.0,
            env_sr=1378.125,
            segments=[HighBpmSegment(39.0, 90.0, 2031.25, 22.0, 39000.0, 1.9, 1726, 0.96, "mid")],
            timing_points=[],
            window_times_sec=[],
            window_bpms=[],
            window_snrs=[],
            peak_bpm=2031.25,
            dominant_bpm=2031.25,
            notes=[],
            high_band_active=True,
        )
        fused = fuse_high_bpm_into_v2(base_v2, high_res, duration=90.0)
        self.assertTrue(any(s.low_confidence for s in fused.segments))
        self.assertFalse(any(abs(tp.time_ms - 29500.0) < 200.0 for tp in fused.timing_points))
        self.assertTrue(any(abs(tp.bpm - 2031.25) < 1.0 for tp in fused.timing_points))

        # 3. Top-level JSON payload must expose headline_bpm=2031.25 (NOT low-conf v1 126.37)
        payload = _build_json_payload(v1, fused, None, None, None, high_res=high_res, auto_routed_to_high_bpm=True)
        self.assertEqual(payload["primary_source"], "v2")
        self.assertAlmostEqual(payload["headline_bpm"], 2031.25, places=2)
        self.assertEqual(payload["headline_source"], "v2_mainline_pulse")

        # 4. Steady v1 track JSON payload must expose headline_bpm=174.0, headline_source="v1"
        v1_steady = _make_v1(174.0, conf="高")
        v2_steady = VariableTempoResult(
            is_variable=False,
            tempo_mode="恒速",
            bpm_min=174.0,
            bpm_max=174.0,
            bpm_median=174.0,
            segments=[],
            timing_points=[],
            beat_times_sec=[],
            beat_bpms=[],
            viterbi_times_sec=[],
            viterbi_bpms=[],
            ramp_model=None,
            backend="dp_tempogram",
            notes=[],
        )
        payload_steady = _build_json_payload(v1_steady, v2_steady, None, None, None)
        self.assertEqual(payload_steady["primary_source"], "v1")
        self.assertAlmostEqual(payload_steady["headline_bpm"], 174.0, places=2)
        self.assertEqual(payload_steady["headline_source"], "v1")

    def test_folded_accelerando_note_includes_manual_review_hint(self) -> None:
        segs = [
            TempoSegment(30.0, 40.0, 200.0, 125.0, 162.5, 30000.0, "ritardando", 27, 25.0),
            TempoSegment(40.5, 65.0, 1371.0, 1371.0, 1371.0, 40500.0, "high_bpm", 560, 2.0),
        ]
        notes = _fix_folded_ritardando_before_high_bpm(segs)
        self.assertTrue(any("粗测加速过渡段，具体档位建议人工核对" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
