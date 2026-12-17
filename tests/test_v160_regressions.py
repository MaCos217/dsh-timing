"""Regression tests for dsh-timing v1.6.0: sub16 p85 calibration, ThreadPoolExecutor, and persistent worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

import song_analyzer
from song_analyzer.audio_io import AudioInfo
from song_analyzer.bpm_v1 import analyze_bpm_v1
from song_analyzer.cli import run_analysis_ex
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


class TestV160Regressions(unittest.TestCase):
    def test_version_1_6_1_and_worker_ogg_precheck_in_index_js(self) -> None:
        self.assertEqual(song_analyzer.__version__, "1.6.1")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "package.json"), "r", encoding="utf-8") as f:
            pkg = json.load(f)
        self.assertEqual(pkg["version"], "1.6.1")
        with open(os.path.join(root, "index.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("oggHasTheoraStream", js)
        self.assertIn("hasSystemFfmpeg", js)
        self.assertIn("--worker", js)

    def test_melbourne_bounce_offbeat_bass_still_calibrates_via_sub16_grid(self) -> None:
        # Even when low-frequency kick_onset has offbeat Melbourne Bounce bass (low_cov < 25%, low_p85 > 100ms),
        # direct sub16_p85_ms calibration must still calibrate p85 < 25ms and restore confidence == "高".
        env_sr = 250.0
        dur = 40.0
        n = int(round(dur * env_sr))
        period = 60.0 / 128.0
        offset = 0.463

        beat_times = np.arange(offset, dur - 0.5, period)
        intro_n = int(len(beat_times) * 0.4)
        intro_beats = beat_times[:intro_n]
        drop_beats = beat_times[intro_n:]

        # Offbeat Melbourne Bounce bass in 40-160Hz (deliberately off whole beats!)
        kick = np.zeros(n, dtype=np.float64)
        _add_pulses(kick, env_sr, drop_beats + 0.5 * period, amp=1.0)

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
            path="cheerio_bounce.ogg",
            filename="cheerio_bounce.ogg",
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
        self.assertLess(res.p85_ms, 25.0)
        self.assertEqual(res.confidence, "高")
        self.assertTrue(any("1/16 细分格测算" in n for n in res.notes))

    def test_persistent_worker_handles_two_consecutive_requests_and_recovers_from_error(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        wrapper = os.path.join(root, "dsh_plugin", "tool_wrapper.py")

        # Synthesize a tiny 6s 128 BPM wav
        sr = 44100
        dur = 6.0
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        y = np.zeros_like(t)
        period = 60.0 / 128.0
        klen = int(0.04 * sr)
        kt = np.arange(klen, dtype=np.float32) / sr
        kick = np.sin(2 * np.pi * 90 * kt) * np.exp(-kt / 0.015)
        for i in range(int(dur / period)):
            s = int(round(i * period * sr))
            e = min(len(y), s + klen)
            y[s:e] += kick[: e - s]
        pcm = (y / (np.max(np.abs(y)) + 1e-9) * 30000).astype(np.int16)

        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, "worker_test.wav")
            with wave.open(wav_p, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            # Send 3 requests to the SAME persistent worker:
            # 1) ping, 2) invalid path (must return ok=False without crashing), 3) real wav analysis (must return ok=True)
            reqs = [
                json.dumps({"cmd": "ping"}),
                json.dumps({"audio_path": os.path.join(td, "missing.wav"), "output_dir": td}),
                json.dumps({"audio_path": wav_p, "output_dir": td, "auto_high_bpm": False}),
            ]
            proc = subprocess.run(
                [sys.executable, wrapper, "--worker"],
                input="\n".join(reqs) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=True,
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3, f"Expected 3 JSON lines, got: {lines} (stderr={proc.stderr})")
            r0, r1, r2 = [json.loads(ln) for ln in lines]
            self.assertTrue(r0.get("ok") and r0.get("pong"))
            self.assertFalse(r1.get("ok"))
            self.assertIn("error", r1)
            self.assertTrue(r2.get("ok"), f"Worker analysis failed: {r2}")
            self.assertAlmostEqual(r2["metrics"]["recommended_bpm"], 128.0, delta=1.5)

            # Also verify parallel run_analysis_ex produces consistent v3/v4/quality
            res = run_analysis_ex(wav_p, enable_v2=True, enable_v3=True, enable_v4=True, auto_high_bpm=False)
            self.assertIsNotNone(res["v3"])
            self.assertIsNotNone(res["v4"])
            self.assertIsNotNone(res["quality"])


if __name__ == "__main__":
    unittest.main()
