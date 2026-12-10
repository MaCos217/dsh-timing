"""Universal audio loader via ffmpeg/ffprobe with codec & encoder-delay metadata."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


LOSSY_CODECS = {"mp3", "aac", "opus", "vorbis", "wma", "wmav2", "ac3"}

# Typical encoder priming/delay ranges (ms) that can shift absolute offset across decoders
ENCODER_DELAY_HINTS_MS = {
    "mp3": "MP3 (LAME/Fraunhofer) 常存在约 12–52 ms 编码器前导延迟，不同音游引擎解码后的 offset 可能有轻微差异",
    "aac": "AAC 通常存在约 20–45 ms 编码器延迟，制谱核对时建议以游戏内实听为准",
    "opus": "Opus 通常存在约 6.5 ms pre-skip，现代解码器大多自动补偿",
    "vorbis": "OGG Vorbis 解码延迟通常极小，但仍为有损压缩",
}


@dataclass
class AudioInfo:
    path: str
    filename: str
    sample_rate: int
    channels: int
    duration: float
    codec: str
    container: str
    bitrate_kbps: Optional[float]
    is_lossy: bool
    encoder_delay_warning: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _check_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"未找到 `{name}`。请安装 FFmpeg 并将其加入系统 PATH（支持 mp3/flac/wav/ogg/m4a/opus 等全格式解码）。"
        )
    return path


def probe_audio(path: str) -> AudioInfo:
    """Inspect audio container/codec metadata using ffprobe."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"音频文件不存在: {path}")

    ffprobe = _check_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-select_streams", "a:0",
        "-of", "json",
        path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    meta = json.loads(res.stdout)

    streams = meta.get("streams") or []
    fmt = meta.get("format") or {}
    if not streams:
        raise ValueError(f"文件中未检测到音频轨道: {path}")

    a0 = streams[0]
    codec = (a0.get("codec_name") or "unknown").lower()
    container = (fmt.get("format_name") or os.path.splitext(path)[1].lstrip(".")).lower()
    sr = int(a0.get("sample_rate") or 44100)
    channels = int(a0.get("channels") or 2)
    duration = float(fmt.get("duration") or a0.get("duration") or 0.0)

    raw_br = fmt.get("bit_rate") or a0.get("bit_rate")
    bitrate_kbps = round(float(raw_br) / 1000.0, 1) if raw_br else None

    is_lossy = codec in LOSSY_CODECS
    warning = ENCODER_DELAY_HINTS_MS.get(codec) if is_lossy else None

    return AudioInfo(
        path=os.path.abspath(path),
        filename=os.path.basename(path),
        sample_rate=sr,
        channels=channels,
        duration=duration,
        codec=codec,
        container=container,
        bitrate_kbps=bitrate_kbps,
        is_lossy=is_lossy,
        encoder_delay_warning=warning,
    )


def load_audio(path: str, target_sr: int = 44100) -> tuple[np.ndarray, int, AudioInfo]:
    """Decode any ffmpeg-supported audio file into mono float64 waveform in [-1, 1]."""
    info = probe_audio(path)
    ffmpeg = _check_binary("ffmpeg")

    cmd = [
        ffmpeg,
        "-v", "error",
        "-i", path,
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    if audio.size == 0:
        raise ValueError(f"解码后的音频为空: {path}")

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    # Update exact decoded duration
    info.duration = round(len(audio) / float(target_sr), 4)
    return audio, target_sr, info
