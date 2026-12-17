"""Universal audio loader: miniaudio-first (MP3/WAV/FLAC/OGG) with ffmpeg/ffprobe fallback."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

try:
    import miniaudio
except BaseException:
    miniaudio = None  # type: ignore[assignment]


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


def _missing_ffmpeg_message(path: str, tool_name: str, miniaudio_err: Optional[Exception] = None) -> str:
    ext = os.path.splitext(path)[1].lower() or "未知格式"
    detail = f"（miniaudio 报错：{miniaudio_err}）" if miniaudio_err else ""
    if ext == ".ogg":
        return (
            f"无法解码 OGG 音频，且系统未找到 `{tool_name}`{detail}。"
            "内置 miniaudio (stb_vorbis) 仅支持 Vorbis 编码的 .ogg；"
            "若文件为 Opus-in-OGG 等编码，请安装 ffmpeg/ffprobe 并加入系统 PATH 以自动回退解码。"
        )
    return (
        f"无法解码音频（{ext}），且系统未找到 `{tool_name}`{detail}。"
        f"MP3 / WAV / FLAC / Vorbis-OGG 无需安装 ffmpeg，仅 Opus-in-OGG / m4a / aac / opus / wma 等格式才需要安装 ffmpeg 并加入系统 PATH。"
    )


def _miniaudio_format_names(path: str, file_format: object) -> tuple[str, str]:
    """Map miniaudio.FileFormat (or file extension) to (codec, container)."""
    if miniaudio is not None:
        fmt_map = {
            miniaudio.FileFormat.MP3: ("mp3", "mp3"),
            miniaudio.FileFormat.WAV: ("pcm", "wav"),
            miniaudio.FileFormat.FLAC: ("flac", "flac"),
            miniaudio.FileFormat.VORBIS: ("vorbis", "ogg"),
        }
        if file_format in fmt_map:
            return fmt_map[file_format]

    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext == "ogg":
        return "vorbis", "ogg"
    if ext == "wav":
        return "pcm", "wav"
    return (ext or "unknown"), (ext or "unknown")


def _probe_with_miniaudio(path: str) -> AudioInfo:
    if miniaudio is None:
        raise RuntimeError("miniaudio 未安装")

    file_format = None
    try:
        ma_info = miniaudio.get_file_info(path)
        sr = int(ma_info.sample_rate or 44100)
        channels = int(ma_info.nchannels or 2)
        duration = float(ma_info.duration or 0.0)
        file_format = getattr(ma_info, "file_format", None)
    except Exception:
        # Windows C fopen in miniaudio.get_file_info can fail on non-ASCII/CJK paths;
        # read bytes in Python and probe via miniaudio.decode().
        with open(path, "rb") as f:
            raw = f.read()
        decoded = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.FLOAT32)
        sr = int(decoded.sample_rate or 44100)
        channels = int(decoded.nchannels or 2)
        duration = float(decoded.num_frames) / float(sr) if sr > 0 else 0.0

    codec, container = _miniaudio_format_names(path, file_format)

    file_size = os.path.getsize(path)
    bitrate_kbps = round((file_size * 8.0) / (duration * 1000.0), 1) if duration > 0 else None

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


def _probe_with_av(path: str) -> AudioInfo:
    """Lazy-imported PyAV fallback probe (handles non-standard OGG/Opus/M4A/AAC without system ffmpeg)."""
    import av  # Lazy import: zero overhead when miniaudio succeeds

    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"文件中未检测到音频轨道: {path}")
        stream = container.streams.audio[0]
        codec_ctx = stream.codec_context
        sr = int(getattr(stream, "rate", None) or getattr(codec_ctx, "sample_rate", None) or 44100)
        channels = int(getattr(stream, "channels", None) or getattr(codec_ctx, "channels", None) or 2)

        duration = 0.0
        if container.duration is not None and getattr(av, "time_base", None):
            duration = float(container.duration) / float(av.time_base)
        elif stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)

        codec = str(getattr(codec_ctx, "name", None) or os.path.splitext(path)[1].lstrip(".") or "unknown").lower()
        fmt_name = str(getattr(getattr(container, "format", None), "name", "") or "").lower()
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        container_name = ext or (fmt_name.split(",")[0] if fmt_name else "unknown")

        raw_br = getattr(stream, "bit_rate", None) or getattr(container, "bit_rate", None)
        if raw_br:
            bitrate_kbps = round(float(raw_br) / 1000.0, 1)
        elif duration > 0:
            bitrate_kbps = round((os.path.getsize(path) * 8.0) / (duration * 1000.0), 1)
        else:
            bitrate_kbps = None

        is_lossy = codec in LOSSY_CODECS
        warning = ENCODER_DELAY_HINTS_MS.get(codec) if is_lossy else None

        return AudioInfo(
            path=os.path.abspath(path),
            filename=os.path.basename(path),
            sample_rate=sr,
            channels=channels,
            duration=duration,
            codec=codec,
            container=container_name,
            bitrate_kbps=bitrate_kbps,
            is_lossy=is_lossy,
            encoder_delay_warning=warning,
        )


def _decode_with_av(path: str, target_sr: int) -> np.ndarray:
    """Lazy-imported PyAV fallback decoder -> mono float64 waveform at target_sr."""
    import av  # Lazy import: zero overhead when miniaudio succeeds

    chunks: list[np.ndarray] = []
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"文件中未检测到音频轨道: {path}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=int(target_sr))

        def _collect(resampled: object) -> None:
            if resampled is None:
                return
            frames = resampled if isinstance(resampled, (list, tuple)) else [resampled]
            for rf in frames:
                arr = np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)

        for frame in container.decode(stream):
            _collect(resampler.resample(frame))
        _collect(resampler.resample(None))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def _probe_with_soundfile(path: str) -> AudioInfo:
    import soundfile as sf  # Lazy import so DLL/policy errors never block startup

    with open(path, "rb") as f:
        sf_info = sf.info(f)

    sr = int(sf_info.samplerate or 44100)
    channels = int(sf_info.channels or 2)
    duration = float(sf_info.duration or 0.0)
    subtype = (sf_info.subtype or "").lower()
    fmt = (sf_info.format or os.path.splitext(path)[1].lstrip(".")).lower()

    if "opus" in subtype:
        codec = "opus"
    elif "vorbis" in subtype:
        codec = "vorbis"
    elif "pcm" in subtype or "float" in subtype or "double" in subtype:
        codec = "pcm"
    elif "flac" in fmt:
        codec = "flac"
    elif "mpeg" in subtype or "mp3" in fmt:
        codec = "mp3"
    else:
        codec = subtype or fmt or "unknown"

    container = "ogg" if "ogg" in fmt else (fmt or os.path.splitext(path)[1].lstrip(".").lower() or "unknown")
    file_size = os.path.getsize(path)
    bitrate_kbps = round((file_size * 8.0) / (duration * 1000.0), 1) if duration > 0 else None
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


def _probe_with_ffprobe(path: str, miniaudio_err: Optional[Exception] = None) -> AudioInfo:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        # If ffmpeg is installed without ffprobe, allow fallback decoding via ffmpeg with basic metadata
        if shutil.which("ffmpeg"):
            ext = os.path.splitext(path)[1].lstrip(".").lower() or "unknown"
            codec = "opus" if ext == "ogg" else ext
            is_lossy = codec in LOSSY_CODECS or ext == "ogg"
            return AudioInfo(
                path=os.path.abspath(path),
                filename=os.path.basename(path),
                sample_rate=44100,
                channels=2,
                duration=0.0,
                codec=codec,
                container=ext,
                bitrate_kbps=None,
                is_lossy=is_lossy,
                encoder_delay_warning=ENCODER_DELAY_HINTS_MS.get(codec) if is_lossy else None,
            )
        raise RuntimeError(_missing_ffmpeg_message(path, "ffprobe", miniaudio_err))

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


def probe_audio(path: str) -> AudioInfo:
    """Inspect audio container/codec metadata: miniaudio -> av (optional) -> soundfile (optional) -> ffprobe/ffmpeg."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"音频文件不存在: {path}")

    last_err: Optional[Exception] = None
    if miniaudio is not None:
        try:
            return _probe_with_miniaudio(path)
        except Exception as exc:
            last_err = exc

    try:
        return _probe_with_av(path)
    except BaseException as exc:
        if isinstance(exc, Exception):
            last_err = exc

    try:
        return _probe_with_soundfile(path)
    except BaseException as exc:
        if isinstance(exc, Exception):
            last_err = exc

    return _probe_with_ffprobe(path, miniaudio_err=last_err)


def _decode_with_soundfile(path: str, target_sr: int) -> np.ndarray:
    import soundfile as sf  # Lazy import so DLL/policy errors never block startup

    with open(path, "rb") as f:
        data, orig_sr = sf.read(f, dtype="float32", always_2d=True)
    y = np.mean(data, axis=1, dtype=np.float32)
    if int(orig_sr) != int(target_sr) and y.size > 0:
        g = math.gcd(int(target_sr), int(orig_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        y = resample_poly(y, up, down).astype(np.float32)
    return y


def _decode_with_miniaudio(path: str, target_sr: int) -> np.ndarray:
    if miniaudio is None:
        raise RuntimeError("miniaudio 未安装")

    try:
        decoded = miniaudio.decode_file(
            path,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=target_sr,
        )
    except Exception:
        # Windows C fopen in miniaudio.decode_file can fail on non-ASCII/CJK paths;
        # reading bytes in Python and calling miniaudio.decode() handles all Unicode paths.
        with open(path, "rb") as f:
            raw = f.read()
        decoded = miniaudio.decode(
            raw,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=target_sr,
        )
    return np.asarray(decoded.samples, dtype=np.float32)


def _decode_with_ffmpeg(path: str, target_sr: int, miniaudio_err: Optional[Exception] = None) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(_missing_ffmpeg_message(path, "ffmpeg", miniaudio_err))

    cmd = [
        ffmpeg,
        "-v", "error",
        "-i", path,
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        stderr_txt = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        ma_part = f"；miniaudio 报错：{miniaudio_err}" if miniaudio_err else ""
        raise RuntimeError(f"ffmpeg 回退解码失败（{os.path.basename(path)}）：{stderr_txt or exc}{ma_part}") from exc
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(path: str, target_sr: int = 22050) -> tuple[np.ndarray, int, AudioInfo]:
    """Decode audio into mono float64 waveform in [-1, 1]: miniaudio -> av (optional) -> soundfile (optional) -> ffmpeg."""
    info = probe_audio(path)

    last_err: Optional[Exception] = None
    audio: Optional[np.ndarray] = None
    if miniaudio is not None:
        try:
            audio = _decode_with_miniaudio(path, target_sr)
        except Exception as exc:
            last_err = exc

    if audio is None:
        try:
            audio = _decode_with_av(path, target_sr)
        except BaseException as exc:
            if isinstance(exc, Exception):
                last_err = exc

    if audio is None:
        try:
            audio = _decode_with_soundfile(path, target_sr)
        except BaseException as exc:
            if isinstance(exc, Exception):
                last_err = exc

    if audio is None:
        audio = _decode_with_ffmpeg(path, target_sr, miniaudio_err=last_err)

    if audio.size == 0:
        raise ValueError(f"解码后的音频为空: {path}")

    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio / np.float32(peak)

    # Update exact decoded duration
    info.duration = round(len(audio) / float(target_sr), 4)
    return audio, target_sr, info
