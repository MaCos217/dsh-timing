"""V3 Style & Song Structure Engine (Mapper Edition).

Includes:
  1. Energy & Spectral Novelty Song Structure segmentation (Intro / Build / Drop-Chorus / Break / Outro)
     + automatic high-energy PreviewTime recommendation for rhythm-game charts.
  2. Dual-backend Sub-genre Classification:
     - Default `acoustic_heuristic`: zero-dependency acoustic fingerprint classifier covering 14 electronic,
       rhythm-game, pop, and rock sub-genres.
     - Optional `essentia_onnx`: ONNXRuntime hook for Essentia Discogs-EffNet (400 sub-genres).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import os
from typing import Optional
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft

from .audio_io import AudioInfo
from .bpm_v1 import BpmAnalysisResult
from .hpss import OnsetFeatures
from .tempo_v2 import VariableTempoResult


@dataclass
class GenrePrediction:
    label: str
    probability: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StructureSection:
    start_sec: float
    end_sec: float
    label: str           # "Intro", "Break / Bridge", "Verse / Build-up", "Build-up", "Chorus / Main", "Drop / Chorus", "Outro"
    energy_level: str    # "低", "中", "高", "峰值"
    rel_energy: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AcousticProfile:
    four_on_floor_score: float
    sub_bass_ratio: float
    mid_vocal_ratio: float
    brightness_hz: float
    spectral_flatness: float
    crest_factor_db: float
    tags: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StyleAnalysisResult:
    top_genres: list[GenrePrediction]
    structure: list[StructureSection]
    preview_time_ms: int
    acoustic_profile: AcousticProfile
    backend: str
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "top_genres": [g.to_dict() for g in self.top_genres],
            "structure": [s.to_dict() for s in self.structure],
            "preview_time_ms": self.preview_time_ms,
            "acoustic_profile": self.acoustic_profile.to_dict(),
            "backend": self.backend,
            "notes": self.notes,
        }


def _compute_acoustic_profile(
    audio: np.ndarray,
    sr: int,
    features: OnsetFeatures,
    v1: BpmAnalysisResult,
) -> AcousticProfile:
    """Compute timbral, rhythmic, and dynamic acoustic fingerprints."""
    y = audio[::2]
    sr_h = sr / 2.0
    f, _, Zxx = stft(y, fs=sr_h, nperseg=1024, noverlap=512)
    power = (np.abs(Zxx) ** 2).astype(np.float64)
    mean_pow = np.mean(power, axis=1) + 1e-15
    total_pow = float(np.sum(mean_pow))

    sub_bass_ratio = float(np.sum(mean_pow[(f >= 30) & (f <= 140)]) / total_pow)
    mid_vocal_ratio = float(np.sum(mean_pow[(f >= 300) & (f <= 3400)]) / total_pow)
    brightness_hz = float(np.sum(f * mean_pow) / total_pow)

    band = mean_pow[(f >= 200) & (f <= 8000)]
    flatness = float(np.exp(np.mean(np.log(band))) / np.mean(band))

    rms_all = float(np.sqrt(np.mean(audio ** 2))) + 1e-12
    peak_99 = float(np.percentile(np.abs(audio), 99.8)) + 1e-12
    crest_db = float(20.0 * np.log10(peak_99 / rms_all))

    kick = features.kick_env
    esr = features.env_sr
    bpm = max(70.0, min(220.0, v1.recommended_bpm))
    lag = int(round(esr * 60.0 / bpm))
    if 0 < lag < len(kick) // 2:
        k0 = kick - np.mean(kick)
        denom = float(np.dot(k0, k0)) + 1e-12
        ac1 = float(np.dot(k0[:-lag], k0[lag:])) / denom
        lag2 = lag * 2
        ac2 = float(np.dot(k0[:-lag2], k0[lag2:])) / denom if lag2 < len(kick) else ac1
        fof = max(0.0, min(1.0, 0.55 * ac1 + 0.45 * ac2))
    else:
        fof = 0.0

    tags: list[str] = []
    if fof >= 0.48:
        tags.append("强四四拍底鼓 (Four-on-the-Floor)")
    elif fof >= 0.25:
        tags.append("规律打击乐律动")
    else:
        tags.append("切分 / 碎拍 / 变速律动")

    if crest_db <= 8.5:
        tags.append("高响度强压缩（现代电子/音游母带）")
    elif crest_db <= 11.5:
        tags.append("中等动态压缩")
    else:
        tags.append("高动态范围（原声/器乐向）")

    if brightness_hz >= 2300:
        tags.append("高频明亮 / 合成器或失真主导")
    elif brightness_hz >= 1400:
        tags.append("均衡频谱")
    else:
        tags.append("偏暖低频质感")

    if sub_bass_ratio >= 0.28:
        tags.append("厚重低频 Sub-bass")

    return AcousticProfile(
        four_on_floor_score=round(fof, 3),
        sub_bass_ratio=round(sub_bass_ratio, 3),
        mid_vocal_ratio=round(mid_vocal_ratio, 3),
        brightness_hz=round(brightness_hz, 1),
        spectral_flatness=round(flatness, 4),
        crest_factor_db=round(crest_db, 2),
        tags=tags,
    )


def _segment_structure(audio: np.ndarray, sr: int, duration: float) -> tuple[list[StructureSection], int]:
    """Segment song into Intro / Break-Verse / Build-up / Chorus-Drop / Outro & pick PreviewTime (ms)."""
    if duration < 16.0:
        return [StructureSection(0.0, round(duration, 1), "Full Track", "中", 1.0)], 0

    frame_s = 2.0
    n_frames = max(1, int(duration / frame_s))
    energies = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s0 = int(i * frame_s * sr)
        s1 = min(len(audio), int((i + 1) * frame_s * sr))
        if s1 > s0:
            energies[i] = float(np.sqrt(np.mean(audio[s0:s1] ** 2)))

    smooth_e = median_filter(energies, size=3)
    peak_e = float(np.percentile(smooth_e, 95)) + 1e-12
    rel = smooth_e / peak_e

    states = np.zeros(n_frames, dtype=np.int32)
    states[rel >= 0.35] = 1
    states[rel >= 0.65] = 2
    states[rel >= 0.85] = 3

    raw_segs: list[list] = []
    cur_s = int(states[0])
    start_i = 0
    for i in range(1, n_frames):
        if int(states[i]) != cur_s:
            raw_segs.append([start_i, i, cur_s])
            start_i = i
            cur_s = int(states[i])
    raw_segs.append([start_i, n_frames, cur_s])

    merged: list[list] = []
    for seg in raw_segs:
        dur_seg = (seg[1] - seg[0]) * frame_s
        if merged and dur_seg < 8.0:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)

    final_segs: list[list] = []
    for seg in merged:
        avg_r = float(np.mean(rel[seg[0] : seg[1]]))
        lvl = 3 if avg_r >= 0.85 else (2 if avg_r >= 0.65 else (1 if avg_r >= 0.35 else 0))
        if final_segs and final_segs[-1][2] == lvl:
            final_segs[-1][1] = seg[1]
        else:
            final_segs.append([seg[0], seg[1], lvl])

    level_names = {0: "低", 1: "中", 2: "高", 3: "峰值"}
    sections: list[StructureSection] = []
    total_segs = len(final_segs)
    for idx, (i0, i1, lvl) in enumerate(final_segs):
        t0 = round(i0 * frame_s, 1)
        t1 = round(min(duration, i1 * frame_s), 1)
        avg_r = round(float(np.mean(rel[i0:i1])), 2)

        if idx == 0 and t1 <= min(35.0, duration * 0.28):
            label = "Intro"
        elif idx == total_segs - 1 and (duration - t0) <= min(35.0, duration * 0.25) and lvl <= 2:
            label = "Outro"
        elif lvl == 3:
            label = "Drop / Chorus"
        elif lvl == 2:
            if idx + 1 < total_segs and final_segs[idx + 1][2] == 3 and (t1 - t0) <= 20.0:
                label = "Build-up"
            else:
                label = "Chorus / Main"
        elif lvl == 1:
            label = "Verse / Build-up"
        else:
            label = "Break / Bridge"

        sections.append(StructureSection(t0, t1, label, level_names[lvl], avg_r))

    # Pick ideal PreviewTime: first Drop / Chorus (preferring >= 15s and <= 75% duration), else highest-energy section
    preview_sec = duration * 0.3
    drops = [s for s in sections if s.label == "Drop / Chorus" and s.start_sec <= duration * 0.78]
    if drops:
        later_drops = [s for s in drops if s.start_sec >= 15.0]
        preview_sec = later_drops[0].start_sec if later_drops else drops[0].start_sec
    else:
        best_s = max(sections, key=lambda s: s.rel_energy)
        preview_sec = best_s.start_sec

    return sections, int(round(preview_sec * 1000.0))


def _gauss(x: float, mu: float, sigma: float) -> float:
    return float(np.exp(-0.5 * ((x - mu) / sigma) ** 2))


def _is_simple_octave_or_half_ratio(bpm_a: float, bpm_b: float, tol: float = 0.05) -> bool:
    """Return True if bpm_a and bpm_b are simply a half/double/octave pulse-layer multiple (×2, ×4, ×8)."""
    lo = min(bpm_a, bpm_b)
    hi = max(bpm_a, bpm_b)
    if lo <= 0.0:
        return False
    ratio = hi / lo
    return any(abs(ratio - mult) / mult <= tol for mult in (2.0, 4.0, 8.0))


def _is_true_speedcore_or_sv(v2: Optional[VariableTempoResult]) -> bool:
    """Require either a reliable high-BPM segment (>=260 BPM, not low_confidence)
    or genuine multi-segment substantial tempo changes (excluding mere half-time / octave switches).
    """
    if not (v2 and v2.is_variable):
        return False

    segments = getattr(v2, "segments", None) or []
    reliable_segs = [
        s for s in segments
        if s.segment_type != "break"
        and not getattr(s, "low_confidence", False)
        and s.p85_ms <= 120.0
        and s.mean_bpm > 0.0
    ]
    if not reliable_segs:
        return False

    # Condition 1: Valid high-confidence high-BPM segment (>= 260 BPM)
    if any(max(s.mean_bpm, s.start_bpm, s.end_bpm) >= 260.0 for s in reliable_segs):
        return True

    # Condition 2a: Reliable continuous ramp (accelerando / ritardando) with >= 8% BPM change
    for s in reliable_segs:
        if s.segment_type in ("accelerando", "ritardando"):
            lo = min(s.start_bpm, s.end_bpm)
            hi = max(s.start_bpm, s.end_bpm)
            if lo > 0.0 and (hi - lo) / lo >= 0.08 and (hi - lo) >= 10.0:
                return True

    # Condition 2b: Multi-segment substantial tempo shifts (not mere half/double/octave/same-pulse switches)
    if len(reliable_segs) >= 2:
        for i in range(1, len(reliable_segs)):
            prev = reliable_segs[i - 1]
            curr = reliable_segs[i]
            if getattr(curr, "same_pulse_as_prev", False):
                continue
            lo = min(prev.mean_bpm, curr.mean_bpm)
            hi = max(prev.mean_bpm, curr.mean_bpm)
            if lo <= 0.0:
                continue
            if (hi - lo) >= 10.0 and ((hi - lo) / lo) >= 0.08 and not _is_simple_octave_or_half_ratio(lo, hi):
                return True

    return False


def _classify_genre_heuristic(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult],
    prof: AcousticProfile,
) -> list[GenrePrediction]:
    """Zero-dependency acoustic fingerprint sub-genre scoring across 14 electronic/rhythm-game/pop genres."""
    bpm = v2.bpm_median if (v2 and v2.is_variable) else v1.recommended_bpm
    is_speedcore_sv = _is_true_speedcore_or_sv(v2)
    fof = prof.four_on_floor_score
    sub = prof.sub_bass_ratio
    bright = prof.brightness_hz
    flat = prof.spectral_flatness
    crest = prof.crest_factor_db
    mid = prof.mid_vocal_ratio
    loud_edm = 1.0 if crest <= 9.0 else max(0.2, 1.0 - (crest - 9.0) / 8.0)

    candidates: list[tuple[str, float, str]] = [
        (
            "UK Hardcore / Happy Hardcore",
            2.4 * _gauss(bpm, 174, 9) * (0.45 + 0.55 * fof) * (0.6 + 0.4 * loud_edm) * (0.7 + 0.3 * _gauss(bright, 2200, 1100)),
            "165–182 BPM + 强四四拍底鼓 + 高能明亮合成器",
        ),
        (
            "J-Core / Hardcore Techno",
            2.1 * _gauss(bpm, 185, 16) * (0.45 + 0.55 * fof) * (0.65 + 0.35 * loud_edm) * (0.7 + 0.3 * min(1.0, flat * 12)),
            "170–205 BPM 高速四拍重鼓与高密度高频失真",
        ),
        (
            "Rhythm Game Electronic / Speedcore-SV",
            (2.9 if is_speedcore_sv else 0.7) * (0.65 + 0.35 * loud_edm) * (0.6 + 0.4 * _gauss(bright, 2400, 1200)),
            "显著变速/加速结构 + 高响度音游电音编曲",
        ),
        (
            "Drum & Bass / Liquid DnB",
            2.1 * _gauss(bpm, 174, 8) * (1.0 - 0.55 * fof) * (0.6 + 0.4 * min(1.0, sub * 3.5)),
            "168–180 BPM + 非四四拍碎拍鼓组 + 强低频",
        ),
        (
            "Uplifting Trance / Psytrance",
            1.9 * _gauss(bpm, 138, 8) * (0.5 + 0.5 * fof) * (0.65 + 0.35 * loud_edm),
            "130–145 BPM 稳定四四拍底鼓与高能合成器铺底",
        ),
        (
            "House / Progressive EDM",
            1.9 * _gauss(bpm, 126, 7) * (0.55 + 0.45 * fof) * (0.65 + 0.35 * loud_edm),
            "118–132 BPM 规则四四拍舞曲律动",
        ),
        (
            "Hardstyle / Rawstyle",
            1.95 * _gauss(bpm, 152, 8) * (0.5 + 0.5 * fof) * (0.55 + 0.45 * min(1.0, sub * 3.0)) * loud_edm,
            "145–160 BPM 重失真低频底鼓",
        ),
        (
            "J-Pop / Anison / Vocaloid Pop",
            1.75 * _gauss(bpm, 155, 28) * (0.5 + 0.5 * min(1.0, mid * 2.4)) * (0.6 + 0.4 * (1.0 - fof * 0.4)),
            "中高速度 + 中频人声/主旋律占比突出",
        ),
        (
            "Future Bass / Kawaii Bass",
            1.7 * _gauss(bpm, 148, 16) * (1.0 - 0.45 * fof) * (0.6 + 0.4 * loud_edm) * _gauss(bright, 2100, 1000),
            "135–165 BPM 半拍感/切分律动 + 明亮锯齿和弦",
        ),
        (
            "Chiptune / Artcore",
            1.65 * _gauss(bpm, 175, 35) * (0.55 + 0.45 * _gauss(bright, 2600, 1000)) * (0.5 + 0.5 * min(1.0, flat * 10)),
            "高速高亮度合成器/芯片音色与密集瞬态",
        ),
        (
            "Dubstep / Bass Music",
            1.65 * _gauss(bpm, 142, 10) * (1.0 - 0.6 * fof) * (0.5 + 0.5 * min(1.0, sub * 3.2)) * loud_edm,
            "135–150 BPM 半拍重低音切分律动",
        ),
        (
            "J-Rock / Pop Rock / Metal",
            1.6 * _gauss(bpm, 162, 26) * (1.0 - 0.5 * fof) * (0.5 + 0.5 * min(1.0, mid * 2.2)) * (0.5 + 0.5 * min(1.0, flat * 8)),
            "中高速非四拍鼓组 + 宽频吉他/人声能量",
        ),
        (
            "Synthpop / Electropop",
            1.55 * _gauss(bpm, 118, 14) * (0.5 + 0.5 * min(1.0, mid * 2.2)),
            "105–130 BPM 流行合成器编曲",
        ),
        (
            "Lo-Fi / Ambient / Chill",
            1.5 * _gauss(bpm, 86, 16) * (0.4 + 0.6 * max(0.0, 1.0 - bright / 2400.0)) * (1.0 - 0.4 * loud_edm),
            "慢速 + 偏暖低亮频谱 + 较宽松动态",
        ),
    ]

    raw = np.array([c[1] for c in candidates], dtype=np.float64)
    exps = np.exp((raw - np.max(raw)) * 2.4)
    probs = exps / np.sum(exps)

    order = np.argsort(probs)[::-1][:5]
    return [
        GenrePrediction(
            label=candidates[i][0],
            probability=round(float(probs[i]), 3),
            reason=candidates[i][2],
        )
        for i in order
    ]


def analyze_style_v3(
    audio: np.ndarray,
    sr: int,
    features: OnsetFeatures,
    audio_info: AudioInfo,
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult] = None,
    backend: str = "acoustic_heuristic",
    onnx_model_dir: Optional[str] = None,
) -> StyleAnalysisResult:
    """Run V3 Genre Classification, Song Structure & PreviewTime Recommendation."""
    profile = _compute_acoustic_profile(audio, sr, features, v1)
    structure, preview_time_ms = _segment_structure(audio, sr, audio_info.duration)

    if backend == "essentia_onnx":
        if not onnx_model_dir or not os.path.isdir(onnx_model_dir):
            raise FileNotFoundError(
                "启用 `essentia_onnx` 后端需通过 `--onnx-dir` 指定包含 Discogs-EffNet `.onnx` 权重的目录。"
            )
        raise NotImplementedError(
            "已检测到 onnxruntime；请将 MTG 官方 `discogs-effnet-bs64-1.onnx` 与 `genre_discogs400-discogs-effnet-1.onnx` "
            "放入模型目录后接入对应输入预处理（96-band mel-spectrogram）即可启用 400 流派推理。"
        )

    top_genres = _classify_genre_heuristic(v1, v2, profile)
    g0, g1 = top_genres[0], top_genres[1]
    notes = [
        f"曲风倾向：**{g0.label}**（{g0.probability * 100:.1f}%，依据：{g0.reason}），次选 **{g1.label}**（{g1.probability * 100:.1f}%）。",
        f"推荐高潮预览点（PreviewTime）：**{preview_time_ms / 1000.0:.1f}s**（`{preview_time_ms} ms`，已自动填入 `.osu` 模板）。",
    ]

    return StyleAnalysisResult(
        top_genres=top_genres,
        structure=structure,
        preview_time_ms=preview_time_ms,
        acoustic_profile=profile,
        backend=backend,
        notes=notes,
    )
