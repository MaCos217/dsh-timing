"""CLI entrypoint for Song Analyzer V4 (Steady BPM + Variable Tempo + Style/Key + Rhythm-Game Suite)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from typing import Optional

from .audio_io import load_audio
from .bpm_v1 import analyze_bpm_v1, BpmAnalysisResult
from .high_bpm import (
    analyze_high_bpm,
    compute_dual_band_envelopes,
    equivalent_conventional_bpm,
    fuse_high_bpm_into_v2,
    probe_midband_modulation,
    HighBpmResult,
)
from .hpss import extract_onset_features
from .report_html import generate_html_report
from .rhythm_v4 import analyze_rhythm_game_v4, RhythmGameResult, _build_chart_exports
from .style_v3 import analyze_style_v3, StyleAnalysisResult
from .tempo_v2 import analyze_variable_tempo_v2, TempoSegment, TimingPoint, VariableTempoResult
from .quality_check import analyze_audio_quality, AudioQualityResult


def _is_buildup_snare_roll(
    v1: BpmAnalysisResult,
    v4: Optional[RhythmGameResult],
    duration: float,
    v2: Optional[VariableTempoResult] = None,
    probe_mid_top_bpm: Optional[float] = None,
) -> tuple[bool, float, float]:
    """Check whether V4 Extratone hits are merely EDM pre-drop snare rolls (×4 / ×8 / ×12 / ×16).

    Supports dual-drop EDM tracks (each roll <= 8.0s, total <= 16.0s or <= 10.0% of track duration)
    when probe_mid_top_bpm < 700.0 and V1 is high-confidence steady.
    Returns (is_buildup_roll, total_extratone_duration_sec, peak_bpm).
    """
    if not (v4 and v4.extratone_sections):
        return False, 0.0, 0.0
    if probe_mid_top_bpm is not None and probe_mid_top_bpm >= 700.0:
        return False, 0.0, 0.0
    if v1.steady_coverage_pct < 90.0 or v1.alignment_ratio < 8.0 or v1.recommended_bpm <= 0.0:
        return False, 0.0, 0.0

    sec_durs = [max(0.0, float(s.end_sec) - float(s.start_sec)) for s in v4.extratone_sections]
    total_ext_dur = sum(sec_durs)
    if any(d > 8.0 for d in sec_durs):
        return False, total_ext_dur, 0.0

    is_short = (total_ext_dur <= 16.0) or (duration > 0.0 and (total_ext_dur / duration) <= 0.10)
    if not is_short:
        return False, total_ext_dur, 0.0

    base_bpm = float(v1.recommended_bpm)
    targets = (base_bpm * 4.0, base_bpm * 8.0, base_bpm * 12.0, base_bpm * 16.0)
    all_roll_harmonic = all(
        any(abs(float(s.peak_bpm) - target) / target <= 0.04 for target in targets if target > 0.0)
        for s in v4.extratone_sections
    )
    if not all_roll_harmonic:
        return False, total_ext_dur, 0.0

    peak_bpm = max(float(s.peak_bpm) for s in v4.extratone_sections)
    return True, total_ext_dur, peak_bpm


def _sync_steady_v2_to_v1(v1: BpmAnalysisResult, v2: Optional[VariableTempoResult]) -> None:
    """When v2 is steady (not is_variable), align v2.segments & v2.timing_points to exact v1 offset/BPM (0 ms delta)."""
    if v2 is None or v2.is_variable or v1.recommended_bpm <= 0.0:
        return
    base_bpm = float(v1.recommended_bpm)
    total_dur = float(v1.audio_info.get("duration", 0.0)) if isinstance(v1.audio_info, dict) else 0.0
    if total_dur <= 0.0 and v2.segments:
        total_dur = max(float(s.end_sec) for s in v2.segments)
    beat_len_ms = 60000.0 / base_bpm
    beat_count = max(1, int(round(total_dur * base_bpm / 60.0))) if total_dur > 0.0 else 1
    v2.tempo_mode = "恒速"
    v2.bpm_min = round(base_bpm, 2)
    v2.bpm_max = round(base_bpm, 2)
    v2.bpm_median = round(base_bpm, 2)
    v2.segments = [
        TempoSegment(
            start_sec=0.0,
            end_sec=round(total_dur, 2),
            start_bpm=round(base_bpm, 2),
            end_bpm=round(base_bpm, 2),
            mean_bpm=round(base_bpm, 2),
            offset_ms=round(float(v1.offset_ms), 2),
            segment_type="constant",
            beat_count=beat_count,
            p85_ms=round(float(v1.p85_ms), 2),
            low_confidence=False,
        )
    ]
    v2.timing_points = [
        TimingPoint(
            time_ms=round(float(v1.offset_ms), 2),
            bpm=round(base_bpm, 2),
            beat_length_ms=round(beat_len_ms, 6),
            osu_line=v1.osu_timing_point,
        )
    ]


def _reconcile_steady_octave_v2(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult],
) -> bool:
    """Fold V2 back to V1 steady single-redline when there are no high_bpm segments, V1 is locked steady,
    and all reliable non-break V2 segments are constant within ±3% of {0.5, 1.0, 2.0} × v1.recommended_bpm.
    """
    if not (v2 and v2.is_variable):
        return False
    if v1.steady_coverage_pct < 90.0 or v1.alignment_ratio < 8.0 or v1.recommended_bpm <= 0.0:
        return False
    if any(s.segment_type == "high_bpm" for s in (v2.segments or [])):
        return False

    valid_segs = [
        s for s in (v2.segments or [])
        if s.segment_type != "break"
        and not getattr(s, "low_confidence", False)
        and s.p85_ms <= 120.0
    ]
    if not valid_segs:
        return False

    base_bpm = float(v1.recommended_bpm)
    octave_targets = (base_bpm * 0.5, base_bpm, base_bpm * 2.0)
    all_constant_octave = all(
        s.segment_type == "constant"
        and any(abs(float(s.mean_bpm) - target) / target <= 0.03 for target in octave_targets if target > 0.0)
        for s in valid_segs
    )
    if not all_constant_octave:
        return False

    distinct_bpms = sorted({round(float(s.mean_bpm), 1) for s in valid_segs})
    bpm_desc = " / ".join(f"{b:g}" for b in distinct_bpms)
    total_dur = float(v1.audio_info.get("duration", 0.0)) if isinstance(v1.audio_info, dict) else 0.0
    if total_dur <= 0.0 and v2.segments:
        total_dur = max(float(s.end_sec) for s in v2.segments)
    beat_len_ms = 60000.0 / base_bpm
    beat_count = max(1, int(round(total_dur * base_bpm / 60.0))) if total_dur > 0.0 else 1

    v2.is_variable = False
    v2.tempo_mode = "恒速"
    v2.bpm_min = round(base_bpm, 2)
    v2.bpm_max = round(base_bpm, 2)
    v2.bpm_median = round(base_bpm, 2)
    v2.segments = [
        TempoSegment(
            start_sec=0.0,
            end_sec=round(total_dur, 2),
            start_bpm=round(base_bpm, 2),
            end_bpm=round(base_bpm, 2),
            mean_bpm=round(base_bpm, 2),
            offset_ms=round(float(v1.offset_ms), 2),
            segment_type="constant",
            beat_count=beat_count,
            p85_ms=round(float(v1.p85_ms), 2),
            low_confidence=False,
        )
    ]
    v2.timing_points = [
        TimingPoint(
            time_ms=round(float(v1.offset_ms), 2),
            bpm=round(base_bpm, 2),
            beat_length_ms=round(beat_len_ms, 6),
            osu_line=v1.osu_timing_point,
        )
    ]
    v2.notes = [
        f"V2 有效段均为恒速半拍/倍频拍感变体（{bpm_desc} BPM，对应主速 {base_bpm:g} BPM 的 0.5×/1×/2×），"
        "已自动归并回 V1 恒速单红线（忽略低置信尾奏/碎片分段）。"
    ]
    return True


def _dominant_mainline_pulse(v2: Optional[VariableTempoResult]) -> tuple[Optional[float], Optional[int], Optional[float]]:
    """Return (dominant_bpm, equiv_div, equiv_bpm) for high-BPM hybrid V2 results."""
    if not (v2 and v2.is_variable and v2.segments):
        return None, None, None
    reliable_hi = [
        s for s in v2.segments
        if (s.segment_type == "high_bpm" or s.mean_bpm >= 300.0)
        and not getattr(s, "low_confidence", False)
    ]
    if not reliable_hi:
        return None, None, None
    dom_seg = max(reliable_hi, key=lambda s: (s.end_sec - s.start_sec, s.mean_bpm))
    dom_bpm = round(float(dom_seg.mean_bpm), 2)
    div, eq_bpm = equivalent_conventional_bpm(dom_bpm)
    return dom_bpm, div, eq_bpm


def format_markdown_summary(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult] = None,
    v3: Optional[StyleAnalysisResult] = None,
    v4: Optional[RhythmGameResult] = None,
    quality: Optional[AudioQualityResult] = None,
    html_path: str | None = None,
    high_bpm_mode: bool = False,
    auto_routed_to_high_bpm: bool = False,
    probe_mid_top_bpm: Optional[float] = None,
) -> str:
    info = v1.audio_info
    dur_m = int(info["duration"] // 60)
    dur_s = int(info["duration"] % 60)
    lines: list[str] = []
    primary_source = "v2" if (v2 and v2.is_variable) else "v1"

    if auto_routed_to_high_bpm:
        if probe_mid_top_bpm and probe_mid_top_bpm >= 700.0:
            trigger_desc = f"中频调制谱探针检出 **{probe_mid_top_bpm:g} BPM**"
        else:
            ext_peak = f"（最高 ~{v4.max_extratone_bpm:.0f} BPM）" if (v4 and v4.max_extratone_bpm > 0) else ""
            trigger_desc = f"V4 检出强 Extratone 脉冲{ext_peak}"
        lines.append(
            f"> 自动路由：{trigger_desc}，已自动升级为高速混合管线（`primary_source: \"{primary_source}\"`）。"
        )
        lines.append("")
    elif high_bpm_mode:
        has_high_seg = bool(
            v2 and any(s.segment_type == "high_bpm" and s.mean_bpm >= 300.0 for s in v2.segments)
        )
        if not has_high_seg:
            lines.append(
                "> 提示：本曲未检测到高置信度 ≥300 BPM 超高速脉冲，已回退保留常规 V2 结果；常规曲目建议改用 `analyze_song` 以获得更高常规精度。"
            )
            lines.append("")

    dom_bpm, dom_div, dom_eq = _dominant_mainline_pulse(v2)
    if v2 and v2.is_variable:
        if dom_bpm is not None:
            eq_part = f"（等效 ÷{dom_div} = **{dom_eq:g} BPM**）" if (dom_div and dom_eq) else ""
            raw_part = (
                f"（原始 {len(v2.raw_segments)} 段同脉冲已合并为主线 {len(v2.segments)} 段）"
                if getattr(v2, "raw_segments", None)
                else f"（主线 {len(v2.segments)} 段）"
            )
            lines.append(
                f"主线稳态脉冲 **~{dom_bpm:g} BPM**{eq_part} · **{v2.tempo_mode}**，速度区间 **{v2.bpm_min:g}–{v2.bpm_max:g} BPM**，"
                f"生成 **{len(v2.timing_points)}** 条主线红线{raw_part}。"
            )
        else:
            lines.append(
                f"检测到 **{v2.tempo_mode}**，速度区间 **{v2.bpm_min:g}–{v2.bpm_max:g} BPM**（中位数 {v2.bpm_median:g} BPM），"
                f"共追踪 **{len(v2.beat_times_sec)}** 个拍点，生成 **{len(v2.timing_points)}** 条红线。"
            )
    else:
        lines.append(
            f"**{v1.recommended_bpm:g} BPM**，offset **{v1.offset_ms:.1f} ms**，首个显著起音在 **{v1.first_sound_ms:.1f} ms** 处。"
        )

    sub_parts: list[str] = []
    if v4:
        sub_parts.append(f"拍号 **{v4.meter}**（{v4.swing_label} {v4.swing_ratio_pct:.0f}%，推荐 `{v4.subdivisions.dominant_grid}`）")
        sub_parts.append(f"起音密度均 **{v4.mean_nps}/s** / 峰 **{v4.peak_nps}/s**")
    if v3:
        g0 = v3.top_genres[0]
        sub_parts.append(f"主曲风 **{g0.label}**（{g0.probability * 100:.1f}%），推荐预览点 **{v3.preview_time_ms/1000:.1f}s**")
    if sub_parts:
        lines.append("；".join(sub_parts) + "。")

    lines.append("")
    lines.append("```text")
    if v2 and v2.is_variable:
        if dom_bpm is not None:
            eq_txt = f" (÷{dom_div}={dom_eq:g})" if (dom_div and dom_eq) else ""
            lines.append(
                f"主线脉冲: ~{dom_bpm:g} BPM{eq_txt} · 模式: {v2.tempo_mode} · 区间 {v2.bpm_min:g}–{v2.bpm_max:g} BPM · 主线红线 {len(v2.timing_points)} 条"
            )
        else:
            lines.append(f"模式: {v2.tempo_mode} · 区间 {v2.bpm_min:g}–{v2.bpm_max:g} BPM · 拍点数 {len(v2.beat_times_sec)} · 红线 {len(v2.timing_points)} 条")
    else:
        lines.append(f"{v1.recommended_bpm:g} BPM · offset {v1.offset_ms:.1f} ms · 第一个音 {v1.first_sound_ms:.1f} ms · p85 {v1.p85_ms:.1f} ms")
        lines.append(f"osu! TimingPoint: {v4.chart_exports.osu_timing_points if v4 else v1.osu_timing_point}")
    if v4:
        s = v4.subdivisions
        lines.append(
            f"拍号: {v4.meter} · Swing {v4.swing_ratio_pct:.1f}% ({v4.swing_label}) · "
            f"细分 1/1:{s.whole_1_1_pct}% 1/2:{s.eighth_1_2_pct}% 1/4:{s.sixteenth_1_4_pct}% 1/3:{s.triplet_1_3_pct}% · NPS {v4.mean_nps}/{v4.peak_nps}"
        )
    if v3:
        lines.append(
            f"曲风: {v3.top_genres[0].label} ({v3.top_genres[0].probability*100:.0f}%) / "
            f"{v3.top_genres[1].label} ({v3.top_genres[1].probability*100:.0f}%)"
        )
    q_str = f" · 响度 {quality.lufs_approx:.1f} LUFS · 高频截止 {quality.cutoff_khz:.1f}kHz · 削波 {quality.clipping_pct:.2f}%" if quality else ""
    lines.append(f"音频: {dur_m}:{dur_s:02d} / {info['codec']}" + (f" ({info['bitrate_kbps']} kbps)" if info.get("bitrate_kbps") else "") + q_str)
    lines.append("```")

    if v2 and v2.is_variable:
        lines.extend([
            "",
            "| 时间区间 | 段落类型 | 起止 BPM | 均值 BPM | 拍数 | 段内 p85 (ms) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ])
        for s in v2.segments:
            if s.segment_type == "break":
                seg_label = "停顿过渡 (break)"
            elif getattr(s, "low_confidence", False) or s.p85_ms > 120.0:
                seg_label = f"不可靠(需人工) / {s.segment_type}"
            elif s.segment_type == "high_bpm":
                seg_label = "超高速 (high_bpm)"
            else:
                seg_label = s.segment_type
            if getattr(s, "same_pulse_as_prev", False) and getattr(s, "pulse_ratio_label", ""):
                seg_label = f"{seg_label} · {s.pulse_ratio_label}"
            lines.append(
                f"| {s.start_sec:.2f}s – {s.end_sec:.2f}s | {seg_label} | "
                f"{s.start_bpm:.1f} → {s.end_bpm:.1f} | {s.mean_bpm:.1f} | {s.beat_count} | {s.p85_ms:.1f} |"
            )
    else:
        lines.extend([
            "",
            "| BPM (推荐 / 实测) | 关系 | offset (ms) | 首个音偏差 (ms) | 对齐比 | 自相关 | p85 (ms) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for c in v1.candidates:
            bpm_str = f"**{c.snapped_bpm:g}** ({c.bpm:.2f})" if c.is_recommended else f"{c.snapped_bpm:g} ({c.bpm:.2f})"
            lines.append(
                f"| {bpm_str} | {c.relation} | {c.offset_ms:.1f} | {c.first_onset_diff_ms:+.1f} | "
                f"{c.alignment_ratio:.2f} | {c.autocorr_strength:.3f} | {c.p85_ms:.1f} |"
            )

    if v4 and (v4.burst_sections or v4.triplet_sections):
        lines.append("")
        if v4.burst_sections:
            b_str = " · ".join(f"{int(b.start_sec)}s–{int(b.end_sec)}s (峰 {b.peak_nps}/s)" for b in v4.burst_sections)
            lines.append(f"高密度爆发段：{b_str}")
        if v4.triplet_sections:
            t_str = " · ".join(f"{int(t.start_sec)}s–{int(t.end_sec)}s" for t in v4.triplet_sections)
            lines.append(f"三连音/1/3细分预警段：{t_str}")
        if v4.stop_sections:
            s_str = " · ".join(f"{s.start_sec:.1f}s ({s.duration_ms}ms)" for s in v4.stop_sections[:6])
            lines.append(f"骤停/留白演出点：{s_str}")

    if v3:
        lines.append("")
        lines.append("曲式段落：" + " → ".join(f"{s.label} ({int(s.start_sec)}s)" for s in v3.structure))

    lines.append("")
    lines.append("要点：")
    if primary_source == "v2":
        lines.append(
            "- 主结论来源：**`v2`**（`v1` 仅作为 60–240 BPM 单速常规参考基准，变速/超高速曲请以 `v2` 分段与红线为准）。"
        )
    if quality:
        for n in quality.notes:
            lines.append(f"- {n}")
    if v4:
        for n in v4.notes:
            lines.append(f"- {n}")
    if v3:
        for n in v3.notes:
            lines.append(f"- {n}")
    if v2:
        for n in v2.notes:
            lines.append(f"- {n}")
    for n in v1.notes:
        lines.append(f"- {n}")
    if (not high_bpm_mode) and (not auto_routed_to_high_bpm) and v4 and v4.extratone_sections:
        is_roll, _, _ = _is_buildup_snare_roll(
            v1, v4, float(info.get("duration", 0.0)), v2=v2, probe_mid_top_bpm=probe_mid_top_bpm
        )
        if not is_roll:
            lines.append(
                f"- 检测到强 Extratone / 超高速脉冲（最高 ~{v4.max_extratone_bpm:.0f} BPM），如需获取真实高速段 BPM 与红线，建议改用 `analyze_high_bpm` 工具重新分析。"
            )

    if html_path:
        lines.append(f"\n交互式 HTML 核验台（支持 osu! / Phigros RPE / Malody / StepMania 一键导出）：`{html_path}`")
    return "\n".join(lines)


def _build_json_payload(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult],
    v3: Optional[StyleAnalysisResult],
    v4: Optional[RhythmGameResult],
    quality: Optional[AudioQualityResult],
    high_res: Optional[HighBpmResult] = None,
    auto_routed_to_high_bpm: bool = False,
    probe_mid_top_bpm: Optional[float] = None,
) -> dict:
    primary_source = "v2" if (v2 and v2.is_variable) else "v1"
    dom_bpm, _, _ = _dominant_mainline_pulse(v2)
    if primary_source == "v1":
        headline_bpm = round(float(v1.recommended_bpm), 2)
        headline_source = "v1"
    elif dom_bpm is not None:
        headline_bpm = round(float(dom_bpm), 2)
        headline_source = "v2_mainline_pulse"
    else:
        headline_bpm = round(float(v2.bpm_median), 2) if v2 else round(float(v1.recommended_bpm), 2)
        headline_source = "v2_median" if v2 else "v1"

    v1_dict = v1.to_dict()
    if primary_source == "v2":
        v1_dict["reference_note"] = "v1 仅作为 60–240 BPM 单速常规参考基准；本曲为变速/超高速曲，请以 v2 分段与红线为准。"
    payload = {
        "primary_source": primary_source,
        "headline_bpm": headline_bpm,
        "headline_source": headline_source,
        "auto_routed_to_high_bpm": bool(auto_routed_to_high_bpm),
        "probe_mid_top_bpm": probe_mid_top_bpm,
        "v1": v1_dict,
        "v2": v2.to_dict() if v2 else None,
        "v3": v3.to_dict() if v3 else None,
        "v4": v4.to_dict() if v4 else None,
        "quality": quality.to_dict() if quality else None,
    }
    if high_res is not None:
        payload["high_bpm"] = high_res.to_dict()
    return payload


def _write_json_report(json_out: str, payload: dict) -> None:
    jparent = os.path.dirname(os.path.abspath(json_out))
    if jparent:
        os.makedirs(jparent, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_high_bpm_analysis(
    audio_path: str,
    html_out: str | None = None,
    json_out: str | None = None,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
    enable_v3: bool = True,
    enable_v4: bool = True,
    style_backend: str = "acoustic_heuristic",
    onnx_dir: str | None = None,
    auto_routed_to_high_bpm: bool = False,
    probe_mid_top_bpm: Optional[float] = None,
) -> tuple[
    BpmAnalysisResult,
    VariableTempoResult,
    Optional[StyleAnalysisResult],
    Optional[RhythmGameResult],
    Optional[AudioQualityResult],
    HighBpmResult,
    str | None,
    str | None,
]:
    """Run dedicated 200–3000 BPM high-BPM engine and fuse >= 300 BPM segments into regular V2 base."""
    audio, sr, info = load_audio(audio_path, target_sr=44100)
    audio_22k = audio[::2] if sr > 26000 else audio
    sr_22k = sr // 2 if sr > 26000 else sr
    # High-BPM hybrid mode uses full-precision 500 Hz median-filter HPSS for exact base_v2 segment boundaries
    features = extract_onset_features(audio, sr, target_env_sr=500.0, high_precision=True)
    v1 = analyze_bpm_v1(features, info)
    base_v2 = analyze_variable_tempo_v2(features, info)
    dual_envs = compute_dual_band_envelopes(audio, sr=sr)
    high_res = analyze_high_bpm(
        audio=audio,
        sr=sr,
        audio_info=info,
        dual_envelopes=dual_envs,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
    )
    v2 = fuse_high_bpm_into_v2(
        base_v2,
        high_res,
        info.duration,
        override_min_bpm=300.0,
        dual_envelopes=dual_envs,
    )
    _reconcile_steady_octave_v2(v1, v2)
    _sync_steady_v2_to_v1(v1, v2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_v3 = (
            pool.submit(
                analyze_style_v3, audio_22k, sr_22k, features, info, v1, v2=v2, backend=style_backend, onnx_model_dir=onnx_dir
            )
            if enable_v3
            else None
        )
        fut_v4 = (
            pool.submit(analyze_rhythm_game_v4, features, info, v1, v2=v2, audio=audio_22k, sr=sr_22k)
            if enable_v4
            else None
        )
        fut_q = pool.submit(analyze_audio_quality, audio, sr, info)
        v3 = fut_v3.result() if fut_v3 is not None else None
        v4 = fut_v4.result() if fut_v4 is not None else None
        quality = fut_q.result()

    if html_out:
        generate_html_report(v1, html_out, v2_result=v2, v3_result=v3, v4_result=v4, quality_result=quality)
    if json_out:
        _write_json_report(
            json_out,
            _build_json_payload(
                v1,
                v2,
                v3,
                v4,
                quality,
                high_res=high_res,
                auto_routed_to_high_bpm=auto_routed_to_high_bpm,
                probe_mid_top_bpm=probe_mid_top_bpm,
            ),
        )
    return v1, v2, v3, v4, quality, high_res, html_out, json_out


def run_analysis_ex(
    audio_path: str,
    html_out: str | None = None,
    json_out: str | None = None,
    enable_v2: bool = True,
    enable_v3: bool = True,
    enable_v4: bool = True,
    style_backend: str = "acoustic_heuristic",
    onnx_dir: str | None = None,
    high_bpm: bool = False,
    auto_high_bpm: bool = True,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
) -> dict:
    """Extended analysis runner with built-in midband modulation auto-routing to high-BPM hybrid pipeline."""
    if high_bpm:
        v1, v2, v3, v4, quality, high_res, html_p, json_p = run_high_bpm_analysis(
            audio_path,
            html_out=html_out,
            json_out=json_out,
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            enable_v3=enable_v3,
            enable_v4=enable_v4,
            style_backend=style_backend,
            onnx_dir=onnx_dir,
        )
        return {
            "v1": v1,
            "v2": v2,
            "v3": v3,
            "v4": v4,
            "quality": quality,
            "high_bpm": high_res,
            "primary_source": "v2" if (v2 and v2.is_variable) else "v1",
            "auto_routed_to_high_bpm": False,
            "probe_mid_top_bpm": None,
            "html_out": html_p,
            "json_out": json_p,
        }

    audio, sr, info = load_audio(audio_path, target_sr=44100)
    audio_22k = audio[::2] if sr > 26000 else audio
    sr_22k = sr // 2 if sr > 26000 else sr
    features = extract_onset_features(audio_22k, sr_22k, target_env_sr=250.0)
    v1 = analyze_bpm_v1(features, info)
    v2 = analyze_variable_tempo_v2(features, info) if enable_v2 else None

    auto_routed = False
    probe_mid_top_bpm: Optional[float] = None
    high_res: Optional[HighBpmResult] = None
    v4: Optional[RhythmGameResult] = None

    if auto_high_bpm and enable_v2:
        probe = probe_midband_modulation(audio, sr)
        probe_mid_top_bpm = probe["mid_top_bpm"]

        if probe_mid_top_bpm >= 900.0:
            # Direct automatic upgrade to high-BPM hybrid pipeline with high-precision 500 Hz base_v2
            hp_features = extract_onset_features(audio, sr, target_env_sr=500.0, high_precision=True)
            base_v2_hp = analyze_variable_tempo_v2(hp_features, info)
            dual_envs = compute_dual_band_envelopes(audio, sr=sr)
            high_res = analyze_high_bpm(
                audio=audio,
                sr=sr,
                audio_info=info,
                dual_envelopes=dual_envs,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
            )
            v2 = fuse_high_bpm_into_v2(
                base_v2_hp,
                high_res,
                info.duration,
                override_min_bpm=300.0,
                dual_envelopes=dual_envs,
            )
            features = hp_features
            auto_routed = True
        else:
            # Run V4 once; upgrade if V4 detects real Extratone pulses (>=950 BPM),
            # or if probe is in the 700–900 BPM buffer zone with low V1 confidence.
            # Intercept short EDM pre-drop 32nd-note snare rolls (×4 / ×8 of a high-confidence steady V1 BPM).
            v4 = analyze_rhythm_game_v4(features, info, v1, v2=v2, audio=audio_22k, sr=sr_22k) if enable_v4 else None
            has_extratone = bool(v4 and v4.extratone_sections)
            in_buffer_low_conf = (probe_mid_top_bpm >= 700.0) and (v1.confidence == "低")

            should_upgrade = False
            if in_buffer_low_conf:
                should_upgrade = True
            elif has_extratone:
                is_roll, roll_dur, roll_peak_bpm = _is_buildup_snare_roll(
                    v1, v4, float(info.duration), v2=v2, probe_mid_top_bpm=probe_mid_top_bpm
                )
                if is_roll:
                    v4.notes.append(
                        f"检测到短时滚奏（~{roll_peak_bpm:.0f} BPM，累计 {roll_dur:.1f}s，主速整倍滚奏），"
                        "已判定为常规恒速曲 Build-up 段落，未升级高速管线。"
                    )
                else:
                    should_upgrade = True

            if should_upgrade:
                hp_features = extract_onset_features(audio, sr, target_env_sr=500.0, high_precision=True)
                base_v2_hp = analyze_variable_tempo_v2(hp_features, info)
                dual_envs = compute_dual_band_envelopes(audio, sr=sr)
                high_res = analyze_high_bpm(
                    audio=audio,
                    sr=sr,
                    audio_info=info,
                    dual_envelopes=dual_envs,
                    min_bpm=min_bpm,
                    max_bpm=max_bpm,
                )
                v2 = fuse_high_bpm_into_v2(
                    base_v2_hp,
                    high_res,
                    info.duration,
                    override_min_bpm=300.0,
                    dual_envelopes=dual_envs,
                )
                features = hp_features
                auto_routed = True
                v4 = None  # Recompute V4 below with the fused high-BPM V2 redlines

    reconciled = _reconcile_steady_octave_v2(v1, v2)
    _sync_steady_v2_to_v1(v1, v2)
    if reconciled and v4 is not None:
        v4.chart_exports = _build_chart_exports(v1, v2, v4.meter_numerator)

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_v3 = (
            pool.submit(
                analyze_style_v3, audio_22k, sr_22k, features, info, v1, v2=v2, backend=style_backend, onnx_model_dir=onnx_dir
            )
            if enable_v3
            else None
        )
        fut_v4 = (
            pool.submit(analyze_rhythm_game_v4, features, info, v1, v2=v2, audio=audio_22k, sr=sr_22k)
            if (v4 is None and enable_v4)
            else None
        )
        fut_q = pool.submit(analyze_audio_quality, audio, sr, info)
        v3 = fut_v3.result() if fut_v3 is not None else None
        if fut_v4 is not None:
            v4 = fut_v4.result()
        quality = fut_q.result()

    if html_out:
        generate_html_report(v1, html_out, v2_result=v2, v3_result=v3, v4_result=v4, quality_result=quality)
    if json_out:
        _write_json_report(
            json_out,
            _build_json_payload(
                v1,
                v2,
                v3,
                v4,
                quality,
                high_res=high_res,
                auto_routed_to_high_bpm=auto_routed,
                probe_mid_top_bpm=probe_mid_top_bpm,
            ),
        )

    return {
        "v1": v1,
        "v2": v2,
        "v3": v3,
        "v4": v4,
        "quality": quality,
        "high_bpm": high_res,
        "primary_source": "v2" if (v2 and v2.is_variable) else "v1",
        "auto_routed_to_high_bpm": auto_routed,
        "probe_mid_top_bpm": probe_mid_top_bpm,
        "html_out": html_out,
        "json_out": json_out,
    }


def run_analysis(
    audio_path: str,
    html_out: str | None = None,
    json_out: str | None = None,
    enable_v2: bool = True,
    enable_v3: bool = True,
    enable_v4: bool = True,
    style_backend: str = "acoustic_heuristic",
    onnx_dir: str | None = None,
    high_bpm: bool = False,
    auto_high_bpm: bool = True,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
) -> tuple[
    BpmAnalysisResult,
    Optional[VariableTempoResult],
    Optional[StyleAnalysisResult],
    Optional[RhythmGameResult],
    Optional[AudioQualityResult],
    str | None,
    str | None,
]:
    res = run_analysis_ex(
        audio_path,
        html_out=html_out,
        json_out=json_out,
        enable_v2=enable_v2,
        enable_v3=enable_v3,
        enable_v4=enable_v4,
        style_backend=style_backend,
        onnx_dir=onnx_dir,
        high_bpm=high_bpm,
        auto_high_bpm=auto_high_bpm,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
    )
    return (
        res["v1"],
        res["v2"],
        res["v3"],
        res["v4"],
        res["quality"],
        res["html_out"],
        res["json_out"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Song Analyzer V4 - 恒速/变速 BPM、曲风、调性与音游制谱全维引擎")
    parser.add_argument("audio", help="音频文件路径（支持 mp3/wav/ogg/flac/m4a/opus 等）")
    parser.add_argument("--html", nargs="?", const="AUTO", default=None, help="输出离线交互式 HTML 报告路径")
    parser.add_argument("--json", nargs="?", const="AUTO", default=None, help="输出 JSON 报告路径")
    parser.add_argument("--no-v2", action="store_true", help="跳过 V2 变速逐拍追踪")
    parser.add_argument("--no-v3", action="store_true", help="跳过 V3 曲风/调性/曲式分析")
    parser.add_argument("--no-v4", action="store_true", help="跳过 V4 音游向分析（拍号/Swing/细分/NPS）")
    parser.add_argument("--style-backend", default="acoustic_heuristic", choices=["acoustic_heuristic", "essentia_onnx"])
    parser.add_argument("--onnx-dir", default=None, help="当使用 essentia_onnx 后端时的模型权重目录")
    parser.add_argument("--high-bpm", action="store_true", help="强制启用 200–3000 BPM 超高速引擎（Speedcore / Extratone / 混合整活曲）")
    parser.add_argument("--no-auto-high-bpm", action="store_true", help="关闭常规模式下的中频调制谱自动分流探针")
    parser.add_argument("--min-bpm", type=float, default=200.0, help="超高速引擎搜索下限 BPM（默认 200）")
    parser.add_argument("--max-bpm", type=float, default=3000.0, help="超高速引擎搜索上限 BPM（默认 3000）")
    parser.add_argument("--print-json", action="store_true", help="直接向 stdout 打印 JSON 结果")
    args = parser.parse_args(argv)

    stem = os.path.splitext(args.audio)[0]
    html_out = f"{stem}-analysis.html" if args.html == "AUTO" else args.html
    json_out = f"{stem}-analysis.json" if args.json == "AUTO" else args.json

    res = run_analysis_ex(
        args.audio,
        html_out=html_out,
        json_out=json_out,
        enable_v2=not args.no_v2,
        enable_v3=not args.no_v3,
        enable_v4=not args.no_v4,
        style_backend=args.style_backend,
        onnx_dir=args.onnx_dir,
        high_bpm=args.high_bpm,
        auto_high_bpm=not args.no_auto_high_bpm,
        min_bpm=args.min_bpm,
        max_bpm=args.max_bpm,
    )
    v1, v2, v3, v4, quality = res["v1"], res["v2"], res["v3"], res["v4"], res["quality"]
    high_res = res["high_bpm"]
    html_path = res["html_out"]

    if args.print_json:
        payload = _build_json_payload(
            v1,
            v2,
            v3,
            v4,
            quality,
            high_res=high_res,
            auto_routed_to_high_bpm=res["auto_routed_to_high_bpm"],
            probe_mid_top_bpm=res["probe_mid_top_bpm"],
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            format_markdown_summary(
                v1,
                v2=v2,
                v3=v3,
                v4=v4,
                quality=quality,
                html_path=html_path,
                high_bpm_mode=args.high_bpm,
                auto_routed_to_high_bpm=res["auto_routed_to_high_bpm"],
                probe_mid_top_bpm=res["probe_mid_top_bpm"],
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
