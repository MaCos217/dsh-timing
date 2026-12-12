"""CLI entrypoint for Song Analyzer V4 (Steady BPM + Variable Tempo + Style/Key + Rhythm-Game Suite)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from .audio_io import load_audio
from .bpm_v1 import analyze_bpm_v1, BpmAnalysisResult
from .high_bpm import analyze_high_bpm, compute_dual_band_envelopes, fuse_high_bpm_into_v2, HighBpmResult
from .hpss import extract_onset_features
from .report_html import generate_html_report
from .rhythm_v4 import analyze_rhythm_game_v4, RhythmGameResult
from .style_v3 import analyze_style_v3, StyleAnalysisResult
from .tempo_v2 import analyze_variable_tempo_v2, VariableTempoResult
from .quality_check import analyze_audio_quality, AudioQualityResult


def format_markdown_summary(
    v1: BpmAnalysisResult,
    v2: Optional[VariableTempoResult] = None,
    v3: Optional[StyleAnalysisResult] = None,
    v4: Optional[RhythmGameResult] = None,
    quality: Optional[AudioQualityResult] = None,
    html_path: str | None = None,
    high_bpm_mode: bool = False,
) -> str:
    info = v1.audio_info
    dur_m = int(info["duration"] // 60)
    dur_s = int(info["duration"] % 60)
    lines: list[str] = []

    if high_bpm_mode:
        has_high_seg = bool(
            v2 and any(s.segment_type == "high_bpm" and s.mean_bpm >= 300.0 for s in v2.segments)
        )
        if not has_high_seg:
            lines.append(
                "> 提示：本曲未检测到高置信度 ≥300 BPM 超高速脉冲，已回退保留常规 V2 结果；常规曲目建议改用 `analyze_song` 以获得更高常规精度。"
            )
            lines.append("")

    if v2 and v2.is_variable:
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
    if (not high_bpm_mode) and v4 and v4.extratone_sections:
        lines.append(
            f"- 检测到强 Extratone / 超高速脉冲（最高 ~{v4.max_extratone_bpm:.0f} BPM），如需获取真实高速段 BPM 与红线，建议改用 `analyze_high_bpm` 工具重新分析。"
        )

    if html_path:
        lines.append(f"\n交互式 HTML 核验台（支持 osu! / Phigros RPE / Malody / StepMania 一键导出）：`{html_path}`")
    return "\n".join(lines)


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
    features = extract_onset_features(audio, sr, target_env_sr=500.0)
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
    v3 = (
        analyze_style_v3(audio, sr, features, info, v1, v2=v2, backend=style_backend, onnx_model_dir=onnx_dir)
        if enable_v3
        else None
    )
    v4 = analyze_rhythm_game_v4(features, info, v1, v2=v2, audio=audio, sr=sr) if enable_v4 else None
    quality = analyze_audio_quality(audio, sr, info)

    if html_out:
        generate_html_report(v1, html_out, v2_result=v2, v3_result=v3, v4_result=v4, quality_result=quality)
    if json_out:
        jparent = os.path.dirname(os.path.abspath(json_out))
        if jparent:
            os.makedirs(jparent, exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "v1": v1.to_dict(),
                    "v2": v2.to_dict() if v2 else None,
                    "v3": v3.to_dict() if v3 else None,
                    "v4": v4.to_dict() if v4 else None,
                    "quality": quality.to_dict() if quality else None,
                    "high_bpm": high_res.to_dict(),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    return v1, v2, v3, v4, quality, high_res, html_out, json_out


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
    if high_bpm:
        v1, v2, v3, v4, quality, _, html_p, json_p = run_high_bpm_analysis(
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
        return v1, v2, v3, v4, quality, html_p, json_p

    audio, sr, info = load_audio(audio_path, target_sr=44100)
    features = extract_onset_features(audio, sr, target_env_sr=500.0)
    v1 = analyze_bpm_v1(features, info)
    v2 = analyze_variable_tempo_v2(features, info) if enable_v2 else None
    v3 = (
        analyze_style_v3(audio, sr, features, info, v1, v2=v2, backend=style_backend, onnx_model_dir=onnx_dir)
        if enable_v3
        else None
    )
    v4 = analyze_rhythm_game_v4(features, info, v1, v2=v2, audio=audio, sr=sr) if enable_v4 else None
    quality = analyze_audio_quality(audio, sr, info)

    if html_out:
        generate_html_report(v1, html_out, v2_result=v2, v3_result=v3, v4_result=v4, quality_result=quality)
    if json_out:
        jparent = os.path.dirname(os.path.abspath(json_out))
        if jparent:
            os.makedirs(jparent, exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "v1": v1.to_dict(),
                    "v2": v2.to_dict() if v2 else None,
                    "v3": v3.to_dict() if v3 else None,
                    "v4": v4.to_dict() if v4 else None,
                    "quality": quality.to_dict() if quality else None,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    return v1, v2, v3, v4, quality, html_out, json_out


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
    parser.add_argument("--high-bpm", action="store_true", help="启用 200–3000 BPM 超高速引擎（Speedcore / Extratone / 混合整活曲）")
    parser.add_argument("--min-bpm", type=float, default=200.0, help="超高速引擎搜索下限 BPM（默认 200）")
    parser.add_argument("--max-bpm", type=float, default=3000.0, help="超高速引擎搜索上限 BPM（默认 3000）")
    parser.add_argument("--print-json", action="store_true", help="直接向 stdout 打印 JSON 结果")
    args = parser.parse_args(argv)

    stem = os.path.splitext(args.audio)[0]
    html_out = f"{stem}-analysis.html" if args.html == "AUTO" else args.html
    json_out = f"{stem}-analysis.json" if args.json == "AUTO" else args.json

    high_res: Optional[HighBpmResult] = None
    if args.high_bpm:
        v1, v2, v3, v4, quality, high_res, html_path, _ = run_high_bpm_analysis(
            args.audio,
            html_out=html_out,
            json_out=json_out,
            min_bpm=args.min_bpm,
            max_bpm=args.max_bpm,
            enable_v3=not args.no_v3,
            enable_v4=not args.no_v4,
            style_backend=args.style_backend,
            onnx_dir=args.onnx_dir,
        )
    else:
        v1, v2, v3, v4, quality, html_path, _ = run_analysis(
            args.audio,
            html_out=html_out,
            json_out=json_out,
            enable_v2=not args.no_v2,
            enable_v3=not args.no_v3,
            enable_v4=not args.no_v4,
            style_backend=args.style_backend,
            onnx_dir=args.onnx_dir,
        )

    if args.print_json:
        payload = {
            "v1": v1.to_dict(),
            "v2": v2.to_dict() if v2 else None,
            "v3": v3.to_dict() if v3 else None,
            "v4": v4.to_dict() if v4 else None,
            "quality": quality.to_dict() if quality else None,
        }
        if high_res is not None:
            payload["high_bpm"] = high_res.to_dict()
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
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
