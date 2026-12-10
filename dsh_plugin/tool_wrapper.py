"""DeepSeek Harness (DSH) Plugin Tool Wrapper for Song Analyzer V4 Complete."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from song_analyzer.cli import run_analysis, format_markdown_summary


def dsh_analyze_song(
    audio_path: str,
    output_dir: str | None = None,
    enable_v2: bool = True,
    enable_v3: bool = True,
    enable_v4: bool = True,
) -> dict:
    """
    DSH tool handler: runs V1 steady BPM + V2 variable tempo + V3 style/key/structure + V4 rhythm-game suite,
    generates a self-contained offline HTML workbench, and returns structured metrics + Markdown summary.
    """
    out_dir = output_dir or os.path.dirname(os.path.abspath(audio_path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    html_path = os.path.join(out_dir, f"{stem}-analysis.html")
    json_path = os.path.join(out_dir, f"{stem}-analysis.json")

    v1, v2, v3, v4, quality, _, _ = run_analysis(
        audio_path,
        html_out=html_path,
        json_out=json_path,
        enable_v2=enable_v2,
        enable_v3=enable_v3,
        enable_v4=enable_v4,
    )
    summary_md = format_markdown_summary(v1, v2=v2, v3=v3, v4=v4, quality=quality, html_path=html_path)

    metrics = {
        "is_variable_tempo": bool(v2 and v2.is_variable),
        "tempo_mode": v2.tempo_mode if v2 else v1.verdict,
        "recommended_bpm": v1.recommended_bpm,
        "offset_ms": v1.offset_ms,
        "first_sound_ms": v1.first_sound_ms,
        "confidence": v1.confidence,
        "p85_ms": v1.p85_ms,
    }
    if v2 and v2.is_variable:
        metrics.update(
            {
                "bpm_min": v2.bpm_min,
                "bpm_max": v2.bpm_max,
                "bpm_median": v2.bpm_median,
                "tracked_beats": len(v2.beat_times_sec),
                "timing_point_count": len(v2.timing_points),
                "ramp_r2": v2.ramp_model.r2 if v2.ramp_model else None,
            }
        )
    if v3:
        metrics.update(
            {
                "top_genre": v3.top_genres[0].label if v3.top_genres else None,
                "preview_time_ms": v3.preview_time_ms,
            }
        )
    if v4:
        metrics.update(
            {
                "meter": v4.meter,
                "swing_ratio_pct": v4.swing_ratio_pct,
                "swing_label": v4.swing_label,
                "dominant_grid": v4.subdivisions.dominant_grid,
                "mean_nps": v4.mean_nps,
                "peak_nps": v4.peak_nps,
                "burst_count": len(v4.burst_sections),
                "triplet_section_count": len(v4.triplet_sections),
                "stop_count": len(v4.stop_sections),
            }
        )

    if quality:
        metrics.update({
            "cutoff_khz": quality.cutoff_khz,
            "lufs_approx": quality.lufs_approx,
            "sample_peak_dbfs": quality.sample_peak_dbfs,
            "clipping_pct": quality.clipping_pct,
        })

    return {
        "ok": True,
        "summary_markdown": summary_md,
        "html_report_path": html_path,
        "json_report_path": json_path,
        "metrics": metrics,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tool_wrapper.py <audio_path> [output_dir]", file=sys.stderr)
        sys.exit(1)
    audio = sys.argv[1]
    out_d = sys.argv[2] if len(sys.argv) > 2 else None
    payload = dsh_analyze_song(audio, out_d)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
