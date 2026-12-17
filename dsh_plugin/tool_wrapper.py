"""DeepSeek Harness (DSH) Plugin Tool Wrapper for Song Analyzer V4 Complete."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from song_analyzer.cli import (
    _dominant_mainline_pulse,
    format_markdown_summary,
    run_analysis_ex,
    run_high_bpm_analysis,
)


def _build_metrics(
    v1,
    v2,
    v3,
    v4,
    quality,
    high_res=None,
    auto_routed_to_high_bpm: bool = False,
    probe_mid_top_bpm: float | None = None,
) -> dict:
    primary_source = "v2" if (v2 and v2.is_variable) else "v1"
    metrics = {
        "primary_source": primary_source,
        "auto_routed_to_high_bpm": bool(auto_routed_to_high_bpm),
        "probe_mid_top_bpm": probe_mid_top_bpm,
        "is_variable_tempo": bool(v2 and v2.is_variable),
        "tempo_mode": v2.tempo_mode if v2 else v1.verdict,
        "recommended_bpm": v1.recommended_bpm,
        "offset_ms": v1.offset_ms,
        "first_sound_ms": v1.first_sound_ms,
        "confidence": v1.confidence,
        "p85_ms": v1.p85_ms,
    }
    if v2 and v2.is_variable:
        dom_bpm, dom_div, dom_eq = _dominant_mainline_pulse(v2)
        metrics.update(
            {
                "bpm_min": v2.bpm_min,
                "bpm_max": v2.bpm_max,
                "bpm_median": v2.bpm_median,
                "tracked_beats": len(v2.beat_times_sec),
                "timing_point_count": len(v2.timing_points),
                "segment_count": len(v2.segments),
                "raw_segment_count": len(v2.raw_segments) if getattr(v2, "raw_segments", None) else len(v2.segments),
                "dominant_mainline_bpm": dom_bpm,
                "equivalent_conventional_bpm": dom_eq,
                "equivalent_divisor": dom_div,
                "ramp_r2": v2.ramp_model.r2 if v2.ramp_model else None,
            }
        )
    if high_res is not None:
        metrics.update(
            {
                "high_bpm_mode": True,
                "high_bpm_min": high_res.min_bpm,
                "high_bpm_max": high_res.max_bpm,
                "high_bpm_peak": high_res.peak_bpm,
                "high_bpm_dominant": high_res.dominant_bpm,
                "high_bpm_segment_count": len(high_res.segments),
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
    return metrics


def dsh_analyze_song(
    audio_path: str,
    output_dir: str | None = None,
    enable_v2: bool = True,
    enable_v3: bool = True,
    enable_v4: bool = True,
    auto_high_bpm: bool = True,
) -> dict:
    """
    DSH tool handler: runs V1 steady BPM + V2 variable tempo + V3 style/key/structure + V4 rhythm-game suite,
    with built-in midband modulation auto-routing to the high-BPM hybrid pipeline when ultra-high BPM is detected.
    """
    out_dir = output_dir or os.path.dirname(os.path.abspath(audio_path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    html_path = os.path.join(out_dir, f"{stem}-analysis.html")
    json_path = os.path.join(out_dir, f"{stem}-analysis.json")

    res = run_analysis_ex(
        audio_path,
        html_out=html_path,
        json_out=json_path,
        enable_v2=enable_v2,
        enable_v3=enable_v3,
        enable_v4=enable_v4,
        auto_high_bpm=auto_high_bpm,
    )
    v1, v2, v3, v4, quality = res["v1"], res["v2"], res["v3"], res["v4"], res["quality"]
    high_res = res["high_bpm"]
    summary_md = format_markdown_summary(
        v1,
        v2=v2,
        v3=v3,
        v4=v4,
        quality=quality,
        html_path=html_path,
        high_bpm_mode=False,
        auto_routed_to_high_bpm=res["auto_routed_to_high_bpm"],
        probe_mid_top_bpm=res["probe_mid_top_bpm"],
    )
    metrics = _build_metrics(
        v1,
        v2,
        v3,
        v4,
        quality,
        high_res=high_res,
        auto_routed_to_high_bpm=res["auto_routed_to_high_bpm"],
        probe_mid_top_bpm=res["probe_mid_top_bpm"],
    )

    return {
        "ok": True,
        "primary_source": res["primary_source"],
        "auto_routed_to_high_bpm": res["auto_routed_to_high_bpm"],
        "probe_mid_top_bpm": res["probe_mid_top_bpm"],
        "summary_markdown": summary_md,
        "html_report_path": html_path,
        "json_report_path": json_path,
        "metrics": metrics,
    }


def dsh_analyze_high_bpm(
    audio_path: str,
    output_dir: str | None = None,
    min_bpm: float = 200.0,
    max_bpm: float = 3000.0,
) -> dict:
    """
    DSH tool handler for 200–3000 BPM Speedcore / Splittercore / Extratone / Hybrid tracks.
    Fuses high-confidence >= 300 BPM segments into the regular V2 base, exports all 4 rhythm-game
    formats + offline HTML workbench, and returns the exact same JSON structure as dsh_analyze_song.
    """
    out_dir = output_dir or os.path.dirname(os.path.abspath(audio_path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    html_path = os.path.join(out_dir, f"{stem}-highbpm-analysis.html")
    json_path = os.path.join(out_dir, f"{stem}-highbpm-analysis.json")

    v1, v2, v3, v4, quality, high_res, _, _ = run_high_bpm_analysis(
        audio_path,
        html_out=html_path,
        json_out=json_path,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
    )
    summary_md = format_markdown_summary(
        v1, v2=v2, v3=v3, v4=v4, quality=quality, html_path=html_path, high_bpm_mode=True
    )
    metrics = _build_metrics(v1, v2, v3, v4, quality, high_res=high_res)
    primary_source = "v2" if (v2 and v2.is_variable) else "v1"

    return {
        "ok": True,
        "primary_source": primary_source,
        "auto_routed_to_high_bpm": False,
        "probe_mid_top_bpm": None,
        "summary_markdown": summary_md,
        "html_report_path": html_path,
        "json_report_path": json_path,
        "metrics": metrics,
    }


def _run_worker_loop() -> int:
    """Persistent stdin/stdout JSON-line worker mode to eliminate per-call Python cold startup."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "ping":
                resp = {"ok": True, "pong": True}
            elif req.get("high_bpm"):
                resp = dsh_analyze_high_bpm(
                    req["audio_path"],
                    req.get("output_dir"),
                    min_bpm=float(req.get("min_bpm", 200.0)),
                    max_bpm=float(req.get("max_bpm", 3000.0)),
                )
            else:
                resp = dsh_analyze_song(
                    req["audio_path"],
                    req.get("output_dir"),
                    auto_high_bpm=bool(req.get("auto_high_bpm", True)),
                )
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DSH Tool Wrapper for Song Analyzer")
    parser.add_argument("audio_path", nargs="?", default=None, help="Audio file path")
    parser.add_argument("output_dir", nargs="?", default=None, help="Optional output directory")
    parser.add_argument("--worker", action="store_true", help="Run as persistent JSON-line stdin/stdout worker")
    parser.add_argument("--high-bpm", action="store_true", help="Force 200–3000 BPM high-BPM engine")
    parser.add_argument("--no-auto-high-bpm", action="store_true", help="Disable auto high-BPM routing probe")
    parser.add_argument("--min-bpm", type=float, default=200.0, help="Min BPM for high-BPM search (default 200)")
    parser.add_argument("--max-bpm", type=float, default=3000.0, help="Max BPM for high-BPM search (default 3000)")
    args = parser.parse_args()

    if args.worker:
        sys.exit(_run_worker_loop())

    if not args.audio_path:
        parser.error("the following arguments are required: audio_path")

    if args.high_bpm:
        payload = dsh_analyze_high_bpm(
            args.audio_path,
            args.output_dir,
            min_bpm=args.min_bpm,
            max_bpm=args.max_bpm,
        )
    else:
        payload = dsh_analyze_song(
            args.audio_path,
            args.output_dir,
            auto_high_bpm=not args.no_auto_high_bpm,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
