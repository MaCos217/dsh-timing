"""Single-file offline interactive HTML workbench (V4 Complete: BPM + Variable Tempo + Style/Key + Rhythm-Game Suite)."""

from __future__ import annotations

import html
import json
import os
from typing import Optional

from .bpm_v1 import BpmAnalysisResult
from .rhythm_v4 import RhythmGameResult
from .quality_check import AudioQualityResult
from .style_v3 import StyleAnalysisResult
from .tempo_v2 import VariableTempoResult


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ - 歌曲全维分析与音游制谱核验台 (V4)</title>
<style>
  :root {
    --bg: #070910;
    --bg-well: #0a0d16;
    --surface: #0f1320;
    --surface-2: #141a2b;
    --surface-3: #1b2338;
    --line: #1e263c;
    --line-2: #2c3654;
    --line-hi: #41507a;
    --text: #edf1fa;
    --text-2: #b5bfd7;
    --muted: #7a85a3;
    --blue: #5b82ff;
    --violet: #a78bfa;
    --cyan: #22d3ee;
    --mint: #4df0b8;
    --amber: #ffb547;
    --coral: #ff4d6d;
    --pink: #ff66d9;
    --grad: linear-gradient(95deg, #5b82ff 0%, #a78bfa 52%, #22d3ee 100%);
    --grad-v: linear-gradient(180deg, #5b82ff 0%, #a78bfa 52%, #22d3ee 100%);
    --glow: 0 0 0 1px rgba(120, 144, 255, 0.55), 0 0 14px -3px rgba(91, 130, 255, 0.52);
    --radius: 12px;
    --radius-sm: 7px;
    --sans: "Inter", "Segoe UI Variable Text", "Segoe UI", -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei UI", "Noto Sans CJK SC", sans-serif;
    --mono: "JetBrains Mono", "Cascadia Code", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
    --spark: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M12 1C12.85 7.55 16.45 11.15 23 12C16.45 12.85 12.85 16.45 12 23C11.15 16.45 7.55 12.85 1 12C7.55 11.15 11.15 7.55 12 1Z'/%3E%3C/svg%3E");
    --chev: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M9 6l6 6-6 6'/%3E%3C/svg%3E");
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  html { color-scheme: dark; }
  body {
    margin: 0;
    padding: 14px 24px 32px;
    background:
      radial-gradient(960px 320px at 8% -12%, rgba(91, 130, 255, 0.09), transparent 62%),
      radial-gradient(840px 300px at 94% -10%, rgba(34, 211, 238, 0.055), transparent 60%),
      radial-gradient(rgba(148, 168, 232, 0.045) 1px, transparent 1px),
      var(--bg);
    background-size: auto, auto, 24px 24px, auto;
    background-attachment: fixed;
    color: var(--text);
    font: 13.5px/1.5 var(--sans);
    -webkit-font-smoothing: antialiased;
  }
  ::selection { background: rgba(167, 139, 250, 0.34); color: #fff; }
  .app { max-width: 1640px; margin: 0 auto; display: flex; flex-direction: column; gap: 11px; }
  .meta { color: var(--muted); font-size: 12px; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .meta strong { color: var(--text-2); }
  .link { color: #c4b5fd; cursor: pointer; border-bottom: 1px dashed rgba(196, 181, 253, 0.45); transition: color 0.15s, border-color 0.15s; }
  .link:hover { color: #e2d9ff; border-bottom-color: rgba(226, 217, 255, 0.75); }
  .svg-ico { width: 14px; height: 14px; flex: none; display: inline-block; vertical-align: middle; }

  /* ---------- Top Header ---------- */
  .topbar {
    position: relative;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px 18px;
    padding: 10px 15px;
    background: linear-gradient(180deg, rgba(20, 26, 43, 0.92), rgba(14, 18, 31, 0.94));
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: 0 10px 28px -22px rgba(0, 0, 0, 0.85);
  }
  .topbar::before {
    content: ""; position: absolute; left: 18px; right: 18px; top: -1px; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(91, 130, 255, 0.55) 18%, rgba(167, 139, 250, 0.45) 50%, rgba(34, 211, 238, 0.5) 82%, transparent);
    pointer-events: none;
  }
  .brand { display: flex; align-items: center; gap: 12px; min-width: 0; flex: 1 1 380px; }
  .brand-badge {
    width: 34px; height: 34px; flex: none; border-radius: 9px;
    display: grid; place-items: center;
    background: linear-gradient(150deg, #171e35, #0c101d) padding-box,
                linear-gradient(135deg, rgba(91, 130, 255, 0.75), rgba(167, 139, 250, 0.65), rgba(34, 211, 238, 0.75)) border-box;
    border: 1px solid transparent;
    box-shadow: 0 0 18px -6px rgba(107, 136, 255, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  .brand-mark { width: 20px; height: 20px; filter: drop-shadow(0 0 6px rgba(139, 155, 255, 0.55)); }
  .brand-text { min-width: 0; }
  .eyebrow {
    display: flex; align-items: center; gap: 6px;
    font-size: 10px; font-weight: 650; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted);
  }
  .eyebrow .sep { opacity: 0.4; }
  .ver {
    font-family: var(--mono); letter-spacing: 0.04em; padding: 1px 6px; line-height: 14px; border-radius: 4px;
    background: rgba(167, 139, 250, 0.10);
    border: 1px solid rgba(167, 139, 250, 0.38); color: #cfc3ff; font-size: 9.5px;
  }
  .topbar h1 {
    margin: 2px 0 0; font-size: 17.5px; font-weight: 650; letter-spacing: -0.015em; line-height: 1.25;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text);
  }
  .top-meta { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; height: 26px; padding: 0 10px; border-radius: 999px;
    background: var(--bg-well); border: 1px solid var(--line-2); color: var(--text-2);
    font: 11.5px/1 var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  .chip .svg-ico { width: 12px; height: 12px; color: var(--cyan); opacity: 0.85; }
  .chip.genre {
    font-family: var(--sans); font-weight: 550; color: #eae4ff;
    border: 1px solid transparent;
    background: linear-gradient(95deg, rgba(24, 30, 56, 0.95), rgba(20, 26, 46, 0.95)) padding-box,
                linear-gradient(95deg, rgba(91, 130, 255, 0.55), rgba(167, 139, 250, 0.65), rgba(34, 211, 238, 0.5)) border-box;
    box-shadow: 0 0 14px -6px rgba(167, 139, 250, 0.7);
  }
  .chip.genre::before, .spark-ico {
    content: ""; width: 10px; height: 10px; flex: none; background: var(--grad);
    -webkit-mask: var(--spark) center / contain no-repeat; mask: var(--spark) center / contain no-repeat;
  }

  /* ---------- KPI Strip ---------- */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .kpi {
    position: relative; padding: 9px 14px 10px; min-width: 0;
    background: linear-gradient(180deg, rgba(19, 24, 39, 0.92), var(--surface) 75%);
    transition: background 0.15s;
  }
  .kpi .label {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    font-size: 10.5px; font-weight: 550; color: var(--muted); letter-spacing: 0.04em;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi .val {
    margin-top: 3px; font: 650 20.5px/1.2 var(--mono); font-variant-numeric: tabular-nums;
    color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    letter-spacing: -0.02em;
  }
  .kpi .unit { font-size: 11px; font-weight: 500; color: var(--muted); margin-left: 5px; letter-spacing: 0; text-shadow: none; }
  .kpi .sub {
    margin-top: 2px; font: 11px/1.35 var(--mono); font-variant-numeric: tabular-nums;
    color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .kpi.neon::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px; background: var(--grad); }
  .kpi.neon .val { color: #e2e8ff; text-shadow: 0 0 14px rgba(107, 136, 255, 0.55); }
  .kpi.offset::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px; background: linear-gradient(90deg, rgba(34, 211, 238, 0.85), rgba(91, 130, 255, 0.35)); }
  .kpi.offset .val { color: #c7f6ff; text-shadow: 0 0 10px rgba(34, 211, 238, 0.32); }
  .kpi.cyan .val { color: #b5f3fc; }
  .kpi.mint .val { color: #aaf7db; }
  .kpi.violet::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px; background: linear-gradient(90deg, rgba(167, 139, 250, 0.8), transparent 85%); }
  .kpi.violet .val { color: #dfd4ff; text-shadow: 0 0 12px rgba(167, 139, 250, 0.35); }
  .kpi.click { cursor: pointer; }
  .kpi.click .label::after { content: "↗"; font-family: var(--mono); font-size: 11px; color: var(--violet); opacity: 0.85; }
  .kpi.click:hover { background: linear-gradient(180deg, rgba(28, 35, 58, 0.96), var(--surface-2) 80%); }

  /* ---------- Cards ---------- */
  .card {
    position: relative; padding: 14px 16px; border-radius: var(--radius);
    background: linear-gradient(180deg, var(--surface-2), var(--surface) 130px);
    border: 1px solid var(--line);
  }
  .card.hero::before, .card.edge::before {
    content: ""; position: absolute; left: 16px; right: 16px; top: -1px; height: 1px;
    background: linear-gradient(90deg, transparent, #5b82ff 20%, #a78bfa 50%, #22d3ee 80%, transparent);
    background-size: 200% 100%; animation: flow 10s linear infinite; pointer-events: none;
  }
  .card.edge::before { opacity: 0.42; animation: none; background-size: 100% 100%; }
  .card.hero {
    padding: 13px 16px 14px;
    border-color: #252e4a;
    box-shadow: 0 22px 48px -32px rgba(91, 130, 255, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.03);
  }
  @keyframes flow { to { background-position: -200% 0; } }
  .card-title {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px 12px;
    margin: 0 0 10px; font-size: 13.5px; font-weight: 600; color: var(--text);
  }
  .card-title > span:first-child { display: inline-flex; align-items: center; gap: 8px; }
  .card-title > span:first-child::before { content: ""; width: 3px; height: 13px; border-radius: 2px; background: var(--grad-v); }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: 11px; }

  /* ---------- Hero Workbench ---------- */
  .wb-head {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 6px 14px; margin-bottom: 10px;
  }
  .wb-title { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .wb-title .spark-svg { width: 15px; height: 15px; flex: none; filter: drop-shadow(0 0 5px rgba(139, 155, 255, 0.6)); }
  .wb-title h2 { margin: 0; font-size: 15px; font-weight: 650; letter-spacing: 0.01em; }
  .wb-sub { font-size: 11.5px; color: var(--muted); }
  kbd {
    display: inline-block; min-width: 17px; text-align: center; font: 10px/1 var(--mono);
    padding: 2.5px 4.5px; border-radius: 4px;
    background: var(--bg-well); color: var(--text-2);
    border: 1px solid var(--line-2); border-bottom-width: 2px;
  }
  .kbd-hints { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 11px; color: var(--muted); }
  .kbd-hints span { display: inline-flex; align-items: center; gap: 3px; }
  .kbd-hints kbd:last-of-type { margin-right: 2px; }

  /* Grouped Control Bar */
  .toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: stretch; user-select: none; }
  .tgroup {
    display: flex; flex-wrap: wrap; align-items: center; gap: 4px;
    padding: 4px 5px 4px 9px;
    background: var(--bg-well); border: 1px solid var(--line); border-radius: 9px;
  }
  .tg-label {
    font-size: 10px; font-weight: 650; letter-spacing: 0.10em; text-transform: uppercase;
    color: var(--muted); white-space: nowrap; margin-right: 3px;
    display: inline-flex; align-items: center; gap: 5px;
  }
  .tg-label::before { content: ""; width: 4px; height: 4px; border-radius: 1px; transform: rotate(45deg); background: var(--blue); opacity: 0.85; }
  .tsep { width: 1px; height: 18px; background: var(--line-2); margin: 0 2px; flex: none; }
  .seg { display: inline-flex; }
  .seg > button { border-radius: 0; margin-left: -1px; padding: 0 7px; }
  .seg > button:first-child { border-radius: var(--radius-sm) 0 0 var(--radius-sm); margin-left: 0; }
  .seg > button:last-child { border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
  .seg > button:hover, .seg > button:focus-visible { position: relative; z-index: 1; }

  button, .file-btn, .select {
    display: inline-flex; align-items: center; justify-content: center; gap: 4.5px;
    height: 29px; padding: 0 8.5px; border-radius: var(--radius-sm); cursor: pointer;
    user-select: none; white-space: nowrap;
    background: var(--surface-2); color: var(--text-2); border: 1px solid var(--line-2);
    font: 500 12px/1 var(--sans); font-variant-numeric: tabular-nums;
    transition: background 0.14s, border-color 0.14s, color 0.14s, box-shadow 0.14s, transform 0.08s;
  }
  button:hover, .file-btn:hover {
    background: var(--surface-3); border-color: var(--line-hi); color: var(--text);
  }
  .select:hover {
    background-color: var(--surface-3); border-color: var(--line-hi); color: var(--text);
  }
  button:active { transform: translateY(0.5px); }
  button:focus-visible, .select:focus-visible { outline: none; box-shadow: var(--glow); }
  button.ghost { background: transparent; border-color: var(--line); color: var(--muted); }
  button.ghost:hover { background: var(--surface-2); border-color: var(--line-2); color: var(--text-2); }
  button kbd { padding: 1.5px 4px; min-width: 0; font-size: 9.5px; }
  button.primary {
    color: #f4f7ff; font-weight: 600; border: 1px solid transparent;
    background: linear-gradient(180deg, #232c4c, #181f38) padding-box, var(--grad) border-box;
    box-shadow: 0 0 14px -5px rgba(107, 136, 255, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  button.primary:hover {
    color: #fff;
    background: linear-gradient(180deg, #2b365d, #1e2644) padding-box, var(--grad) border-box;
    box-shadow: 0 0 18px -4px rgba(120, 148, 255, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.12);
  }
  button.active {
    color: #cffafe; border-color: rgba(34, 211, 238, 0.65); background: rgba(34, 211, 238, 0.12);
    box-shadow: 0 0 12px -4px rgba(34, 211, 238, 0.65);
  }
  button.primary.active {
    color: #ecfeff; border-color: transparent;
    background: linear-gradient(180deg, #103242, #0d2230) padding-box,
                linear-gradient(95deg, #22d3ee, #a78bfa) border-box;
    box-shadow: 0 0 16px -4px rgba(34, 211, 238, 0.72);
  }
  #muteClickBtn.is-muted {
    color: var(--muted); border-color: var(--line); background: transparent;
  }
  #modeToggleBtn.is-v2 {
    color: #e4dcff; border-color: rgba(167, 139, 250, 0.55); background: rgba(167, 139, 250, 0.11);
    box-shadow: 0 0 10px -4px rgba(167, 139, 250, 0.55);
  }
  input[type="file"] { display: none; }

  /* Inline-SVG Data-URI Mask Icons (survive JS textContent updates cleanly) */
  .ico::before {
    content: ""; width: 13px; height: 13px; flex: none; background: currentColor;
    -webkit-mask: var(--ico) center / contain no-repeat; mask: var(--ico) center / contain no-repeat;
  }
  #playBtn { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M7 4.6v14.8a1 1 0 0 0 1.5.86l12.3-7.4a1 1 0 0 0 0-1.72L8.5 3.74A1 1 0 0 0 7 4.6z'/%3E%3C/svg%3E"); }
  #playBtn.active { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Crect x='5' y='5' width='14' height='14' rx='2.5'/%3E%3C/svg%3E"); }
  #muteClickBtn { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M11 5 6 9H3v6h3l5 4z' fill='%23000'/%3E%3Cpath d='M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13'/%3E%3C/svg%3E"); }
  #muteClickBtn.is-muted { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M11 5 6 9H3v6h3l5 4z' fill='%23000'/%3E%3Cpath d='m22 9-6 6M16 9l6 6'/%3E%3C/svg%3E"); }
  .i-loop { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m17 2 4 4-4 4M3 11V9a3 3 0 0 1 3-3h15M7 22l-4-4 4-4M21 13v2a3 3 0 0 1-3 3H3'/%3E%3C/svg%3E"); }
  .i-tap { --ico: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M2 12h4l3-8 6 16 3-8h4'/%3E%3C/svg%3E"); }

  /* Status & Cursor Telemetry Bar */
  .status-line {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 6px 14px; margin: 9px 0 7px; min-height: 20px;
  }
  .status-left { display: flex; align-items: center; gap: 8px; min-width: 0; flex: 1 1 320px; }
  .status-dot {
    width: 7px; height: 7px; border-radius: 50%; flex: none;
    background: var(--blue); box-shadow: 0 0 8px rgba(91, 130, 255, 0.85);
    transition: background 0.2s, box-shadow 0.2s;
  }
  .status-dot.loaded { background: var(--mint); box-shadow: 0 0 8px rgba(77, 240, 184, 0.85); }
  .status-dot.playing {
    background: var(--cyan); box-shadow: 0 0 10px var(--cyan);
    animation: pulse-dot 1.1s ease-in-out infinite;
  }
  @keyframes pulse-dot { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.45; transform: scale(0.82); } }
  .cursor-pill {
    font: 11px/1 var(--mono); font-variant-numeric: tabular-nums; color: var(--muted);
    padding: 4px 8px; border-radius: 6px; background: var(--bg-well); border: 1px solid var(--line);
    white-space: nowrap;
  }
  .cursor-pill.active { color: #b5f3fc; border-color: rgba(34, 211, 238, 0.38); }

  /* Waveform Stage */
  .wave-stage {
    position: relative; border-radius: 9px; padding: 1px; user-select: none;
    background: linear-gradient(180deg, rgba(91, 130, 255, 0.24), rgba(30, 38, 60, 0.85) 35%, rgba(30, 38, 60, 0.9));
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 10px 24px -18px rgba(0, 0, 0, 0.9);
  }
  canvas { width: 100%; display: block; background: #05070e; border: 1px solid var(--line); border-radius: 8px; }
  #waveCanvas {
    height: clamp(188px, 24vh, 256px);
    border: none;
    background: linear-gradient(180deg, #05070e 0%, #090d1a 52%, #05070e 100%);
    cursor: crosshair;
    touch-action: pan-y;
  }
  #waveCanvas.dragging { cursor: grabbing; }
  #npsCanvas { height: 136px; }
  #curveCanvas { height: 184px; }

  /* View Navigation & 3-Band Overlay Bar */
  .viewbar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px 14px; margin-top: 9px; user-select: none;
  }
  .slider-wrap {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 4px 10px; border-radius: 8px; background: var(--bg-well); border: 1px solid var(--line);
    font-size: 11.5px; color: var(--muted);
  }
  .sl-label { font-size: 11px; letter-spacing: 0.04em; color: var(--muted); }
  .sl-val { min-width: 78px; font: 11.5px/1 var(--mono); font-variant-numeric: tabular-nums; color: var(--text-2); }
  input[type="range"] {
    -webkit-appearance: none; appearance: none; width: 128px; height: 4px; margin: 0; cursor: pointer;
    background: var(--line-2); border-radius: 999px; outline: none;
  }
  input[type="range"].pan { width: 210px; }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 13px; height: 13px; border-radius: 50%;
    background: #eff3ff; border: 2px solid var(--violet);
    box-shadow: 0 0 8px rgba(167, 139, 250, 0.7); transition: transform 0.12s;
  }
  input[type="range"]::-webkit-slider-thumb:hover { transform: scale(1.14); }
  input[type="range"]::-moz-range-thumb {
    width: 9px; height: 9px; border-radius: 50%;
    background: #eff3ff; border: 2px solid var(--violet); box-shadow: 0 0 8px rgba(167, 139, 250, 0.7);
  }
  input[type="range"]:focus-visible { box-shadow: var(--glow); }

  .band-toggles {
    display: flex; align-items: center; gap: 5px; flex-wrap: wrap;
    padding: 4px 6px 4px 10px; border-radius: 9px; background: var(--bg-well); border: 1px solid var(--line);
  }
  .band-chip {
    --c: #fff; position: relative; display: inline-flex; align-items: center; gap: 6px;
    height: 27px; padding: 0 10px; border-radius: 999px; cursor: pointer; user-select: none;
    border: 1px solid var(--line-2); background: var(--surface); color: var(--muted); font-size: 11.5px;
    transition: color 0.14s, border-color 0.14s, background 0.14s, box-shadow 0.14s;
  }
  .band-chip.kick { --c: #ffb547; }
  .band-chip.mid { --c: #c084fc; }
  .band-chip.high { --c: #22d3ee; }
  .band-chip input { position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; pointer-events: none; }
  .band-chip i { width: 8px; height: 8px; border-radius: 50%; border: 1.5px solid var(--c); transition: 0.14s; }
  .band-chip input:checked + i { background: var(--c); box-shadow: 0 0 7px var(--c); }
  .band-chip:hover { color: var(--text-2); border-color: var(--line-hi); }
  .band-chip:has(input:checked) {
    color: var(--c); border-color: color-mix(in srgb, var(--c) 58%, transparent);
    background: color-mix(in srgb, var(--c) 10%, transparent);
    box-shadow: 0 0 12px -5px var(--c);
  }
  .band-chip:has(input:focus-visible) { box-shadow: var(--glow); }

  .legend {
    display: flex; flex-wrap: wrap; align-items: center; gap: 4px 15px;
    margin-top: 7px; padding: 0 2px; font-size: 11px; color: var(--muted); user-select: none;
  }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .lg { display: inline-block; flex: none; }
  .lg.line { width: 13px; height: 2px; border-radius: 1px; }
  .lg.red { background: #ff4d6d; box-shadow: 0 0 6px rgba(255, 77, 109, 0.85); }
  .lg.beat { background: rgba(168, 184, 232, 0.55); }
  .lg.play { background: #e6fdff; box-shadow: 0 0 6px #22d3ee; }
  .lg.box { width: 12px; height: 10px; border-radius: 2px; }
  .lg.ab { background: rgba(124, 147, 255, 0.22); border: 1px solid #7c93ff; }
  .lg.stop { background: repeating-linear-gradient(135deg, rgba(255, 102, 217, 0.55) 0 2px, transparent 2px 4px); border: 1px solid #ff66d9; }

  /* Export Dock */
  .export {
    margin-top: 11px; border: 1px solid var(--line); border-radius: 9px;
    background: var(--bg-well); overflow: hidden;
  }
  .export-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 7px 12px;
    padding: 6px 9px 6px 11px;
    background: linear-gradient(180deg, var(--surface-2), var(--surface));
    border-bottom: 1px solid var(--line);
  }
  .export-left, .export-right { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .tabs {
    display: inline-flex; flex-wrap: wrap; gap: 2px; padding: 2px;
    background: var(--bg-well); border: 1px solid var(--line); border-radius: 8px;
  }
  .tabs button {
    height: 25px; padding: 0 9px; border-radius: 6px;
    border: 1px solid transparent; background: transparent; color: var(--muted); font-size: 11.5px;
  }
  .tabs button:hover { background: var(--surface-2); color: var(--text-2); border-color: transparent; }
  .tabs button.tab-active {
    color: #fff; font-weight: 600; border: 1px solid transparent;
    background: linear-gradient(180deg, #252e4f, #1a213b) padding-box, var(--grad) border-box;
    box-shadow: 0 0 11px -4px rgba(107, 136, 255, 0.72);
  }
  .select {
    display: inline-block; overflow: hidden; -webkit-appearance: none; appearance: none;
    padding: 0 26px 0 9px; font: 11.5px/1 var(--mono);
    background: var(--surface-2) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%237a85a3' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E") no-repeat right 8px center / 11px;
  }
  .select::picker-icon { display: none; }
  .count-pill {
    font: 11px/1 var(--mono); font-variant-numeric: tabular-nums; color: var(--text-2);
    padding: 4px 8px; border-radius: 999px; background: var(--bg-well); border: 1px solid var(--line);
  }
  #chartExportText {
    display: block; width: 100%; height: 92px; min-height: 70px; max-height: 280px; resize: vertical;
    margin: 0; padding: 9px 13px; background: transparent; color: #9ff5dc; border: none; outline: none;
    font: 12px/1.55 var(--mono); font-variant-numeric: tabular-nums;
  }

  /* ---------- Secondary Analytical Modules ---------- */
  .genre-row { margin-bottom: 9px; }
  .genre-row:last-child { margin-bottom: 0; }
  .genre-head { display: flex; justify-content: space-between; gap: 8px; font-size: 12.5px; margin-bottom: 4px; color: var(--text-2); }
  .genre-head strong { color: var(--text); font-weight: 600; }
  .genre-head .meta { color: var(--text-2); }
  .genre-bar-bg { height: 6px; background: var(--bg-well); border-radius: 999px; overflow: hidden; border: 1px solid var(--line); }
  .genre-bar-fill {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #5b82ff, #a78bfa);
    box-shadow: 0 0 8px rgba(107, 136, 255, 0.4);
  }
  .genre-bar-fill.cyan { background: linear-gradient(90deg, #22d3ee, #5b82ff); box-shadow: 0 0 8px rgba(34, 211, 238, 0.35); }
  .genre-bar-fill.warn { background: linear-gradient(90deg, #ffb547, #ff4d6d); box-shadow: 0 0 8px rgba(255, 181, 71, 0.35); }
  .genre-reason { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .tag-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .tag {
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px;
    background: var(--bg-well); border: 1px solid var(--line-2); color: var(--text-2);
    font-size: 11.5px; font-variant-numeric: tabular-nums;
  }
  .tag.clickable { cursor: pointer; transition: border-color 0.14s, color 0.14s, box-shadow 0.14s, transform 0.1s; }
  .tag.clickable:hover { border-color: var(--violet); color: #ede8ff; box-shadow: 0 0 11px -4px var(--violet); transform: translateY(-0.5px); }
  .tag.burst { border-color: rgba(255, 77, 109, 0.48); color: #ffb3c2; background: rgba(255, 77, 109, 0.08); }
  .tag.triplet { border-color: rgba(255, 181, 71, 0.48); color: #ffda9e; background: rgba(255, 181, 71, 0.08); }
  .tag.extratone { border-color: rgba(192, 132, 252, 0.52); color: #e2ccff; background: rgba(192, 132, 252, 0.09); }
  .tag.stop { border-color: rgba(255, 102, 217, 0.52); color: #ffc7f1; background: rgba(255, 102, 217, 0.08); }
  .tag.danger { border-color: rgba(255, 77, 109, 0.65); color: #ff9eb0; background: rgba(255, 77, 109, 0.10); }

  .struct-bar {
    display: flex; gap: 2px; width: 100%; height: 28px; border-radius: 7px; overflow: hidden;
    border: 1px solid var(--line); background: var(--bg-well); padding: 2px; margin-bottom: 8px;
  }
  .struct-seg {
    display: flex; align-items: center; justify-content: center; font-size: 10.5px; font-weight: 600;
    letter-spacing: 0.02em; color: rgba(255, 255, 255, 0.94); border-radius: 4px;
    cursor: pointer; overflow: hidden; white-space: nowrap; text-overflow: ellipsis;
    padding: 0 5px; transition: filter 0.14s, transform 0.1s;
  }
  .struct-seg:hover { filter: brightness(1.22) saturate(1.12); }

  table { width: 100%; border-collapse: collapse; font: 12px/1.4 var(--mono); font-variant-numeric: tabular-nums; }
  th, td { padding: 7.5px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { color: var(--muted); font: 600 11px/1.4 var(--sans); letter-spacing: 0.04em; background: var(--bg-well); }
  tbody tr { cursor: pointer; transition: background 0.12s; }
  tbody tr:hover { background: rgba(91, 130, 255, 0.08); }
  tbody tr.selected { background: rgba(124, 140, 255, 0.14); }
  tbody tr.selected td:first-child { box-shadow: inset 2.5px 0 0 var(--cyan); }
  .table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 9px; background: var(--surface); }
  .table-wrap tbody tr:last-child td { border-bottom: none; }
  .badge { display: inline-block; padding: 1px 7px; border-radius: 999px; font: 600 10px/1.55 var(--sans); vertical-align: 1px; }
  .badge.rec { background: rgba(77, 240, 184, 0.10); color: #5ef2b5; border: 1px solid rgba(77, 240, 184, 0.36); }
  .badge.acc { background: rgba(167, 139, 250, 0.12); color: #cfc0ff; border: 1px solid rgba(167, 139, 250, 0.42); }
  .badge.rit { background: rgba(255, 181, 71, 0.10); color: #ffc872; border: 1px solid rgba(255, 181, 71, 0.42); }
  .badge.high { background: rgba(255, 77, 109, 0.14); color: #ff9eb0; border: 1px solid rgba(255, 77, 109, 0.48); }
  .badge.warn { background: rgba(255, 181, 71, 0.14); color: #ffcf70; border: 1px solid rgba(255, 181, 71, 0.52); }
  .badge.brk { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.38); }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; vertical-align: 0; }

  /* Collapsible Details Stack */
  .fold-stack { display: flex; flex-direction: column; gap: 9px; }
  details.fold {
    position: relative; background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--radius); transition: border-color 0.15s;
  }
  details.fold:hover { border-color: var(--line-2); }
  details.fold[open] {
    border-color: #293354;
    background: linear-gradient(180deg, var(--surface-2), var(--surface) 110px);
  }
  details.fold[open]::before {
    content: ""; position: absolute; left: 16px; right: 16px; top: -1px; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(91, 130, 255, 0.55), rgba(34, 211, 238, 0.45), transparent);
    pointer-events: none;
  }
  details.fold > summary {
    list-style: none; display: flex; align-items: center; gap: 10px; padding: 10px 14px 10px 15px;
    cursor: pointer; user-select: none; font-size: 13px; font-weight: 600; color: var(--text);
    border-radius: var(--radius);
  }
  details.fold > summary::-webkit-details-marker { display: none; }
  details.fold > summary::before {
    content: ""; width: 13px; height: 13px; flex: none; background: var(--muted);
    -webkit-mask: var(--chev) center / contain no-repeat; mask: var(--chev) center / contain no-repeat;
    transition: transform 0.18s, background 0.15s;
  }
  details.fold > summary > span:first-child { min-width: 0; }
  details.fold > summary > .meta {
    margin-left: auto; font-weight: 400; min-width: 0;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  details.fold > summary::after {
    content: "展开"; flex: none; padding: 2px 9px; border-radius: 999px;
    border: 1px solid var(--line-2); background: var(--bg-well);
    font-size: 10.5px; font-weight: 550; color: var(--muted); transition: 0.15s;
  }
  details.fold > summary:hover::after { color: var(--text-2); border-color: var(--line-hi); }
  details.fold > summary:focus-visible { outline: none; box-shadow: var(--glow); }
  details.fold[open] > summary { border-bottom: 1px solid var(--line); border-radius: var(--radius) var(--radius) 0 0; }
  details.fold[open] > summary::before { transform: rotate(90deg); background: var(--cyan); }
  details.fold[open] > summary::after {
    content: "收起"; color: #d8ceff;
    border-color: rgba(167, 139, 250, 0.48); background: rgba(167, 139, 250, 0.10);
  }
  details.fold > .fold-body { padding: 13px 15px 15px; }

  .notes { margin: 0; padding: 0; list-style: none; display: grid; gap: 7px; color: var(--text-2); font-size: 12.5px; }
  .notes li { position: relative; padding-left: 19px; line-height: 1.6; }
  .notes li::before {
    content: ""; position: absolute; left: 2px; top: 0.46em; width: 9px; height: 9px; background: var(--grad);
    -webkit-mask: var(--spark) center / contain no-repeat; mask: var(--spark) center / contain no-repeat;
  }
  .notes strong { color: var(--text); }
  .foot {
    display: flex; justify-content: center; align-items: center; gap: 8px;
    color: var(--muted); font: 10.5px/1 var(--mono); letter-spacing: 0.12em; padding-top: 4px; opacity: 0.72;
  }
  .foot .spark-ico { width: 9px; height: 9px; opacity: 0.85; }

  /* Subtle dark scrollbars */
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: var(--bg-well); }
  ::-webkit-scrollbar-thumb { background: var(--line-2); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--line-hi); }

  /* ---------- Responsive Breakpoints ---------- */
  @media (max-width: 1380px) {
    body { padding: 12px 18px 28px; }
    button, .file-btn { padding: 0 8px; }
    .kpi { padding: 8px 12px 9px; }
    .kpi .val { font-size: 19px; }
  }
  @media (max-width: 1100px) {
    body { padding: 12px 14px 26px; }
    .kbd-hints { display: none; }
    .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .tsep { display: none; }
  }
  @media (max-width: 760px) {
    .topbar { padding: 10px 12px; }
    .topbar h1 { white-space: normal; word-break: break-word; font-size: 16px; }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tgroup, .band-toggles, .slider-wrap { flex: 1 1 100%; }
    .tg-label { flex: 1 1 100%; margin: 0 0 2px; }
    input[type="range"], input[type="range"].pan { width: 118px; }
    .export-left, .export-right { width: 100%; }
    .wb-sub, .cursor-pill { display: none; }
    details.fold > summary > .meta { display: none; }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <div class="brand-badge" aria-hidden="true">
        <svg class="brand-mark" viewBox="0 0 24 24">
          <defs>
            <linearGradient id="sparkGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stop-color="#5b82ff"/>
              <stop offset=".52" stop-color="#a78bfa"/>
              <stop offset="1" stop-color="#22d3ee"/>
            </linearGradient>
          </defs>
          <path fill="url(#sparkGrad)" d="M12 1.2C12.85 7.6 16.4 11.15 22.8 12C16.4 12.85 12.85 16.4 12 22.8C11.15 16.4 7.6 12.85 1.2 12C7.6 11.15 11.15 7.6 12 1.2Z"/>
          <path fill="#eff4ff" opacity=".9" d="M19.8 1.4c.22 1.4.95 2.13 2.35 2.35-1.4.22-2.13.95-2.35 2.35-.22-1.4-.95-2.13-2.35-2.35 1.4-.22 2.13-.95 2.35-2.35z"/>
        </svg>
      </div>
      <div class="brand-text">
        <div class="eyebrow">Song Analyzer <span class="sep">/</span> Chart Timing Workbench <span class="ver">V4</span></div>
        <h1 id="songTitle" title="__TITLE__">__TITLE__</h1>
      </div>
    </div>
    <div class="top-meta">
      <span class="chip">
        <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3 12h2l2-5 3 10 3-13 3 11 2-3h3"/></svg>
        <span id="audioMeta"></span>
      </span>
      <span class="chip genre" id="hdrGenre" hidden></span>
    </div>
  </header>

  <section class="kpi-strip" id="kpiGrid"></section>

  <!-- Main Mapper Workbench: Play/Seek -> Tempo/Nudge -> 3-Band Overlay -> 4-Engine Export -->
  <section class="card hero" id="workbench">
    <div class="wb-head">
      <div class="wb-title">
        <svg class="spark-svg" viewBox="0 0 24 24" aria-hidden="true">
          <path fill="url(#sparkGrad)" d="M12 1.5C12.85 7.7 16.3 11.15 22.5 12C16.3 12.85 12.85 16.3 12 22.5C11.15 16.3 7.7 12.85 1.5 12C7.7 11.15 11.15 7.7 12 1.5Z"/>
        </svg>
        <h2>写谱验证工作台</h2>
        <span class="wb-sub">波形 · 节拍器 · A/B 循环 · Tap BPM · 三频段叠加 · 四引擎导出</span>
      </div>
      <div class="kbd-hints" aria-label="快捷键">
        <span><kbd>Space</kbd>播放/停</span>
        <span><kbd>←</kbd><kbd>→</kbd>±1ms</span>
        <span><kbd>Shift</kbd>±5ms</span>
        <span><kbd>[</kbd><kbd>]</kbd>设 A/B</span>
        <span><kbd>T</kbd>Tap</span>
        <span><kbd>Shift</kbd><kbd>T</kbd>应用</span>
      </div>
    </div>

    <div class="toolbar">
      <div class="tgroup">
        <span class="tg-label">播放 / 定位</span>
        <label class="file-btn" title="加载报告对应的原始音频，与节拍器同步试听校准">
          <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>
          加载原音频<input type="file" id="audioFileInput" accept="audio/*" />
        </label>
        <button id="playBtn" class="primary ico" title="播放 / 停止（Space）">播放节拍器</button>
        <button id="muteClickBtn" class="ico" title="开关节拍器提示音">节拍声: 开</button>
        <button id="modeToggleBtn" title="在 V2 逐拍变速与恒速网格之间切换">模式: --</button>
        <span class="tsep" aria-hidden="true"></span>
        <button onclick="setLoopPoint('A')" title="在当前播放 / 视图位置设置 A 点">设A <kbd>[</kbd></button>
        <button onclick="setLoopPoint('B')" title="在当前播放 / 视图位置设置 B 点">设B <kbd>]</kbd></button>
        <button id="loopBtn" class="ico i-loop" onclick="toggleLoop()">A-B循环: 关</button>
        <button class="ghost" onclick="clearLoop()" title="清除 A/B 循环区间">清AB</button>
      </div>

      <div class="tgroup">
        <span class="tg-label">节拍 / 微调</span>
        <div class="seg">
          <button onclick="shiftOffset(-5)" title="Offset −5ms（Shift+←）">-5ms</button>
          <button onclick="shiftOffset(-1)" title="Offset −1ms（←）">-1ms</button>
          <button onclick="shiftOffset(1)" title="Offset +1ms（→）">+1ms</button>
          <button onclick="shiftOffset(5)" title="Offset +5ms（Shift+→）">+5ms</button>
        </div>
        <div class="seg">
          <button onclick="scaleBpm(0.5)" title="BPM 减半">÷2</button>
          <button onclick="scaleBpm(2)" title="BPM 翻倍">×2</button>
        </div>
        <button id="tapBtn" class="ico i-tap" onclick="handleTapBpm()" title="连续按 T 测速；Shift+T 应用到恒速模式">Tap 测速 (T)</button>
        <button class="ghost" onclick="resetParams()" title="恢复分析推荐的 BPM / Offset">
          <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
          重置
        </button>
      </div>
    </div>

    <div class="status-line">
      <div class="status-left">
        <span class="status-dot" id="statusDot"></span>
        <span class="meta" id="audioLoadStatus">未加载原音频：当前为纯节拍器预览，点击「加载原音频」即可与原曲同步校准。</span>
      </div>
      <span class="cursor-pill" id="waveCursorReadout">滚轮缩放 · 拖拽平移 · 点击定位</span>
    </div>

    <div class="wave-stage">
      <canvas id="waveCanvas" width="1080" height="190"></canvas>
    </div>

    <div class="viewbar">
      <div class="slider-wrap">
        <span class="sl-label">缩放</span>
        <input type="range" id="zoomSlider" min="1" max="30" value="8" />
        <span class="sl-val" id="zoomLabel">8x</span>
        <span class="tsep" aria-hidden="true"></span>
        <span class="sl-label">位置</span>
        <input type="range" id="panSlider" class="pan" min="0" max="1000" value="0" />
        <span class="sl-val" id="panLabel">0.0s</span>
      </div>
      <div class="band-toggles">
        <span class="tg-label">频段叠加</span>
        <label class="band-chip kick"><input type="checkbox" id="chkKick" onchange="drawWaveform()" /><i></i>底鼓 30–140Hz</label>
        <label class="band-chip mid"><input type="checkbox" id="chkMid" onchange="drawWaveform()" /><i></i>人声 / 主旋律</label>
        <label class="band-chip high"><input type="checkbox" id="chkHigh" onchange="drawWaveform()" /><i></i>军鼓 / 镲片</label>
      </div>
    </div>

    <div class="legend">
      <span><i class="lg line red"></i>小节线 / 红线</span>
      <span><i class="lg line beat"></i>拍线</span>
      <span><i class="lg line play"></i>播放指针</span>
      <span><i class="lg box ab"></i>A/B 循环区</span>
      <span><i class="lg box stop"></i>骤停 Gimmick</span>
    </div>

    <div class="export">
      <div class="export-head">
        <div class="export-left">
          <span class="tg-label">导出</span>
          <div class="tabs">
            <button id="tabOsu" class="tab-active" onclick="setExportTab('osu')">osu! TimingPoints</button>
            <button id="tabRpe" onclick="setExportTab('rpe')">Phigros / RPE JSON</button>
            <button id="tabMc" onclick="setExportTab('mc')">Malody (.mc)</button>
            <button id="tabSm" onclick="setExportTab('sm')">StepMania (.sm)</button>
          </div>
          <select id="thinSelect" class="select" onchange="updateExportBox()">
            <option value="0">红线精度: 原始</option>
            <option value="0.005">红线抽稀: ±0.5%</option>
            <option value="0.01">红线抽稀: ±1.0%</option>
            <option value="0.02">红线抽稀: ±2.0%</option>
          </select>
          <span class="count-pill" id="exportPointCount"></span>
        </div>
        <div class="export-right">
          <button onclick="copyTiming()">
            <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/></svg>
            一键复制当前格式
          </button>
          <button class="primary" onclick="downloadOsuTemplate()">
            <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M5 20h14"/></svg>
            下载空白 .osu 模板
          </button>
        </div>
      </div>
      <textarea id="chartExportText" readonly spellcheck="false"></textarea>
    </div>
  </section>

  <!-- V4 Rhythm-Game Panel: Subdivision, Swing, NPS, Bursts, Triplets, Stops & Extratone -->
  <section class="two-col" id="v4Panel" style="display:none;">
    <div class="card edge">
      <div class="card-title">
        <span>节奏细分与摇摆感（Subdivision &amp; Swing）</span>
        <span class="meta" id="v4GridMeta"></span>
      </div>
      <div id="subdivBars"></div>
      <div class="tag-list" id="v4Tags"></div>
    </div>
    <div class="card edge">
      <div class="card-title">
        <span>起音物量密度（NPS）与高能 / 骤停预警</span>
        <span class="meta" id="npsMeta"></span>
      </div>
      <canvas id="npsCanvas" width="520" height="135"></canvas>
      <div class="tag-list" id="burstTags"></div>
    </div>
  </section>

  <!-- V3 Compact Genre & Song Structure Panel (Chroma/Key removed for Mapper focus) -->
  <section class="two-col" id="v3Panel" style="display:none;">
    <div class="card">
      <div class="card-title">
        <span>曲风倾向（Genre）</span>
        <span class="meta" id="v3Backend"></span>
      </div>
      <div id="genreList"></div>
    </div>
    <div class="card">
      <div class="card-title">
        <span>曲式能量分段（点击跳转）与预览点</span>
        <span class="meta" id="previewMeta"></span>
      </div>
      <div class="struct-bar" id="structBar"></div>
      <div class="meta" id="structLegend"></div>
      <div class="tag-list" id="acousticTags"></div>
    </div>
  </section>

  <!-- V2 Variable Tempo Segments (Shown when variable) -->
  <section class="card edge" id="v2SegmentsCard" style="display:none;">
    <div class="card-title">
      <span>V2 分段变速与相位重置表（点击任意段跳转波形位置）</span>
      <span class="meta" id="v2SegMeta"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>时间区间</th>
            <th>段落类型</th>
            <th>起止 BPM</th>
            <th>均值 BPM</th>
            <th>拍数</th>
            <th>段内偏差 p85</th>
          </tr>
        </thead>
        <tbody id="segBody"></tbody>
      </table>
    </div>
  </section>

  <div class="fold-stack">
    <details class="fold" id="qualityFold" style="display:none;">
      <summary>
        <span>音质与响度体检（频谱截断 / LUFS / 削波率）</span>
        <span class="meta" id="qualitySummary"></span>
      </summary>
      <div class="fold-body">
        <div class="tag-list" id="qualityTags" style="margin-top:0;"></div>
      </div>
    </details>

    <!-- V2 Tempo Curve (Auto-collapsed on steady tracks!) -->
    <details class="fold" id="v2CurveFold">
      <summary>
        <span>V2 逐拍速度轨迹（Viterbi / 外推速度曲线 + DP 逐拍瞬时 BPM）</span>
        <span class="meta" id="v2CurveSummary"></span>
      </summary>
      <div class="fold-body">
        <div class="meta" style="margin-bottom:8px;">
          <span class="dot" style="background:#7c93ff; box-shadow:0 0 6px #7c93ff;"></span>连续速度曲线
          <span class="dot" style="background:#22d3ee; margin-left:12px;"></span>逐拍瞬时 BPM
        </div>
        <canvas id="curveCanvas" width="1080" height="180"></canvas>
      </div>
    </details>

    <!-- V1 Candidate Table (Open on steady tracks, folded on variable tracks) -->
    <details class="fold" id="v1CandFold">
      <summary>
        <span>V1 全局倍比候选档位（恒速参考 · 点击切换恒速试听）</span>
        <span class="meta">每行 Offset 均基于该网格独立测算</span>
      </summary>
      <div class="fold-body">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>BPM (推荐 / 实测)</th>
                <th>倍比关系</th>
                <th>Offset (ms)</th>
                <th>首个音偏差 (ms)</th>
                <th>网格对齐比</th>
                <th>自相关</th>
                <th>p85 (ms)</th>
              </tr>
            </thead>
            <tbody id="candBody"></tbody>
          </table>
        </div>
      </div>
    </details>

    <details class="fold" id="notesFold">
      <summary>
        <span>综合分析说明与制谱提示</span>
        <span class="meta">质量 · 节奏 · 曲风 · 变速 · 恒速 全部备注</span>
      </summary>
      <div class="fold-body">
        <ul class="notes" id="notesList"></ul>
      </div>
    </details>
  </div>

  <div class="foot"><span class="spark-ico" aria-hidden="true"></span><span>SONG ANALYZER · OFFLINE SINGLE-FILE WORKBENCH</span></div>
</div>

<script>
const PAYLOAD = __DATA_JSON__;
const V1 = PAYLOAD.v1;
const V2 = PAYLOAD.v2;
const V3 = PAYLOAD.v3;
const V4 = PAYLOAD.v4;
const QUAL = PAYLOAD.quality;

let useV2Mode = Boolean(V2 && V2.is_variable);
let loopA = null;
let loopB = null;
let loopEnabled = false;
let activeBpm = V1.recommended_bpm;
let activeOffsetMs = V1.offset_ms;
let v2ShiftMs = 0.0;
let exportTab = 'osu';
let clickMuted = false;
const meterNum = (V4 && V4.meter_numerator) ? V4.meter_numerator : 4;

let audioCtx = null;
let audioBuffer = null;
let sourceNode = null;
let isPlaying = false;
let playStartCtxTime = 0;
let playStartSongTime = 0;
let nextBeatIdx = 0;
let schedulerTimer = null;

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function jumpToTime(sec) {
  const dur = V1.audio_info.duration || 1;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const viewDur = dur / zoom;
  const maxStart = Math.max(0.01, dur - viewDur);
  const ratio = Math.min(1, Math.max(0, sec / maxStart));
  document.getElementById('panSlider').value = Math.round(ratio * 1000);
  drawWaveform();
}

function initUI() {
  const info = V1.audio_info;
  document.getElementById('audioMeta').textContent =
    `${fmtTime(info.duration)} · ${info.codec.toUpperCase()} · ${info.sample_rate} Hz` +
    (info.bitrate_kbps ? ` · ${info.bitrate_kbps} kbps` : '') +
    (info.is_lossy ? ' (有损)' : ' (无损)');

  const hdrGenre = document.getElementById('hdrGenre');
  if (hdrGenre && V3 && V3.top_genres && V3.top_genres.length) {
    const g0 = V3.top_genres[0];
    hdrGenre.textContent = `${g0.label.split('/')[0].trim()} · ${(g0.probability * 100).toFixed(0)}%`;
    hdrGenre.title = g0.label;
    hdrGenre.hidden = false;
  }

  renderKPIs();
  renderV4();
  renderV3();
  renderSegments();
  renderCandidates();

  if (QUAL) {
    document.getElementById('qualityFold').style.display = 'block';
    document.getElementById('qualitySummary').textContent = `${QUAL.lufs_approx.toFixed(1)} LUFS · 高频 ${QUAL.cutoff_khz.toFixed(1)} kHz · 削波 ${QUAL.clipping_pct.toFixed(2)}%`;
    const clipCls = QUAL.clipping_pct >= 0.15 ? ' danger' : '';
    document.getElementById('qualityTags').innerHTML = `
      <span class="tag">${QUAL.lossless_verdict}</span>
      <span class="tag">集成响度 ${QUAL.lufs_approx.toFixed(1)} LUFS</span>
      <span class="tag">峰值 ${QUAL.sample_peak_dbfs.toFixed(2)} dBFS</span>
      <span class="tag${clipCls}">削波率 ${QUAL.clipping_pct.toFixed(3)}%</span>
    `;
  }

  // Auto-collapse V2 curve on steady tracks; open on variable tracks
  const isVar = Boolean(V2 && V2.is_variable);
  const v2Fold = document.getElementById('v2CurveFold');
  const v1Fold = document.getElementById('v1CandFold');
  if (isVar) {
    v2Fold.open = true;
    v1Fold.open = false;
    document.getElementById('v2CurveSummary').textContent = `${V2.tempo_mode} · ${V2.bpm_min}–${V2.bpm_max} BPM`;
  } else {
    v2Fold.open = false;
    v1Fold.open = true;
    document.getElementById('v2CurveSummary').textContent = '恒速曲（默认折叠，点击展开查看逐拍稳定性）';
  }

  const allNotes = [
    ...(QUAL ? QUAL.notes : []),
    ...(V4 ? V4.notes : []),
    ...(V3 ? V3.notes : []),
    ...(V2 ? V2.notes : []),
    ...V1.notes,
  ];
  document.getElementById('notesList').innerHTML = allNotes
    .map(n => `<li>${n.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')}</li>`)
    .join('');

  updateActiveDisplay();
  drawCurve();
}

function renderKPIs() {
  const grid = document.getElementById('kpiGrid');
  const kpi = (cls, label, valHtml, sub, attrs) =>
    `<div class="kpi ${cls}"${attrs || ''}><div class="label">${label}</div><div class="val">${valHtml}</div>${sub ? `<div class="sub">${sub}</div>` : ''}</div>`;
  const isVarTrack = Boolean(V2 && V2.is_variable);
  const gridCard = kpi('mint', isVarTrack ? '网格精度 p85 · V1 恒速参考' : '网格精度 p85',
    `${V1.p85_ms.toFixed(1)}<span class="unit">ms</span>`, `对齐比 ${V1.alignment_ratio.toFixed(2)}`);
  const meterCard = V4
    ? kpi('cyan', '拍号 / 摇摆度', `${V4.meter}<span class="unit">swing ${V4.swing_ratio_pct.toFixed(0)}%</span>`, V4.swing_label)
    : '';
  const prevMs = (V3 && V3.preview_time_ms) ? V3.preview_time_ms : 0;
  const previewCard = V3
    ? kpi('violet click', '推荐 PreviewTime', fmtTime(prevMs / 1000), `${prevMs} ms · 点击定位`,
        ` onclick="jumpToTime(${prevMs / 1000})" title="跳转波形至推荐预览点"`)
    : '';
  const npsCard = V4
    ? kpi('', '起音密度 均 / 峰', `${V4.mean_nps}<span class="unit">/ ${V4.peak_nps} nps</span>`, '每秒起音数')
    : '';

  if (isVarTrack) {
    grid.innerHTML =
      kpi('neon', 'BPM 区间 · V2 变速', `${V2.bpm_min}–${V2.bpm_max}<span class="unit">BPM</span>`, V2.tempo_mode) +
      kpi('offset', 'Offset 微调', '<span id="kpiShift">0.0 ms</span>', '←/→ ±1ms · Shift ±5ms') +
      gridCard + meterCard + previewCard + npsCard;
  } else {
    grid.innerHTML =
      kpi('neon', '推荐 BPM', `<span id="kpiBpm">${V1.recommended_bpm}</span><span class="unit">BPM</span>`, '恒速网格 · 可 ÷2 / ×2') +
      kpi('offset', 'Offset', `<span id="kpiOffset">${V1.offset_ms.toFixed(1)}</span><span class="unit">ms</span>`, '←/→ ±1ms · Shift ±5ms') +
      gridCard + meterCard + previewCard + npsCard;
  }
}

function renderV4() {
  if (!V4) return;
  document.getElementById('v4Panel').style.display = 'grid';
  document.getElementById('v4GridMeta').textContent = `拍号 ${V4.meter} · ${V4.swing_label} · ${V4.subdivisions.dominant_grid}`;
  document.getElementById('npsMeta').textContent = `均值 ${V4.mean_nps}/s · 峰值 ${V4.peak_nps}/s`;

  const s = V4.subdivisions;
  const rows = [
    { name: '1/1 整拍（正拍）', pct: s.whole_1_1_pct, cls: '' },
    { name: '1/2 八分（反拍）', pct: s.eighth_1_2_pct, cls: 'cyan' },
    { name: '1/4 十六分（直拍细分）', pct: s.sixteenth_1_4_pct, cls: 'cyan' },
    { name: '1/3 三连音（Triplet）', pct: s.triplet_1_3_pct, cls: 'warn' },
    { name: '1/6 二十四分（Sextuplet）', pct: s.sextuplet_1_6_pct, cls: 'warn' },
  ];
  document.getElementById('subdivBars').innerHTML = rows.map(r => `
    <div class="genre-row">
      <div class="genre-head"><span>${r.name}</span><span class="meta">${r.pct.toFixed(1)}%</span></div>
      <div class="genre-bar-bg"><div class="genre-bar-fill ${r.cls}" style="width:${Math.min(100, r.pct).toFixed(1)}%"></div></div>
    </div>
  `).join('');

  document.getElementById('v4Tags').innerHTML = `
    <span class="tag">推荐网格: ${s.dominant_grid}</span>
    <span class="tag">八分反拍重心: ${V4.swing_ratio_pct.toFixed(1)}%</span>
    <span class="tag">拍号置信度: ${Math.round(V4.meter_confidence * 100)}%</span>
  `;

  // Draw NPS canvas
  const canvas = document.getElementById('npsCanvas');
  const ctx = canvas.getContext('2d');
  const { dpr, W, H } = canvasBox(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const dur = V1.audio_info.duration || 1;
  const maxN = Math.max(6, V4.peak_nps * 1.15);

  const xOf = (t) => 36 + (t / dur) * (W - 46);
  const yOf = (v) => H - 18 - (v / maxN) * (H - 30);

  // Subtle horizontal reference grid
  ctx.strokeStyle = 'rgba(148, 168, 224, 0.08)';
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach(f => {
    const gy = Math.round(yOf(maxN * f)) + 0.5;
    ctx.beginPath(); ctx.moveTo(34, gy); ctx.lineTo(W - 8, gy); ctx.stroke();
  });

  // Highlight burst zones
  ctx.fillStyle = 'rgba(255, 77, 109, 0.14)';
  V4.burst_sections.forEach(b => {
    const x0 = xOf(b.start_sec), x1 = xOf(b.end_sec);
    ctx.fillRect(x0, 8, Math.max(2, x1 - x0), H - 26);
  });

  // Highlight triplet zones
  ctx.fillStyle = 'rgba(255, 181, 71, 0.14)';
  V4.triplet_sections.forEach(tr => {
    const x0 = xOf(tr.start_sec), x1 = xOf(tr.end_sec);
    ctx.fillRect(x0, 8, Math.max(2, x1 - x0), H - 26);
  });

  // Mean NPS dashed line
  const meanY = Math.round(yOf(V4.mean_nps)) + 0.5;
  ctx.strokeStyle = 'rgba(167, 139, 250, 0.42)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(34, meanY); ctx.lineTo(W - 8, meanY); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#7a85a3';
  ctx.font = '10px "JetBrains Mono", Consolas, monospace';
  ctx.fillText(`${maxN.toFixed(0)}/s`, 4, 14);
  ctx.fillText(`${V4.mean_nps.toFixed(1)}`, 4, meanY + 3);

  // NPS polyline
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 1.7;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < V4.nps_times_sec.length; i++) {
    const x = xOf(V4.nps_times_sec[i]);
    const y = yOf(V4.nps_values[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  const npsN = V4.nps_times_sec.length;
  if (npsN > 1) {
    ctx.lineTo(xOf(V4.nps_times_sec[npsN - 1]), H - 18);
    ctx.lineTo(xOf(V4.nps_times_sec[0]), H - 18);
    ctx.closePath();
    const npsGrad = ctx.createLinearGradient(0, 8, 0, H - 18);
    npsGrad.addColorStop(0, 'rgba(34, 211, 238, 0.24)');
    npsGrad.addColorStop(1, 'rgba(34, 211, 238, 0)');
    ctx.fillStyle = npsGrad;
    ctx.fill();
  }

  // Clickable burst & triplet tags
  const bEl = document.getElementById('burstTags');
  const chips = [];
  V4.burst_sections.forEach(b => {
    chips.push(`<span class="tag clickable burst" onclick="jumpToTime(${b.start_sec})">▲ 爆发 ${fmtTime(b.start_sec)}–${fmtTime(b.end_sec)} (峰${b.peak_nps}/s)</span>`);
  });
  V4.triplet_sections.forEach(tr => {
    chips.push(`<span class="tag clickable triplet" onclick="jumpToTime(${tr.start_sec})">♪ 三连音段 ${fmtTime(tr.start_sec)}–${fmtTime(tr.end_sec)}</span>`);
  });
  (V4.extratone_sections || []).forEach(ex => {
    chips.push(`<span class="tag clickable extratone" onclick="jumpToTime(${ex.start_sec})">ϟ Extratone ${fmtTime(ex.start_sec)}–${fmtTime(ex.end_sec)} (~${Math.round(ex.peak_bpm)} BPM)</span>`);
  });
  (V4.stop_sections || []).forEach(st => {
    chips.push(`<span class="tag clickable stop" onclick="jumpToTime(${st.start_sec})">‖ 骤停 ${fmtTime(st.start_sec)} (${st.duration_ms}ms)</span>`);
  });
  bEl.innerHTML = chips.length ? chips.join('') : '<span class="tag">全曲物量分布较均匀，无极端单段爆发或纯三连音段落</span>';
}

function renderV3() {
  if (!V3) return;
  document.getElementById('v3Panel').style.display = 'grid';
  document.getElementById('v3Backend').textContent = `后端: ${V3.backend}`;
  const prevSec = (V3.preview_time_ms || 0) / 1000.0;
  document.getElementById('previewMeta').innerHTML =
    `推荐 PreviewTime: <strong class="link" onclick="jumpToTime(${prevSec})">${fmtTime(prevSec)} (${V3.preview_time_ms || 0} ms)</strong>`;

  const gEl = document.getElementById('genreList');
  gEl.innerHTML = V3.top_genres.slice(0, 4).map(g => `
    <div class="genre-row">
      <div class="genre-head"><strong>${g.label}</strong><span class="meta">${(g.probability * 100).toFixed(1)}%</span></div>
      <div class="genre-bar-bg"><div class="genre-bar-fill" style="width:${Math.min(100, g.probability * 100).toFixed(1)}%"></div></div>
      <div class="genre-reason">${g.reason}</div>
    </div>
  `).join('');

  const tEl = document.getElementById('acousticTags');
  const p = V3.acoustic_profile;
  const metricTags = [
    `四四拍指数 ${p.four_on_floor_score.toFixed(2)}`,
    `明亮度 ${Math.round(p.brightness_hz)} Hz`,
    `峰值因数 ${p.crest_factor_db.toFixed(1)} dB`,
    ...p.tags,
  ];
  tEl.innerHTML = metricTags.map(t => `<span class="tag">${t}</span>`).join('');

  const sBar = document.getElementById('structBar');
  const dur = V1.audio_info.duration || 1;
  const colorMap = {
    'Intro': '#242b44',
    'Break / Bridge': '#313c60',
    'Verse / Build-up': '#3b58cc',
    'Build-up': '#be7b26',
    'Chorus / Main': '#7856db',
    'Drop / Chorus': '#d93e66',
    'Outro': '#1c2236',
  };
  sBar.innerHTML = V3.structure.map(s => {
    const pct = Math.max(3, ((s.end_sec - s.start_sec) / dur) * 100);
    const bg = colorMap[s.label] || '#4f6bd8';
    return `<div class="struct-seg" style="width:${pct.toFixed(2)}%;background:${bg};" title="${s.label}: ${fmtTime(s.start_sec)}–${fmtTime(s.end_sec)}" onclick="jumpToTime(${s.start_sec})">${pct > 7 ? s.label.split(' ')[0] : ''}</div>`;
  }).join('');
  document.getElementById('structLegend').textContent = V3.structure
    .map(s => `${s.label}(${fmtTime(s.start_sec)})`).join(' → ');
}

function renderSegments() {
  if (!V2 || !V2.segments || V2.segments.length === 0) return;
  document.getElementById('v2SegmentsCard').style.display = 'block';
  const rInfo = V2.ramp_model ? ` · ${V2.ramp_model.rate_desc} (R²=${V2.ramp_model.r2})` : '';
  document.getElementById('v2SegMeta').textContent = `后端: ${V2.backend}${rInfo}`;
  const tbody = document.getElementById('segBody');
  tbody.innerHTML = '';
  V2.segments.forEach(s => {
    const tr = document.createElement('tr');
    let badge;
    if (s.segment_type === 'break') {
      badge = '<span class="badge brk">停顿过渡</span>';
    } else if (s.low_confidence || s.p85_ms > 120) {
      badge = '<span class="badge warn">不可靠(需人工)</span>';
    } else if (s.segment_type === 'accelerando') {
      badge = '<span class="badge acc">渐加速</span>';
    } else if (s.segment_type === 'ritardando') {
      badge = '<span class="badge rit">渐减速</span>';
    } else if (s.segment_type === 'high_bpm') {
      badge = '<span class="badge high">超高速</span>';
    } else {
      badge = '<span class="badge rec">恒速</span>';
    }
    tr.innerHTML = `
      <td>${fmtTime(s.start_sec)} – ${fmtTime(s.end_sec)} <span style="color:var(--muted)">(${s.start_sec}s)</span></td>
      <td>${badge}</td>
      <td>${s.start_bpm} → ${s.end_bpm}</td>
      <td>${s.mean_bpm}</td>
      <td>${s.beat_count}</td>
      <td>${s.p85_ms} ms</td>
    `;
    tr.onclick = () => jumpToTime(s.start_sec);
    tbody.appendChild(tr);
  });
}

function renderCandidates() {
  const tbody = document.getElementById('candBody');
  tbody.innerHTML = '';
  V1.candidates.forEach(c => {
    const tr = document.createElement('tr');
    if (!useV2Mode && Math.abs(c.snapped_bpm - activeBpm) < 0.05) tr.classList.add('selected');
    const diffStr = (c.first_onset_diff_ms >= 0 ? '+' : '') + c.first_onset_diff_ms.toFixed(1);
    tr.innerHTML = `
      <td><strong>${c.snapped_bpm}</strong> <span style="color:var(--muted)">(${c.bpm.toFixed(2)})</span> ${c.is_recommended ? '<span class="badge rec">V1推荐</span>' : ''}</td>
      <td>${c.relation}</td>
      <td>${c.offset_ms.toFixed(1)}</td>
      <td>${diffStr}</td>
      <td>${c.alignment_ratio.toFixed(2)}</td>
      <td>${c.autocorr_strength.toFixed(3)}</td>
      <td>${c.p85_ms.toFixed(1)}</td>
    `;
    tr.onclick = () => {
      useV2Mode = false;
      activeBpm = c.snapped_bpm;
      activeOffsetMs = c.offset_ms;
      updateActiveDisplay();
      renderCandidates();
    };
    tbody.appendChild(tr);
  });
}

function setExportTab(tab) {
  exportTab = tab;
  ['osu', 'rpe', 'mc', 'sm'].forEach(t => {
    const el = document.getElementById('tab' + t.charAt(0).toUpperCase() + t.slice(1));
    if (el) el.classList.toggle('tab-active', t === tab);
  });
  updateExportBox();
}

function buildDynamicPoints() {
  if (useV2Mode && V2 && V2.timing_points.length > 0) {
    return V2.timing_points.map(tp => ({
      t_ms: Math.max(0, tp.time_ms + v2ShiftMs),
      bpm: tp.bpm,
    }));
  }
  return [{ t_ms: Math.max(0, activeOffsetMs), bpm: activeBpm }];
}

function toFracBeat(b) {
  let whole = Math.floor(b + 1e-6);
  let rem = Math.round((b - whole) * 4);
  if (rem === 4) { whole += 1; rem = 0; }
  return [whole, rem, 4];
}

function getThinnedPoints() {
  const raw = buildDynamicPoints();
  const sel = document.getElementById('thinSelect');
  const tol = sel ? Number(sel.value) : 0;
  if (!tol || raw.length <= 2) return { pts: raw, rawLen: raw.length };
  const kept = [raw[0]];
  for (let i = 1; i < raw.length - 1; i++) {
    const lastBpm = kept[kept.length - 1].bpm;
    if (Math.abs(raw[i].bpm - lastBpm) / Math.max(1, lastBpm) >= tol) {
      kept.push(raw[i]);
    }
  }
  kept.push(raw[raw.length - 1]);
  return { pts: kept, rawLen: raw.length };
}

function downloadOsuTemplate() {
  const { pts } = getThinnedPoints();
  const tpLines = pts.map(p => `${Math.round(p.t_ms)},${(60000.0 / p.bpm).toFixed(6)},${meterNum},1,0,100,1,0`).join('\n');
  const fn = V1.audio_info.filename || 'audio.mp3';
  const title = fn.replace(/\.[^.]+$/, '');
  const osuBody = [
    'osu file format v14',
    '',
    '[General]',
    `AudioFilename: ${fn}`,
    'AudioLeadIn: 0',
    `PreviewTime: ${(V3 && V3.preview_time_ms) ? V3.preview_time_ms : -1}`,
    'Countdown: 0',
    'SampleSet: Soft',
    'Mode: 3',
    '',
    '[Metadata]',
    `Title:${title}`,
    `TitleUnicode:${title}`,
    'Artist:Unknown',
    'Creator:SongAnalyzer',
    'Version:Timing Template',
    '',
    '[Difficulty]',
    'HPDrainRate:5',
    'CircleSize:4',
    'OverallDifficulty:8',
    'ApproachRate:5',
    'SliderMultiplier:1.4',
    'SliderTickRate:1',
    '',
    '[TimingPoints]',
    tpLines,
    '',
    '[HitObjects]',
    ''
  ].join('\n');
  const blob = new Blob([osuBody], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${title} [Timing Template].osu`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  document.getElementById('audioLoadStatus').textContent = `已下载空白 .osu 制谱模板（共 ${pts.length} 条 TimingPoints）。`;
}

function updateExportBox() {
  const { pts, rawLen } = getThinnedPoints();
  const cntEl = document.getElementById('exportPointCount');
  if (cntEl) cntEl.textContent = pts.length === rawLen ? `共 ${pts.length} 点` : `已抽稀: ${pts.length} / ${rawLen} 点`;
  const ta = document.getElementById('chartExportText');

  if (exportTab === 'osu') {
    ta.value = pts.map(p => {
      const bl = 60000.0 / p.bpm;
      return `${Math.round(p.t_ms)},${bl.toFixed(6)},${meterNum},1,0,100,1,0`;
    }).join('\n');
    return;
  }

  // Compute cumulative beat coordinates
  const coords = [{ b: 0, bpm: pts[0].bpm }];
  let cum = 0;
  for (let i = 1; i < pts.length; i++) {
    const dt = Math.max(0, (pts[i].t_ms - pts[i - 1].t_ms) / 1000.0);
    cum += dt * (pts[i - 1].bpm / 60.0);
    coords.push({ b: Math.round(cum * 4) / 4, bpm: pts[i].bpm });
  }

  if (exportTab === 'rpe') {
    ta.value = JSON.stringify({
      META: { offset: Math.round(pts[0].t_ms) },
      BPMList: coords.map(c => ({ bpm: Number(c.bpm.toFixed(3)), startTime: toFracBeat(c.b) })),
    }, null, 2);
  } else if (exportTab === 'mc') {
    ta.value = JSON.stringify({
      time: coords.map(c => ({ beat: toFracBeat(c.b), bpm: Number(c.bpm.toFixed(3)) })),
      offset_ms_note: Math.round(pts[0].t_ms),
    }, null, 2);
  } else if (exportTab === 'sm') {
    const offSec = -(pts[0].t_ms / 1000.0);
    const bpmsStr = coords.map(c => `${c.b.toFixed(3)}=${c.bpm.toFixed(3)}`).join(',\n  ');
    ta.value = `#OFFSET:${offSec.toFixed(6)};\n#BPMS:\n  ${bpmsStr};`;
  }
}

function updateActiveDisplay() {
  const modeBtn = document.getElementById('modeToggleBtn');
  modeBtn.textContent = useV2Mode ? '模式: V2 逐拍变速' : `模式: 恒速 (${activeBpm} BPM)`;
  modeBtn.classList.toggle('is-v2', useV2Mode);

  const kpiBpm = document.getElementById('kpiBpm');
  const kpiOff = document.getElementById('kpiOffset');
  const kpiShift = document.getElementById('kpiShift');
  if (kpiBpm) kpiBpm.textContent = Number(activeBpm.toFixed(2));
  if (kpiOff) kpiOff.textContent = activeOffsetMs.toFixed(1);
  if (kpiShift) kpiShift.textContent = `${v2ShiftMs >= 0 ? '+' : ''}${v2ShiftMs.toFixed(1)} ms`;

  updateExportBox();
  drawWaveform();
}

function shiftOffset(delta) {
  if (useV2Mode) v2ShiftMs = Math.round((v2ShiftMs + delta) * 10) / 10;
  else activeOffsetMs = Math.round((activeOffsetMs + delta) * 10) / 10;
  updateActiveDisplay();
}

function scaleBpm(factor) {
  useV2Mode = false;
  activeBpm = Math.round(activeBpm * factor * 100) / 100;
  updateActiveDisplay();
  renderCandidates();
}

function resetParams() {
  useV2Mode = Boolean(V2 && V2.is_variable);
  activeBpm = V1.recommended_bpm;
  activeOffsetMs = V1.offset_ms;
  v2ShiftMs = 0.0;
  updateActiveDisplay();
  renderCandidates();
}

function copyTiming() {
  const text = document.getElementById('chartExportText').value;
  navigator.clipboard.writeText(text).then(() => {
    document.getElementById('audioLoadStatus').textContent = `已复制 ${exportTab.toUpperCase()} 格式时间轴到剪贴板。`;
  });
}

let waveHoverX = null;

function canvasBox(c) {
  const dpr = c._dpr || 1;
  return { dpr, W: c.width / dpr, H: c.height / dpr };
}

function fmtPreciseTime(sec) {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}:${rem < 10 ? '0' : ''}${rem.toFixed(2)}`;
}

function syncStatusDot() {
  const dot = document.getElementById('statusDot');
  if (!dot) return;
  dot.classList.toggle('playing', isPlaying);
  dot.classList.toggle('loaded', !isPlaying && Boolean(audioBuffer));
}

function drawWaveform() {
  const canvas = document.getElementById('waveCanvas');
  const ctx = canvas.getContext('2d');
  const { dpr, W, H } = canvasBox(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const peaks = V1.waveform_peaks;
  const dur = V1.audio_info.duration || 1;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const panRatio = Number(document.getElementById('panSlider').value) / 1000.0;

  const viewDur = dur / zoom;
  const startSec = panRatio * Math.max(0, dur - viewDur);
  const endSec = startSec + viewDur;
  document.getElementById('zoomLabel').textContent = `${zoom}x (${viewDur.toFixed(1)}s)`;
  document.getElementById('panLabel').textContent = `${startSec.toFixed(1)}s`;

  const rulerH = 19;
  const bodyH = H - rulerH;
  const midY = rulerH + bodyH / 2;

  // Top timeline ruler (osu!lazer style)
  ctx.fillStyle = 'rgba(10, 14, 25, 0.94)';
  ctx.fillRect(0, 0, W, rulerH);
  ctx.fillStyle = 'rgba(46, 58, 92, 0.72)';
  ctx.fillRect(0, rulerH - 1, W, 1);

  const tickSteps = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60];
  let tickStep = 5;
  for (let i = 0; i < tickSteps.length; i++) {
    if ((tickSteps[i] / viewDur) * W >= 86) { tickStep = tickSteps[i]; break; }
  }
  const firstTick = Math.ceil(startSec / tickStep) * tickStep;
  ctx.font = '10px "JetBrains Mono", Consolas, monospace';
  ctx.fillStyle = '#7380a3';
  ctx.strokeStyle = 'rgba(130, 148, 200, 0.26)';
  ctx.lineWidth = 1;
  for (let t = firstTick; t <= endSec + 1e-6; t += tickStep) {
    const tx = Math.round(((t - startSec) / viewDur) * W) + 0.5;
    if (tx < 2 || tx > W - 2) continue;
    ctx.beginPath(); ctx.moveTo(tx, rulerH - 5); ctx.lineTo(tx, rulerH); ctx.stroke();
    const label = tickStep < 1 ? fmtPreciseTime(t) : fmtTime(t);
    if (tx < W - 36) ctx.fillText(label, tx + 4, 13);
  }

  // Subtle horizontal reference rails inside waveform lane
  ctx.fillStyle = 'rgba(116, 138, 210, 0.08)';
  ctx.fillRect(0, Math.round(rulerH + bodyH * 0.25), W, 1);
  ctx.fillRect(0, Math.round(rulerH + bodyH * 0.75), W, 1);
  ctx.fillStyle = 'rgba(130, 152, 232, 0.20)';
  ctx.fillRect(0, Math.floor(midY), W, 1);

  // Waveform silhouette (crisp low-glare indigo core)
  const waveGrad = ctx.createLinearGradient(0, rulerH, 0, H);
  waveGrad.addColorStop(0, 'rgba(84, 118, 245, 0.26)');
  waveGrad.addColorStop(0.5, 'rgba(148, 170, 255, 0.72)');
  waveGrad.addColorStop(1, 'rgba(84, 118, 245, 0.26)');
  ctx.fillStyle = waveGrad;
  const n = peaks.length;
  for (let x = 0; x < W; x++) {
    const t = startSec + (x / W) * viewDur;
    const idx = Math.min(n - 1, Math.max(0, Math.floor((t / dur) * n)));
    const amp = peaks[idx] * (bodyH * 0.43);
    ctx.fillRect(x, midY - amp, 1.35, Math.max(1, amp * 2));
  }

  // Optional 3-band mapping reference overlays (Kick / Mid-Lead / High)
  if (V4) {
    const bands = [
      { id: 'chkKick', data: V4.band_kick, color: 'rgba(255, 181, 71, 0.95)', fill: 'rgba(255, 181, 71, 0.07)' },
      { id: 'chkMid',  data: V4.band_mid,  color: 'rgba(192, 132, 252, 0.95)', fill: 'rgba(192, 132, 252, 0.07)' },
      { id: 'chkHigh', data: V4.band_high, color: 'rgba(34, 211, 238, 0.95)', fill: 'rgba(34, 211, 238, 0.07)' },
    ];
    bands.forEach(b => {
      const cb = document.getElementById(b.id);
      if (!cb || !cb.checked || !b.data || b.data.length === 0) return;
      ctx.beginPath();
      const bn = b.data.length;
      for (let x = 0; x <= W; x += 2) {
        const cx = Math.min(W, x);
        const t = startSec + (cx / W) * viewDur;
        const idx = Math.min(bn - 1, Math.max(0, Math.floor((t / dur) * bn)));
        const y = H - 6 - b.data[idx] * (bodyH - 16);
        if (x === 0) ctx.moveTo(cx, y); else ctx.lineTo(cx, y);
      }
      ctx.strokeStyle = b.color;
      ctx.lineWidth = 1.65;
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.lineTo(W, H);
      ctx.lineTo(0, H);
      ctx.closePath();
      ctx.fillStyle = b.fill;
      ctx.fill();
    });
  }

  // Gimmick stop markers (V4.stop_sections): diagonal hatched pink zone + top/bottom neon rails + STOP pill
  if (V4 && V4.stop_sections && V4.stop_sections.length) {
    V4.stop_sections.forEach(st => {
      const s0 = st.start_sec;
      const s1 = st.start_sec + (st.duration_ms || 0) / 1000.0;
      if (s1 < startSec || s0 > endSec) return;
      const x0 = Math.max(0, ((s0 - startSec) / viewDur) * W);
      const x1 = Math.min(W, Math.max(x0 + 3, ((s1 - startSec) / viewDur) * W));
      const sw = x1 - x0;
      ctx.save();
      ctx.beginPath(); ctx.rect(x0, rulerH, sw, bodyH); ctx.clip();
      ctx.fillStyle = 'rgba(255, 102, 217, 0.11)';
      ctx.fillRect(x0, rulerH, sw, bodyH);
      ctx.strokeStyle = 'rgba(255, 102, 217, 0.24)';
      ctx.lineWidth = 1;
      for (let hx = x0 - bodyH; hx < x1 + bodyH; hx += 8) {
        ctx.beginPath(); ctx.moveTo(hx, H); ctx.lineTo(hx + bodyH, rulerH); ctx.stroke();
      }
      ctx.restore();
      ctx.fillStyle = 'rgba(255, 102, 217, 0.92)';
      ctx.fillRect(x0, rulerH, sw, 2.5);
      ctx.fillRect(x0, H - 2.5, sw, 2.5);
      const badgeX = Math.min(W - 36, x0 + 3);
      ctx.fillStyle = 'rgba(20, 10, 26, 0.86)';
      ctx.fillRect(badgeX, H - 19, 32, 13);
      ctx.strokeStyle = 'rgba(255, 102, 217, 0.72)';
      ctx.lineWidth = 1;
      ctx.strokeRect(badgeX + 0.5, H - 18.5, 31, 12);
      ctx.fillStyle = '#ff9be8';
      ctx.font = 'bold 9.5px "JetBrains Mono", Consolas, monospace';
      ctx.fillText('STOP', badgeX + 4, H - 9);
    });
  }

  const vline = (x, color, w, yTop = rulerH) => {
    const px = w >= 2 ? Math.round(x) : Math.round(x) + 0.5;
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.beginPath(); ctx.moveTo(px, yTop); ctx.lineTo(px, H); ctx.stroke();
  };

  const drawBeatLine = (x, isDownbeat) => {
    if (isDownbeat) {
      vline(x, 'rgba(255, 77, 109, 0.92)', 2, rulerH);
      ctx.fillStyle = '#ff4d6d';
      ctx.fillRect(Math.round(x) - 2, rulerH - 4, 4, 4);
    } else {
      vline(x, 'rgba(168, 184, 232, 0.25)', 1, rulerH);
    }
  };

  if (useV2Mode && V2 && V2.beat_times_sec.length > 0) {
    const shiftSec = v2ShiftMs / 1000.0;
    for (let k = 0; k < V2.beat_times_sec.length; k++) {
      const bt = V2.beat_times_sec[k] + shiftSec;
      if (bt < startSec) continue;
      if (bt > endSec) break;
      const x = ((bt - startSec) / viewDur) * W;
      drawBeatLine(x, k % meterNum === 0);
    }
  } else {
    const period = 60.0 / activeBpm;
    const offsetSec = activeOffsetMs / 1000.0;
    let k = Math.floor((startSec - offsetSec) / period);
    while (true) {
      const bt = offsetSec + k * period;
      if (bt > endSec) break;
      if (bt >= startSec) {
        const x = ((bt - startSec) / viewDur) * W;
        const isDownbeat = ((k % meterNum) + meterNum) % meterNum === 0;
        drawBeatLine(x, isDownbeat);
      }
      k++;
    }
  }

  if (loopA !== null && loopB !== null && loopB > loopA) {
    const lx0 = Math.max(0, ((loopA - startSec) / viewDur) * W);
    const lx1 = Math.min(W, ((loopB - startSec) / viewDur) * W);
    if (lx1 > 0 && lx0 < W) {
      ctx.fillStyle = loopEnabled ? 'rgba(116, 144, 255, 0.16)' : 'rgba(116, 144, 255, 0.06)';
      ctx.fillRect(lx0, rulerH, Math.max(2, lx1 - lx0), bodyH);
      if (loopEnabled) {
        ctx.fillStyle = 'rgba(116, 144, 255, 0.72)';
        ctx.fillRect(lx0, rulerH, Math.max(2, lx1 - lx0), 2);
      }
    }
  }
  [['A', loopA], ['B', loopB]].forEach(([lbl, secVal]) => {
    if (secVal !== null && secVal >= startSec && secVal <= endSec) {
      const mx = ((secVal - startSec) / viewDur) * W;
      vline(mx, '#7c93ff', 2, rulerH);
      const bx = Math.min(W - 18, Math.max(1, Math.round(mx) + 2));
      ctx.fillStyle = '#182144';
      ctx.fillRect(bx, rulerH + 3, 15, 14);
      ctx.strokeStyle = '#7c93ff';
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, rulerH + 3.5, 14, 13);
      ctx.fillStyle = '#dce4ff';
      ctx.font = 'bold 10px "JetBrains Mono", Consolas, monospace';
      ctx.fillText(lbl, bx + 4, rulerH + 13);
    }
  });

  // Hover crosshair + ruler timecode badge
  if (waveHoverX !== null && waveHoverX >= 0 && waveHoverX <= W) {
    const hx = Math.round(waveHoverX) + 0.5;
    const hSec = startSec + (waveHoverX / W) * viewDur;
    ctx.save();
    ctx.strokeStyle = 'rgba(204, 218, 255, 0.36)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, rulerH); ctx.lineTo(hx, H); ctx.stroke();
    ctx.setLineDash([]);
    const tag = fmtPreciseTime(hSec);
    ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
    const tw = Math.max(44, Math.ceil(ctx.measureText(tag).width) + 10);
    const tx = Math.min(W - tw - 2, Math.max(2, waveHoverX - tw / 2));
    ctx.fillStyle = '#141c33';
    ctx.fillRect(tx, 2, tw, 15);
    ctx.strokeStyle = 'rgba(167, 139, 250, 0.65)';
    ctx.strokeRect(tx + 0.5, 2.5, tw - 1, 14);
    ctx.fillStyle = '#e8eeff';
    ctx.fillText(tag, tx + 5, 12.5);
    ctx.restore();
  }

  // Glowing electric-cyan playhead beam
  if (isPlaying && audioCtx) {
    const curSec = playStartSongTime + (audioCtx.currentTime - playStartCtxTime);
    if (curSec >= startSec && curSec <= endSec) {
      const px = ((curSec - startSec) / viewDur) * W;
      ctx.save();
      ctx.shadowColor = 'rgba(34, 211, 238, 0.95)';
      ctx.shadowBlur = 11;
      vline(px, '#ecfeff', 2, 0);
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.moveTo(px - 5.5, 0); ctx.lineTo(px + 5.5, 0); ctx.lineTo(px, 7.5);
      ctx.closePath(); ctx.fill();
      ctx.restore();
    }
  }
}

function drawCurve() {
  const canvas = document.getElementById('curveCanvas');
  const ctx = canvas.getContext('2d');
  const { dpr, W, H } = canvasBox(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!V2 || (V2.viterbi_bpms.length === 0 && V2.beat_bpms.length === 0)) return;

  const dur = V1.audio_info.duration || 1;
  let rawMin = Infinity, rawMax = -Infinity;
  const scan = (arr) => {
    if (!arr) return;
    for (let i = 0; i < arr.length; i++) {
      const v = Number(arr[i]);
      if (Number.isFinite(v) && v > 0) {
        if (v < rawMin) rawMin = v;
        if (v > rawMax) rawMax = v;
      }
    }
  };
  scan(V2.viterbi_bpms);
  scan(V2.beat_bpms);
  if (V2.segments) {
    V2.segments.forEach(s => {
      if (s.start_bpm > 0) { rawMin = Math.min(rawMin, s.start_bpm); rawMax = Math.max(rawMax, s.start_bpm); }
      if (s.end_bpm > 0) { rawMin = Math.min(rawMin, s.end_bpm); rawMax = Math.max(rawMax, s.end_bpm); }
      if (s.mean_bpm > 0) { rawMin = Math.min(rawMin, s.mean_bpm); rawMax = Math.max(rawMax, s.mean_bpm); }
    });
  }
  if (!Number.isFinite(rawMin) || !Number.isFinite(rawMax)) return;

  const span = Math.max(10, rawMax - rawMin);
  const pad = Math.max(12, span * 0.12);
  const roundUnit = rawMax >= 1000 ? 100 : (rawMax >= 400 ? 50 : 10);
  const minB = Math.max(40, Math.floor((rawMin - pad) / roundUnit) * roundUnit);
  const maxB = Math.ceil((rawMax + pad) / roundUnit) * roundUnit;

  const leftPad = maxB >= 1000 ? 56 : 46;
  const yOf = (b) => H - 18 - ((b - minB) / Math.max(1, maxB - minB)) * (H - 34);
  const xOf = (t) => leftPad + (t / dur) * (W - leftPad - 12);

  ctx.strokeStyle = 'rgba(150, 170, 224, 0.10)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#7a85a3';
  ctx.font = '10.5px "JetBrains Mono", Consolas, monospace';
  const rawStep = (maxB - minB) / 5;
  const niceSteps = [10, 20, 25, 50, 100, 200, 250, 500, 1000];
  let step = niceSteps[niceSteps.length - 1];
  for (let i = 0; i < niceSteps.length; i++) {
    if (niceSteps[i] >= rawStep) { step = niceSteps[i]; break; }
  }
  for (let b = minB; b <= maxB; b += step) {
    const y = Math.round(yOf(b)) + 0.5;
    ctx.beginPath(); ctx.moveTo(leftPad - 4, y); ctx.lineTo(W - 8, y); ctx.stroke();
    ctx.fillText(String(b), 6, y + 3.5);
  }

  ctx.fillStyle = 'rgba(34, 211, 238, 0.56)';
  const beatStride = V2.beat_bpms.length > 1500 ? Math.ceil(V2.beat_bpms.length / 1500) : 1;
  for (let i = 0; i < V2.beat_bpms.length; i += beatStride) {
    const x = xOf(V2.beat_times_sec[i]);
    const y = yOf(V2.beat_bpms[i]);
    ctx.beginPath(); ctx.arc(x, y, 2.2, 0, Math.PI * 2); ctx.fill();
  }

  ctx.strokeStyle = '#7c93ff';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.shadowColor = 'rgba(124, 147, 255, 0.65)';
  ctx.shadowBlur = 7;
  ctx.beginPath();
  for (let i = 0; i < V2.viterbi_times_sec.length; i++) {
    const x = xOf(V2.viterbi_times_sec[i]);
    const y = yOf(V2.viterbi_bpms[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.shadowBlur = 0;
}

function scheduleClick(when, isDownbeat) {
  if (clickMuted || !audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'triangle';
  osc.frequency.setValueAtTime(isDownbeat ? 1250 : 820, when);
  gain.gain.setValueAtTime(isDownbeat ? 0.35 : 0.2, when);
  gain.gain.exponentialRampToValueAtTime(0.001, when + 0.032);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start(when);
  osc.stop(when + 0.038);
}

function getCurrentViewOrPlaySec() {
  if (isPlaying && audioCtx) {
    return playStartSongTime + (audioCtx.currentTime - playStartCtxTime);
  }
  const dur = V1.audio_info.duration || 60;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const panRatio = Number(document.getElementById('panSlider').value) / 1000.0;
  return panRatio * Math.max(0, dur - dur / zoom);
}

function setLoopPoint(which) {
  const sec = Math.round(getCurrentViewOrPlaySec() * 100) / 100;
  if (which === 'A') loopA = sec;
  else loopB = sec;
  if (loopA !== null && loopB !== null && loopB <= loopA) {
    const tmp = loopA; loopA = loopB; loopB = tmp;
  }
  if (loopA !== null && loopB !== null && loopB > loopA && !loopEnabled) {
    loopEnabled = true;
    document.getElementById('loopBtn').textContent = 'A-B循环: 开';
    document.getElementById('loopBtn').classList.add('active');
  }
  drawWaveform();
}

function toggleLoop() {
  loopEnabled = !loopEnabled;
  const btn = document.getElementById('loopBtn');
  btn.textContent = loopEnabled ? 'A-B循环: 开' : 'A-B循环: 关';
  btn.classList.toggle('active', loopEnabled);
  drawWaveform();
}

function clearLoop() {
  loopA = null; loopB = null; loopEnabled = false;
  const btn = document.getElementById('loopBtn');
  btn.textContent = 'A-B循环: 关';
  btn.classList.remove('active');
  drawWaveform();
}

function startPlaybackFrom(startSec) {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  if (sourceNode) { try { sourceNode.onended = null; sourceNode.stop(); } catch (e) {} sourceNode = null; }

  playStartSongTime = startSec;
  playStartCtxTime = audioCtx.currentTime + 0.04;

  if (audioBuffer) {
    sourceNode = audioCtx.createBufferSource();
    sourceNode.buffer = audioBuffer;
    sourceNode.connect(audioCtx.destination);
    sourceNode.start(playStartCtxTime, Math.min(startSec, Math.max(0, audioBuffer.duration - 0.1)));
    sourceNode.onended = () => { if (isPlaying && !loopEnabled) stopPlayback(); };
  }

  if (useV2Mode && V2 && V2.beat_times_sec.length > 0) {
    const shiftSec = v2ShiftMs / 1000.0;
    nextBeatIdx = V2.beat_times_sec.findIndex(t => (t + shiftSec) >= startSec);
    if (nextBeatIdx < 0) nextBeatIdx = V2.beat_times_sec.length;
  } else {
    const period = 60.0 / activeBpm;
    const offsetSec = activeOffsetMs / 1000.0;
    nextBeatIdx = Math.ceil((startSec - offsetSec) / period);
  }
}

function runScheduler() {
  if (!isPlaying || !audioCtx) return;
  const nowCtx = audioCtx.currentTime;
  const curSongSec = playStartSongTime + (nowCtx - playStartCtxTime);
  if (loopEnabled && loopA !== null && loopB !== null && loopB > loopA && curSongSec >= loopB) {
    startPlaybackFrom(loopA);
    return;
  }
  const lookAhead = 0.14;

  if (useV2Mode && V2 && V2.beat_times_sec.length > 0) {
    const shiftSec = v2ShiftMs / 1000.0;
    while (nextBeatIdx < V2.beat_times_sec.length) {
      const beatSongTime = V2.beat_times_sec[nextBeatIdx] + shiftSec;
      const beatCtxTime = playStartCtxTime + (beatSongTime - playStartSongTime);
      if (beatCtxTime > nowCtx + lookAhead) break;
      if (beatCtxTime >= nowCtx - 0.02) {
        scheduleClick(Math.max(nowCtx, beatCtxTime), nextBeatIdx % meterNum === 0);
      }
      nextBeatIdx++;
    }
  } else {
    const period = 60.0 / activeBpm;
    const offsetSec = activeOffsetMs / 1000.0;
    while (true) {
      const beatSongTime = offsetSec + nextBeatIdx * period;
      const beatCtxTime = playStartCtxTime + (beatSongTime - playStartSongTime);
      if (beatCtxTime > nowCtx + lookAhead) break;
      if (beatCtxTime >= nowCtx - 0.02) {
        const isDownbeat = ((nextBeatIdx % meterNum) + meterNum) % meterNum === 0;
        scheduleClick(Math.max(nowCtx, beatCtxTime), isDownbeat);
      }
      nextBeatIdx++;
    }
  }
  drawWaveform();
}

function stopPlayback() {
  isPlaying = false;
  if (schedulerTimer) { clearInterval(schedulerTimer); schedulerTimer = null; }
  if (sourceNode) { try { sourceNode.stop(); } catch (e) {} sourceNode = null; }
  const btn = document.getElementById('playBtn');
  btn.textContent = audioBuffer ? '同步播放原曲 + 节拍器' : '播放节拍器';
  btn.classList.remove('active');
  syncStatusDot();
}

function togglePlayback() {
  if (isPlaying) { stopPlayback(); return; }
  const dur = V1.audio_info.duration || 60;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const panRatio = Number(document.getElementById('panSlider').value) / 1000.0;
  let startSec = panRatio * Math.max(0, dur - dur / zoom);
  if (loopEnabled && loopA !== null && loopB !== null && loopB > loopA) {
    startSec = loopA;
  }
  startPlaybackFrom(startSec);
  isPlaying = true;
  const btn = document.getElementById('playBtn');
  btn.textContent = '停止';
  btn.classList.add('active');
  syncStatusDot();
  schedulerTimer = setInterval(runScheduler, 25);
}

document.getElementById('playBtn').onclick = togglePlayback;
document.getElementById('modeToggleBtn').onclick = () => {
  if (!V2 || V2.beat_times_sec.length === 0) return;
  useV2Mode = !useV2Mode;
  if (isPlaying) stopPlayback();
  updateActiveDisplay();
  renderCandidates();
};
document.getElementById('muteClickBtn').onclick = () => {
  clickMuted = !clickMuted;
  const btn = document.getElementById('muteClickBtn');
  btn.textContent = clickMuted ? '节拍声: 关' : '节拍声: 开';
  btn.classList.toggle('is-muted', clickMuted);
};
document.getElementById('zoomSlider').oninput = drawWaveform;
document.getElementById('panSlider').oninput = drawWaveform;

document.getElementById('audioFileInput').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  stopPlayback();
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  document.getElementById('audioLoadStatus').textContent = `正在解码 ${file.name} ...`;
  try {
    const arr = await file.arrayBuffer();
    audioBuffer = await audioCtx.decodeAudioData(arr);
    document.getElementById('audioLoadStatus').textContent =
      `已加载 ${file.name}（${fmtTime(audioBuffer.duration)}），点击「同步播放原曲 + 节拍器」即可实时校准。`;
    document.getElementById('playBtn').textContent = '同步播放原曲 + 节拍器';
    syncStatusDot();
  } catch (err) {
    document.getElementById('audioLoadStatus').textContent = `解码失败：${err.message}`;
  }
};

let tapTimes = [];
function handleTapBpm() {
  const now = performance.now();
  if (tapTimes.length > 0 && now - tapTimes[tapTimes.length - 1] > 2200) {
    tapTimes = [];
  }
  tapTimes.push(now);
  if (tapTimes.length > 10) tapTimes.shift();
  const btn = document.getElementById('tapBtn');
  if (tapTimes.length >= 2) {
    const intervals = [];
    for (let i = 1; i < tapTimes.length; i++) intervals.push(tapTimes[i] - tapTimes[i - 1]);
    const avgMs = intervals.reduce((a, b) => a + b, 0) / intervals.length;
    const estBpm = Math.round((60000.0 / avgMs) * 10) / 10;
    btn.textContent = `Tap: ${estBpm} BPM`;
    document.getElementById('audioLoadStatus').textContent =
      `手动 Tap 测速：${estBpm} BPM（已采样 ${tapTimes.length} 次；按住 Shift+T 可直接应用到恒速模式）`;
  } else {
    btn.textContent = 'Tap 测速 (继续按 T)';
  }
}

document.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  if (e.code === 'Space') {
    e.preventDefault();
    togglePlayback();
  } else if (e.key === 'ArrowLeft') {
    e.preventDefault();
    shiftOffset(e.shiftKey ? -5 : -1);
  } else if (e.key === 'ArrowRight') {
    e.preventDefault();
    shiftOffset(e.shiftKey ? 5 : 1);
  } else if (e.key === '[') {
    setLoopPoint('A');
  } else if (e.key === ']') {
    setLoopPoint('B');
  } else if (e.key === 't' || e.key === 'T') {
    if (e.shiftKey && tapTimes.length >= 3) {
      const intervals = [];
      for (let i = 1; i < tapTimes.length; i++) intervals.push(tapTimes[i] - tapTimes[i - 1]);
      const avgMs = intervals.reduce((a, b) => a + b, 0) / intervals.length;
      useV2Mode = false;
      activeBpm = Math.round((60000.0 / avgMs) * 10) / 10;
      updateActiveDisplay();
      renderCandidates();
    } else {
      handleTapBpm();
    }
  }
});

// Direct waveform interactions: wheel zoom around cursor, drag pan, click-to-seek, hover timecode
(function bindWaveformInteractions() {
  const wc = document.getElementById('waveCanvas');
  const readout = document.getElementById('waveCursorReadout');
  const zoomEl = document.getElementById('zoomSlider');
  const panEl = document.getElementById('panSlider');
  if (!wc) return;

  let dragging = false;
  let didDrag = false;
  let dragStartX = 0;
  let dragStartPanSec = 0;

  const viewState = () => {
    const dur = V1.audio_info.duration || 1;
    const zoom = Number(zoomEl.value);
    const viewDur = dur / zoom;
    const maxStart = Math.max(0.001, dur - viewDur);
    const startSec = (Number(panEl.value) / 1000.0) * maxStart;
    return { dur, zoom, viewDur, maxStart, startSec };
  };

  wc.addEventListener('mousedown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    dragging = true;
    didDrag = false;
    dragStartX = e.clientX;
    dragStartPanSec = viewState().startSec;
    wc.classList.add('dragging');
  });

  window.addEventListener('mousemove', (e) => {
    const rect = wc.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const st = viewState();
    if (dragging) {
      const dx = e.clientX - dragStartX;
      if (Math.abs(dx) >= 4) didDrag = true;
      if (didDrag && rect.width > 0) {
        const dt = -(dx / rect.width) * st.viewDur;
        const nextStart = Math.min(st.maxStart, Math.max(0, dragStartPanSec + dt));
        panEl.value = Math.round((nextStart / st.maxStart) * 1000);
        waveHoverX = Math.min(rect.width, Math.max(0, x));
        drawWaveform();
      }
      return;
    }
    if (x >= 0 && x <= rect.width && e.clientY >= rect.top && e.clientY <= rect.bottom) {
      waveHoverX = x;
      const hoverSec = st.startSec + (x / Math.max(1, rect.width)) * st.viewDur;
      if (readout) {
        readout.textContent = `光标 ${fmtPreciseTime(hoverSec)} (${Math.round(hoverSec * 1000)} ms)`;
        readout.classList.add('active');
      }
      drawWaveform();
    }
  });

  window.addEventListener('mouseup', (e) => {
    if (!dragging) return;
    dragging = false;
    wc.classList.remove('dragging');
    if (!didDrag) {
      const rect = wc.getBoundingClientRect();
      const x = Math.min(rect.width, Math.max(0, e.clientX - rect.left));
      const st = viewState();
      const clickedSec = Math.min(st.dur, Math.max(0, st.startSec + (x / Math.max(1, rect.width)) * st.viewDur));
      if (isPlaying) {
        startPlaybackFrom(clickedSec);
        drawWaveform();
      } else {
        jumpToTime(clickedSec);
      }
    }
  });

  wc.addEventListener('mouseleave', () => {
    if (!dragging) {
      waveHoverX = null;
      if (readout) {
        readout.textContent = '滚轮缩放 · 拖拽平移 · 点击定位';
        readout.classList.remove('active');
      }
      drawWaveform();
    }
  });

  wc.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = wc.getBoundingClientRect();
    const relX = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const st = viewState();
    const anchorSec = st.startSec + relX * st.viewDur;
    const step = e.deltaY < 0 ? Math.max(1, Math.round(st.zoom * 0.2)) : -Math.max(1, Math.round(st.zoom * 0.2));
    const nextZoom = Math.min(Number(zoomEl.max), Math.max(Number(zoomEl.min), st.zoom + step));
    if (nextZoom === st.zoom) return;
    zoomEl.value = nextZoom;
    const nextViewDur = st.dur / nextZoom;
    const nextMaxStart = Math.max(0.001, st.dur - nextViewDur);
    const nextStart = Math.min(nextMaxStart, Math.max(0, anchorSec - relX * nextViewDur));
    panEl.value = Math.round((nextStart / nextMaxStart) * 1000);
    drawWaveform();
  }, { passive: false });
})();

// Keep canvas backing stores crisp across DPR and viewport resizes.
function fitCanvas(c) {
  if (!c) return false;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(c.clientWidth), h = Math.round(c.clientHeight);
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (!w || !h || (c.width === pw && c.height === ph && c._dpr === dpr)) return false;
  c.width = pw; c.height = ph; c._dpr = dpr;
  return true;
}
function refitAllCanvases() {
  if (fitCanvas(document.getElementById('waveCanvas'))) drawWaveform();
  if (V4 && fitCanvas(document.getElementById('npsCanvas'))) renderV4();
  if (fitCanvas(document.getElementById('curveCanvas'))) drawCurve();
}
let fitTimer = null;
window.addEventListener('resize', () => { clearTimeout(fitTimer); fitTimer = setTimeout(refitAllCanvases, 80); });
document.getElementById('v2CurveFold').addEventListener('toggle', refitAllCanvases);

initUI();
syncStatusDot();
refitAllCanvases();
</script>
</body>
</html>
"""


def generate_html_report(
    v1_result: BpmAnalysisResult,
    output_path: str,
    v2_result: Optional[VariableTempoResult] = None,
    v3_result: Optional[StyleAnalysisResult] = None,
    v4_result: Optional[RhythmGameResult] = None,
    quality_result: Optional[AudioQualityResult] = None,
) -> str:
    """Render a self-contained offline interactive HTML workbench (V1 + V2 + V3 + V4 + Quality)."""
    title = html.escape(v1_result.audio_info.get("filename", "Audio Track"))
    payload = {
        "v1": v1_result.to_dict(),
        "v2": v2_result.to_dict() if v2_result else None,
        "v3": v3_result.to_dict() if v3_result else None,
        "v4": v4_result.to_dict() if v4_result else None,
        "quality": quality_result.to_dict() if quality_result else None,
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    content = HTML_TEMPLATE.replace("__TITLE__", title).replace("__DATA_JSON__", data_json)
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path
