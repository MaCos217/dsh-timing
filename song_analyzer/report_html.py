"""Single-file offline interactive HTML workbench (V4 Complete: BPM + Variable Tempo + Style/Key + Rhythm-Game Suite)."""

from __future__ import annotations

from datetime import datetime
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
<title>__TITLE__ — DSH / TIMING 音频分析报告</title>
<style>
  :root {
    --bg: #0b0d12;
    --surface: #11141c;
    --surface-2: #161a24;
    --well: #0d1017;
    --border: rgba(255, 255, 255, 0.08);
    --border-hi: rgba(255, 255, 255, 0.16);
    --text: #f1f5f9;
    --text-2: #94a3b8;
    --muted: #64748b;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --accent-soft: rgba(56, 189, 248, 0.12);
    --accent-border: rgba(56, 189, 248, 0.32);
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --radius: 10px;
    --radius-sm: 6px;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI Variable Text", "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI", sans-serif;
    --mono: ui-monospace, "SF Mono", "Cascadia Code", "JetBrains Mono", Menlo, Consolas, monospace;
  }

  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  html { color-scheme: dark; }

  body {
    margin: 0;
    padding: 0 24px 56px;
    background: var(--bg);
    color: var(--text);
    font: 13.5px/1.6 var(--sans);
    -webkit-font-smoothing: antialiased;
  }

  ::selection { background: rgba(56, 189, 248, 0.24); color: #fff; }

  .num, .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .link {
    color: var(--accent);
    cursor: pointer;
    text-decoration: none;
    border-bottom: 1px dashed rgba(56, 189, 248, 0.4);
    transition: color 0.15s, border-color 0.15s;
  }
  .link:hover { color: var(--accent-2); border-bottom-color: rgba(129, 140, 248, 0.7); }

  .shell {
    max-width: 1120px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 32px;
  }

  /* ---------- Top Bar ---------- */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px 20px;
    padding: 18px 0 16px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .brand-star { width: 19px; height: 19px; flex: none; display: block; }
  .brand-word {
    font: 600 12px/1 var(--mono);
    letter-spacing: 0.10em;
    color: var(--text);
    text-transform: uppercase;
  }
  .brand-sep { color: var(--muted); opacity: 0.55; margin: 0 2px; }
  .brand-sub {
    font: 500 11.5px/1 var(--mono);
    letter-spacing: 0.08em;
    color: var(--muted);
    text-transform: uppercase;
  }
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .gen-time {
    font: 11.5px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
  }

  /* ---------- Buttons & Inputs ---------- */
  button, .file-btn, .select {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    height: 30px;
    padding: 0 10px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-2);
    font: 500 12px/1 var(--sans);
    font-variant-numeric: tabular-nums;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
    transition: background 0.14s, border-color 0.14s, color 0.14s;
  }
  button:hover, .file-btn:hover, .select:hover {
    background: #1c2130;
    border-color: var(--border-hi);
    color: var(--text);
  }
  button:focus-visible, .select:focus-visible, input[type="range"]:focus-visible {
    outline: 1px solid var(--accent);
    outline-offset: 1px;
  }
  button.ghost {
    background: transparent;
    border-color: var(--border);
    color: var(--text-2);
  }
  button.ghost:hover {
    background: var(--surface);
    color: var(--text);
  }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #07111a;
    font-weight: 600;
  }
  button.primary:hover {
    background: #5cc9fa;
    border-color: #5cc9fa;
    color: #050d14;
  }
  button.active {
    background: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
  }
  button.primary.active {
    background: var(--accent-2);
    border-color: var(--accent-2);
    color: #0b0d12;
  }
  #muteClickBtn.is-muted {
    background: transparent;
    color: var(--muted);
  }
  #modeToggleBtn.is-v2 {
    background: rgba(129, 140, 248, 0.12);
    border-color: rgba(129, 140, 248, 0.34);
    color: #c7d2fe;
  }
  input[type="file"] { display: none; }

  .seg { display: inline-flex; }
  .seg > button { border-radius: 0; margin-left: -1px; padding: 0 7.5px; }
  .seg > button:first-child { border-radius: var(--radius-sm) 0 0 var(--radius-sm); margin-left: 0; }
  .seg > button:last-child { border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
  .seg > button:hover { position: relative; z-index: 1; }

  .select {
    -webkit-appearance: none;
    appearance: none;
    padding: 0 24px 0 9px;
    font: 11.5px/1 var(--mono);
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 7px center;
    background-size: 11px;
  }

  .svg-ico { width: 13px; height: 13px; flex: none; display: inline-block; }

  /* ---------- Hero (Frameless 2/3 + 1/3) ---------- */
  .hero-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.95fr) minmax(260px, 1fr);
    gap: 28px 44px;
    align-items: start;
    padding-top: 4px;
  }
  .hero-filename {
    margin: 0 0 10px;
    font-size: 15px;
    font-weight: 500;
    color: var(--text-2);
    word-break: break-word;
  }
  .hero-bpm-row {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px 18px;
    margin-bottom: 16px;
  }
  .hero-bpm {
    font: 700 clamp(44px, 5.4vw, 62px)/1.02 var(--mono);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.03em;
    color: var(--accent);
  }
  .hero-bpm.compact {
    font-size: clamp(36px, 4.4vw, 50px);
  }
  .hero-bpm-unit {
    font: 600 15px/1 var(--mono);
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-left: 6px;
  }
  .hero-offset {
    font: 500 14px/1.3 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-2);
    padding-left: 16px;
    border-left: 1px solid var(--border);
  }
  .hero-offset strong { color: var(--text); font-weight: 600; }

  .pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 16px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 24px;
    padding: 0 10px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text-2);
    font: 500 11.5px/1 var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .pill.accent { color: var(--accent); background: rgba(56, 189, 248, 0.08); border-color: rgba(56, 189, 248, 0.24); }
  .pill.ok { color: var(--ok); background: rgba(52, 211, 153, 0.08); border-color: rgba(52, 211, 153, 0.22); }
  .pill.warn { color: var(--warn); background: rgba(251, 191, 36, 0.08); border-color: rgba(251, 191, 36, 0.24); }
  .pill.danger { color: var(--danger); background: rgba(248, 113, 113, 0.08); border-color: rgba(248, 113, 113, 0.24); }

  .hero-verdict {
    margin: 0;
    max-width: 660px;
    font-size: 13.5px;
    line-height: 1.65;
    color: var(--text-2);
  }
  .hero-verdict strong { color: var(--text); font-weight: 600; }

  /* Frameless Spec Table */
  .spec-list {
    margin: 0;
    padding: 0;
    list-style: none;
    border-top: 1px solid var(--border);
  }
  .spec-list li {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 14px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
    font-size: 12.5px;
  }
  .spec-k { color: var(--muted); white-space: nowrap; }
  .spec-v {
    color: var(--text);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
    word-break: break-word;
  }

  /* ---------- Collapsible Diagnostic Strip ---------- */
  details.diag-bar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  details.diag-bar > summary {
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 18px;
    cursor: pointer;
    user-select: none;
    color: var(--text-2);
    font-size: 13px;
    font-weight: 500;
  }
  details.diag-bar > summary::-webkit-details-marker { display: none; }
  details.diag-bar > summary:hover { color: var(--text); }
  .diag-title { display: inline-flex; align-items: center; gap: 9px; }
  .diag-chev {
    display: inline-block;
    width: 12px;
    color: var(--muted);
    font: 600 13px/1 var(--mono);
    transition: transform 0.16s ease, color 0.16s ease;
  }
  details.diag-bar[open] .diag-chev { transform: rotate(90deg); color: var(--accent); }
  .diag-meta {
    font: 11.5px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
  }
  .diag-body {
    padding: 4px 22px 18px;
    border-top: 1px solid var(--border);
  }
  .diag-notes {
    margin: 12px 0 0;
    padding: 0 0 0 16px;
    display: grid;
    gap: 7px;
    color: var(--text-2);
    font-size: 12.5px;
    line-height: 1.65;
  }
  .diag-notes strong { color: var(--text); font-weight: 600; }
  .diag-notes code {
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--well);
    border: 1px solid var(--border);
    color: #cbd5e1;
    font-size: 11.5px;
  }

  /* ---------- Segmented Pill Tabs ---------- */
  .nav-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }
  .nav-pills {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
  }
  .nav-pill {
    height: 30px;
    padding: 0 14px;
    border-radius: 999px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-2);
    font: 500 12.5px/1 var(--sans);
  }
  .nav-pill:hover {
    background: rgba(255, 255, 255, 0.04);
    border-color: transparent;
    color: var(--text);
  }
  .nav-pill.active {
    background: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
    font-weight: 600;
  }
  .nav-count {
    font: 11px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: inherit;
    opacity: 0.78;
    margin-left: 2px;
  }
  .kbd-inline {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
  }
  kbd {
    display: inline-block;
    padding: 2px 5px;
    border-radius: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text-2);
    font: 10px/1 var(--mono);
    margin-right: 3px;
  }

  /* ---------- Tab Panels & Cards ---------- */
  .tab-panel {
    display: none;
    flex-direction: column;
    gap: 24px;
  }
  .tab-panel.active { display: flex; }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px 28px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-bottom: 18px;
  }
  .card-head h2 {
    margin: 0;
    font-size: 14.5px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .card-meta {
    font: 11.5px/1.3 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
  }
  .two-col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr));
    gap: 24px;
  }

  /* ---------- Workbench Controls & Waveform ---------- */
  .wb-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px 12px;
    padding-bottom: 16px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }
  .wb-group {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
  }
  .vsep {
    width: 1px;
    height: 18px;
    background: var(--border);
    margin: 0 3px;
  }

  .status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 16px;
    margin-bottom: 10px;
  }
  .status-left {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }
  .status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex: none;
    background: var(--muted);
  }
  .status-dot.loaded { background: var(--ok); }
  .status-dot.playing { background: var(--accent); }
  .status-text {
    font: 12px/1.4 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-2);
  }
  .cursor-readout {
    font: 11.5px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
  }
  .cursor-readout.active { color: var(--accent); }

  canvas {
    width: 100%;
    display: block;
    background: var(--well);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  #waveCanvas {
    height: clamp(232px, 30vh, 310px);
    cursor: crosshair;
    touch-action: pan-y;
  }
  #waveCanvas.dragging { cursor: grabbing; }
  #curveCanvas { height: 220px; }
  #npsCanvas { height: 175px; }

  .view-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px 18px;
    margin-top: 14px;
  }
  .sliders {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px 14px;
    font-size: 12px;
    color: var(--muted);
  }
  .sl-val {
    min-width: 68px;
    font: 11.5px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-2);
  }
  input[type="range"] {
    -webkit-appearance: none;
    appearance: none;
    width: 116px;
    height: 3px;
    background: rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    cursor: pointer;
  }
  input[type="range"].pan { width: 190px; }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--accent);
    border: 2px solid var(--bg);
  }
  input[type="range"]::-moz-range-thumb {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    border: 2px solid var(--bg);
  }

  .band-toggles {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
  }
  .band-chip {
    --c: var(--accent);
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 26px;
    padding: 0 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.14s, color 0.14s, background 0.14s;
  }
  .band-chip.kick { --c: #fbbf24; }
  .band-chip.mid { --c: #818cf8; }
  .band-chip.high { --c: #38bdf8; }
  .band-chip input { position: absolute; opacity: 0; width: 1px; height: 1px; pointer-events: none; }
  .band-chip i { width: 7px; height: 7px; border-radius: 50%; border: 1.5px solid var(--c); }
  .band-chip input:checked + i { background: var(--c); }
  .band-chip:hover { color: var(--text-2); border-color: var(--border-hi); }
  .band-chip:has(input:checked) {
    color: var(--text);
    border-color: rgba(255, 255, 255, 0.22);
    background: rgba(255, 255, 255, 0.04);
  }

  .legend-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 16px;
    margin-top: 12px;
    font-size: 11px;
    color: var(--muted);
  }
  .legend-row span { display: inline-flex; align-items: center; gap: 6px; }
  .lg { display: inline-block; flex: none; }
  .lg.line { width: 12px; height: 2px; border-radius: 1px; }
  .lg.red { background: #f87171; }
  .lg.beat { background: rgba(148, 163, 184, 0.45); }
  .lg.play { background: var(--accent); }
  .lg.box { width: 11px; height: 9px; border-radius: 2px; }
  .lg.ab { background: rgba(129, 140, 248, 0.20); border: 1px solid #818cf8; }
  .lg.stop { background: rgba(248, 113, 113, 0.18); border: 1px solid #f87171; }

  /* ---------- Export Dock ---------- */
  .export-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px 14px;
    margin-bottom: 14px;
  }
  .export-left, .export-right {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .mini-tabs {
    display: inline-flex;
    gap: 3px;
    padding: 3px;
    border-radius: 7px;
    background: var(--well);
    border: 1px solid var(--border);
  }
  .mini-tabs button {
    height: 24px;
    padding: 0 9px;
    border-radius: 5px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
  }
  .mini-tabs button:hover { color: var(--text); background: rgba(255, 255, 255, 0.04); }
  .mini-tabs button.tab-active {
    background: var(--accent-soft);
    border-color: var(--accent-border);
    color: var(--accent);
    font-weight: 600;
  }
  .count-pill {
    font: 11px/1 var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--muted);
  }
  #chartExportText {
    display: block;
    width: 100%;
    height: 112px;
    min-height: 80px;
    max-height: 280px;
    resize: vertical;
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--well);
    color: #cbd5e1;
    font: 12px/1.6 var(--mono);
    font-variant-numeric: tabular-nums;
    outline: none;
  }
  #chartExportText:focus { border-color: var(--border-hi); }

  /* ---------- Tables & Badges ---------- */
  .table-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--well);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font: 12px/1.45 var(--mono);
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    text-align: right;
    white-space: nowrap;
  }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th {
    color: var(--muted);
    font: 500 11px/1.4 var(--sans);
    letter-spacing: 0.03em;
    background: rgba(255, 255, 255, 0.02);
  }
  tbody tr { cursor: pointer; transition: background 0.12s; }
  tbody tr:hover { background: rgba(56, 189, 248, 0.06); }
  tbody tr.selected { background: rgba(56, 189, 248, 0.10); }
  tbody tr.selected td:first-child { box-shadow: inset 2px 0 0 var(--accent); }
  tbody tr:last-child td { border-bottom: none; }

  .badge {
    display: inline-flex;
    align-items: center;
    height: 20px;
    padding: 0 8px;
    border-radius: 999px;
    font: 500 10.5px/1 var(--sans);
    vertical-align: middle;
  }
  .badge.rec { color: var(--ok); background: rgba(52, 211, 153, 0.10); border: 1px solid rgba(52, 211, 153, 0.24); }
  .badge.acc { color: #a5b4fc; background: rgba(129, 140, 248, 0.10); border: 1px solid rgba(129, 140, 248, 0.24); }
  .badge.rit { color: var(--warn); background: rgba(251, 191, 36, 0.10); border: 1px solid rgba(251, 191, 36, 0.24); }
  .badge.high { color: var(--danger); background: rgba(248, 113, 113, 0.10); border: 1px solid rgba(248, 113, 113, 0.26); }
  .badge.warn { color: var(--warn); background: rgba(251, 191, 36, 0.12); border: 1px solid rgba(251, 191, 36, 0.30); }
  .badge.brk { color: #94a3b8; background: rgba(148, 163, 184, 0.10); border: 1px solid rgba(148, 163, 184, 0.24); }
  .badge.pulse { color: #94a3b8; background: rgba(129, 140, 248, 0.08); border: 1px solid rgba(129, 140, 248, 0.22); margin-left: 6px; font-family: var(--mono); }
  .export-chk {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    height: 30px;
    padding: 0 10px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--well);
    color: var(--text-2);
    font: 500 11.5px/1 var(--sans);
    cursor: pointer;
    user-select: none;
  }
  .export-chk:hover { border-color: var(--border-hi); color: var(--text); }
  .export-chk input { accent-color: var(--accent); margin: 0; cursor: pointer; }

  /* ---------- Analytical Bars & Tags ---------- */
  .bar-row { margin-bottom: 12px; }
  .bar-row:last-child { margin-bottom: 0; }
  .bar-head {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-size: 12.5px;
    color: var(--text-2);
    margin-bottom: 5px;
  }
  .bar-head strong { color: var(--text); font-weight: 500; }
  .bar-track {
    height: 5px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
  }
  .bar-fill.alt { background: var(--accent-2); }
  .bar-fill.warn { background: var(--warn); }
  .bar-reason { font-size: 11.5px; color: var(--muted); margin-top: 3px; }

  .tag-list {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 14px;
  }
  .tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--well);
    border: 1px solid var(--border);
    color: var(--text-2);
    font: 11.5px/1.2 var(--mono);
    font-variant-numeric: tabular-nums;
  }
  .tag.clickable { cursor: pointer; transition: border-color 0.14s, color 0.14s; }
  .tag.clickable:hover { border-color: var(--accent-border); color: var(--accent); }
  .tag.burst { color: #fca5a5; border-color: rgba(248, 113, 113, 0.26); }
  .tag.triplet { color: #fde68a; border-color: rgba(251, 191, 36, 0.26); }
  .tag.extratone { color: #c7d2fe; border-color: rgba(129, 140, 248, 0.28); }
  .tag.stop { color: #f9a8d4; border-color: rgba(244, 114, 182, 0.28); }
  .tag.danger { color: var(--danger); border-color: rgba(248, 113, 113, 0.32); }

  .struct-bar {
    display: flex;
    gap: 2px;
    width: 100%;
    height: 30px;
    padding: 2px;
    border-radius: 7px;
    background: var(--well);
    border: 1px solid var(--border);
    margin-bottom: 10px;
  }
  .struct-seg {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 6px;
    border-radius: 4px;
    font-size: 10.5px;
    font-weight: 600;
    color: #e2e8f0;
    cursor: pointer;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    transition: opacity 0.14s;
  }
  .struct-seg:hover { opacity: 0.85; }

  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 5px; vertical-align: middle; }

  /* ---------- Three-Column Minimal Footer ---------- */
  .site-footer {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 24px 32px;
    margin-top: 8px;
    padding-top: 24px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    line-height: 1.65;
  }
  .foot-col h3 {
    margin: 0 0 8px;
    font: 600 11px/1 var(--mono);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-2);
  }
  .foot-col p { margin: 0; }
  .foot-brand {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    text-align: right;
    gap: 6px;
  }
  .foot-brand-row {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font: 600 11.5px/1 var(--mono);
    letter-spacing: 0.08em;
    color: var(--text-2);
  }
  .foot-star { width: 14px; height: 14px; flex: none; }

  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.12); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.22); }

  /* ---------- Responsive ---------- */
  @media (max-width: 900px) {
    .hero-grid { grid-template-columns: 1fr; gap: 24px; }
    .site-footer { grid-template-columns: 1fr; }
    .foot-brand { align-items: flex-start; text-align: left; }
    .kbd-inline { display: none; }
  }
  @media (max-width: 640px) {
    body { padding: 0 14px 40px; }
    .card { padding: 18px 16px; }
    .hero-offset { padding-left: 0; border-left: none; }
    input[type="range"].pan { width: 130px; }
  }

  /* ---------- Print / Save PDF ---------- */
  @media print {
    :root {
      --bg: #ffffff;
      --surface: #ffffff;
      --surface-2: #f8fafc;
      --well: #f8fafc;
      --border: #e2e8f0;
      --border-hi: #cbd5e1;
      --text: #0f172a;
      --text-2: #334155;
      --muted: #64748b;
      --accent: #0284c7;
      --accent-2: #4f46e5;
    }
    html { color-scheme: light; }
    body { padding: 0; background: #fff; color: #0f172a; }
    .shell { max-width: 100%; gap: 20px; }
    .no-print, .nav-bar, .wb-toolbar, .view-bar, .export-right, .mini-tabs, #thinSelect { display: none !important; }
    .tab-panel { display: flex !important; break-inside: avoid; }
    details.diag-bar { break-inside: avoid; }
    .card { padding: 16px 18px; break-inside: avoid; }
    #chartExportText { height: auto; min-height: 60px; color: #0f172a; }
    canvas { border-color: #cbd5e1; }
  }
</style>
</head>
<body>
<div class="shell">

  <!-- 1. Minimal Top Bar -->
  <header class="topbar">
    <div class="brand">
      <svg class="brand-star" viewBox="0 0 24 24" aria-hidden="true">
        <defs>
          <linearGradient id="dshNeonStar" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#38bdf8" />
            <stop offset="100%" stop-color="#818cf8" />
          </linearGradient>
        </defs>
        <path fill="url(#dshNeonStar)" d="M12 1.5C12.9 7.8 16.2 11.1 22.5 12C16.2 12.9 12.9 16.2 12 22.5C11.1 16.2 7.8 12.9 1.5 12C7.8 11.1 11.1 7.8 12 1.5Z" />
      </svg>
      <span class="brand-word">DSH / TIMING</span>
      <span class="brand-sep">·</span>
      <span class="brand-sub">Audio Timing Analysis</span>
    </div>
    <div class="topbar-right">
      <span class="gen-time" id="genTime">__GENERATED_AT__</span>
      <button class="ghost no-print" onclick="window.print()" title="打印或另存为 PDF 报告">
        <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
        打印 / 保存 PDF
      </button>
    </div>
  </header>

  <!-- 2. Frameless Hero (2/3 Left + 1/3 Right Spec List) -->
  <section class="hero-grid">
    <div>
      <p class="hero-filename" id="songTitle" title="__TITLE__">__TITLE__</p>
      <div class="hero-bpm-row">
        <div class="hero-bpm" id="heroBpm">--<span class="hero-bpm-unit">BPM</span></div>
        <div class="hero-offset" id="heroOffset">offset <strong>--</strong></div>
      </div>
      <div class="pill-row" id="heroPills"></div>
      <p class="hero-verdict" id="heroVerdict"></p>
    </div>
    <ul class="spec-list" id="heroSpecs"></ul>
  </section>

  <!-- 3. Single-Row Collapsible Diagnostic Strip -->
  <details class="diag-bar" id="diagBar">
    <summary>
      <span class="diag-title">
        <span class="diag-chev" aria-hidden="true">›</span>
        <span>为什么是这个结论 / 制谱核对要点</span>
      </span>
      <span class="diag-meta" id="diagMeta"></span>
    </summary>
    <div class="diag-body">
      <ul class="diag-notes" id="notesList"></ul>
    </div>
  </details>

  <!-- 4. Segmented Pill Navigation -->
  <nav class="nav-bar no-print" aria-label="分析视图切换">
    <div class="nav-pills" role="tablist">
      <button class="nav-pill active" id="navTab-workbench" role="tab" aria-selected="true" onclick="setMainTab('workbench')">波形与核验台</button>
      <button class="nav-pill" id="navTab-segments" role="tab" aria-selected="false" onclick="setMainTab('segments')">分段变速与红线 <span class="nav-count" id="navSegCount"></span></button>
      <button class="nav-pill" id="navTab-mapping" role="tab" aria-selected="false" onclick="setMainTab('mapping')">制谱核心参数</button>
      <button class="nav-pill" id="navTab-diagnostics" role="tab" aria-selected="false" onclick="setMainTab('diagnostics')">音质与结构诊断</button>
    </div>
    <div class="kbd-inline" aria-label="快捷键">
      <span><kbd>Space</kbd>播放</span>
      <span><kbd>←</kbd><kbd>→</kbd>±1ms</span>
      <span><kbd>Shift</kbd>±5ms</span>
      <span><kbd>[</kbd><kbd>]</kbd>A/B</span>
      <span><kbd>T</kbd>Tap</span>
    </div>
  </nav>

  <!-- TAB 1: Waveform & Verification Workbench -->
  <section class="tab-panel active" id="panel-workbench">
    <div class="card">
      <div class="wb-toolbar no-print">
        <div class="wb-group">
          <label class="file-btn" title="加载报告对应的原始音频，与节拍器同步试听校准">
            <svg class="svg-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>
            加载原音频<input type="file" id="audioFileInput" accept="audio/*" />
          </label>
          <button id="playBtn" class="primary" title="播放 / 停止（Space）">播放节拍器</button>
          <button id="muteClickBtn" class="ghost" title="开关节拍器提示音">节拍声: 开</button>
          <button id="modeToggleBtn" class="ghost" title="在 V2 逐拍变速与恒速网格之间切换">模式: --</button>
        </div>

        <div class="wb-group">
          <div class="seg">
            <button onclick="shiftOffset(-5)" title="Offset −5ms（Shift+←）">-5</button>
            <button onclick="shiftOffset(-1)" title="Offset −1ms（←）">-1</button>
            <button onclick="shiftOffset(1)" title="Offset +1ms（→）">+1</button>
            <button onclick="shiftOffset(5)" title="Offset +5ms（Shift+→）">+5ms</button>
          </div>
          <div class="seg">
            <button onclick="scaleBpm(0.5)" title="BPM 减半">÷2</button>
            <button onclick="scaleBpm(2)" title="BPM 翻倍">×2</button>
          </div>
          <span class="vsep" aria-hidden="true"></span>
          <div class="seg">
            <button onclick="setLoopPoint('A')" title="设置 A 点 ([)">A</button>
            <button onclick="setLoopPoint('B')" title="设置 B 点 (])">B</button>
            <button id="loopBtn" onclick="toggleLoop()" title="开关 A-B 循环">循环: 关</button>
            <button onclick="clearLoop()" title="清除 A/B 区间">清</button>
          </div>
          <span class="vsep" aria-hidden="true"></span>
          <button id="tapBtn" onclick="handleTapBpm()" title="连续按 T 测速；Shift+T 应用到恒速模式">Tap (T)</button>
          <button class="ghost" onclick="resetParams()" title="恢复分析推荐的 BPM / Offset">重置</button>
        </div>
      </div>

      <div class="status-row">
        <div class="status-left">
          <span class="status-dot" id="statusDot"></span>
          <span class="status-text" id="audioLoadStatus">未加载原音频：当前为纯节拍器预览，点击「加载原音频」同步试听校准。</span>
        </div>
        <span class="cursor-readout" id="waveCursorReadout">滚轮缩放 · 拖拽平移 · 点击定位</span>
      </div>

      <canvas id="waveCanvas" width="1080" height="260"></canvas>

      <div class="view-bar no-print">
        <div class="sliders">
          <span>缩放</span>
          <input type="range" id="zoomSlider" min="1" max="30" value="8" />
          <span class="sl-val" id="zoomLabel">8x</span>
          <span>位置</span>
          <input type="range" id="panSlider" class="pan" min="0" max="1000" value="0" />
          <span class="sl-val" id="panLabel">0.0s</span>
        </div>
        <div class="band-toggles">
          <label class="band-chip kick"><input type="checkbox" id="chkKick" onchange="drawWaveform()" /><i></i>底鼓 30–140Hz</label>
          <label class="band-chip mid"><input type="checkbox" id="chkMid" onchange="drawWaveform()" /><i></i>人声 / 主旋律</label>
          <label class="band-chip high"><input type="checkbox" id="chkHigh" onchange="drawWaveform()" /><i></i>军鼓 / 镲片</label>
        </div>
      </div>

      <div class="legend-row">
        <span><i class="lg line red"></i>小节线 / 红线</span>
        <span><i class="lg line beat"></i>拍线</span>
        <span><i class="lg line play"></i>播放指针</span>
        <span><i class="lg box ab"></i>A/B 循环区</span>
        <span><i class="lg box stop"></i>骤停 Gimmick</span>
      </div>
    </div>

    <div class="card">
      <div class="export-head">
        <div class="export-left">
          <div class="mini-tabs">
            <button id="tabOsu" class="tab-active" onclick="setExportTab('osu')">osu! TimingPoints</button>
            <button id="tabRpe" onclick="setExportTab('rpe')">Phigros / RPE</button>
            <button id="tabMc" onclick="setExportTab('mc')">Malody (.mc)</button>
            <button id="tabSm" onclick="setExportTab('sm')">StepMania (.sm)</button>
          </div>
          <select id="thinSelect" class="select" onchange="updateExportBox()">
            <option value="0">红线精度: 原始</option>
            <option value="0.005">抽稀: ±0.5%</option>
            <option value="0.01">抽稀: ±1.0%</option>
            <option value="0.02">抽稀: ±2.0%</option>
          </select>
          <label class="export-chk" title="默认勾选：将相邻的整数倍同脉冲拍层切换归并为主线稳态红线；取消勾选可查看原始细分段">
            <input type="checkbox" id="chkMergePulse" onchange="onMergePulseToggle()" />
            合并同脉冲拍层
          </label>
          <label class="export-chk" title="默认关闭：自动过滤 low_confidence / p85>120ms 的不可靠段红线；勾选后强制导出全部段">
            <input type="checkbox" id="chkIncludeLowConf" onchange="updateExportBox()" />
            包含低置信段
          </label>
          <span class="count-pill" id="exportPointCount"></span>
        </div>
        <div class="export-right no-print">
          <button onclick="copyTiming()">一键复制当前格式</button>
          <button class="primary" onclick="downloadOsuTemplate()">下载空白 .osu 模板</button>
        </div>
      </div>
      <textarea id="chartExportText" readonly spellcheck="false"></textarea>
    </div>
  </section>

  <!-- TAB 2: Variable Tempo Segments & Redlines -->
  <section class="tab-panel" id="panel-segments">
    <div class="card">
      <div class="card-head">
        <h2>逐拍速度轨迹（连续速度曲线 + 瞬时拍速）</h2>
        <span class="card-meta" id="v2CurveSummary"></span>
      </div>
      <div class="card-meta" style="margin-bottom:10px;">
        <span class="dot" style="background:#38bdf8;"></span>连续速度曲线
        <span class="dot" style="background:#818cf8; margin-left:14px;"></span>逐拍瞬时 BPM
      </div>
      <canvas id="curveCanvas" width="1080" height="220"></canvas>
    </div>

    <div class="card" id="v2SegmentsCard">
      <div class="card-head">
        <h2>分段变速与红线表（点击任意行自动跳转波形核验）</h2>
        <span class="card-meta" id="v2SegMeta"></span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>时间区间</th>
              <th>段落类型 / 状态</th>
              <th>起止 BPM</th>
              <th>均值 BPM</th>
              <th>Offset (ms)</th>
              <th>拍数</th>
              <th>段内 p85</th>
            </tr>
          </thead>
          <tbody id="segBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: Rhythm-Game Mapping Parameters -->
  <section class="tab-panel" id="panel-mapping">
    <div class="two-col" id="v4Panel">
      <div class="card">
        <div class="card-head">
          <h2>节奏细分与摇摆度（Subdivision &amp; Swing）</h2>
          <span class="card-meta" id="v4GridMeta"></span>
        </div>
        <div id="subdivBars"></div>
        <div class="tag-list" id="v4Tags"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <h2>起音密度（NPS）与高能 / 特殊演出点</h2>
          <span class="card-meta" id="npsMeta"></span>
        </div>
        <canvas id="npsCanvas" width="520" height="175"></canvas>
        <div class="tag-list" id="burstTags"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: Audio Quality, Structure & V1 Candidates -->
  <section class="tab-panel" id="panel-diagnostics">
    <div class="two-col">
      <div class="card" id="structCard">
        <div class="card-head">
          <h2>曲式能量分段（点击跳转波形）与预览点</h2>
          <span class="card-meta" id="previewMeta"></span>
        </div>
        <div class="struct-bar" id="structBar"></div>
        <div class="card-meta" id="structLegend"></div>
        <div class="tag-list" id="acousticTags"></div>
      </div>

      <div class="card" id="qualityCard">
        <div class="card-head">
          <h2>音质体检与曲风倾向</h2>
          <span class="card-meta" id="qualitySummary"></span>
        </div>
        <div class="tag-list" id="qualityTags" style="margin-top:0; margin-bottom:18px;"></div>
        <div id="genreList"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>V1 全局倍比候选档位（恒速参考 · 点击切换恒速并跳转核验）</h2>
        <span class="card-meta">每行 Offset 均基于对应网格独立测算</span>
      </div>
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
  </section>

  <!-- 5. Minimal Three-Column Footer -->
  <footer class="site-footer">
    <div class="foot-col">
      <h3>算法与引擎参数</h3>
      <p id="footEngine">纯 NumPy + SciPy 零深度学习依赖管线（44.1 kHz 解码、HPSS 起音包络、DP 变速追踪与 200–3000 BPM 双频带亚毫秒调制谱）。</p>
    </div>
    <div class="foot-col">
      <h3>制谱注意事项</h3>
      <p id="footCaution">MP3 / AAC 有损编码可能存在 12–52 ms 编码器前导延迟，建议加载原音频实听复核；标注「不可靠(需人工)」或「停顿过渡」的段落请勿直接当作可信变速红线。</p>
    </div>
    <div class="foot-col foot-brand">
      <div class="foot-brand-row">
        <svg class="foot-star" viewBox="0 0 24 24" aria-hidden="true">
          <path fill="url(#dshNeonStar)" d="M12 1.5C12.9 7.8 16.2 11.1 22.5 12C16.2 12.9 12.9 16.2 12 22.5C11.1 16.2 7.8 12.9 1.5 12C7.8 11.1 11.1 7.8 12 1.5Z" />
        </svg>
        <span>DSH / TIMING · 离线自包含报告</span>
      </div>
      <p>单文件离线运行 · 零外部依赖 · 支持 osu! / Phigros RPE / Malody / StepMania 导出</p>
    </div>
  </footer>

</div>

<script>
const PAYLOAD = __DATA_JSON__;
const V1 = PAYLOAD.v1;
const V2 = PAYLOAD.v2;
const V3 = PAYLOAD.v3;
const V4 = PAYLOAD.v4;
const QUAL = PAYLOAD.quality;

let currentMainTab = 'workbench';
let useV2Mode = Boolean(V2 && V2.is_variable);
let loopA = null;
let loopB = null;
let loopEnabled = false;
let standbySec = null;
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
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, '0')}`;
}

function fmtPreciseTime(sec) {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}:${rem < 10 ? '0' : ''}${rem.toFixed(2)}`;
}

function setMainTab(tabId) {
  currentMainTab = tabId;
  ['workbench', 'segments', 'mapping', 'diagnostics'].forEach(id => {
    const btn = document.getElementById('navTab-' + id);
    const panel = document.getElementById('panel-' + id);
    const active = id === tabId;
    if (btn) {
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    if (panel) panel.classList.toggle('active', active);
  });
  requestAnimationFrame(refitAllCanvases);
}

function jumpToTime(sec) {
  if (currentMainTab !== 'workbench') {
    setMainTab('workbench');
  }
  standbySec = sec;
  const dur = V1.audio_info.duration || 1;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const viewDur = dur / zoom;
  const maxStart = Math.max(0.01, dur - viewDur);
  const targetStart = Math.max(0, sec - viewDur * 0.12);
  const ratio = Math.min(1, Math.max(0, targetStart / maxStart));
  document.getElementById('panSlider').value = Math.round(ratio * 1000);
  requestAnimationFrame(() => {
    fitCanvas(document.getElementById('waveCanvas'));
    drawWaveform();
  });
}

function initUI() {
  const mergeChk = document.getElementById('chkMergePulse');
  if (mergeChk && V2 && Array.isArray(V2.raw_segments) && V2.raw_segments.length > (V2.segments || []).length) {
    mergeChk.checked = true;
  }
  renderHero();
  renderDiagnostics();
  renderV4();
  renderV3AndQuality();
  renderSegments();
  renderCandidates();
  renderFooter();

  const segCntEl = document.getElementById('navSegCount');
  if (segCntEl && V2 && V2.segments && V2.segments.length) {
    segCntEl.textContent = `(${V2.segments.length})`;
  }

  const isVar = Boolean(V2 && V2.is_variable);
  const curveSum = document.getElementById('v2CurveSummary');
  if (curveSum) {
    curveSum.textContent = isVar
      ? `${V2.tempo_mode} · ${V2.bpm_min}–${V2.bpm_max} BPM`
      : `恒速曲 · ${V1.recommended_bpm} BPM`;
  }

  updateActiveDisplay();
  drawCurve();
}

function renderHero() {
  const info = V1.audio_info;
  const isVar = Boolean(V2 && V2.is_variable);
  const segs = (V2 && V2.segments) ? V2.segments : [];
  const tpCount = (V2 && V2.timing_points && V2.timing_points.length) ? V2.timing_points.length : 1;
  const hiSegs = segs.filter(s => s.segment_type === 'high_bpm');
  const lowConfSegs = segs.filter(s => s.low_confidence || (s.segment_type !== 'break' && s.p85_ms > 120));
  const breakSegs = segs.filter(s => s.segment_type === 'break');

  updateHeroPrimaryNumbers();

  // Pills (max 4 restrained pills)
  const pills = [];
  const modeText = isVar ? V2.tempo_mode.replace(/\s*\(.*?\)/, '') : '恒速';
  pills.push(`<span class="pill accent">${modeText}</span>`);

  const p85Val = isVar && hiSegs.length
    ? Math.min(...hiSegs.map(s => s.p85_ms))
    : V1.p85_ms;
  const p85Cls = p85Val <= 15 ? 'ok' : (p85Val <= 35 ? 'warn' : 'danger');
  const p85Lbl = isVar && hiSegs.length ? `高速 p85 ${p85Val.toFixed(1)} ms` : `p85 ${V1.p85_ms.toFixed(1)} ms`;
  pills.push(`<span class="pill ${p85Cls}">${p85Lbl}</span>`);

  if (V4) {
    pills.push(`<span class="pill">${V4.meter} · ${V4.swing_label.split(' ')[0]}</span>`);
  }
  pills.push(`<span class="pill">${tpCount} 条红线</span>`);
  document.getElementById('heroPills').innerHTML = pills.join('');

  // Concise human-readable verdict
  const verdictEl = document.getElementById('heroVerdict');
  if (isVar && hiSegs.length) {
    const peakHi = Math.max(...hiSegs.map(s => s.mean_bpm));
    const extras = [];
    if (lowConfSegs.length) extras.push(`${lowConfSegs.length} 段低置信度需人工复核`);
    if (breakSegs.length) extras.push(`${breakSegs.length} 处短停顿过渡`);
    const extraTxt = extras.length ? `，另标出 ${extras.join('、')}` : '';
    verdictEl.innerHTML = `检出 <strong>${hiSegs.length} 段超高速脉冲</strong>（峰值 <strong>${peakHi} BPM</strong>）并与常规 V2 基底无重叠融合，共生成 <strong>${tpCount}</strong> 条单调递增红线${extraTxt}。`;
  } else if (isVar) {
    const extraTxt = lowConfSegs.length ? `，其中 <strong>${lowConfSegs.length} 段</strong> p85 偏高已标为需人工复核` : '';
    verdictEl.innerHTML = `判定为 <strong>${V2.tempo_mode}</strong>，速度跨越 <strong>${V2.bpm_min}–${V2.bpm_max} BPM</strong>（中位数 ${V2.bpm_median} BPM），共追踪 ${V2.beat_times_sec.length} 拍并生成 ${tpCount} 条红线${extraTxt}。`;
  } else {
    const gridHint = V4 ? `，推荐按 <strong>${V4.subdivisions.dominant_grid}</strong> 制谱` : '';
    verdictEl.innerHTML = `全曲保持稳定 <strong>${V1.recommended_bpm} BPM</strong>，首个显著起音位于 <strong>${V1.first_sound_ms.toFixed(1)} ms</strong>，网格对齐比 ${V1.alignment_ratio.toFixed(2)}${gridHint}。`;
  }

  // Right frameless spec table
  const srKhz = (info.sample_rate / 1000).toFixed(1).replace(/\.0$/, '');
  const codecStr = `${srKhz} kHz · ${info.codec.toUpperCase()}` + (info.bitrate_kbps ? ` ${Math.round(info.bitrate_kbps)} kbps` : '');
  const engineStr = (V2 && V2.backend) ? V2.backend : 'v1_autocorr';
  const prevMs = (V3 && V3.preview_time_ms) ? V3.preview_time_ms : 0;
  const gridText = V4 ? V4.subdivisions.dominant_grid.replace('网格', '').trim() : '1/4 直拍';
  const gridPrevHtml = V3
    ? `${gridText} · <span class="link" onclick="jumpToTime(${prevMs / 1000})" title="跳转波形至推荐预览点">${fmtTime(prevMs / 1000)}</span>`
    : gridText;
  const qualStr = QUAL
    ? `${QUAL.lufs_approx.toFixed(1)} LUFS · 削波 ${QUAL.clipping_pct.toFixed(2)}%`
    : (info.is_lossy ? '有损压缩' : '无损音频');

  document.getElementById('heroSpecs').innerHTML = `
    <li><span class="spec-k">音频时长</span><span class="spec-v">${fmtTime(info.duration)}</span></li>
    <li><span class="spec-k">采样 / 码率</span><span class="spec-v">${codecStr}</span></li>
    <li><span class="spec-k">分析引擎</span><span class="spec-v">${engineStr}</span></li>
    <li><span class="spec-k">推荐网格 / PreviewTime</span><span class="spec-v">${gridPrevHtml}</span></li>
    <li><span class="spec-k">响度 / 削波</span><span class="spec-v">${qualStr}</span></li>
  `;
}

function updateHeroPrimaryNumbers() {
  const bpmEl = document.getElementById('heroBpm');
  const offEl = document.getElementById('heroOffset');
  if (!bpmEl || !offEl) return;

  if (useV2Mode && V2 && V2.is_variable) {
    const useInt = V2.bpm_max >= 500;
    const minB = useInt ? Math.round(V2.bpm_min) : Number(V2.bpm_min.toFixed(1));
    const maxB = useInt ? Math.round(V2.bpm_max) : Number(V2.bpm_max.toFixed(1));
    const rangeTxt = Math.abs(maxB - minB) < 0.2 ? `${maxB}` : `${minB}–${maxB}`;
    bpmEl.classList.toggle('compact', rangeTxt.length >= 7);
    bpmEl.innerHTML = `${rangeTxt}<span class="hero-bpm-unit">BPM</span>`;
    const shiftStr = `${v2ShiftMs >= 0 ? '+' : ''}${v2ShiftMs.toFixed(1)} ms`;
    const firstOff = (V2.timing_points && V2.timing_points.length) ? (V2.timing_points[0].time_ms + v2ShiftMs).toFixed(1) : V1.offset_ms.toFixed(1);
    offEl.innerHTML = `首红线 <strong>${firstOff} ms</strong> · 微调 <strong>${shiftStr}</strong>`;
  } else {
    const bpmTxt = String(Number(activeBpm.toFixed(2)));
    bpmEl.classList.toggle('compact', bpmTxt.length >= 7);
    bpmEl.innerHTML = `${bpmTxt}<span class="hero-bpm-unit">BPM</span>`;
    offEl.innerHTML = `offset <strong>${activeOffsetMs.toFixed(1)} ms</strong>`;
  }
}

function renderDiagnostics() {
  const allNotes = [
    ...(QUAL ? QUAL.notes : []),
    ...(V4 ? V4.notes : []),
    ...(V3 ? V3.notes : []),
    ...(V2 ? V2.notes : []),
    ...V1.notes,
  ];
  const segs = (V2 && V2.segments) ? V2.segments : [];
  const lowConfCnt = segs.filter(s => s.low_confidence || (s.segment_type !== 'break' && s.p85_ms > 120)).length;
  const breakCnt = segs.filter(s => s.segment_type === 'break').length;

  const metaParts = [];
  if (lowConfCnt) metaParts.push(`${lowConfCnt} 段低置信度`);
  if (breakCnt) metaParts.push(`${breakCnt} 处停顿过渡`);
  metaParts.push(`${allNotes.length} 条诊断说明`);
  document.getElementById('diagMeta').textContent = metaParts.join(' · ');

  document.getElementById('notesList').innerHTML = allNotes
    .map(n => `<li>${n
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/`([^`]+)`/g, '<code class="mono">$1</code>')
    }</li>`)
    .join('');
}

function renderFooter() {
  const info = V1.audio_info;
  const backend = (V2 && V2.backend) ? V2.backend : 'v1_autocorr';
  document.getElementById('footEngine').textContent =
    `后端 ${backend} · 解码采样率 44.1 kHz（源文件 ${info.sample_rate} Hz / ${info.codec.toUpperCase()}）· 纯 NumPy + SciPy 零外部模型依赖。`;

  const cautions = [];
  if (info.is_lossy) cautions.push(`${info.codec.toUpperCase()} 有损编码可能含 12–52 ms 前导延迟，请加载原音频核对`);
  if (V2 && V2.bpm_max >= 300) cautions.push('含 ≥300 BPM 超高速段，导入游戏后请结合 SV / 绿线控制卷动速度');
  cautions.push('标注「不可靠(需人工)」或「停顿过渡」的段落请勿直接当作可信变速红线。');
  document.getElementById('footCaution').textContent = cautions.join('；');
}

function renderV4() {
  if (!V4) {
    const panel = document.getElementById('v4Panel');
    if (panel) panel.innerHTML = '<div class="card"><div class="card-meta">未启用 V4 音游制谱参数分析。</div></div>';
    return;
  }
  document.getElementById('v4GridMeta').textContent = `${V4.meter} · ${V4.swing_label.split(' ')[0]} · ${V4.subdivisions.dominant_grid}`;
  document.getElementById('npsMeta').textContent = `均值 ${V4.mean_nps}/s · 峰值 ${V4.peak_nps}/s`;

  const s = V4.subdivisions;
  const rows = [
    { name: '1/1 整拍（正拍）', pct: s.whole_1_1_pct, cls: '' },
    { name: '1/2 八分（反拍）', pct: s.eighth_1_2_pct, cls: '' },
    { name: '1/4 十六分（直拍细分）', pct: s.sixteenth_1_4_pct, cls: 'alt' },
    { name: '1/3 三连音（Triplet）', pct: s.triplet_1_3_pct, cls: 'warn' },
    { name: '1/6 二十四分（Sextuplet）', pct: s.sextuplet_1_6_pct, cls: 'warn' },
  ];
  document.getElementById('subdivBars').innerHTML = rows.map(r => `
    <div class="bar-row">
      <div class="bar-head"><span>${r.name}</span><span class="mono">${r.pct.toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill ${r.cls}" style="width:${Math.min(100, r.pct).toFixed(1)}%"></div></div>
    </div>
  `).join('');

  document.getElementById('v4Tags').innerHTML = `
    <span class="tag">推荐网格 ${s.dominant_grid}</span>
    <span class="tag">反拍重心 ${V4.swing_ratio_pct.toFixed(1)}%</span>
    <span class="tag">拍号置信度 ${Math.round(V4.meter_confidence * 100)}%</span>
  `;

  drawNpsCanvas();

  const bEl = document.getElementById('burstTags');
  const chips = [];
  V4.burst_sections.forEach(b => {
    chips.push(`<span class="tag clickable burst" onclick="jumpToTime(${b.start_sec})">爆发 ${fmtTime(b.start_sec)}–${fmtTime(b.end_sec)} · 峰 ${b.peak_nps}/s</span>`);
  });
  V4.triplet_sections.forEach(tr => {
    chips.push(`<span class="tag clickable triplet" onclick="jumpToTime(${tr.start_sec})">三连音 ${fmtTime(tr.start_sec)}–${fmtTime(tr.end_sec)}</span>`);
  });
  (V4.extratone_sections || []).forEach(ex => {
    chips.push(`<span class="tag clickable extratone" onclick="jumpToTime(${ex.start_sec})">Extratone ${fmtTime(ex.start_sec)}–${fmtTime(ex.end_sec)} · ~${Math.round(ex.peak_bpm)} BPM</span>`);
  });
  (V4.stop_sections || []).forEach(st => {
    chips.push(`<span class="tag clickable stop" onclick="jumpToTime(${st.start_sec})">骤停 ${fmtTime(st.start_sec)} · ${st.duration_ms}ms</span>`);
  });
  bEl.innerHTML = chips.length ? chips.join('') : '<span class="tag">全曲物量分布较均匀，无极端爆发或骤停演出点</span>';
}

function drawNpsCanvas() {
  if (!V4) return;
  const canvas = document.getElementById('npsCanvas');
  if (!canvas || !canvas.width) return;
  const ctx = canvas.getContext('2d');
  const { dpr, W, H } = canvasBox(canvas);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const dur = V1.audio_info.duration || 1;
  const maxN = Math.max(6, V4.peak_nps * 1.15);

  const xOf = (t) => 38 + (t / dur) * (W - 48);
  const yOf = (v) => H - 18 - (v / maxN) * (H - 30);

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach(f => {
    const gy = Math.round(yOf(maxN * f)) + 0.5;
    ctx.beginPath(); ctx.moveTo(36, gy); ctx.lineTo(W - 8, gy); ctx.stroke();
  });

  ctx.fillStyle = 'rgba(248, 113, 113, 0.12)';
  V4.burst_sections.forEach(b => {
    const x0 = xOf(b.start_sec), x1 = xOf(b.end_sec);
    ctx.fillRect(x0, 8, Math.max(2, x1 - x0), H - 26);
  });

  ctx.fillStyle = 'rgba(251, 191, 36, 0.12)';
  V4.triplet_sections.forEach(tr => {
    const x0 = xOf(tr.start_sec), x1 = xOf(tr.end_sec);
    ctx.fillRect(x0, 8, Math.max(2, x1 - x0), H - 26);
  });

  const meanY = Math.round(yOf(V4.mean_nps)) + 0.5;
  ctx.strokeStyle = 'rgba(129, 140, 248, 0.45)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(36, meanY); ctx.lineTo(W - 8, meanY); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#64748b';
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.fillText(`${maxN.toFixed(0)}/s`, 4, 14);
  ctx.fillText(`${V4.mean_nps.toFixed(1)}`, 4, meanY + 3);

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.6;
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
    ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.fill();
  }
}

function renderV3AndQuality() {
  if (QUAL) {
    document.getElementById('qualitySummary').textContent =
      `${QUAL.lufs_approx.toFixed(1)} LUFS · 高频 ${QUAL.cutoff_khz.toFixed(1)} kHz`;
    const clipCls = QUAL.clipping_pct >= 0.15 ? ' danger' : '';
    document.getElementById('qualityTags').innerHTML = `
      <span class="tag">${QUAL.lossless_verdict}</span>
      <span class="tag">响度 ${QUAL.lufs_approx.toFixed(1)} LUFS</span>
      <span class="tag">峰值 ${QUAL.sample_peak_dbfs.toFixed(2)} dBFS</span>
      <span class="tag${clipCls}">削波 ${QUAL.clipping_pct.toFixed(3)}%</span>
    `;
  }

  if (!V3) {
    document.getElementById('structCard').style.display = 'none';
    return;
  }

  const prevSec = (V3.preview_time_ms || 0) / 1000.0;
  document.getElementById('previewMeta').innerHTML =
    `PreviewTime <span class="link" onclick="jumpToTime(${prevSec})">${fmtTime(prevSec)} (${V3.preview_time_ms || 0} ms)</span>`;

  const gEl = document.getElementById('genreList');
  gEl.innerHTML = V3.top_genres.slice(0, 4).map(g => `
    <div class="bar-row">
      <div class="bar-head"><strong>${g.label}</strong><span class="mono">${(g.probability * 100).toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill alt" style="width:${Math.min(100, g.probability * 100).toFixed(1)}%"></div></div>
      <div class="bar-reason">${g.reason}</div>
    </div>
  `).join('');

  const p = V3.acoustic_profile;
  const metricTags = [
    `四四拍指数 ${p.four_on_floor_score.toFixed(2)}`,
    `明亮度 ${Math.round(p.brightness_hz)} Hz`,
    `峰值因数 ${p.crest_factor_db.toFixed(1)} dB`,
    ...p.tags,
  ];
  document.getElementById('acousticTags').innerHTML = metricTags.map(t => `<span class="tag">${t}</span>`).join('');

  const sBar = document.getElementById('structBar');
  const dur = V1.audio_info.duration || 1;
  const colorMap = {
    'Intro': '#1e2536',
    'Break / Bridge': '#283248',
    'Verse / Build-up': '#2b406e',
    'Build-up': '#5e4726',
    'Chorus / Main': '#3d397a',
    'Drop / Chorus': '#6e2d43',
    'Outro': '#181e2c',
  };
  sBar.innerHTML = V3.structure.map(s => {
    const pct = Math.max(3, ((s.end_sec - s.start_sec) / dur) * 100);
    const bg = colorMap[s.label] || '#334155';
    return `<div class="struct-seg" style="width:${pct.toFixed(2)}%;background:${bg};" title="${s.label}: ${fmtTime(s.start_sec)}–${fmtTime(s.end_sec)}" onclick="jumpToTime(${s.start_sec})">${pct > 7 ? s.label.split(' ')[0] : ''}</div>`;
  }).join('');
  document.getElementById('structLegend').textContent = V3.structure
    .map(s => `${s.label} (${fmtTime(s.start_sec)})`).join(' → ');
}

function getActiveV2Segments() {
  if (!V2) return [];
  const mergeChk = document.getElementById('chkMergePulse');
  const useMerged = !mergeChk || mergeChk.checked;
  if (!useMerged && Array.isArray(V2.raw_segments) && V2.raw_segments.length > 0) {
    return V2.raw_segments;
  }
  return V2.segments || [];
}

function getActiveV2TimingPoints() {
  if (!V2) return [];
  const mergeChk = document.getElementById('chkMergePulse');
  const useMerged = !mergeChk || mergeChk.checked;
  if (!useMerged && Array.isArray(V2.raw_timing_points) && V2.raw_timing_points.length > 0) {
    return V2.raw_timing_points;
  }
  return V2.timing_points || [];
}

function onMergePulseToggle() {
  renderSegments();
  const segCntEl = document.getElementById('navSegCount');
  const activeSegs = getActiveV2Segments();
  if (segCntEl && activeSegs.length) {
    segCntEl.textContent = `(${activeSegs.length})`;
  }
  updateExportBox();
}

function renderSegments() {
  const tbody = document.getElementById('segBody');
  const activeSegs = getActiveV2Segments();
  if (!V2 || activeSegs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--muted);">恒速单段 · ${V1.recommended_bpm} BPM (offset ${V1.offset_ms.toFixed(1)} ms)</td></tr>`;
    document.getElementById('v2SegMeta').textContent = '恒速网格';
    return;
  }
  const rInfo = V2.ramp_model ? ` · ${V2.ramp_model.rate_desc} (R²=${V2.ramp_model.r2})` : '';
  const hasRaw = Array.isArray(V2.raw_segments) && V2.raw_segments.length > (V2.segments || []).length;
  const mergeChk = document.getElementById('chkMergePulse');
  const modeTag = hasRaw ? (mergeChk && mergeChk.checked ? ` · 已合并主线 (${activeSegs.length}/${V2.raw_segments.length}段)` : ` · 原始细分 (${activeSegs.length}段)`) : '';
  document.getElementById('v2SegMeta').textContent = `引擎 ${V2.backend}${rInfo}${modeTag}`;
  tbody.innerHTML = '';
  activeSegs.forEach(s => {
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
    const pulseBadge = (s.same_pulse_as_prev && s.pulse_ratio_label)
      ? `<span class="badge pulse" title="与上一段落为简单整倍拍层关系，可能为拍层切换而非真实变速">${s.pulse_ratio_label}</span>`
      : '';
    tr.innerHTML = `
      <td>${fmtTime(s.start_sec)} – ${fmtTime(s.end_sec)} <span style="color:var(--muted)">(${s.start_sec}s)</span></td>
      <td>${badge}${pulseBadge}</td>
      <td>${s.start_bpm} → ${s.end_bpm}</td>
      <td>${s.mean_bpm}</td>
      <td>${Number(s.offset_ms).toFixed(1)}</td>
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
      <td><strong>${c.snapped_bpm}</strong> <span style="color:var(--muted)">(${c.bpm.toFixed(2)})</span> ${c.is_recommended ? '<span class="badge rec">推荐</span>' : ''}</td>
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
      setMainTab('workbench');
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
  const includeLowChk = document.getElementById('chkIncludeLowConf');
  const includeLowConf = Boolean(includeLowChk && includeLowChk.checked);
  const mergeChk = document.getElementById('chkMergePulse');
  const mergePulse = Boolean(mergeChk && mergeChk.checked);
  const segs = getActiveV2Segments();
  const baseTps = (includeLowConf && V2 && Array.isArray(V2.raw_timing_points) && V2.raw_timing_points.length > 0 && !mergePulse)
    ? V2.raw_timing_points
    : getActiveV2TimingPoints();
  if (useV2Mode && V2 && (baseTps.length > 0 || segs.length > 0)) {
    const hasPreMerged = Array.isArray(V2.raw_segments) && V2.raw_segments.length > (V2.segments || []).length;
    const isLowSeg = s => Boolean(s && (s.low_confidence || (s.segment_type !== 'break' && s.p85_ms > 120)));
    const pts = [];
    for (let i = 0; i < baseTps.length; i++) {
      const tp = baseTps[i];
      const tSec = tp.time_ms / 1000.0;
      const matchedSeg = segs.find(s => tSec >= s.start_sec - 0.15 && tSec < s.end_sec - 0.05);
      if (!includeLowConf && isLowSeg(matchedSeg)) {
        continue;
      }
      if (mergePulse && !hasPreMerged && pts.length > 0 && matchedSeg && matchedSeg.same_pulse_as_prev) {
        continue;
      }
      pts.push({
        t_ms: Math.max(0, tp.time_ms + v2ShiftMs),
        bpm: tp.bpm,
      });
    }
    if (includeLowConf && segs.length > 0) {
      segs.forEach(s => {
        if (!isLowSeg(s)) return;
        const tMs = Math.max(0, Number(s.offset_ms || s.start_sec * 1000.0) + v2ShiftMs);
        const already = pts.some(p => Math.abs(p.t_ms - tMs) <= 200);
        if (!already && s.mean_bpm > 0) {
          pts.push({ t_ms: tMs, bpm: s.mean_bpm });
        }
      });
      pts.sort((a, b) => a.t_ms - b.t_ms);
    }
    return pts.length ? pts : [{ t_ms: Math.max(0, (baseTps[0]?.time_ms ?? V1.offset_ms) + v2ShiftMs), bpm: baseTps[0]?.bpm ?? V1.recommended_bpm }];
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
  if (cntEl) cntEl.textContent = pts.length === rawLen ? `共 ${pts.length} 点` : `已抽稀 ${pts.length} / ${rawLen} 点`;
  const ta = document.getElementById('chartExportText');

  if (exportTab === 'osu') {
    ta.value = pts.map(p => {
      const bl = 60000.0 / p.bpm;
      return `${Math.round(p.t_ms)},${bl.toFixed(6)},${meterNum},1,0,100,1,0`;
    }).join('\n');
    return;
  }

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
  modeBtn.textContent = useV2Mode ? '模式: V2 变速' : `模式: 恒速 (${Number(activeBpm.toFixed(2))})`;
  modeBtn.classList.toggle('is-v2', useV2Mode);

  updateHeroPrimaryNumbers();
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

function syncStatusDot() {
  const dot = document.getElementById('statusDot');
  if (!dot) return;
  dot.classList.toggle('playing', isPlaying);
  dot.classList.toggle('loaded', !isPlaying && Boolean(audioBuffer));
}

function drawWaveform() {
  const canvas = document.getElementById('waveCanvas');
  if (!canvas || !canvas.width) return;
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

  const rulerH = 22;
  const bodyH = H - rulerH;
  const midY = rulerH + bodyH / 2;

  // osu!lazer style top timeline ruler
  ctx.fillStyle = '#0f131c';
  ctx.fillRect(0, 0, W, rulerH);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.fillRect(0, rulerH - 1, W, 1);

  const tickSteps = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60];
  let tickStep = 5;
  for (let i = 0; i < tickSteps.length; i++) {
    if ((tickSteps[i] / viewDur) * W >= 86) { tickStep = tickSteps[i]; break; }
  }
  const firstTick = Math.ceil(startSec / tickStep) * tickStep;
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.fillStyle = '#64748b';
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
  ctx.lineWidth = 1;
  for (let t = firstTick; t <= endSec + 1e-6; t += tickStep) {
    const tx = Math.round(((t - startSec) / viewDur) * W) + 0.5;
    if (tx < 2 || tx > W - 2) continue;
    ctx.beginPath(); ctx.moveTo(tx, rulerH - 5); ctx.lineTo(tx, rulerH); ctx.stroke();
    const label = tickStep < 1 ? fmtPreciseTime(t) : fmtTime(t);
    if (tx < W - 40) ctx.fillText(label, tx + 4, 14);
  }

  // Subtle horizontal reference rails
  ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
  ctx.fillRect(0, Math.round(rulerH + bodyH * 0.25), W, 1);
  ctx.fillRect(0, Math.round(rulerH + bodyH * 0.75), W, 1);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.10)';
  ctx.fillRect(0, Math.floor(midY), W, 1);

  // Waveform silhouette in clean primary cyan accent
  ctx.fillStyle = 'rgba(56, 189, 248, 0.52)';
  const n = peaks.length;
  for (let x = 0; x < W; x++) {
    const t = startSec + (x / W) * viewDur;
    const idx = Math.min(n - 1, Math.max(0, Math.floor((t / dur) * n)));
    const amp = peaks[idx] * (bodyH * 0.43);
    ctx.fillRect(x, midY - amp, 1.25, Math.max(1, amp * 2));
  }

  // Optional 3-band reference overlays
  if (V4) {
    const bands = [
      { id: 'chkKick', data: V4.band_kick, color: 'rgba(251, 191, 36, 0.90)', fill: 'rgba(251, 191, 36, 0.06)' },
      { id: 'chkMid',  data: V4.band_mid,  color: 'rgba(129, 140, 248, 0.90)', fill: 'rgba(129, 140, 248, 0.06)' },
      { id: 'chkHigh', data: V4.band_high, color: 'rgba(56, 189, 248, 0.95)', fill: 'rgba(56, 189, 248, 0.06)' },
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
      ctx.lineWidth = 1.5;
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.lineTo(W, H);
      ctx.lineTo(0, H);
      ctx.closePath();
      ctx.fillStyle = b.fill;
      ctx.fill();
    });
  }

  // Stop gimmick zones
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
      ctx.fillStyle = 'rgba(248, 113, 113, 0.10)';
      ctx.fillRect(x0, rulerH, sw, bodyH);
      ctx.strokeStyle = 'rgba(248, 113, 113, 0.24)';
      ctx.lineWidth = 1;
      for (let hx = x0 - bodyH; hx < x1 + bodyH; hx += 8) {
        ctx.beginPath(); ctx.moveTo(hx, H); ctx.lineTo(hx + bodyH, rulerH); ctx.stroke();
      }
      ctx.restore();
      ctx.fillStyle = '#f87171';
      ctx.fillRect(x0, rulerH, sw, 2);
      const badgeX = Math.min(W - 36, x0 + 3);
      ctx.fillStyle = '#161a24';
      ctx.fillRect(badgeX, H - 19, 32, 13);
      ctx.strokeStyle = 'rgba(248, 113, 113, 0.55)';
      ctx.lineWidth = 1;
      ctx.strokeRect(badgeX + 0.5, H - 18.5, 31, 12);
      ctx.fillStyle = '#fca5a5';
      ctx.font = 'bold 9.5px ui-monospace, Consolas, monospace';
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
      vline(x, 'rgba(248, 113, 113, 0.85)', 1.5, rulerH);
      ctx.fillStyle = '#f87171';
      ctx.fillRect(Math.round(x) - 1.5, rulerH - 4, 3, 4);
    } else {
      vline(x, 'rgba(148, 163, 184, 0.20)', 1, rulerH);
    }
  };

  if (useV2Mode && V2 && V2.beat_times_sec.length > 0) {
    const shiftSec = v2ShiftMs / 1000.0;
    let lastMinorX = -99;
    for (let k = 0; k < V2.beat_times_sec.length; k++) {
      const bt = V2.beat_times_sec[k] + shiftSec;
      if (bt < startSec) continue;
      if (bt > endSec) break;
      const x = ((bt - startSec) / viewDur) * W;
      const isDown = k % meterNum === 0;
      if (!isDown && x - lastMinorX < 3.5) continue;
      drawBeatLine(x, isDown);
      if (!isDown) lastMinorX = x;
    }
  } else {
    const period = 60.0 / activeBpm;
    const offsetSec = activeOffsetMs / 1000.0;
    let k = Math.floor((startSec - offsetSec) / period);
    let lastMinorX = -99;
    while (true) {
      const bt = offsetSec + k * period;
      if (bt > endSec) break;
      if (bt >= startSec) {
        const x = ((bt - startSec) / viewDur) * W;
        const isDown = ((k % meterNum) + meterNum) % meterNum === 0;
        if (isDown || x - lastMinorX >= 3.5) {
          drawBeatLine(x, isDown);
          if (!isDown) lastMinorX = x;
        }
      }
      k++;
    }
  }

  // A/B loop markers
  if (loopA !== null && loopB !== null && loopB > loopA) {
    const lx0 = Math.max(0, ((loopA - startSec) / viewDur) * W);
    const lx1 = Math.min(W, ((loopB - startSec) / viewDur) * W);
    if (lx1 > 0 && lx0 < W) {
      ctx.fillStyle = loopEnabled ? 'rgba(129, 140, 248, 0.14)' : 'rgba(129, 140, 248, 0.06)';
      ctx.fillRect(lx0, rulerH, Math.max(2, lx1 - lx0), bodyH);
      if (loopEnabled) {
        ctx.fillStyle = '#818cf8';
        ctx.fillRect(lx0, rulerH, Math.max(2, lx1 - lx0), 2);
      }
    }
  }
  [['A', loopA], ['B', loopB]].forEach(([lbl, secVal]) => {
    if (secVal !== null && secVal >= startSec && secVal <= endSec) {
      const mx = ((secVal - startSec) / viewDur) * W;
      vline(mx, '#818cf8', 1.5, rulerH);
      const bx = Math.min(W - 18, Math.max(1, Math.round(mx) + 2));
      ctx.fillStyle = '#161a24';
      ctx.fillRect(bx, rulerH + 3, 15, 14);
      ctx.strokeStyle = '#818cf8';
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, rulerH + 3.5, 14, 13);
      ctx.fillStyle = '#e0e7ff';
      ctx.font = 'bold 10px ui-monospace, Consolas, monospace';
      ctx.fillText(lbl, bx + 4, rulerH + 13);
    }
  });

  // Hover crosshair + ruler timecode badge
  if (waveHoverX !== null && waveHoverX >= 0 && waveHoverX <= W) {
    const hx = Math.round(waveHoverX) + 0.5;
    const hSec = startSec + (waveHoverX / W) * viewDur;
    ctx.save();
    ctx.strokeStyle = 'rgba(241, 245, 249, 0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, rulerH); ctx.lineTo(hx, H); ctx.stroke();
    ctx.setLineDash([]);
    const tag = fmtPreciseTime(hSec);
    ctx.font = '600 10px ui-monospace, Consolas, monospace';
    const tw = Math.max(44, Math.ceil(ctx.measureText(tag).width) + 10);
    const tx = Math.min(W - tw - 2, Math.max(2, waveHoverX - tw / 2));
    ctx.fillStyle = '#161a24';
    ctx.fillRect(tx, 3, tw, 15);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.60)';
    ctx.strokeRect(tx + 0.5, 3.5, tw - 1, 14);
    ctx.fillStyle = '#f1f5f9';
    ctx.fillText(tag, tx + 5, 13.5);
    ctx.restore();
  }

  // Quiet standby cursor (when paused and positioned via click or jump)
  if (!isPlaying && standbySec !== null && standbySec >= startSec && standbySec <= endSec) {
    const sx = Math.round(((standbySec - startSec) / viewDur) * W) + 0.5;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(sx, rulerH); ctx.lineTo(sx, H); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.82)';
    ctx.beginPath();
    ctx.moveTo(sx - 4.5, 1); ctx.lineTo(sx + 4.5, 1); ctx.lineTo(sx, 7);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  // Playhead beam
  if (isPlaying && audioCtx) {
    const curSec = playStartSongTime + (audioCtx.currentTime - playStartCtxTime);
    if (curSec >= startSec && curSec <= endSec) {
      const px = ((curSec - startSec) / viewDur) * W;
      vline(px, '#38bdf8', 2, 0);
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.moveTo(px - 5, 0); ctx.lineTo(px + 5, 0); ctx.lineTo(px, 7);
      ctx.closePath(); ctx.fill();
    }
  }
}

function drawCurve() {
  const canvas = document.getElementById('curveCanvas');
  if (!canvas || !canvas.width) return;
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
  let minB = Math.max(40, Math.floor((rawMin - pad) / roundUnit) * roundUnit);
  let maxB = Math.ceil((rawMax + pad) / roundUnit) * roundUnit;

  const useLog = (maxB / Math.max(1, minB)) >= 3 || (rawMax / Math.max(1, rawMin)) >= 3;
  const curveSumEl = document.getElementById('v2CurveSummary');
  if (curveSumEl) {
    const baseTxt = curveSumEl.textContent.replace(/\s*·\s*对数刻度$/, '');
    curveSumEl.textContent = useLog ? `${baseTxt} · 对数刻度` : baseTxt;
  }

  let yOf;
  let ticks = [];
  if (useLog) {
    minB = (rawMin >= 100 && rawMin <= 135) ? 100 : Math.max(40, Math.floor((rawMin * 0.85) / 10) * 10);
    maxB = Math.ceil((rawMax * 1.12) / 200) * 200;
    const logMin = Math.log2(Math.max(1, minB));
    const logMax = Math.log2(Math.max(minB + 1, maxB));
    yOf = (b) => H - 20 - ((Math.log2(Math.max(minB, b)) - logMin) / Math.max(0.01, logMax - logMin)) * (H - 36);
    const logCandidates = [50, 75, 100, 200, 400, 800, 1600, 2400, 3200];
    ticks = logCandidates.filter(v => v >= minB && v <= maxB);
    if (ticks.length < 3) ticks = [minB, Math.round(Math.sqrt(minB * maxB)), maxB];
  } else {
    yOf = (b) => H - 20 - ((b - minB) / Math.max(1, maxB - minB)) * (H - 36);
    const rawStep = (maxB - minB) / 5;
    const niceSteps = [10, 20, 25, 50, 100, 200, 250, 500, 1000];
    let step = niceSteps[niceSteps.length - 1];
    for (let i = 0; i < niceSteps.length; i++) {
      if (niceSteps[i] >= rawStep) { step = niceSteps[i]; break; }
    }
    for (let b = minB; b <= maxB; b += step) ticks.push(b);
  }

  const leftPad = maxB >= 1000 ? 56 : 46;
  const xOf = (t) => leftPad + (t / dur) * (W - leftPad - 12);

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#64748b';
  ctx.font = '10.5px ui-monospace, Consolas, monospace';
  let lastLabelY = Infinity;
  for (let i = 0; i < ticks.length; i++) {
    const b = ticks[i];
    const y = Math.round(yOf(b)) + 0.5;
    if (Math.abs(lastLabelY - y) < 14) continue;
    lastLabelY = y;
    ctx.beginPath(); ctx.moveTo(leftPad - 4, y); ctx.lineTo(W - 8, y); ctx.stroke();
    ctx.fillText(String(b), 6, y + 3.5);
  }

  ctx.fillStyle = 'rgba(129, 140, 248, 0.52)';
  const beatStride = V2.beat_bpms.length > 1500 ? Math.ceil(V2.beat_bpms.length / 1500) : 1;
  for (let i = 0; i < V2.beat_bpms.length; i += beatStride) {
    const x = xOf(V2.beat_times_sec[i]);
    const y = yOf(V2.beat_bpms[i]);
    ctx.beginPath(); ctx.arc(x, y, 2.0, 0, Math.PI * 2); ctx.fill();
  }

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 1.8;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < V2.viterbi_times_sec.length; i++) {
    const x = xOf(V2.viterbi_times_sec[i]);
    const y = yOf(V2.viterbi_bpms[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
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
  if (standbySec !== null) {
    return standbySec;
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
    document.getElementById('loopBtn').textContent = '循环: 开';
    document.getElementById('loopBtn').classList.add('active');
  }
  drawWaveform();
}

function toggleLoop() {
  loopEnabled = !loopEnabled;
  const btn = document.getElementById('loopBtn');
  btn.textContent = loopEnabled ? '循环: 开' : '循环: 关';
  btn.classList.toggle('active', loopEnabled);
  drawWaveform();
}

function clearLoop() {
  loopA = null; loopB = null; loopEnabled = false;
  const btn = document.getElementById('loopBtn');
  btn.textContent = '循环: 关';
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
  btn.textContent = audioBuffer ? '同步播放' : '播放节拍器';
  btn.classList.remove('active');
  syncStatusDot();
  drawWaveform();
}

function togglePlayback() {
  if (isPlaying) { stopPlayback(); return; }
  const dur = V1.audio_info.duration || 60;
  const zoom = Number(document.getElementById('zoomSlider').value);
  const panRatio = Number(document.getElementById('panSlider').value) / 1000.0;
  let startSec = standbySec !== null ? standbySec : panRatio * Math.max(0, dur - dur / zoom);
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
      `已加载 ${file.name}（${fmtTime(audioBuffer.duration)}），点击「同步播放」与节拍器实时校准。`;
    document.getElementById('playBtn').textContent = '同步播放';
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
    btn.textContent = `Tap ${estBpm}`;
    document.getElementById('audioLoadStatus').textContent =
      `手动 Tap 测速：${estBpm} BPM（已采样 ${tapTimes.length} 次；按 Shift+T 应用到恒速模式）`;
  } else {
    btn.textContent = 'Tap ...';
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

// Direct waveform interactions: wheel zoom around cursor, drag pan, click-to-seek, hover ms readout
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
        readout.textContent = `${fmtPreciseTime(hoverSec)} · ${Math.round(hoverSec * 1000)} ms`;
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
      standbySec = clickedSec;
      if (isPlaying) {
        startPlaybackFrom(clickedSec);
        drawWaveform();
      } else {
        if (readout) {
          readout.textContent = `待播 ${fmtPreciseTime(clickedSec)} · ${Math.round(clickedSec * 1000)} ms (Space 播放)`;
          readout.classList.add('active');
        }
        drawWaveform();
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

function fitCanvas(c) {
  if (!c) return false;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(c.clientWidth), h = Math.round(c.clientHeight);
  if (!w || !h) return false;
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (c.width === pw && c.height === ph && c._dpr === dpr) return false;
  c.width = pw; c.height = ph; c._dpr = dpr;
  return true;
}

function refitAllCanvases() {
  const wc = document.getElementById('waveCanvas');
  if (wc && wc.clientWidth > 0) { fitCanvas(wc); drawWaveform(); }
  const nc = document.getElementById('npsCanvas');
  if (V4 && nc && nc.clientWidth > 0) { fitCanvas(nc); drawNpsCanvas(); }
  const cc = document.getElementById('curveCanvas');
  if (cc && cc.clientWidth > 0) { fitCanvas(cc); drawCurve(); }
}

let fitTimer = null;
window.addEventListener('resize', () => { clearTimeout(fitTimer); fitTimer = setTimeout(refitAllCanvases, 80); });
window.addEventListener('beforeprint', () => {
  requestAnimationFrame(refitAllCanvases);
});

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
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    payload = {
        "primary_source": "v2" if (v2_result and v2_result.is_variable) else "v1",
        "v1": v1_result.to_dict(),
        "v2": v2_result.to_dict() if v2_result else None,
        "v3": v3_result.to_dict() if v3_result else None,
        "v4": v4_result.to_dict() if v4_result else None,
        "quality": quality_result.to_dict() if quality_result else None,
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    content = (
        HTML_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__GENERATED_AT__", generated_at)
        .replace("__DATA_JSON__", data_json)
    )
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path
