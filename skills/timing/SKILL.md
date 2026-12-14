---
name: timing
description: 音游制谱与音频 Timing 分析技能：常规曲目调用 analyze_song，超高速曲（200–3000 BPM Speedcore / Splittercore / Extratone / 混合整活曲）调用 analyze_high_bpm，测算 BPM、Offset、变速红线、拍号/Swing/细分/NPS 与骤停演出点，并生成离线交互式 HTML 核验台。
whenToUse: 当用户使用 /timing 呼出，或要求分析音频的 BPM、Offset、变速红线、超高速 Speedcore/Extratone 测速、音游制谱 Timing、生成离线 HTML 核验台，或导出 osu! / Phigros (RPE) / Malody / StepMania TimingPoints 时使用。
---

# /timing — 音游制谱音频分析与 Timing 核验指南

本技能由 `dsh-timing` 插件提供，包含两个互补工具：
- **`analyze_song`**：面向常规曲目（约 65–320 BPM）的全维度制谱分析引擎。
- **`analyze_high_bpm`**：面向 **200–3000 BPM** 超高速曲（Speedcore / Splittercore / Extratone / *Hello (BPM) 2024* 类混合整活曲）的专用亚毫秒调制谱测速与混合融合引擎。

## 工具路由指引

- **默认首选 `analyze_song`（内置音频级自动探针路由）**：
  - `analyze_song` 现已内置百毫秒级中频调制谱探针（`auto_high_bpm=true` 默认开启），无需仅靠文件名或二次调用猜工具：
    - 探针检出 `≥900 BPM` 调制主峰时，一次调用自动升级为高速混合管线；
    - 探针处于 `700–900 BPM` 缓冲带时，若常规置信度低或触发 Extratone 预警也会在同一次调用内自动升级；
    - `<700 BPM` 的常规曲稳走常规管线，不误触发高速引擎。
- **显式强制高速模式 `analyze_high_bpm`**：
  - 向后兼容保留；当需要自定义 `min_bpm` / `max_bpm` 搜索边界（默认 `200`–`3000`）或强制跳过常规探针直接运行高速引擎时使用。

## 执行步骤

1. **确认目标音频路径**
   - 优先从用户的 `/timing <音频路径>` 指令或上下文消息中提取音频文件路径（支持 `mp3`、`wav`、`flac`、`ogg`、`m4a`、`opus` 等常见格式）。
   - 如果用户未提供音频路径，先向用户询问本地音频文件路径（或根据用户要求在当前工作区查找音频文件后再确认）。
   - 若用户指定了输出目录，将其作为 `output_dir` 传入；否则默认输出到音频同目录。

2. **按路由调用 `analyze_song` 或 `analyze_high_bpm`**
   - **首次运行提示**：如果这是用户首次运行本插件（或尚未建立私有 Python 环境），在调用工具前先简短告知用户：「首次运行会自动配置私有 Python 环境（自动选择最快镜像源，约需 15–30 秒）」，避免等待期间误以为卡死。
   - 随后立即调用对应工具：
     - 常规曲目：调用 `analyze_song`，传入 `audio_path`（以及可选的 `output_dir`）。
     - 超高速 / 混合曲：调用 `analyze_high_bpm`，传入 `audio_path`（以及可选的 `output_dir`、`min_bpm`、`max_bpm`）。工具会以 44.1kHz 亚毫秒包络测算 200–3000 BPM 高速段及精确毫秒 Offset，保留常规 V2 分段作为基底并将高置信度 ≥300 BPM 高速段精确融合进去。
   - 完整分析管线输出：
     - **V1 恒速测算**：推荐 BPM、倍比候选对比、精确 Offset、首个显著起音与网格精度 `p85`；
     - **V2 变速与红线追踪 / 高速混合融合**：自动识别恒速 / 阶梯变速 / 渐变速 / 相位重置 / 超高速融合段，生成分段与红线 TimingPoints；
     - **V3 曲风与曲式**：主/次曲风倾向、曲式能量分段与 `PreviewTime` 推荐；
     - **V4 音游制谱套件**：拍号、Swing 摇摆度、1/1–1/6 细分占比、平均/峰值 NPS、高密度爆发段、三连音预警段、骤停（Stop Gimmick）演出点与音频质量体检。

3. **整理并呈现制谱结论**
   - 直接提炼关键制谱参数，保持清晰易读：
     - **核心 Timing**：推荐 BPM（或变速区间与红线条数）、Offset (ms)、首个起音位置与 `p85` 精度；
     - **制谱要点**：拍号与推荐细分网格、Swing 程度、高密度爆发段、三连音预警段、骤停演出点与推荐 `PreviewTime`；
     - **音频质量提示**：如有削波、高频截止偏低或响度异常，明确提醒制谱师。
   - **给出导出与核验产物路径**：明确标出生成的离线交互式 HTML 核验台（`*-analysis.html`）和结构化 JSON 报告（`*-analysis.json`）路径。
   - 提示用户可直接在浏览器打开该 HTML 核验台进行波形缩放、同步节拍器试听、A/B 循环、Tap BPM 复核，以及一键导出 **osu! / Phigros (RPE) / Malody (.mc) / StepMania (.sm)** TimingPoints 与空白 `.osu` 模板。

## 排错说明

- 常规 **MP3 / WAV / FLAC / OGG** 无需安装 `ffmpeg`，首次运行会自动在 `~/.dsh/cache/dsh-timing-venv` 创建私有 Python 环境并安装 `numpy`、`scipy`、`miniaudio`；仅分析 `m4a` / `aac` / `opus` / `wma` 等冷门格式时才需要系统安装 `ffmpeg` / `ffprobe`。
- 若自动环境配置失败或在 Windows 11 遇到 Python 3.15 拦截 `scipy`，提醒用户安装 Python 3.12 并通过环境变量 `DSH_TIMING_PYTHON` 指定解释器路径。
