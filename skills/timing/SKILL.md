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

3. **自动在右侧栏打开预览并给出极简回复**
   - **优先右侧栏直接打开 `preview_url`**：工具返回结果已内置 `preview_url: http://127.0.0.1:<port>/r/<id>/<filename>.html`（由插件内置轻量 HTTP 服务托管，仅白名单访问本报告）。拿到 `preview_url` 后，**优先直接调用 DSH 内置右侧栏 / 浏览器打开工具打开该链接**，无需再手动启动 `python -m http.server` 等后台任务。
   - **默认极简回复（3–5 行以内）**：既然交互式核验台已在右侧栏打开，聊天区回复必须保持精简克制：
     - 仅给出一目了然的核心指标：**曲名 · 主 BPM / 范围 · Offset · 模式 / 红线数 · p85**；
     - 若存在 `不可靠(需人工)` 或 `停顿过渡` 段落，用 **1 行** 提醒对应时间点即可；
     - **不要**在聊天区粘贴完整红线表、长篇算法解释或逐段明细，除非用户明确追问或要求输出表格。
   - **试听校准提示**：顺带一句提示——如需加载原音频同步试听校准（若右侧栏 iframe 受浏览器沙箱限制），点击右上角在外部浏览器打开同一 `preview_url` 链接即可。

## 排错说明

- 常规 **MP3 / WAV / FLAC / OGG** 无需安装 `ffmpeg`，首次运行会自动在 `~/.dsh/cache/dsh-timing-venv` 创建私有 Python 环境并安装 `numpy`、`scipy`、`miniaudio`；仅分析 `m4a` / `aac` / `opus` / `wma` 等冷门格式时才需要系统安装 `ffmpeg` / `ffprobe`。
- 若自动环境配置失败或在 Windows 11 遇到 Python 3.15 拦截 `scipy`，提醒用户安装 Python 3.12 并通过环境变量 `DSH_TIMING_PYTHON` 指定解释器路径。
