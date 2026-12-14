# dsh-timing

面向音游制谱与音频分析的 **DeepSeek Harness (DSH)** 插件（Mapper Edition · Gemini Neon 离线工作台）。零深度学习重依赖、免装 `ffmpeg`（常规 MP3/WAV/FLAC/OGG 内置 `miniaudio` 解码），首次运行自动创建私有虚拟环境安装 Python 依赖。

## 核心能力

- **高精度 BPM 与 Offset 测算（V1）**：支持倍比候选对比、首个显著起音偏差与网格精度 `p85`。
- **变速与红线追踪（V2）**：自动识别恒速 / 阶梯变速 / 渐变速 / 相位重置，生成可直接导入的红线 TimingPoints（支持红线抽稀）。
- **超高速 BPM 引擎（`analyze_high_bpm`，200–3000 BPM）与自动路由**：`analyze_song` 内置中频调制谱前置探针 + V4 Extratone 兜底自动路由（`auto_high_bpm=true`），一次调用即可自动将 Speedcore / Splittercore / Extratone / 混合整活曲无缝升级至 44.1kHz 双频带高速混合管线（常规曲不误触发）；支持同脉冲整倍拍层识别（`同脉冲 ×4` / `÷8`）与 HTML 一键「合并同脉冲拍层」导出，并统一在常规 V2 与高速融合结果中输出 `primary_source`、`low_confidence` 及 `停顿过渡` 标注。
- **音游制谱套件（V4）**：拍号与摇摆度（Swing）、1/1–1/6 细分占比、NPS 起音密度、高能爆发段、三连音预警段、骤停（Stop Gimmick）检测、Extratone 脉冲段。
- **曲风与预览点推荐（V3）**：14 类曲风倾向、曲式能量分段与自动推荐 `PreviewTime`（自动填入 `.osu` 模板）。
- **离线交互式 HTML 核验台与内置本地预览**：克制暗黑工程风 + Gemini Neon 精密点缀，采用无重框 Hero + 折叠诊断条 + 四视图胶囊分段导航，分析完成后通过内置原生 `node:http` 白名单本地服务（`127.0.0.1` 随机空闲端口）自动返回 `preview_url` 供 DSH 右侧栏直接打开，支持 osu!lazer 时间尺、滚轮缩放/拖拽平移/安静待播指针、超高速对数速度曲线、三频段参考叠加、同步节拍器、A/B 循环、Tap BPM、打印/保存 PDF，以及一键导出 **osu! / Phigros (RPE) / Malody (.mc) / StepMania (.sm)** 与空白 `.osu` 模板。
- **内置 `/timing` 技能**：在 DeepSeek Harness 输入框中直接输入 `/timing <音频路径>` 即可呼出音游制谱分析工作流，常规曲自动调用 `analyze_song`，超高速 / Extratone 曲自动路由至 `analyze_high_bpm`，输出制谱参数与离线 HTML 核验台。

## 前置依赖

- **Node.js** `>= 22`（DeepSeek Harness 运行环境）
- **Python 3**（`>= 3.9`，Windows 推荐 Python 3.12）：
  - **免手动 `pip install`**：首次运行 `analyze_song` 时，插件会自动在 `~/.dsh/cache/dsh-timing-venv` 创建私有虚拟环境并安装 `requirements.txt`（`numpy`、`scipy`、`miniaudio`），插件升级也不会反复重装；**首次运行自动配置私有环境可能需要 1–3 分钟**。
- **ffmpeg / ffprobe（可选）**：
  - **MP3 / WAV / FLAC / OGG 无需安装 ffmpeg**（默认通过 `miniaudio` 直接解码与重采样）。
  - 仅在分析 `m4a` / `aac` / `opus` / `wma` 等冷门格式时，才需要安装 `ffmpeg` / `ffprobe` 并加入系统 `PATH` 作为回退。

> 如需指定特定 Python 解释器，可设置环境变量 `DSH_TIMING_PYTHON`（同时兼容旧变量 `DSH_SONG_ANALYZER_PYTHON`）。
>
> **Windows 11 提示**：插件在 Windows 上会优先自动查找 `py -3.12` / `py -3.11` / `py -3.13`。若你在 Python 3.15 等极新版本遇到 `scipy` 的 `_sigtools` 被 Smart App Control（智能应用控制）拦截报错，建议安装 **Python 3.12**（或设置环境变量 `DSH_TIMING_PYTHON` 指向该解释器）。

## 安装到 DeepSeek Harness

### 从 GitHub 安装
```bash
dsh plugin --profile web add "github:MacOs217/dsh-timing#main"
```

### 从 npm 安装（发布后）
```bash
dsh plugin --profile web add dsh-timing
```

### 本地开发挂载
```bash
dsh plugin --profile web add link:/绝对路径/dsh-timing
dsh web --dump-config | grep dsh-timing
```

安装完成后重启 `dsh web`，即可在输入框中通过 `/timing <音频路径>` 呼出技能，或在对话中直接让 Agent 调用 `analyze_song` 工具分析本地音频。

## 单独作为命令行使用

```bash
# 常规曲目
python3 -m song_analyzer /path/to/song.mp3 --html report.html

# 超高速曲 / 混合整活曲（200–3000 BPM）
python3 -m song_analyzer /path/to/extratone.mp3 --high-bpm --min-bpm 200 --max-bpm 3000 --html report.html
```

## 发布到 GitHub 与 npm

```bash
# 1. 初始化并推送到 GitHub（记得在仓库 Topics 添加 dsh-plugin 和 deepseek-harness）
git init
git add .
git commit -m "feat: initial dsh-timing plugin"
git branch -M main
git remote add origin https://github.com/MacOs217/dsh-timing.git
git push -u origin main

# 2. 发布到 npm（可选）
npm login
npm publish --access public
```
