# Changelog

All notable changes to `dsh-timing` (`song_analyzer`) are documented in this file.

## [1.4.4] - 2026-12-15

### Fixed
- **探针宽带过滤与防单窗劫持（`song_analyzer/high_bpm.py: probe_midband_modulation`）**：
  - 新增轻量级三频段谱能量前置门控，对同时满足 `sub(60–180Hz)/mid(180–4000Hz) < 0.15` 且 `hi(4000–12000Hz)/mid < 0.03` 的纯中频无鼓旋律窗不计入 `high_hits`；
  - 要求 `high_hits` 至少命中 2 个及以上窗口且在 ±6% 容差内形成同频聚类，防止全曲仅 1 个孤立 4s 窗口劫持路由直接跳入 `>= 900 BPM` 高速管线。
- **宽带脉冲门控 + 4 分频段局部噪声底（`song_analyzer/high_bpm.py`）**：
  - 在 `analyze_high_bpm()`（Pass 1 / Pass 2 及 `_is_percussive_window()`）中引入三频段能量比校验，彻底滤除纯中频人声/钢琴/合成器间奏拍频假脉冲（1500–3070 BPM），同时保留所有含底鼓或高频起音的真实高速鼓点；
  - 在 `_estimate_window_bpm()` 中将 `[min_bpm, max_bpm]` 均分为 `BAND_COUNT = 4` 个子频段各自取中位数作为局部噪声底，消除高频自然滚降对 2000+ BPM 超高频段 SNR 门控的偏严问题。

## [1.4.3] - 2026-12-14

### Fixed
- **EDM Build-up 滚奏拦截（`song_analyzer/cli.py`）**：收紧 `probe_mid_top_bpm < 900.0` 时仅由 `v4.extratone_sections` 触发的高速管线自动升级逻辑。当 V1 已高置信锁定恒速（`steady_coverage_pct >= 90%` 且 `alignment_ratio >= 8.0`）、检出段累计时长较短（`< 10.0s` 或占全曲 `< 5%`）且所有峰值 BPM 均落在主速度 `×4` / `×8` 的 ±4% 容差内时，判定为 Drop 前 32 分音符军鼓滚奏而不误升高速管线，并在诊断 `notes` 中记录原因；真实高速/混合变速曲（如《2022》）仍正常自动升级。
- **无鼓/安静间奏拍频伪脉冲过滤（`song_analyzer/high_bpm.py`）**：将 Pass 1 / Pass 2 窗口能量门控统一提升至 `0.35 * global_rms`，并新增基于 `diff_env` / `rms_env` 峰均比与瞬态调制深度的轻量级打击乐瞬态校验，过滤钢琴/合成器/人声 Pad 间奏中 25–55 Hz 拍频造成的 1500–3000 BPM 误判，同时保留真实高能高速鼓点段检出。
- **Speedcore-SV 曲风权重触发收紧（`song_analyzer/style_v3.py`）**：`Rhythm Game Electronic / Speedcore-SV` 的高权重（`2.9`）不再仅凭 `v2.is_variable` 触发，改为要求存在有效高置信高速段（`>= 260 BPM` 且非 `low_confidence`）或真实多段大幅变速（排除单纯半拍/倍频切换），否则回落至基础权重 `0.7`，避免误杀恒速 UK Hardcore / Happy Hardcore 曲目。

## [1.4.2]

### Added
- Built-in `127.0.0.1` whitelist HTTP preview server and concise side-pane `/timing` SKILL workflow.

## [1.4.1]

### Fixed
- Unconditional V4 Extratone auto-upgrade fallback and consistent V2 `low_confidence` tagging.

## [1.4.0]

### Added
- Midband modulation auto-routing probe, same-pulse layer detection/merge, and `primary_source` clarity.
