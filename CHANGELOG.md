# Changelog

All notable changes to `dsh-timing` (`song_analyzer`) are documented in this file.

## [1.6.4] - 2026-12-18

### Fixed
- **精修 `_compute_nearest_peak_jitter()` 瞬态峰门限与上升沿-峰顶系统偏置消除（`song_analyzer/bpm_v1.py`）**：
  - 将有效瞬态峰阈值从 `np.percentile(nz, 55)` 提高至 `np.percentile(nz, 70)`，滤除间奏弱毛刺并拉大错速曲 `p85` 区分度；
  - 保留带符号最近峰偏差 `signed_ms`，计算“45% 上升沿 → 100% 峰顶”正向系统偏置并钳位至 `[0.0, 12.0] ms`（`bias_ms = clip(median(signed_ms), 0.0, 12.0)`），以 `abs(signed_ms - bias_ms)` 测算 `hit_rate` 与 `p85_ms`；严格保持 `offset_ms` 原 45% 上升沿红线位置不变。

## [1.6.3] - 2026-12-17

### Fixed & Performance (Zero New Dependencies)
- **根治常规切分曲 `p85_ms` 取峰偏差（`song_analyzer/bpm_v1.py`）**：
  - 新增 `_compute_nearest_peak_jitter()`：先用 `find_peaks` + 3 点抛物线亚帧精修提取全曲有效瞬态峰，再对每条理论拍线用向量化 `np.searchsorted` 在 `±min(120 ms, 0.25 × beat_period)` 窗口内匹配**距离拍线最近**的有效瞬态峰（不再取窗口内 `argmax` 最高峰），避免更响的 1/16 切分音（马林巴/合成器/军鼓）抢走拍线上真拍点导致 `Sad Machine Remix`、`Cheerio!` 等曲目 `p85_ms` 虚高；
  - 在 `analyze_bpm_v1()` 的 `phase_flux` 精细校准分支切换至 `_compute_nearest_peak_jitter()`，同时完整保留原有稳态门控、同相防反拍门控、防退化门控、候选评分 `_compute_beat_grid_jitter()` 与 `sub16_p85_ms` 兜底逻辑。
- **高速曲实测最大瓶颈零损提速（`song_analyzer/hpss.py`、`song_analyzer/high_bpm.py`）**：
  - 基于逐阶段耗时剖析定位到 `extract_onset_features(500Hz, high_precision=True)` 中 2D `scipy.ndimage.median_filter` 占高速管线总耗时 ~50%，新增按滤波轴保证内存连续布局的 `_fast_median_filter_1d()`（`sliding_window_view` + 分块 `np.partition`，`mode="symmetric"`），实现与 `scipy.ndimage.median_filter` **0.0 逐位零差**的同时提速 **2.4×**（150s 高速混合曲 `extract_onset_features` 耗时从 `1854 ms` 降至 `1023 ms`）；
  - 在 `high_bpm.py` 中缓存滑窗 Hann 窗并新增零 `_ureduce` 开销的 `_fast_median_1d()` 与 `_fast_p99_1d()`（与 `np.median` / `np.percentile` 数值一致），`analyze_high_bpm` 耗时再降 **25%**（`433 ms → 325 ms`）。

## [1.6.2] - 2026-12-17

### Added & Performance (Zero New Dependencies)
- **常规曲中高频打击乐相位包络精细校准（`song_analyzer/hpss.py`、`song_analyzer/bpm_v1.py`）**：
  - 在 `extract_onset_features()` 中零额外 STFT 开销复用 `diff_spec` 与 `f`，提取 `180–4000 Hz` 与 `>4000 Hz` 自适应尖峰并合成 `phase_flux` 写入 `OnsetFeatures.phase_flux`（默认 `None` 兼容既有单测）；
  - 在 `analyze_bpm_v1()` 完成 `_build_timeline()` 后、既有 `sub16_p85_ms` 兜底前，新增带稳态门控（非 `疑似变速`、`steady_pct >= 80%`、`alignment_ratio >= 3.5`）、同相防反拍门控（循环相位差 `<= min(25 ms, 0.12 × beat_period)`）与防退化择优门控（`phase_align >= 3.5`、`phase_cov >= 0.45` 且 `phase_p85_ms < best.p85_ms`）的 `p85_ms`/`offset_ms` 精细校准，确保 `osu_tp` 与 `v2` 恒速导出严格一致。
- **高速曲零损提速（`song_analyzer/high_bpm.py`、`song_analyzer/cli.py`）**：
  - `_phase_fold_stats()` 将 `np.add.at` 替换为等价 C 级 `np.bincount`，新增 `sharpness_only=False` 参数在 25 步长基线精调网格搜索中跳过冗余 `fill_rate` 与 `find_peaks`/`p85_ms` 计算，并用 `scipy.ndimage.maximum_filter1d` 向量化 `fill_rate` 逐拍循环（与原逐拍逻辑严格等价）；
  - `run_analysis_ex()` 在 `auto_high_bpm and enable_v2` 时于 `load_audio()` 后立即执行 `probe_midband_modulation()`：若 `mid_top_bpm >= 900.0` 直接跳入 500 Hz `high_precision=True` 混合管线，消除白跑 250 Hz `extract_onset_features` 与 `analyze_variable_tempo_v2` 的重复计算。

## [1.6.1] - 2026-12-17

### Fixed
- **移除 `cli.py` 的 `ThreadPoolExecutor` 多线程并行，恢复单线程顺序执行 `v3 / v4 / quality`**：修复 Windows NumPy/SciPy (OpenBLAS) 环境下多线程引发的 OpenBLAS 线程过载与 GIL 争用导致暖态变慢的问题，同时完整保留 `v1.6.0` 常驻 Python Worker 与 `sub16_p85_ms` 校准。
- **优化 `index.js` 的 `oggHasTheoraStream()` 触发策略**：仅当系统未安装 `ffmpeg` 时才对含 `theora` 流的 `.ogg` 预解码为临时 WAV 走 WASM；若系统已有 `ffmpeg`，直接交由常驻 Python Worker 走 `ffmpeg` 管道解码（更快且保留原始元数据）。

## [1.6.0] - 2026-12-17

### Added & Fixed (Zero New Dependencies)
- **直接采用 1/16 细分格校准切分/反拍曲 `p85_ms` 与置信度（`song_analyzer/bpm_v1.py`）**：修复 `Cheerio!.ogg` 等 Melbourne Bounce 反拍贝斯曲目因 40–160 Hz 含反拍低音导致底鼓门控跳过的现象；当满足前置稳态门控（`p85_ms > 45.0`、`steady_coverage_pct >= 85.0`、`alignment_ratio >= 6.0` 且 `autocorr_strength >= 0.35` 或触发 4:3 反校验）且 `sub16_p85_ms < 25.0` 并小于 `(beat_period / 8.0) * 0.45` 时，直接以 `sub16_p85_ms` 更新 `p85_ms` 并恢复置信度为「高」。
- **Node 侧常驻 Python 后台 Worker（`index.js`、`dsh_plugin/tool_wrapper.py`）**：新增 `--worker` 常驻 JSON-line 模式与单例 Worker 管理（请求排队串行、空闲 5 分钟自动回收、崩溃/超时自动回退一次性子进程、宿主退出自动清理无僵尸进程），消除每次调用 1.5–2.5 s Python 冷启动开销。
- **Python 侧标准库多线程并行（`song_analyzer/cli.py`）**：使用 `concurrent.futures.ThreadPoolExecutor(max_workers=3)` 并行执行互不依赖的 `analyze_style_v3`、`analyze_rhythm_game_v4` 与 `analyze_audio_quality`。
- **`.ogg` 4 KB 文件头轻量预检（`index.js`）**：检测到内嵌 `theora` 封面视频流时直接走内置 `@wasm-audio-decoders/ogg-vorbis` 解码为临时 WAV 送入常驻 Worker，跳过注定失败的首次 `miniaudio` 尝试。

## [1.5.2] - 2026-12-17

### Fixed
- **1/16 切分恒速曲低频底鼓 `p85` 校准（`song_analyzer/bpm_v1.py`）**：针对 `Cheerio!.ogg` 等 1/16 附点切分旋律曲目，新增严格懒触发的 `p85` 校准逻辑（仅当全频段 `p85_ms > 45.0`、`steady_coverage_pct >= 85.0` 且 `alignment_ratio >= 6.0` 时触发）：
  - 双重验证要求全频段起音峰到 1/16 细分格线的 `sub16_p85_ms < 25.0 ms`，且低频底鼓带起音峰整拍覆盖率 `>= 25%`、`low_p85_ms < 35.0 ms`（且 `< 原 p85 × 0.5`）；
  - 通过后采用 `low_p85_ms` 作为最终 `p85_ms`（保持原有精准 `offset_ms` 不变）并重评 `confidence`（恢复为「高」），同时在 `v1.notes` 记录说明；真正乱拍/随机漂移曲无法通过 1/16 细分格门控，保持低置信度。

## [1.5.1] - 2026-12-17

### Fixed
- **消除恒速曲 `v2.timing_points` 与 `v4.chart_exports.osu_timing_points` 的 5 ms 网格偏差（`song_analyzer/cli.py`）**：新增 `_sync_steady_v2_to_v1()`，当 `v2.is_variable == False` 时统一以精确 `v1.offset_ms`、`v1.recommended_bpm` 与 `v1.osu_timing_point` 生成唯一恒速段与单条红线，确保两处导出 0 ms 误差、逐字符一致。
- **恢复高速混合曲（如《2022》）全部高速段与红线精度，同时保住常规曲 50%+ 提速（`song_analyzer/hpss.py`、`cli.py`）**：
  - 常规曲继续使用 22.05 kHz `float32` + O(N) 可分离 HPSS（垂直核收紧为 `size=7` 增强瞬态锐度），保持约 3× 提速；
  - 进入高速混合管线（`auto_routed == True` 或 `high_bpm == True`）时，自动启用 `high_precision=True`（500 Hz 2D 中值滤波 HPSS）重算 `base_v2` 再融合，100% 恢复 `23.51–34.01s` 高速段、`39165 ms` 主副歌红线与 `10 = 10` 条导出红线。

## [1.5.0] - 2026-12-17

### Performance (3× Speedup, Zero Accuracy Regression, Zero New Dependencies)
- **O(N) 1D 可分离 HPSS 与前缀和滑窗均值（`song_analyzer/hpss.py`）**：将 `extract_onset_features()` 中的 2D `median_filter` 替换为 O(N) C 级 `uniform_filter1d`，并将 `kick_energy`、`detect_first_significant_sound_ms` 与 `_local_adaptive_threshold` 中的 O(N·W) `np.convolve` 全部替换为 O(N) 前缀和 `_boxcar_mean`，5 分钟曲目 HPSS 阶段耗时从 `6333.9 ms` 降至 `1080.4 ms`（提速 **5.9×**），同时保持 `hop=128` 5.8 ms 起音精度。
- **常规管线统一 `float32` + `22050 Hz` 零拷贝视图（`audio_io.py`、`cli.py`）**：`load_audio()` 保留 `float32` 波形（内存带宽减半），零拷贝视图 `audio_22k = audio[::2]` 供 `hpss`（`target_env_sr=250.0`）、`v1`、`v2`、`v3`、`v4` 复用；`probe_midband_modulation`、`analyze_high_bpm` 与 `quality_check` 继续使用完整 `44100 Hz` 波形。
- **O(N log N) FFT 底鼓自相关（`song_analyzer/bpm_v1.py`）**：`_kick_autocorr_124()` 升级为严格懒触发的 FFT 自相关（`rfft → |X|² → irfft`），`bpm_v1` 整体提速 **2.9×**。
- 5 分钟测试曲总耗时从 `9.88s` 降至 `3.29s`（**3.00× 提速**），BPM 一致、offset 偏差 `1.4 ms`（`< 2 ms`）。

## [1.4.12] - 2026-12-17

### Fixed
- **4:3 附点八分切分低频底鼓反校验（`song_analyzer/bpm_v1.py`）**：当 V1 初步选出的主速 `B` 落在 `130–200 BPM` 且候选池中存在其 `3/4` 倍速伙伴 `B_sub`（`95–150 BPM`）时，利用低频底鼓起音包络比较 1 拍及 1/2/4 拍均值自相关；若 `B_sub` 的底鼓周期显著更强（1 拍 `>= 1.25×` 且 1/2/4 拍均值 `>= 1.15×`），自动回落至真速 `B_sub`（例如将 128 BPM EDM 的 170.67 BPM 附点切分陷阱拉回 128.0 BPM）并在 `v1.notes` 记录说明。
- **放宽双 Drop EDM 滚奏拦截时长上限（`song_analyzer/cli.py`）**：`_is_buildup_snare_roll()` 在 `probe_mid_top_bpm < 700.0` 且 V1 高置信恒速时，支持单段 `<= 8.0s`、累计 `<= 16.0s`（或占全曲 `<= 10.0%`）的双 Drop 整倍滚奏（`×4/×8/×12/×16`）拦截，避免标准双 Drop EDM 误升高速管线。

## [1.4.11] - 2026-12-16

### Fixed
- **修复 `_build_chart_exports()` 二次时间窗过滤误吞边界相位对齐红线（`song_analyzer/rhythm_v4.py`）**：直接 1:1 信任已过滤的 `v2.timing_points`，不再用粗粒度 `[start_sec, end_sec]` 区间做二次剔除，修复《2022》中低置信段（`34.01–39.26s`）上界误吞下一段主副歌相位对齐红线（`39164.9ms @ 2031.25 BPM`）导致 `v4.chart_exports` 少 1 条红线的边界 bug。

## [1.4.10] - 2026-12-16

### Fixed (Windows 11 Smart App Control / WDAC Hotfix)
- **移除 `av` 必选依赖、恢复极简核心环境（`requirements.txt`、`index.js`、`song_analyzer/audio_io.py`）**：
  - 修复 Windows 11 应用程序控制策略（WDAC / Smart App Control）拦截 PyAV 未签名 FFmpeg DLL 导致启动失败与反复重建 venv 的问题；
  - `requirements.txt` 仅保留核心三件套（`numpy`、`scipy`、`miniaudio`），`index.js` 的 `DEPS_CHECK_CODE` 严格只检查 `import numpy, scipy, miniaudio`；
  - `audio_io.py` 对 `av`、`soundfile` 等可选回退解码器全部改为 `try ... except BaseException` 懒加载，失败静默跳过；
  - 修复 `bootstrapPrivateVenv()` 不再因单次依赖导入失败而粗暴删除已有健康 venv。
- **Node.js 层新增纯 WASM OGG 回退解码（`package.json`、`index.js`）**：
  - 新增 `@wasm-audio-decoders/ogg-vorbis`（MIT 协议，纯 WASM、零原生 DLL）作为 `.ogg` / `.oga` 解码失败时的自动回退层：解码为临时 `.wav`（保留原文件名用于报告标题）交给 Python 分析并在 `finally` 中自动清理，免 ffmpeg 解通多流/非标 OGG。
- 完整保留 `v1.4.9` 的 `headline_bpm` 顶层字段及「默认导出红线自动过滤 `low_confidence=True` 段」功能。

## [1.4.9] - 2026-12-16

### Added & Fixed
- **升级 PyAV (`av`) 通用音频回退解码器（`song_analyzer/audio_io.py`、`requirements.txt`、`index.js`）**：
  - 接入延迟导入的 `av`（PyAV）作为 `miniaudio` 之后的强力回退解码与探测引擎（链路：`miniaudio → av (PyAV) → soundfile(可选) → ffmpeg`），免装系统 `ffmpeg` 即可解通非标 `.ogg` / `.opus` / `.m4a` / `.aac`；
  - `requirements.txt` 升级为 `av>=12.0.0`，`index.js` 同步将 `DEPS_CHECK_CODE` 更新为 `import numpy, scipy, miniaudio, av`，老环境升级自动补装 `av`。
- **默认谱面导出自动剔除低置信垃圾红线（`song_analyzer/high_bpm.py`、`rhythm_v4.py`、`report_html.py`）**：
  - `low_confidence=True`（`p85 > 120ms`）的不可靠段继续保留在 `v2.segments` 与 HTML 时间轴作人工复核警示，但默认导出的 `v2.timing_points` 与 `v4.chart_exports` 自动过滤这些段；
  - HTML 核验台新增默认关闭的「包含低置信段」复选框，按需可一键开启导出。
- **顶层 JSON 新增 `headline_bpm` / `headline_source` 及折叠加速段人工核对提示（`song_analyzer/cli.py`、`high_bpm.py`）**：
  - `_build_json_payload()` 顶层输出 `headline_bpm` 与 `headline_source`（恒速取 `v1.recommended_bpm`，高速混合曲取 V2 主线稳态脉冲层 BPM），避免外部调用误取低置信 `v1` 读数；
  - 240 BPM 折叠修正的 `accelerando` 备注明确标注「粗测加速过渡段，具体档位建议人工核对」。

## [1.4.8] - 2026-12-16

### Fixed
- **补齐 `index.js` 的 `soundfile` 自动安装检测**：将 `DEPS_CHECK_CODE` 更新为 `import numpy, scipy, miniaudio, soundfile`，确保老用户在已有私有 venv 上升级插件时自动补装 `soundfile`。
- **扩展 Build-up 滚奏拦截至 `×12 / ×16` 并加强恒速保护（`song_analyzer/cli.py`）**：
  - `_is_buildup_snare_roll()` 滚奏倍频范围扩展至 `(4.0, 8.0, 12.0, 16.0)`（±4% 容差），修复 175 BPM 恒速曲（如 *Until Debut!*）中 2100 BPM（`175 × 12`）短时滚奏误升高速管线的问题；
  - 当融合前基础 `v2` 本身为恒速（`not v2.is_variable`）且 V1 高置信恒速时，短时滚奏拦截阈值放宽至 `< 12.0s` 或占全曲 `< 6%`；《2022》类真高速混合曲仍正常自动升级。

## [1.4.7] - 2026-12-16

### Added & Fixed
- **彻底修好 `.ogg` 解码与 Windows 中文路径探测（`song_analyzer/audio_io.py`、`requirements.txt`）**：
  - 修复 `_probe_with_miniaudio()` 在 Windows 非 ASCII / 中文路径下的兼容问题（失败时自动通过 Python `open(path, "rb")` 读取字节探测）；
  - 新增 `soundfile`（`libsndfile`，原生免 ffmpeg 支持 Vorbis-OGG 与 Opus-in-OGG）作为 `miniaudio` 与 `ffmpeg` 之间的第二级回退解码器，并将 `soundfile>=0.12.1` 加入 `requirements.txt`。
- **高速混合曲默认同脉冲合并主线与头条主读数修正（`song_analyzer/high_bpm.py`、`tempo_v2.py`、`cli.py`、`report_html.py`、`dsh_plugin/tool_wrapper.py`）**：
  - 新增 `merge_same_pulse_segments()`，将相邻同脉冲族（`×2/÷2/×4/÷4/×8/÷8`）分段合并为连续主线稳态段，优先采用段内高频/主导脉冲层作为代表 BPM 并标注等效常规层（如 `2022 BPM (÷8 = 252.8 BPM)`）；
  - 默认摘要、JSON 主线与默认导出红线采用合并主线，原始细分完整保留在 `v2.raw_segments` / `v2.raw_timing_points`（HTML 核验台默认勾选「合并同脉冲拍层」，支持一键取消查看原始细分）；
  - 高速混合曲摘要头条改以 V2 主线稳态脉冲及等效常规层作为主读数，不再将低置信 V1 读数作为主推荐展示。
- **修复高速段前 240 BPM 折叠导致加速误判为减速（`song_analyzer/high_bpm.py`）**：
  - 在 `fuse_high_bpm_into_v2()` 中新增 `_fix_folded_ritardando_before_high_bpm()`，对紧邻 `>= 600 BPM` 高速段（间隔 `<= 2.0s`）且满足半倍频折叠特征或调制包络后半段加速的 `ritardando`，自动修正为 `accelerando` 加速过渡段。

## [1.4.6] - 2026-12-16

### Fixed
- **V2 归并回 V1 时彻底收口红线与诊断文本（`song_analyzer/cli.py`）**：当 V2 触发纯半拍/倍频变体自动归并回 V1 恒速单红线（`v2.is_variable = False`）时，同步将 `v2.segments` 与 `v2.timing_points` 收口为与 V1 一致的单段单条恒速红线、清理 `v2.notes` 中旧的多条红线/低置信尾奏提示，并同步刷新 `v4.chart_exports`，确保 `primary_source == "v1"` 时全文摘要与所有制谱导出仅输出 1 条恒速红线。
- **收紧残差复检曲末 15 秒淡出尾奏过滤（`song_analyzer/high_bpm.py`）**：`_residual_recheck_bad_segment()` 对位于曲末最后 15 秒内（`t_start >= duration - 15.0`）且能量低于 `0.55 * global_rms` 的淡出尾奏直接跳过复检，消除 `--high-bpm` 强制模式在曲末淡出尾奏误救回假高速段；主扫描噪声底与宽带阈值保持不变，确保《2022》类真实高速曲零回归。

## [1.4.5] - 2026-12-16

### Fixed
- **4 分频段噪声底防误杀中高速段（`song_analyzer/high_bpm.py`）**：将 `_estimate_window_bpm()` 各子频段噪声底改为 `min(local_median, global_median)`，避免 `900–1600 BPM` 中高速段因局部中位数偏高导致 SNR 骤降误杀《2022》中的 `1012 / 1024 / 1090 / 1371 BPM` 段；同时将三频段宽带门控默认阈值微调至 `sub_mid_min=0.12, hi_mid_min=0.02`。
- **残差复检补齐宽带打击乐与尾奏淡出门控（`song_analyzer/high_bpm.py`）**：`_residual_recheck_bad_segment()` 接入三频段宽带脉冲校验与窗口能量/曲末淡出尾奏过滤，防止 `--high-bpm` 模式下在曲末淡出尾奏误救回假高速段。
- **纯倍频拍感变体 + 低置信尾奏自动归并回 V1（`song_analyzer/cli.py`）**：当无 `high_bpm` 段且 V1 已高置信锁死恒速（`steady_coverage_pct >= 90%` 且 `alignment_ratio >= 8.0`）时，若 V2 剔除 `low_confidence` 不可靠段后剩余有效段均为 `constant` 且 BPM 均落在 `v1.recommended_bpm` 的 `{0.5, 1.0, 2.0}` 倍频（±3%）内，自动将 `v2.is_variable` 置为 `False`、`primary_source` 归回 `"v1"` 并记录诊断说明。
- **OGG（Opus-in-OGG）解码回退加固（`song_analyzer/audio_io.py`）**：`miniaudio` 解码 `.ogg` 失败时，即使仅有 `ffmpeg` 而缺少 `ffprobe` 也可自动回退解码，并针对 Opus-in-OGG 给出更清晰的报错提示。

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
