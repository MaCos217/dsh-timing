"""Lightweight Audio Quality & Mastering Diagnostics:
  - Spectral Cutoff & Fake-Lossless Transcode Detection (Welch/STFT high-frequency rolloff)
  - Integrated Loudness (approx. ITU-R BS.1770 K-weighted LUFS), True/Sample Peak dBFS & Clipping Ratio
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from scipy.signal import sosfilt

from .audio_io import AudioInfo


@dataclass
class AudioQualityResult:
    cutoff_khz: float
    lossless_verdict: str         # "真无损", "疑似有损转制（假无损）", "有损格式（高码率）", etc.
    lufs_approx: float
    sample_peak_dbfs: float
    crest_factor_db: float
    clipping_pct: float
    clipped_samples: int
    mastering_label: str
    notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _k_weight_sos(sr: float) -> np.ndarray:
    """Return 2-stage ITU-R BS.1770-4 K-weighting SOS filter (exact at 48k, bilinear-matched for 44.1k)."""
    # Stage 1: High-shelf (+4 dB above ~1.68 kHz)
    # Stage 2: High-pass (~38 Hz)
    # Using standard pre-computed 44.1kHz / 48kHz BS.1770 coefficients
    if abs(sr - 48000.0) < 500.0:
        sos1 = [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585]
        sos2 = [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]
    else:
        # 44.1 kHz matched BS.1770 K-weighting
        sos1 = [1.5308412300498355, -2.6509799951536985, 1.1690790799210682, 1.0, -1.6636551132560204, 0.7125954280732254]
        sos2 = [1.0, -2.0, 1.0, 1.0, -1.9891696736297957, 0.9891990357870394]
    return np.array([sos1, sos2], dtype=np.float64)


def _estimate_spectral_cutoff_khz(audio: np.ndarray, sr: int) -> float:
    """Estimate upper spectral cutoff / rolloff knee (kHz) over active musical frames."""
    nyquist_khz = sr / 2000.0
    if nyquist_khz < 16.0 or len(audio) < sr * 2:
        return round(nyquist_khz, 1)

    nfft = 4096
    hop = 2048
    win = np.hanning(nfft)
    # Sample up to 60 evenly spaced frames across the track (fast & representative)
    max_frames = max(1, (len(audio) - nfft) // hop)
    step_f = max(1, max_frames // 60)

    specs = []
    for f_idx in range(0, max_frames, step_f):
        s0 = f_idx * hop
        seg = audio[s0 : s0 + nfft].astype(np.float64)
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.02:
            continue
        mag = np.abs(np.fft.rfft(seg * win))
        specs.append(mag ** 2)

    if not specs:
        return round(nyquist_khz, 1)

    mean_psd = np.mean(specs, axis=0)
    psd_db = 10.0 * np.log10(mean_psd + 1e-18)
    freqs_khz = np.fft.rfftfreq(nfft, d=1.0 / sr) / 1000.0

    # Reference mid-high band (6–12 kHz) vs high-frequency shelf steps
    ref_mask = (freqs_khz >= 6.0) & (freqs_khz <= 12.0)
    ref_db = float(np.median(psd_db[ref_mask])) if np.any(ref_mask) else -60.0

    # Scan from 21.5 kHz down to 11.0 kHz in 0.25 kHz bins to find where energy rises above -42 dB relative to ref
    # (or -35 dB relative to ref for bright electronic tracks)
    thresh_db = ref_db - 36.0
    cutoff = 11.0
    f_probe = np.arange(min(nyquist_khz - 0.2, 21.8), 11.0, -0.25)
    for fk in f_probe:
        band = (freqs_khz >= fk - 0.2) & (freqs_khz <= fk + 0.2)
        if np.any(band) and float(np.percentile(psd_db[band], 75)) >= thresh_db:
            cutoff = float(fk)
            break

    return round(min(nyquist_khz, cutoff), 1)


def analyze_audio_quality(audio: np.ndarray, sr: int, info: AudioInfo) -> AudioQualityResult:
    """Run lightweight loudness, clipping, and spectral-cutoff (fake-lossless) check."""
    x = audio.astype(np.float64)
    if x.size == 0:
        return AudioQualityResult(
            cutoff_khz=0.0,
            lossless_verdict="未知",
            lufs_approx=-70.0,
            sample_peak_dbfs=-90.0,
            crest_factor_db=0.0,
            clipping_pct=0.0,
            clipped_samples=0,
            mastering_label="未知",
            notes=[],
        )

    peak_abs = float(np.max(np.abs(x)))
    sample_peak_dbfs = round(20.0 * np.log10(max(peak_abs, 1e-9)), 2)

    rms_all = float(np.sqrt(np.mean(x ** 2)))
    rms_dbfs = 20.0 * np.log10(max(rms_all, 1e-9))
    crest_db = round(max(0.0, sample_peak_dbfs - rms_dbfs), 1)

    # Clipping: samples hitting >= 0.998 (digital full-scale ceiling)
    clipped_mask = np.abs(x) >= 0.998
    clipped_samples = int(np.sum(clipped_mask))
    clipping_pct = round(100.0 * clipped_samples / float(x.size), 3)

    # Approx Integrated LUFS (K-weighted + BS.1770 400ms gated block mean)
    kw = sosfilt(_k_weight_sos(float(sr)), x)
    blk = max(1, int(round(0.4 * sr)))
    n_blk = len(kw) // blk
    if n_blk >= 1:
        blk_pow = np.mean(kw[: n_blk * blk].reshape(n_blk, blk) ** 2, axis=1)
        blk_lufs = -0.691 + 10.0 * np.log10(blk_pow + 1e-12)
        abs_gated = blk_pow[blk_lufs > -70.0]
        if abs_gated.size > 0:
            rel_thresh = -0.691 + 10.0 * np.log10(float(np.mean(abs_gated)) + 1e-12) - 10.0
            rel_gated = abs_gated[(-0.691 + 10.0 * np.log10(abs_gated + 1e-12)) > rel_thresh]
            mean_p = float(np.mean(rel_gated)) if rel_gated.size > 0 else float(np.mean(abs_gated))
            lufs_approx = round(-0.691 + 10.0 * np.log10(mean_p + 1e-12), 1)
        else:
            lufs_approx = -70.0
    else:
        lufs_approx = round(-0.691 + 10.0 * np.log10(float(np.mean(kw ** 2)) + 1e-12), 1)

    cutoff_khz = _estimate_spectral_cutoff_khz(audio, sr)
    codec = info.codec.lower()
    is_lossless_container = not info.is_lossy

    if is_lossless_container:
        if cutoff_khz < 17.5:
            lossless_verdict = f"疑似假无损（高频截断于 ~{cutoff_khz:.1f} kHz，疑为低码率有损转制）"
        elif cutoff_khz < 19.6:
            lossless_verdict = f"高频略滚降（~{cutoff_khz:.1f} kHz，可能为 320k MP3 转制或老式母带）"
        else:
            lossless_verdict = f"真无损（全频段保留至 {cutoff_khz:.1f} kHz）"
    else:
        if cutoff_khz >= 19.5:
            tier = "高码率级（~320k / Vorbis 高品）"
        elif cutoff_khz >= 17.5:
            tier = "中高码率级（~192–256k）"
        else:
            tier = "低码率截断（~128k 级）"
        lossless_verdict = f"有损格式 ({codec.upper()}) · {tier}，高频保留至 {cutoff_khz:.1f} kHz"

    if lufs_approx >= -7.5 or clipping_pct >= 0.15:
        mastering_label = "极高响度强压限（音游/电音满血母带）"
    elif lufs_approx >= -11.5:
        mastering_label = "现代高响度母带（主流流媒体/ACG 水准）"
    else:
        mastering_label = "动态余量充足（-12 LUFS 以下，原声/轻压限）"

    notes = [
        f"音质与频谱体检：{lossless_verdict}。",
        f"响度与削波：集成响度约 **{lufs_approx:.1f} LUFS**，峰值 **{sample_peak_dbfs:.2f} dBFS**，峰值因数 `{crest_db:.1f} dB`，数字削波率 `{clipping_pct:.3f}%`（{mastering_label}）。",
    ]

    return AudioQualityResult(
        cutoff_khz=cutoff_khz,
        lossless_verdict=lossless_verdict,
        lufs_approx=lufs_approx,
        sample_peak_dbfs=sample_peak_dbfs,
        crest_factor_db=crest_db,
        clipping_pct=clipping_pct,
        clipped_samples=clipped_samples,
        mastering_label=mastering_label,
        notes=notes,
    )
