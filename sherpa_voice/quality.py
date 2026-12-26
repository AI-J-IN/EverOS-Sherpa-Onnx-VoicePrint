"""Registration quality gate (P0-2).

A noisy enrollment is a permanent, silent failure: VoxLock locks onto the
wrong speaker (factor_tests #8, SNR10 enrollment -> CER 54%). The gate checks
duration / effective speech / estimated SNR / clipping / loudness / silence
and returns explicit reject reasons with re-record advice.
"""
import numpy as np

from .audio_utils import SR, load_audio
from .config import QualityGateConfig


def frame_db(samples, sr=SR, frame_s=0.02):
    x = np.asarray(samples, dtype=np.float64)
    frame = int(frame_s * sr)
    n = len(x) // frame
    if n == 0:
        return np.array([-120.0])
    fr = x[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9)


def quality_metrics(samples, sr=SR):
    x = np.asarray(samples, dtype=np.float64)
    db = frame_db(x, sr)
    noise_db = float(np.percentile(db, 10))
    speech_db = float(np.percentile(db, 90))
    duration = len(x) / sr
    effective = float(np.mean((db > noise_db + 10) & (db > -50))) * duration
    return {
        "duration_s": round(duration, 3),
        "effective_speech_s": round(effective, 3),
        "snr_est_db": round(speech_db - noise_db, 2),
        "noise_floor_db": round(noise_db, 2),
        "speech_level_db": round(speech_db, 2),
        "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)), 2),
        "peak": round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
        "clip_frac": round(float(np.mean(np.abs(x) >= 0.999)) if len(x) else 0.0, 6),
        "silence_frac": round(float(np.mean(db < -50)), 4),
    }


def check_enrollment(samples, sr=SR, cfg=None):
    """Return {passed, metrics, rejects:[{code,message,advice}], warnings:[...]}."""
    cfg = cfg or QualityGateConfig()
    m = quality_metrics(samples, sr)
    rejects, warnings = [], []

    def reject(code, message, advice):
        rejects.append({"code": code, "message": message, "advice": advice})

    def warn(code, message, advice):
        warnings.append({"code": code, "message": message, "advice": advice})

    if m["duration_s"] < cfg.min_duration_s:
        reject("too_short",
               f"录音时长 {m['duration_s']}s < {cfg.min_duration_s}s",
               "请连续说满至少 5 秒再注册")
    elif m["duration_s"] < cfg.recommend_duration_s:
        warn("short",
             f"录音时长 {m['duration_s']}s，建议 ≥{cfg.recommend_duration_s}s",
             "时长越足，隔离模型挑最响 3 秒的余地越大")
    if m["effective_speech_s"] < cfg.min_effective_speech_s:
        reject("little_speech",
               f"有效语音 {m['effective_speech_s']}s < {cfg.min_effective_speech_s}s",
               "停顿太多或声音太小，请靠近麦克风连续说话重录")
    if m["snr_est_db"] < cfg.snr_reject_db:
        reject("noisy",
               f"估计信噪比 {m['snr_est_db']}dB < {cfg.snr_reject_db}dB，环境噪声过大",
               "带噪注册会让隔离模型锁错人。请到安静环境、靠近麦克风重录")
    elif m["snr_est_db"] < cfg.snr_warn_db:
        warn("somewhat_noisy",
             f"估计信噪比 {m['snr_est_db']}dB 偏低",
             "建议在更安静的环境重录以提高隔离质量")
    if m["clip_frac"] > cfg.clip_reject_frac:
        reject("clipping",
               f"削波样本比例 {m['clip_frac']:.2%} > {cfg.clip_reject_frac:.2%}",
               "声音过大导致失真，请离麦克风远一点或降低录音音量重录")
    elif m["clip_frac"] > cfg.clip_warn_frac:
        warn("near_clipping", f"存在少量削波（{m['clip_frac']:.3%}）",
             "建议略微降低录音音量")
    if m["rms_dbfs"] < cfg.rms_reject_dbfs:
        reject("too_quiet",
               f"整体音量 {m['rms_dbfs']}dBFS 过低",
               "请靠近麦克风或提高录音音量重录")
    elif m["rms_dbfs"] < cfg.rms_warn_dbfs:
        warn("quiet", f"整体音量 {m['rms_dbfs']}dBFS 偏低",
             "音量本身影响不大，但建议靠近麦克风")
    if m["silence_frac"] > cfg.silence_reject_frac:
        reject("mostly_silence",
               f"静音比例 {m['silence_frac']:.0%} 过高",
               "大部分时间没有说话，请连续说话重录")
    elif m["silence_frac"] > cfg.silence_warn_frac:
        warn("much_silence", f"静音比例 {m['silence_frac']:.0%} 偏高",
             "建议减少停顿")

    return {"passed": not rejects, "metrics": m,
            "rejects": rejects, "warnings": warnings}


def check_enrollment_file(path, cfg=None):
    samples, sr = load_audio(path)
    return check_enrollment(samples, sr, cfg)
