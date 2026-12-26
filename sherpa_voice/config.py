"""Central configuration. Thresholds are config, not constants buried in code,
so calibration results can be applied without editing logic."""
from dataclasses import dataclass, field
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent  # ./
MODELS = BASE / "models"


@dataclass
class Config:
    # model paths (defaults per DEFAULTS.md: VoxLock v2 sherpa export)
    campplus_model: Path = MODELS / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    sensevoice_dir: Path = MODELS / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
    voxlock_dir: Path = MODELS / "voxlock-v2-sherpa"
    silero_vad_model: Path = MODELS / "silero_vad.onnx"
    num_threads: int = 1
    # per-model ONNX intra-op threads; None -> num_threads. On the 1.5-CPU
    # VM, parallel tracks (below) already use the quota, so 1/model wins;
    # see PERF.md for the 1-vs-2 measurements.
    campplus_threads: int = None
    asr_threads: int = None
    voxlock_threads: int = None

    # P1 parallelism: track-level worker pool (probe speculative + multi
    # candidates). 1 = fully serial (P0 behaviour). Default 2 matches the
    # 1.5-CPU quota; raise on bigger machines (see PERF.md).
    parallel_workers: int = 2
    # probe path: isolate the dominant speaker concurrently with the probe
    # instead of waiting for probe verification. Result semantics unchanged;
    # if the probe is rejected the speculative isolation is discarded
    # (wasted CPU, logged as timings.speculative_wasted_s).
    speculative_probe: bool = True

    # voiceprint decision thresholds (calibration: see CALIBRATION.md)
    # Isolation-track verification line (probe/multi tracks): unchanged.
    voiceprint_threshold: float = 0.45   # isolated track self score must reach this
    margin_threshold: float = 0.08       # isolated track must beat others by this
    # Raw fast-judge single-accept line, split from the isolation line after
    # audio_v2 (2026-12-26): 2/4 true strangers scored raw top 0.471/0.498
    # with margin 0.117/0.133 (would false-accept at 0.45/0.08), while true
    # singles scored >=0.785 with margin >=0.35 (new 3) and historical
    # calibration variants min 0.653. 0.55/0.20 sits between; sample is
    # small (4 female strangers, same corpus) -- config, revisit on扩样.
    single_threshold: float = 0.55       # raw top score for single accept
    single_margin: float = 0.20          # raw margin for single accept
    # Probe trigger gate, lowered 0.29 -> 0.20 after audio_v2: a true second
    # speaker's raw score can be 0.2025 (hetero_new, silently missed at
    # 0.29 with eligible=true). False triggers only cost extra probe
    # isolations (probe verification decides), never false accepts.
    # Measured cost: clean singles in a 7-person registry probe 0-4
    # candidates at 0.20 vs 0-2 at 0.29 (probe_explore.json).
    second_gate: float = 0.20            # multi-candidate probe trigger
    max_probe_candidates: int = 4        # cap; unprobed remainder => degraded
    # Fast single check (P0 latency, 2026-12-26): when the raw single-
    # accept line is met and >=2 probe candidates would be isolated,
    # isolate the dominant speaker on the loudest 3s window first
    # (parallel with the first probe). If that track explains the window
    # (residual energy ratio <= 0.08) there is no second speaker worth
    # probing. Measured: clean singles residual 0.0003-0.063, mixes
    # >=0.09 (-9dB weak second 0.090/0.112, equal mixes >=0.16);
    # a -12dB weak second (0.044/0.068) slips through -- documented
    # boundary. Noisy singles (MUSAN SNR10, 0.13) fail the check and
    # fall back to full probing, so failure only costs time.
    fast_single_window_s: float = 3.0
    fast_single_residual_max: float = 0.08
    probe_min_asr_chars: int = 4         # content evidence for isolated track
    text_similarity_max: float = 0.70    # two tracks more similar => fake/crosstalk
    residual_ratio_max: float = 0.20     # mix energy unexplained by tracks

    # ASR post-processing: remove adjacent repeated CJK segments
    # (isolated-track stutter: 驾驶设置设置/高速高速). Conservative
    # rules + whitelist in audio_utils.dedupe_asr_text; removals are
    # logged per track (text_raw/deduped_segments). Default on.
    asr_dedupe: bool = True

    # policy
    short_utterance_s: float = 3.0       # below this: no long-term memory write
    max_candidates: int = 4              # cap on per-speaker isolation attempts
    denoiser_cache_size: int = 4         # LRU cap (memory guard)

    # VAD / long-audio segmentation
    vad_threshold: float = 0.5
    vad_min_silence_s: float = 0.5
    vad_min_speech_s: float = 0.25
    segment_pad_s: float = 0.30          # expand VAD segments both sides
    max_chunk_s: float = 6.0             # split longer VAD segments into chunks
    min_chunk_s: float = 1.0             # merge/drop chunks shorter than this


@dataclass
class QualityGateConfig:
    """Registration quality gate thresholds.

    Evidence (factor_tests #8): enrollment with white noise SNR=10dB makes
    VoxLock lock onto the wrong speaker (CER 2.7% -> 54%). Our frame-energy
    SNR estimator reads ~4.5dB above true SNR on synthetic mixes
    (true 10 -> est 14.5, true 15 -> 19.3, true 20 -> 24.0), while clean
    enrollments read 31-43dB. Reject below est 18dB (~true 13.5dB) keeps a
    safety margin above the collapse point without rejecting clean audio.
    Volume itself is not a failure mode (-12dB variant was fine), so the
    loudness floor is deliberately very low.
    """
    min_duration_s: float = 3.0
    recommend_duration_s: float = 5.0    # warn below this (VoxLock picks loudest 3s)
    min_effective_speech_s: float = 1.5
    snr_reject_db: float = 18.0          # estimated SNR
    snr_warn_db: float = 22.0
    clip_reject_frac: float = 0.001      # >0.1% samples at full scale
    clip_warn_frac: float = 0.0001
    rms_reject_dbfs: float = -45.0
    rms_warn_dbfs: float = -35.0
    silence_reject_frac: float = 0.70
    silence_warn_frac: float = 0.40
