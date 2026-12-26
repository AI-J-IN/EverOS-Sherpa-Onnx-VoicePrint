"""Voice activity segmentation (P0-3).

Primary: sherpa-onnx Silero VAD (models/silero_vad.onnx, 643,854 B,
downloaded 2026-12-26 from k2-fsa/sherpa-onnx GitHub release asr-models,
sha256 9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6).
Fallback: energy VAD when the model file is missing. Silero is preferred
because energy VAD false-triggers on noise and misses quiet speech tails;
the fallback keeps the package usable offline without the model.

Segments are padded, merged, and long segments are chunked so the
orchestrator never isolates a whole long recording in one pass (whole-segment
isolation pulls other speakers into the target's silent spans).
"""
import numpy as np

from .audio_utils import SR
from .config import Config
from .quality import frame_db


def _silero_segments(samples, sr, cfg):
    import sherpa_onnx

    vc = sherpa_onnx.VadModelConfig()
    vc.silero_vad.model = str(cfg.silero_vad_model)
    vc.silero_vad.threshold = cfg.vad_threshold
    vc.silero_vad.min_silence_duration = cfg.vad_min_silence_s
    vc.silero_vad.min_speech_duration = cfg.vad_min_speech_s
    vc.silero_vad.window_size = 512
    vc.sample_rate = sr
    vad = sherpa_onnx.VoiceActivityDetector(
        vc, buffer_size_in_seconds=max(60.0, len(samples) / sr + 5))
    segs = []
    x = np.asarray(samples, dtype=np.float32)
    for i in range(0, len(x), 512):
        vad.accept_waveform(x[i:i + 512])
        while not vad.empty():
            seg = vad.front
            segs.append((seg.start / sr, (seg.start + len(seg.samples)) / sr))
            vad.pop()
    vad.flush()
    while not vad.empty():
        seg = vad.front
        segs.append((seg.start / sr, (seg.start + len(seg.samples)) / sr))
        vad.pop()
    return segs


def _energy_segments(samples, sr, cfg):
    db = frame_db(samples, sr)
    frame_s = 0.02
    noise = np.percentile(db, 10)
    active = db > max(noise + 10, -50)
    segs, start = [], None
    min_sil_frames = int(cfg.vad_min_silence_s / frame_s)
    sil_run = 0
    for i, a in enumerate(active):
        if a:
            if start is None:
                start = i
            sil_run = 0
        elif start is not None:
            sil_run += 1
            if sil_run >= min_sil_frames:
                segs.append((start * frame_s, (i - sil_run + 1) * frame_s))
                start, sil_run = None, 0
    if start is not None:
        segs.append((start * frame_s, len(db) * frame_s))
    return [(s, e) for s, e in segs if e - s >= cfg.vad_min_speech_s]


def segment_audio(samples, sr=SR, cfg=None):
    """Return [{start_s, end_s, samples}] speech segments, padded+merged+chunked."""
    cfg = cfg or Config()
    duration = len(samples) / sr
    if cfg.silero_vad_model.exists():
        raw, backend = _silero_segments(samples, sr, cfg), "silero"
    else:
        raw, backend = _energy_segments(samples, sr, cfg), "energy"
    if not raw:
        raw = [(0.0, duration)]

    padded = sorted((max(0.0, s - cfg.segment_pad_s),
                     min(duration, e + cfg.segment_pad_s)) for s, e in raw)
    merged = []
    for s, e in padded:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    chunks = []
    for s, e in merged:
        t = s
        while e - t > cfg.max_chunk_s:
            chunks.append((t, t + cfg.max_chunk_s))
            t += cfg.max_chunk_s
        if e - t >= cfg.min_chunk_s or not chunks:
            chunks.append((t, e))
        elif chunks:  # tiny tail: extend previous chunk instead of dropping
            chunks[-1] = (chunks[-1][0], e)

    return {
        "backend": backend,
        "segments": [
            {"start_s": round(s, 3), "end_s": round(e, 3),
             "samples": np.asarray(samples[int(s * sr):int(e * sr)], dtype=np.float32)}
            for s, e in chunks
        ],
    }
