"""Speaker diarization (who speaks when) for long audio.

Model: pyannote segmentation-3.0 converted to ONNX by k2-fsa
(sherpa-onnx release ``speaker-segmentation-models``, MIT license,
model.onnx 5.8MB) + the existing CAM++ speaker embedding model +
sherpa-onnx FastClustering. No PyTorch, no Hugging Face token: the
ONNX conversion is a plain GitHub release download.

Measured 2026-12-27 (results/diarization/): AliMeeting far-field 60s,
4 speakers, heavy overlap -- clustering threshold 0.5 recovers 4
clusters, DER 29.0% (21.9% with 0.25s collar), 7.8s compute on the
1.5-CPU VM (RTF ~0.13). The eres2net embedding sherpa-onnx docs
recommend was 2x slower with no DER gain, so CAM++ is reused.
Turn-taking 4 speakers concatenated with no gap: 4 clusters, a
returning speaker merges back into the same cluster. A 6.5s clip of
two unregistered speakers overlapping still yields 1 cluster --
diarization labels segments, it does not separate overlapped voices;
that stays VoxLock target extraction's job (registered speakers only).

Diarization only decides segment boundaries + cluster ids. Identity
still comes from the orchestrator's voiceprint matching per segment;
unmatched clusters become 访客N labels in process_long.
"""
import time

import numpy as np

from .audio_utils import SR
from .config import Config


class Diarizer:
    """Lazy-loaded OfflineSpeakerDiarization; safe to construct always."""

    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self._sd = None
        self._failed = False

    def available(self):
        return (self.cfg.diarization_enabled
                and self.cfg.diarization_model.exists()
                and self.cfg.campplus_model.exists()
                and not self._failed)

    def _load(self):
        if self._sd is not None:
            return self._sd
        import sherpa_onnx

        cfg = self.cfg
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx
                .OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(cfg.diarization_model)),
                num_threads=cfg.num_threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(cfg.campplus_model),
                num_threads=cfg.campplus_threads or cfg.num_threads),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=-1,
                threshold=cfg.diarization_clustering_threshold),
            min_duration_on=cfg.diarization_min_duration_on_s,
            min_duration_off=cfg.diarization_min_duration_off_s)
        if not config.validate():
            raise ValueError("invalid diarization config")
        self._sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        return self._sd

    def process(self, samples, sr=SR):
        """-> {segments: [{start_s, end_s, cluster}], clusters, elapsed_s}
        or None when unavailable/failed (caller falls back to VAD)."""
        if not self.available() or sr != SR:
            return None
        t0 = time.perf_counter()
        try:
            sd = self._load()
            result = sd.process(
                np.asarray(samples, dtype=np.float32)).sort_by_start_time()
        except Exception:
            self._failed = True
            return None
        segments = [{"start_s": round(float(s.start), 3),
                     "end_s": round(float(s.end), 3),
                     "cluster": int(s.speaker)} for s in result
                    if s.end - s.start >= 0.2]
        if not segments:
            return None
        return {
            "segments": segments,
            "clusters": len({s["cluster"] for s in segments}),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
