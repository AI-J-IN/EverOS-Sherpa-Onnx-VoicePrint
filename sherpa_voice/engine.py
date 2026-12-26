"""Model engine: CAM++ embedding + SenseVoice ASR + VoxLock isolation,
all via sherpa-onnx / ONNX Runtime. Denoisers are LRU-cached per speaker
(creation ~0.56s with v2; uncapped caching blew RSS to ~1.4GB in tests).

Thread safety (P1, verified empirically 2026-12-26, see PERF.md):
shared extractor / recognizer / denoiser instances called concurrently
from multiple threads (separate stream per call) produce bit-identical
output vs serial, including the same denoiser run concurrently. So one
Engine is shared across the orchestrator's worker pool; only the denoiser
LRU cache needs a lock. Evicting a denoiser that another thread is using
is safe: the caller's local reference keeps the object alive.
"""
import gc
import threading
import time
from collections import OrderedDict

import numpy as np
import sherpa_onnx

from .audio_utils import SR, dedupe_asr_text, pcm16_roundtrip
from .config import Config


class Engine:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.load_times = {}
        t = time.perf_counter()
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.cfg.campplus_model),
            num_threads=self.cfg.campplus_threads or self.cfg.num_threads,
            debug=False, provider="cpu")
        assert config.validate(), config
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.load_times["campplus_s"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(self.cfg.sensevoice_dir / "model.int8.onnx"),
            tokens=str(self.cfg.sensevoice_dir / "tokens.txt"),
            num_threads=self.cfg.asr_threads or self.cfg.num_threads,
            language="zh", use_itn=True,
            debug=False, provider="cpu")
        self.load_times["sensevoice_s"] = round(time.perf_counter() - t, 3)
        self._local = threading.local()  # per-thread ASR dedupe record
        self._denoisers = OrderedDict()  # (speaker, ref_path) -> denoiser (LRU)
        self._cache_lock = threading.Lock()
        self._create_lock = threading.Lock()

    def embedding(self, samples, sr=SR):
        t = time.perf_counter()
        stream = self.extractor.create_stream()
        stream.accept_waveform(sample_rate=sr, waveform=np.asarray(samples, dtype=np.float32))
        stream.input_finished()
        emb = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        return emb, round(time.perf_counter() - t, 3)

    def asr(self, samples, sr=SR):
        t = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sr, np.asarray(samples, dtype=np.float32))
        self.recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        self._local.dedupe = None
        if getattr(self.cfg, "asr_dedupe", True):
            clean, removed = dedupe_asr_text(text)
            if removed:
                self._local.dedupe = {"text_raw": text,
                                      "deduped_segments": removed}
                text = clean
        return text, round(time.perf_counter() - t, 3)

    def last_asr_dedupe(self):
        """Dedupe record of this thread's most recent asr() call, or
        None. Thread-local so parallel tracks don't cross records."""
        return getattr(self._local, "dedupe", None)

    def _denoiser(self, speaker, reference_path):
        key = (speaker, str(reference_path))
        with self._cache_lock:
            if key in self._denoisers:
                self._denoisers.move_to_end(key)
                return self._denoisers[key], 0.0
        # Creation is CPU-bound (~0.56s); serialize it so two threads racing
        # on the same new speaker don't both pay. Cache hits never wait here.
        with self._create_lock:
            with self._cache_lock:
                if key in self._denoisers:
                    self._denoisers.move_to_end(key)
                    return self._denoisers[key], 0.0
            t = time.perf_counter()
            config = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
                        enroll_model=str(self.cfg.voxlock_dir / "voxlock_enroll.onnx"),
                        chunk_model=str(self.cfg.voxlock_dir / "voxlock_chunk_int8.onnx"),
                        voice_sample=str(reference_path)),
                    num_threads=self.cfg.voxlock_threads or self.cfg.num_threads,
                    debug=False, provider="cpu"))
            assert config.validate(), config
            denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)
            create_s = round(time.perf_counter() - t, 3)
            with self._cache_lock:
                self._denoisers[key] = denoiser
                while len(self._denoisers) > self.cfg.denoiser_cache_size:
                    _, evicted = self._denoisers.popitem(last=False)
                    del evicted  # in-use objects survive via caller reference
                    gc.collect()
            return denoiser, create_s

    def evict_denoiser(self, speaker):
        """Drop cached denoiser (speaker deleted / re-registered with a new
        reference). In-flight calls keep their local reference alive."""
        with self._cache_lock:
            keys = [k for k in self._denoisers if k[0] == speaker]
            evicted = [self._denoisers.pop(k) for k in keys]
        if evicted:
            del evicted
            gc.collect()
        return bool(keys)

    def isolate(self, speaker, reference_path, samples, sr=SR):
        """Return (pcm16-roundtripped isolated samples, timing dict)."""
        denoiser, create_s = self._denoiser(speaker, reference_path)
        t = time.perf_counter()
        out = denoiser.run(np.asarray(samples, dtype=np.float32), sr)
        run_s = round(time.perf_counter() - t, 3)
        return pcm16_roundtrip(out.samples), {
            "denoiser_create_s": create_s, "isolation_s": run_s}
