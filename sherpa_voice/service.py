#!/usr/bin/env python3
"""HTTP service layer for sherpa_voice (stdlib only, no new dependencies).

Why http.server instead of FastAPI: FastAPI/uvicorn are not installed in
the project venv, and this is a single-maintainer local service whose
bottleneck is CPU inference (1.5 shared cores), not HTTP throughput.
Stdlib ThreadingHTTPServer + a bounded inference gate is enough, keeps
the dependency surface at sherpa-onnx/numpy/soundfile, and runs anywhere
the package runs. Trade-off: multipart parsing and routing are hand-rolled
here (small, tested by tests/api_smoke.py); if this ever needs OpenAPI
docs, streaming, or many concurrent clients, revisit FastAPI then.

Security posture: binds 127.0.0.1 by default. Voiceprints are biometric
data and scores are memory routing, NOT identity authentication. If
SHERPA_VOICE_TOKEN is unset there is no auth -- local use only, never
expose to a public network. With a token set, every /api/* route needs
`Authorization: Bearer <token>` (constant-time compare); /health stays
public and returns no speaker details.

Concurrency: inference is gated by a bounded queue (default 1 running +
4 waiting on the 1.5-CPU VM; the orchestrator already parallelizes
tracks internally). Queue full -> 429. A request that waits/runs longer
than the timeout -> 504; the job itself cannot be killed safely, so it
finishes in the background still holding its slot (documented, logged).
Registry mutations and inference are serialized by one state lock so a
register/delete can never mutate the speaker table mid-orchestration;
 /health reads cached counters and never blocks on it.

Audio input: multipart/form-data file field `audio` (primary) or JSON
{"audio_base64": "..."} (secondary). WAV/FLAC/OGG/MP3 via libsndfile,
downmixed to mono, resampled to 16kHz (windowed-sinc lowpass + linear
interp; 16kHz WAV remains the recommended input). Size and duration are
capped per endpoint.
"""
import argparse
import base64
import binascii
import hmac
import io
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import soundfile as sf

from . import __version__
from .audio_utils import SR, write_audio
from .config import Config
from .engine import Engine
from .orchestrator import Orchestrator
from .quality import check_enrollment
from .registry import Registry
from .everos_adapter import EverOSAdapter, EverOSError

PKG_DIR = Path(__file__).resolve().parent
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
ALLOWED_SEX = {None, "", "male", "female", "other", "unknown"}


class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.details = details


@dataclass
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8766
    token: str = None                 # None = no auth (local only!)
    registry_path: Path = PKG_DIR / "registry.json"
    data_dir: Path = PKG_DIR / "data"  # uploaded reference audio lives here
    log_path: Path = PKG_DIR / "orchestration_log.jsonl"
    max_concurrent: int = 1           # inference jobs running at once
    max_queue: int = 4                # extra requests allowed to wait
    request_timeout_s: float = 120.0  # queue+run budget before 504
    max_upload_mb: float = 10.0       # register/quality/utterance
    max_long_upload_mb: float = 50.0  # process_long
    max_register_s: float = 60.0
    max_utterance_s: float = 30.0
    max_long_s: float = 600.0
    everos_api_key: str = None        # EVEROS_API_KEY; None = writes off
    everos_base_url: str = None       # EVEROS_BASE_URL override (self-host)
    everos_mock: bool = False         # test only: mock transport, no HTTP
    web_dir: Path = None              # demo page dir; None = auto-detect

    @classmethod
    def from_env(cls):
        env = os.environ
        cfg = cls()
        cfg.host = env.get("SHERPA_VOICE_HOST", cfg.host)
        cfg.port = int(env.get("SHERPA_VOICE_PORT", cfg.port))
        cfg.token = env.get("SHERPA_VOICE_TOKEN") or None
        if env.get("SHERPA_VOICE_REGISTRY"):
            cfg.registry_path = Path(env["SHERPA_VOICE_REGISTRY"])
        if env.get("SHERPA_VOICE_DATA_DIR"):
            cfg.data_dir = Path(env["SHERPA_VOICE_DATA_DIR"])
        if env.get("SHERPA_VOICE_LOG"):
            cfg.log_path = (None if env["SHERPA_VOICE_LOG"].lower() == "off"
                            else Path(env["SHERPA_VOICE_LOG"]))
        cfg.max_concurrent = int(env.get("SHERPA_VOICE_MAX_CONCURRENT",
                                         cfg.max_concurrent))
        cfg.max_queue = int(env.get("SHERPA_VOICE_MAX_QUEUE", cfg.max_queue))
        cfg.request_timeout_s = float(env.get("SHERPA_VOICE_TIMEOUT_S",
                                              cfg.request_timeout_s))
        cfg.everos_api_key = env.get("EVEROS_API_KEY") or None
        cfg.everos_base_url = env.get("EVEROS_BASE_URL") or None
        cfg.everos_mock = truthy(env.get("SHERPA_VOICE_EVEROS_MOCK", ""))
        if env.get("SHERPA_VOICE_WEB_DIR"):
            cfg.web_dir = Path(env["SHERPA_VOICE_WEB_DIR"])
        return cfg


# --------------------------------------------------------------------------
# audio decoding / resampling
# --------------------------------------------------------------------------

def resample_to_16k(samples, sr):
    """Mono float32 -> 16kHz. Downsampling gets a windowed-sinc lowpass
    (FFT convolution) before linear interpolation; upsampling is plain
    linear interpolation. Good enough for ASR/voiceprint; native 16kHz
    WAV is still the recommended input."""
    x = np.asarray(samples, dtype=np.float64)
    if sr == SR or len(x) == 0:
        return x.astype(np.float32)
    if sr > SR:
        # lowpass at 0.92 * output Nyquist, ~129-tap Hamming sinc
        cutoff = 0.92 * (SR / 2) / sr  # cycles/sample
        taps = 129
        n = np.arange(taps) - (taps - 1) / 2
        kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        kernel /= kernel.sum()
        size = 1 << int(np.ceil(np.log2(len(x) + taps)))
        x = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(kernel, size),
                         size)[(taps - 1) // 2:(taps - 1) // 2 + len(x)]
    out_len = int(round(len(x) * SR / sr))
    idx = np.linspace(0, len(x) - 1, out_len)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def decode_audio(data, max_duration_s, what="audio"):
    """Bytes -> (mono 16kHz float32 samples, meta dict). Raises ApiError."""
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        raise ApiError(415, "unsupported_audio",
                       "无法解析音频文件，请上传 WAV/FLAC/OGG/MP3（推荐 16kHz WAV）")
    if info.samplerate < 8000 or info.samplerate > 48000:
        raise ApiError(415, "unsupported_sample_rate",
                       f"采样率 {info.samplerate}Hz 不支持（接受 8000–48000）")
    duration = info.frames / info.samplerate if info.samplerate else 0
    if duration > max_duration_s:
        raise ApiError(413, "audio_too_long",
                       f"{what} 时长 {duration:.1f}s 超过上限 {max_duration_s}s")
    try:
        samples, sr = sf.read(io.BytesIO(data), always_2d=True, dtype="float32")
    except Exception:
        raise ApiError(415, "unsupported_audio", "音频解码失败，文件可能损坏")
    if len(samples) == 0:
        raise ApiError(422, "empty_audio", "音频为空")
    mono = samples.mean(axis=1).astype(np.float32)  # downmix
    if not np.all(np.isfinite(mono)):
        raise ApiError(422, "invalid_audio", "音频包含 NaN/Inf 样本")
    resampled = sr != SR
    if resampled:
        mono = resample_to_16k(mono, sr)
    meta = {"format": info.format, "original_sample_rate": sr,
            "channels": info.channels, "duration_s": round(len(mono) / SR, 3),
            "resampled_to_16k": resampled}
    return np.ascontiguousarray(mono), meta


# --------------------------------------------------------------------------
# request body parsing (multipart primary, base64 JSON secondary)
# --------------------------------------------------------------------------

def parse_multipart(body, content_type):
    """Minimal binary-safe multipart/form-data parser -> (fields, files).
    fields: name->str, files: name->(filename, bytes)."""
    m = re.search(r"boundary=(?:\"([^\"]+)\"|([^;]+))", content_type or "")
    if not m:
        raise ApiError(400, "bad_multipart", "缺少 multipart boundary")
    boundary = (m.group(1) or m.group(2)).strip().encode()
    fields, files = {}, {}
    for part in body.split(b"--" + boundary):
        if part in (b"", b"--", b"--\r\n", b"\r\n"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"--"):
            part = part[:-2]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        head, sep, payload = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        disp = ""
        for line in head.decode("utf-8", "replace").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line
        name_m = re.search(r'name="([^"]*)"', disp)
        if not name_m:
            continue
        name = name_m.group(1)
        file_m = re.search(r'filename="([^"]*)"', disp)
        if file_m is not None:
            files[name] = (file_m.group(1), payload)
        else:
            fields[name] = payload.decode("utf-8", "replace")
    return fields, files


def parse_request_audio(handler, body, max_bytes):
    """Return (fields dict, audio bytes). Raises ApiError."""
    if len(body) > max_bytes:
        raise ApiError(413, "payload_too_large",
                       f"请求体 {len(body) / 1e6:.1f}MB 超过上限 "
                       f"{max_bytes / 1e6:.0f}MB")
    ctype = handler.headers.get("Content-Type", "")
    if ctype.startswith("multipart/form-data"):
        fields, files = parse_multipart(body, ctype)
        if "audio" not in files or not files["audio"][1]:
            raise ApiError(400, "missing_audio",
                           "multipart 请求缺少 audio 文件字段")
        return fields, files["audio"][1]
    if ctype.startswith("application/json"):
        try:
            obj = json.loads(body.decode("utf-8"))
        except Exception:
            raise ApiError(400, "bad_json", "JSON 解析失败")
        if not isinstance(obj, dict) or not obj.get("audio_base64"):
            raise ApiError(400, "missing_audio",
                           "JSON 请求缺少 audio_base64 字段")
        try:
            data = base64.b64decode(obj.pop("audio_base64"), validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(400, "bad_base64", "audio_base64 不是合法 base64")
        fields = {k: (str(v).lower() if isinstance(v, bool) else str(v))
                  for k, v in obj.items() if v is not None}
        return fields, data
    raise ApiError(415, "unsupported_content_type",
                   "请用 multipart/form-data（audio 文件字段）或 "
                   "application/json（audio_base64 字段）")


def truthy(value):
    return str(value).strip().lower() in ("1", "true", "yes", "on")


# --------------------------------------------------------------------------
# service core (transport-independent; HTTP handler is a thin shell)
# --------------------------------------------------------------------------

class VoiceService:
    def __init__(self, cfg=None, engine=None, registry=None, orch_cfg=None,
                 everos_adapter=None):
        self.cfg = cfg or ServiceConfig()
        self.engine = engine or Engine(orch_cfg)
        self.registry = registry or Registry(self.cfg.registry_path)
        self.orch = Orchestrator(self.engine, self.registry, cfg=orch_cfg,
                                 log_path=self.cfg.log_path)
        self.everos_adapter = everos_adapter  # injectable for tests
        self._everos_calls = []               # mock-mode call log (tests)
        self.started_at = time.time()
        self._state_lock = threading.RLock()   # registry + inference
        self._speaker_count = len(self.registry.speakers)  # health, lock-free
        slots = max(1, self.cfg.max_concurrent) + max(0, self.cfg.max_queue)
        self._slots = threading.BoundedSemaphore(slots)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, self.cfg.max_concurrent),
            thread_name_prefix="sherpa-infer")

    def close(self):
        self._executor.shutdown(wait=True)
        self.orch.close()

    # -- inference gate ----------------------------------------------------
    def _run_gated(self, fn):
        if not self._slots.acquire(blocking=False):
            raise ApiError(429, "too_many_requests",
                           "推理队列已满（CPU 配额有限），请稍后重试")
        def job():
            try:
                with self._state_lock:
                    return fn()
            finally:
                self._slots.release()
        future = self._executor.submit(job)
        try:
            return future.result(timeout=self.cfg.request_timeout_s)
        except FutureTimeout:
            # Job keeps running and holding its slot; cannot kill safely.
            print("[service] request timed out; job continues in background",
                  file=sys.stderr, flush=True)
            raise ApiError(504, "request_timeout",
                           f"请求超过 {self.cfg.request_timeout_s}s 未完成，"
                           "任务仍在后台执行，请稍后重试")

    # -- helpers -------------------------------------------------------------
    def _speaker_public(self, speaker_id, info):
        quality = info.get("quality") or {}
        return {
            "speaker_id": speaker_id,
            "name": info.get("name") or speaker_id,
            "sex": info.get("sex"),
            "enrolled_at": info.get("enrolled_at"),
            "has_reference": bool(info.get("reference_path")),
            "reference_count": len(info.get("references") or [1]),
            "quality_passed": quality.get("passed"),
            "quality_metrics": quality.get("metrics"),
        }

    def _require_speakers(self):
        if not self.registry.speakers:
            raise ApiError(409, "no_speakers",
                           "注册表为空，请先 POST /api/register 注册说话人")

    def _shape_segment(self, seg):
        """Orchestrator segment -> API shape (speaker_id/name per track)."""
        tracks = []
        for sp in seg["speakers"]:
            sid = sp["speaker"]
            info = self.registry.speakers.get(sid) or {}
            tracks.append({
                "speaker_id": sid,
                "name": (info.get("name") or sid) if sid else None,
                "text": sp["text"],
                "self_score": sp["self_score"],
                "margin": sp["margin"],
                "verified": sp["verified"],
                "visitor": bool(sp.get("visitor")),
                "memory_eligible": bool(seg["memory_eligible"]
                                        and sp["verified"] and sid),
                "degraded": seg["degraded"],
            })
            if sp.get("deduped_segments"):
                tracks[-1]["text_raw"] = sp.get("text_raw")
                tracks[-1]["deduped_segments"] = sp["deduped_segments"]
        out = {k: seg[k] for k in (
            "start_s", "end_s", "duration_s", "path", "raw_scores", "top",
            "top_score", "second", "second_score", "margin",
            "short_utterance", "degraded", "degrade_reasons",
            "memory_eligible", "residual_ratio", "elapsed_s", "rtf",
            "timings") if k in seg}
        out["top_speaker_id"] = out.pop("top", None)
        out["second_speaker_id"] = out.pop("second", None)
        for opt in ("probe", "probes", "probe_candidates", "single_accept",
                    "asr_dedupe",
                    "fast_single_check",
                    "candidate_tracks", "track_text_similarity"):
            if opt in seg:
                out[opt] = seg[opt]
        out["tracks"] = tracks
        return out


    # -- EverOS memory write (optional, opt-in per request) ----------------
    def _get_everos_adapter(self):
        if self.everos_adapter is not None:
            return self.everos_adapter
        if self.cfg.everos_mock:
            def transport(method, url, headers, payload, timeout):
                self._everos_calls.append(
                    {"url": url, "payload": payload})
                return 200, {"data": {"mock": True}}
            self.everos_adapter = EverOSAdapter(transport=transport)
            return self.everos_adapter
        if not self.cfg.everos_api_key:
            return None
        os.environ.setdefault("EVEROS_API_KEY", self.cfg.everos_api_key)
        self.everos_adapter = EverOSAdapter(
            base_url=self.cfg.everos_base_url)
        return self.everos_adapter

    def _write_memory(self, shaped_segments, fields):
        """Write eligible tracks to EverOS when requested.

        fields: write_memory=true, session_strategy=per_user|shared
        (default per_user), session_id optional (shared strategy).
        Mutates tracks with memory_written/memory_session_id and
        returns a summary dict, or None when not requested (response
        shape unchanged). Write failures are per-track, never fail
        the utterance request.
        """
        if not truthy(fields.get("write_memory", "")):
            return None
        strategy = (fields.get("session_strategy") or "per_user").strip()
        if strategy not in ("per_user", "shared"):
            raise ApiError(400, "bad_session_strategy",
                           "session_strategy 只能是 per_user 或 shared")
        adapter = self._get_everos_adapter()
        shared_session = (fields.get("session_id") or "").strip() or \
            f"sherpa-shared-{uuid.uuid4().hex[:8]}"
        summary = {"requested": True, "enabled": adapter is not None,
                   "session_strategy": strategy, "written": 0,
                   "skipped": 0, "errors": []}
        if adapter is None:
            summary["reason"] = "EVEROS_API_KEY 未设置，记忆写入未启用"
        sessions_used = set()
        for seg in shaped_segments:
            for tr in seg["tracks"]:
                session_id = (shared_session if strategy == "shared"
                              else f"sherpa-{tr['speaker_id']}")
                tr["memory_session_id"] = session_id if tr["speaker_id"] else None
                if adapter is None or not tr["memory_eligible"]:
                    tr["memory_written"] = False
                    summary["skipped"] += 1
                    continue
                try:
                    res = adapter.write_utterance(
                        tr["speaker_id"], tr["text"], True, session_id,
                        sender_name=tr["name"])
                    tr["memory_written"] = bool(res["written"])
                    if res["written"]:
                        summary["written"] += 1
                        sessions_used.add(session_id)
                    else:
                        summary["skipped"] += 1
                except EverOSError as e:
                    tr["memory_written"] = False
                    tr["memory_error"] = str(e)
                    summary["errors"].append(
                        {"speaker_id": tr["speaker_id"], "error": str(e)})
        for session_id in sorted(sessions_used):
            try:
                adapter.flush(session_id)
            except EverOSError as e:
                summary["errors"].append(
                    {"session_id": session_id, "error": f"flush: {e}"})
        summary["sessions"] = sorted(sessions_used)
        return summary

    # -- endpoints -----------------------------------------------------------
    def health(self):
        return {
            "status": "ok",
            "version": __version__,
            "models_ready": True,
            "model_load_times_s": self.engine.load_times,
            "models": {"voiceprint": "CAM++ zh-en advanced",
                       "asr": "SenseVoiceSmall int8",
                       "isolation": "VoxLock v2 (sherpa export)",
                       "vad": "Silero" if Path(
                           self.orch.cfg.silero_vad_model).exists()
                       else "energy-fallback"},
            "registered_speakers": self._speaker_count,
            "parallel_workers": self.orch.cfg.parallel_workers,
            "auth_enabled": bool(self.cfg.token),
            "everos_write_configured": bool(self.cfg.everos_api_key
                                            or self.cfg.everos_mock
                                            or self.everos_adapter),
            "uptime_s": round(time.time() - self.started_at, 1),
        }

    def list_speakers(self):
        with self._state_lock:
            speakers = [self._speaker_public(sid, info)
                        for sid, info in sorted(self.registry.speakers.items())]
        return {"speakers": speakers, "count": len(speakers)}

    def quality(self, audio_bytes):
        samples, meta = decode_audio(audio_bytes, self.cfg.max_register_s,
                                     "注册音频")
        result = check_enrollment(samples, SR)
        return {"audio": meta, **result}

    def register(self, fields, audio_bytes):
        speaker_id = (fields.get("speaker_id") or "").strip()
        if not SPEAKER_ID_RE.match(speaker_id):
            raise ApiError(400, "bad_speaker_id",
                           "speaker_id 需为 1–64 位字母/数字/._- 且以字母或数字开头")
        name = (fields.get("name") or speaker_id).strip()[:100]
        sex = (fields.get("sex") or "").strip().lower() or None
        if sex not in ALLOWED_SEX:
            raise ApiError(400, "bad_sex", "sex 只能是 male/female/other/unknown")
        overwrite = truthy(fields.get("overwrite", "false"))
        append = truthy(fields.get("append", "false")) and not overwrite
        samples, meta = decode_audio(audio_bytes, self.cfg.max_register_s,
                                     "注册音频")
        quality = check_enrollment(samples, SR)
        if not quality["passed"]:
            raise ApiError(422, "quality_gate_rejected",
                           "注册音频未通过质量门，请按建议重录",
                           details={"quality": quality, "audio": meta})

        def do_register():
            existed = speaker_id in self.registry.speakers
            if existed and not overwrite and not append:
                raise ApiError(409, "speaker_exists",
                               f"speaker_id {speaker_id} 已存在，"
                               "覆盖请传 overwrite=true，"
                               "追加参考音请传 append=true")
            ref_dir = self.cfg.data_dir / "references"
            ref_dir.mkdir(parents=True, exist_ok=True)
            # appends get their own file; first/overwrite uses <id>.wav
            ref_path = (ref_dir / f"{speaker_id}__{uuid.uuid4().hex[:8]}.wav"
                        if append and existed
                        else ref_dir / f"{speaker_id}.wav")
            tmp_path = ref_dir / f".{speaker_id}.{uuid.uuid4().hex[:8]}.tmp.wav"
            write_audio(tmp_path, samples, SR)
            try:
                self.engine.evict_denoiser(speaker_id)  # stale reference guard
                result = self.registry.register_samples(
                    self.engine, speaker_id, samples, SR, ref_path,
                    sex=sex, display_name=name, quality=quality,
                    append=append)
                tmp_path.replace(ref_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            self._speaker_count = len(self.registry.speakers)
            return existed, result

        existed, result = self._run_gated(do_register)
        return (200 if existed else 201), {
            "registered": True, "overwritten": existed and not append,
            "appended": bool(result.get("appended")),
            "reference_count": result.get("reference_count", 1),
            "speaker": self._speaker_public(
                speaker_id, self.registry.speakers[speaker_id]),
            "quality": quality, "audio": meta}

    def delete_speaker(self, speaker_id):
        def do_delete():
            info = self.registry.speakers.get(speaker_id)
            if info is None:
                raise ApiError(404, "speaker_not_found",
                               f"speaker_id {speaker_id} 不存在")
            ref_paths = [r.get("path") for r in info.get("references") or []]
            if info.get("reference_path") not in ref_paths:
                ref_paths.append(info.get("reference_path"))
            self.registry.remove(speaker_id)
            self.engine.evict_denoiser(speaker_id)
            self._speaker_count = len(self.registry.speakers)
            # only delete reference files this service owns (uploaded ones);
            # pre-existing registry entries may point at user files elsewhere
            owned_dir = (self.cfg.data_dir / "references").resolve()
            removed = 0
            for rp in ref_paths:
                if not rp:
                    continue
                ref = Path(rp)
                try:
                    if ref.resolve().parent == owned_dir and ref.exists():
                        ref.unlink()
                        removed += 1
                except OSError:
                    pass
            return {"deleted": True, "speaker_id": speaker_id,
                    "reference_file_removed": removed > 0,
                    "reference_files_removed": removed}
        return self._run_gated(do_delete)

    def utterance(self, audio_bytes, fields=None):
        samples, meta = decode_audio(audio_bytes, self.cfg.max_utterance_s,
                                     "短音频")
        if meta["duration_s"] < 0.3:
            raise ApiError(422, "audio_too_short", "音频短于 0.3s，无法识别")
        def do():
            self._require_speakers()
            seg = self._shape_segment(self.orch.process_segment(samples, SR))
            memory = self._write_memory([seg], fields or {})
            if memory is not None:
                seg["memory"] = memory
            return seg
        return {"audio": meta, **self._run_gated(do)}

    def process_long(self, audio_bytes, fields=None):
        samples, meta = decode_audio(audio_bytes, self.cfg.max_long_s, "长音频")
        if meta["duration_s"] < 0.3:
            raise ApiError(422, "audio_too_short", "音频短于 0.3s，无法识别")
        def do():
            self._require_speakers()
            result = self.orch.process_long(samples, SR)
            segments = [self._shape_segment(s) for s in result["segments"]]
            speakers = {}
            for seg in segments:
                for tr in seg["tracks"]:
                    if tr["speaker_id"]:
                        speakers.setdefault(tr["speaker_id"], {
                            "name": tr["name"], "utterances": []}
                        )["utterances"].append({
                            "start_s": seg["start_s"], "end_s": seg["end_s"],
                            "text": tr["text"],
                            "memory_eligible": tr["memory_eligible"]})
            out = {"vad_backend": result["vad_backend"],
                   "duration_s": result["duration_s"],
                   "segments": segments, "speakers": speakers,
                   "recognized_speaker_ids": result["recognized_speakers"],
                   "elapsed_s": result["elapsed_s"]}
            memory = self._write_memory(segments, fields or {})
            if memory is not None:
                out["memory"] = memory
            return out
        return {"audio": meta, **self._run_gated(do)}


# --------------------------------------------------------------------------
# HTTP shell
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = f"sherpa_voice/{__version__}"
    protocol_version = "HTTP/1.1"

    # -- plumbing ------------------------------------------------------------
    def log_message(self, fmt, *args):  # replaced by structured log below
        pass

    def _send_html(self, status, body, request_id):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", request_id)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return len(body)

    def _send_json(self, status, obj, request_id):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", request_id)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return len(body)

    def _read_body(self, max_bytes):
        length = self.headers.get("Content-Length")
        if length is None:
            raise ApiError(411, "length_required", "缺少 Content-Length")
        try:
            length = int(length)
        except ValueError:
            raise ApiError(400, "bad_content_length", "Content-Length 非法")
        if length > max_bytes:
            # drain a bounded amount so the connection stays sane, then 413
            remaining = min(length, max_bytes + 1)
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            raise ApiError(413, "payload_too_large",
                           f"请求体超过上限 {max_bytes / 1e6:.0f}MB")
        return self.rfile.read(length) if length else b""

    def _authorized(self):
        token = self.server.service.cfg.token
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        return header.startswith("Bearer ") and hmac.compare_digest(
            header[7:].strip(), token)

    # -- routing ---------------------------------------------------------------
    def _dispatch(self):
        svc = self.server.service
        cfg = svc.cfg
        path = urlparse(self.path).path.rstrip("/") or "/"
        method = self.command
        small = int(cfg.max_upload_mb * 1e6)
        large = int(cfg.max_long_upload_mb * 1e6)

        if path == "/health" and method == "GET":
            return 200, svc.health()
        if path in ("/", "/index.html") and method in ("GET", "HEAD"):
            # demo page (static, no data; /api/* still enforces auth)
            candidates = [svc.cfg.web_dir] if svc.cfg.web_dir else []
            candidates += [PKG_DIR.parent / "web", PKG_DIR / "web"]
            for cand in candidates:
                page = Path(cand) / "index.html"
                if page.exists():
                    return 200, ("__html__", page.read_bytes())
            raise ApiError(404, "not_found", "演示页未找到（web/index.html）")
        if not path.startswith("/api/"):
            raise ApiError(404, "not_found", f"未知路径 {path}")
        if not self._authorized():
            raise ApiError(401, "unauthorized",
                           "缺少或错误的 Bearer token")

        if path == "/api/speakers" and method == "GET":
            return 200, svc.list_speakers()
        if path.startswith("/api/speakers/") and method == "DELETE":
            speaker_id = unquote(path[len("/api/speakers/"):])
            if "/" in speaker_id or not speaker_id:
                raise ApiError(404, "not_found", f"未知路径 {path}")
            return 200, svc.delete_speaker(speaker_id)
        if method == "POST" and path in ("/api/register", "/api/quality",
                                         "/api/utterance"):
            fields, audio = parse_request_audio(
                self, self._read_body(small), small)
            if path == "/api/register":
                return svc.register(fields, audio)
            if path == "/api/quality":
                return 200, svc.quality(audio)
            return 200, svc.utterance(audio, fields)
        if method == "POST" and path == "/api/process_long":
            fields, audio = parse_request_audio(
                self, self._read_body(large), large)
            return 200, svc.process_long(audio, fields)
        raise ApiError(405, "method_not_allowed",
                       f"{method} {path} 不支持")

    def _handle(self):
        request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        status, size = 500, 0
        try:
            status, obj = self._dispatch()
            if isinstance(obj, tuple) and obj and obj[0] == "__html__":
                size = self._send_html(status, obj[1], request_id)
            else:
                size = self._send_json(status, obj, request_id)
        except ApiError as e:
            status = e.status
            err = {"error": {"code": e.code, "message": e.message},
                   "request_id": request_id}
            if e.details is not None:
                err["error"]["details"] = e.details
            try:
                size = self._send_json(status, err, request_id)
            except (BrokenPipeError, ConnectionResetError):
                pass
        except (BrokenPipeError, ConnectionResetError):
            status = 499
        except Exception as e:  # never leak stack traces to clients
            print(f"[service] unhandled error: {e!r}", file=sys.stderr,
                  flush=True)
            try:
                size = self._send_json(500, {
                    "error": {"code": "internal_error",
                              "message": "服务器内部错误"},
                    "request_id": request_id}, request_id)
            except (BrokenPipeError, ConnectionResetError):
                pass
        # request log: no audio content, no embeddings, no auth header
        print(f"[service] {request_id} {self.command} "
              f"{urlparse(self.path).path} -> {status} "
              f"{(time.perf_counter() - t0) * 1000:.0f}ms {size}B",
              file=sys.stderr, flush=True)

    do_GET = _handle
    do_POST = _handle
    do_DELETE = _handle
    do_PUT = _handle
    do_PATCH = _handle
    do_HEAD = _handle


def make_server(cfg=None, service=None):
    cfg = cfg or ServiceConfig.from_env()
    service = service or VoiceService(cfg)
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    httpd.daemon_threads = True
    httpd.service = service
    return httpd


def main(argv=None):
    cfg = ServiceConfig.from_env()
    ap = argparse.ArgumentParser(
        description="sherpa_voice HTTP service (stdlib, local-first)")
    ap.add_argument("--host", default=cfg.host)
    ap.add_argument("--port", type=int, default=cfg.port)
    ap.add_argument("--registry", default=str(cfg.registry_path))
    ap.add_argument("--data-dir", default=str(cfg.data_dir))
    ap.add_argument("--log", default=str(cfg.log_path) if cfg.log_path else "off",
                    help="orchestration JSONL log path, or 'off'")
    ap.add_argument("--max-concurrent", type=int, default=cfg.max_concurrent)
    ap.add_argument("--max-queue", type=int, default=cfg.max_queue)
    ap.add_argument("--timeout-s", type=float, default=cfg.request_timeout_s)
    args = ap.parse_args(argv)
    cfg.host, cfg.port = args.host, args.port
    cfg.registry_path, cfg.data_dir = Path(args.registry), Path(args.data_dir)
    cfg.log_path = None if args.log.lower() == "off" else Path(args.log)
    cfg.max_concurrent, cfg.max_queue = args.max_concurrent, args.max_queue
    cfg.request_timeout_s = args.timeout_s

    print("[service] loading models...", file=sys.stderr, flush=True)
    httpd = make_server(cfg)
    svc = httpd.service
    print(f"[service] sherpa_voice {__version__} listening on "
          f"http://{cfg.host}:{cfg.port} "
          f"(speakers={svc._speaker_count}, "
          f"auth={'on' if cfg.token else 'OFF - local only, do not expose'}, "
          f"models={svc.engine.load_times})", file=sys.stderr, flush=True)

    def shutdown(signum, _frame):
        print(f"[service] signal {signum}, shutting down...",
              file=sys.stderr, flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        httpd.serve_forever(poll_interval=0.2)
    finally:
        httpd.server_close()
        svc.close()
        print("[service] stopped", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
