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
{"audio_base64": "..."} (secondary). WAV/FLAC/OGG/MP3 via libsndfile;
WebM/Opus (browser MediaRecorder, demo page records 32kbps Opus) via an
ffmpeg pipe when ffmpeg is on PATH (libsndfile cannot read the WebM
container; OGG/Opus works via libsndfile directly). Downmixed to mono,
resampled to 16kHz. Size and duration are capped per endpoint.
"""
import argparse
import base64
import binascii
import hmac
import io
import json
import os
import re
import shutil
import signal
import subprocess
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
from .audio_utils import SR, load_audio, write_audio
from .guests import GuestStore
from .config import Config
from .engine import Engine
from .orchestrator import Orchestrator
from .quality import check_enrollment
from .registry import Registry
from .everos_adapter import EverOSAdapter, EverOSError
from .replies import (DEFAULT_MIN_EVIDENCE_SCORE, LLMReplyClient,
                      LLMStreamError, build_answer, extract_evidence,
                      gate_evidence, summarize_answer)
from .write_queue import WriteQueue

PKG_DIR = Path(__file__).resolve().parent
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
ALLOWED_SEX = {None, "", "male", "female", "other", "unknown"}


def _iter_chain(first_items, rest):
    yield from first_items
    yield from rest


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
    reply_base_url: str = None        # REPLY_BASE_URL (OpenAI-compatible)
    reply_model: str = None           # REPLY_MODEL
    reply_api_key: str = None         # REPLY_API_KEY (env only, never logged)
    reply_mock: bool = False          # test only: canned LLM reply
    reply_mock_fail: bool = False     # test only: LLM always fails -> fallback
    ask_min_evidence_score: float = DEFAULT_MIN_EVIDENCE_SCORE  # hard gate
    # Async memory write queue + local recent-text cache (2026-12-26):
    # self-hosted EverOS extraction is minutes-scale (100 facts =
    # 930-1455s measured), so write_memory enqueues to local SQLite
    # (ms) and a background worker drains to EverOS with backoff
    # retry. Ask merges un-extracted local originals as evidence.
    # SHERPA_VOICE_WRITE_ASYNC=0 restores synchronous writes.
    write_async: bool = True
    write_queue_path: Path = None     # None = data_dir/write_queue.db
    write_queue_max_retries: int = 5
    write_queue_backoff_s: float = 2.0
    write_queue_batch: int = 20
    write_queue_autostart: bool = True  # tests may start manually
    cache_per_speaker: int = 50       # recent originals scanned in Ask
    guests_path: Path = None          # None = data_dir/guests.json
    guest_match_threshold: float = 0.55  # unknown->existing guest merge line
    guest_min_duration_s: float = 2.0    # shorter: embedding too unreliable
    web_dir: Path = None              # demo page dir; None = auto-detect
    # Data governance (2026-12-27): EverOS memory has no TTL, so
    # retention is enforced here -- episodes older than retention_days
    # are deleted via delete_by_ids (profile is only reported, never
    # auto-deleted). 0 = off (default). Env RETENTION_DAYS or
    # SHERPA_VOICE_RETENTION_DAYS.
    retention_days: float = 0
    retention_check_interval_s: float = 86400.0  # daily when enabled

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
        cfg.reply_base_url = env.get("REPLY_BASE_URL") or None
        cfg.reply_model = env.get("REPLY_MODEL") or None
        cfg.reply_api_key = env.get("REPLY_API_KEY") or None
        cfg.reply_mock = truthy(env.get("SHERPA_VOICE_REPLY_MOCK", ""))
        cfg.reply_mock_fail = truthy(env.get("SHERPA_VOICE_REPLY_MOCK_FAIL", ""))
        if env.get("ASK_MIN_EVIDENCE_SCORE"):
            cfg.ask_min_evidence_score = float(env["ASK_MIN_EVIDENCE_SCORE"])
        if env.get("SHERPA_VOICE_WRITE_ASYNC") is not None:
            cfg.write_async = truthy(env["SHERPA_VOICE_WRITE_ASYNC"])
        if env.get("SHERPA_VOICE_WRITE_QUEUE"):
            cfg.write_queue_path = Path(env["SHERPA_VOICE_WRITE_QUEUE"])
        if env.get("SHERPA_VOICE_WRITE_QUEUE_MAX_RETRIES"):
            cfg.write_queue_max_retries = int(
                env["SHERPA_VOICE_WRITE_QUEUE_MAX_RETRIES"])
        if env.get("SHERPA_VOICE_WRITE_QUEUE_BACKOFF_S"):
            cfg.write_queue_backoff_s = float(
                env["SHERPA_VOICE_WRITE_QUEUE_BACKOFF_S"])
        if env.get("SHERPA_VOICE_CACHE_PER_SPEAKER"):
            cfg.cache_per_speaker = int(env["SHERPA_VOICE_CACHE_PER_SPEAKER"])
        if env.get("SHERPA_VOICE_GUESTS"):
            cfg.guests_path = Path(env["SHERPA_VOICE_GUESTS"])
        if env.get("SHERPA_VOICE_WEB_DIR"):
            cfg.web_dir = Path(env["SHERPA_VOICE_WEB_DIR"])
        retention = env.get("SHERPA_VOICE_RETENTION_DAYS") \
            or env.get("RETENTION_DAYS")
        if retention:
            cfg.retention_days = float(retention)
        if env.get("SHERPA_VOICE_RETENTION_CHECK_INTERVAL_S"):
            cfg.retention_check_interval_s = float(
                env["SHERPA_VOICE_RETENTION_CHECK_INTERVAL_S"])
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


def _decode_via_ffmpeg(data, max_duration_s, what):
    """WebM/Opus (and anything else libsndfile rejects) -> 16k mono via
    an ffmpeg pipe. Returns (samples, meta) or None if ffmpeg is absent
    or cannot decode. Fixed argv, no shell; output capped by duration."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    # cap decoded bytes at max_duration (+2s slack) of f32le 16k mono
    cap = int((max_duration_s + 2) * SR) * 4
    try:
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", "pipe:0", "-vn", "-ac", "1",
             "-ar", str(SR), "-f", "f32le", "pipe:1"],
            input=data, capture_output=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    raw = proc.stdout[:cap]
    mono = np.frombuffer(raw[:len(raw) // 4 * 4], dtype="<f4").copy()
    if len(mono) == 0:
        return None
    duration = len(mono) / SR
    if duration > max_duration_s:
        raise ApiError(413, "audio_too_long",
                       f"{what} 时长 {duration:.1f}s 超过上限 {max_duration_s}s")
    if not np.all(np.isfinite(mono)):
        raise ApiError(422, "invalid_audio", "音频包含 NaN/Inf 样本")
    fmt = "WEBM" if data[:4] == b"\x1a\x45\xdf\xa3" else "FFMPEG"
    meta = {"format": fmt, "original_sample_rate": SR, "channels": 1,
            "duration_s": round(duration, 3), "resampled_to_16k": False,
            "decoded_via": "ffmpeg"}
    return np.ascontiguousarray(mono), meta


def decode_audio(data, max_duration_s, what="audio"):
    """Bytes -> (mono 16kHz float32 samples, meta dict). Raises ApiError."""
    try:
        info = sf.info(io.BytesIO(data))
    except Exception:
        decoded = _decode_via_ffmpeg(data, max_duration_s, what)
        if decoded is not None:
            return decoded
        raise ApiError(415, "unsupported_audio",
                       "无法解析音频文件，请上传 WAV/FLAC/OGG/MP3/WebM-Opus"
                       "（WebM 需服务端装 ffmpeg）")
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
        self.guests = GuestStore(self.cfg.guests_path
                                 or self.cfg.data_dir / "guests.json")
        self._guest_count = len(self.guests.guests)  # health, lock-free
        self.everos_adapter = everos_adapter  # injectable for tests
        self._everos_calls = []               # mock-mode call log (tests)
        self.write_queue = WriteQueue(
            self.cfg.write_queue_path
            or self.cfg.data_dir / "write_queue.db",
            max_retries=self.cfg.write_queue_max_retries,
            backoff_base_s=self.cfg.write_queue_backoff_s,
            batch_size=self.cfg.write_queue_batch,
            cache_per_speaker=self.cfg.cache_per_speaker)
        if self.cfg.write_async and self.cfg.write_queue_autostart:
            self.write_queue.start_worker(self._get_everos_adapter)
        self.started_at = time.time()
        self._state_lock = threading.RLock()   # registry + inference
        self._speaker_count = len(self.registry.speakers)  # health, lock-free
        slots = max(1, self.cfg.max_concurrent) + max(0, self.cfg.max_queue)
        self._slots = threading.BoundedSemaphore(slots)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, self.cfg.max_concurrent),
            thread_name_prefix="sherpa-infer")
        self._retention_last = None   # last retention run report
        self._retention_stop = threading.Event()
        self._retention_thread = None
        if self.cfg.retention_days and self.cfg.retention_days > 0:
            self._retention_thread = threading.Thread(
                target=self._retention_loop, name="sherpa-retention",
                daemon=True)
            self._retention_thread.start()

    def close(self):
        self._retention_stop.set()
        self.write_queue.close()
        self._executor.shutdown(wait=True)
        self.orch.close()

    def write_queue_status(self, status=None, limit=20):
        return {"async": self.cfg.write_async,
                **self.write_queue.stats(),
                "recent": self.write_queue.recent_rows(status, limit)}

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
                "guest_label": (seg.get("guest_label")
                                if not sid else None),
                "memory_eligible": bool(seg["memory_eligible"]
                                        and sp["verified"] and sid
                                        and sp.get("memory_eligible")
                                        is not False),
                "degraded": seg["degraded"],
            })
            if sp.get("boundary_suspect"):
                tracks[-1]["boundary_suspect"] = True
                tracks[-1]["boundary_support"] = sp.get("boundary_support")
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
        for opt in ("cluster", "guest_label", "overlap",
                    "probe", "probes", "probe_candidates", "single_accept",
                    "asr_dedupe", "degraded_reason", "eligible_gate",
                    "fast_single_check", "boundary_trimmed",
                    "boundary_suspect",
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
                if url.endswith("/delete"):
                    return 200, {"data": {"count": 3, "mock": True}}
                if url.endswith("/delete_by_ids"):
                    return 200, {"data": {
                        "deleted": len(payload.get("memory_ids") or []),
                        "mock": True}}
                if url.endswith("/get"):
                    uid = payload.get("user_id", "?")
                    if payload.get("memory_type") == "profile":
                        return 200, {"data": {"profiles": [
                            {"profile": f"{uid} 画像：偏好二十一度（mock）",
                             "timestamp": 1766707200000}],
                            "total_count": 1}}
                    # one recent + one ancient episode (retention tests)
                    return 200, {"data": {"episodes": [
                        {"id": f"{uid}-ep-recent",
                         "episode": f"{uid} 的记忆：空调偏好二十一度，"
                                    f"负责安卓崩溃率跟进（mock）",
                         "timestamp": int(time.time() * 1000),
                         "score": 0.91},
                        {"id": f"{uid}-ep-old",
                         "episode": f"{uid} 的旧记忆：平时喝无糖黑咖啡（mock）",
                         "timestamp": 1577836800000, "score": 0.83},
                    ], "total_count": 2}}
                if url.endswith("/search"):
                    uid = payload.get("user_id", "?")
                    q = payload.get("query", "")
                    if "护照" in q:
                        # no-hit shape: low-score evidence only, for the
                        # Ask hard-gate smoke assertion
                        return 200, {"data": {"episodes": [
                            {"episode": f"{uid} 的记忆：空调偏好二十一度（mock）",
                             "timestamp": 1766707200000, "score": 0.06},
                        ], "query_echo": q}}
                    return 200, {"data": {"episodes": [
                        {"episode": f"{uid} 的记忆：空调偏好二十一度，"
                                    f"负责安卓崩溃率跟进（mock）",
                         "timestamp": 1766707200000, "score": 0.91},
                        {"episode": f"{uid} 的记忆：平时喝无糖黑咖啡（mock）",
                         "timestamp": 1766793600000, "score": 0.83},
                    ], "query_echo": q}}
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
        (default per_user), session_id optional (shared strategy),
        write_mode=async|sync (default: cfg.write_async, async).
        Async: eligible tracks land in the local SQLite queue in
        milliseconds (track gets memory_queued/memory_queue_id,
        summary.queued counts them) and the background worker
        drains to EverOS with retry; the originals double as the
        Ask local cache. Sync: previous behaviour, add+flush inline.
        Mutates tracks and returns a summary dict, or None when not
        requested. Failures never fail the utterance request.
        """
        if not truthy(fields.get("write_memory", "")):
            return None
        strategy = (fields.get("session_strategy") or "per_user").strip()
        if strategy not in ("per_user", "shared"):
            raise ApiError(400, "bad_session_strategy",
                           "session_strategy 只能是 per_user 或 shared")
        mode = (fields.get("write_mode") or "").strip().lower()
        if mode not in ("", "async", "sync"):
            raise ApiError(400, "bad_write_mode",
                           "write_mode 只能是 async 或 sync")
        use_async = self.cfg.write_async if not mode else mode == "async"
        adapter = self._get_everos_adapter()
        shared_session = (fields.get("session_id") or "").strip() or \
            f"sherpa-shared-{uuid.uuid4().hex[:8]}"
        # Local queue/cache works without EverOS: eligible text is
        # enqueued either way so Ask can answer from local originals
        # immediately; the worker only digests into EverOS once an
        # adapter is configured (rows stay pending until then).
        if adapter is None:
            use_async = True
        summary = {"requested": True, "enabled": True,
                   "everos_configured": adapter is not None,
                   "mode": "async" if use_async else "sync",
                   "session_strategy": strategy, "written": 0,
                   "queued": 0, "deduped": 0,
                   "skipped": 0, "errors": []}
        if adapter is None:
            summary["reason"] = ("EverOS 未配置：已写入本地队列缓存，"
                                 "Ask 可立刻答；长期记忆待配置 EverOS "
                                 "后由后台消化")
        sessions_used = set()
        for seg in shaped_segments:
            for tr in seg["tracks"]:
                session_id = (shared_session if strategy == "shared"
                              else f"sherpa-{tr['speaker_id']}")
                tr["memory_session_id"] = session_id if tr["speaker_id"] else None
                tr["memory_written"] = False
                tr["memory_queued"] = False
                if not tr["memory_eligible"]:
                    summary["skipped"] += 1
                    continue
                if use_async:
                    res = self.write_queue.enqueue(
                        tr["speaker_id"], tr["text"], session_id,
                        speaker_name=tr["name"])
                    tr["memory_queued"] = bool(res["queued"])
                    tr["memory_queue_id"] = res["id"]
                    if res["queued"]:
                        summary["queued"] += 1
                        summary["deduped"] += 1 if res["deduped"] else 0
                        sessions_used.add(session_id)
                    else:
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
                    tr["memory_error"] = str(e)
                    summary["errors"].append(
                        {"speaker_id": tr["speaker_id"], "error": str(e)})
        if not use_async and adapter is not None:
            for session_id in sorted(sessions_used):
                try:
                    adapter.flush(session_id)
                except EverOSError as e:
                    summary["errors"].append(
                        {"session_id": session_id, "error": f"flush: {e}"})
        summary["sessions"] = sorted(sessions_used)
        return summary

    # -- guests: unknown speakers stashed for later claim ------------------
    def _capture_guests(self, shaped_segments, samples):
        """Stash single-unknown-track segments as guest records.

        Only visitor/single_degraded segments whose every track is
        unknown: a degraded segment that also has a verified track may
        carry that speaker's words in the unknown track, so it is never
        stashed. Guests never write/search memory before claim.
        Annotates the track with guest_id; returns captured guest ids.
        Caller must hold the state lock (inside _run_gated)."""
        captured = []
        label_to_guest = {}
        guest_to_label = {}
        for seg in shaped_segments:
            tracks = seg["tracks"]
            if seg["path"] not in ("visitor", "single_degraded"):
                continue
            if len(tracks) != 1 or tracks[0]["speaker_id"]:
                continue
            tr = tracks[0]
            text = (tr["text"] or "").strip()
            duration = seg["duration_s"]
            if duration < self.cfg.guest_min_duration_s or len(text) < 2:
                continue
            start = int(seg["start_s"] * SR)
            end = int(seg["end_s"] * SR)
            clip = np.ascontiguousarray(samples[start:end], dtype=np.float32)
            if len(clip) < int(self.cfg.guest_min_duration_s * SR):
                continue
            emb, _ = self.engine.embedding(clip, SR)
            label = seg.get("guest_label")
            if label and label in label_to_guest:
                guest_id, score = label_to_guest[label], None
            else:
                guest_id, score = self.guests.find_match(
                    emb, self.cfg.guest_match_threshold)
                if (guest_id is not None and label
                        and guest_to_label.get(guest_id) not in (None, label)):
                    guest_id = None  # another cluster's guest: keep separate
            created = False
            if guest_id is None:
                guest_dir = self.cfg.data_dir / "guests"
                guest_dir.mkdir(parents=True, exist_ok=True)
                # placeholder name; renamed once the id exists
                tmp = guest_dir / f".{uuid.uuid4().hex[:8]}.tmp.wav"
                write_audio(tmp, clip, SR)
                guest_id = self.guests.create(
                    emb, tmp, quality=check_enrollment(clip, SR))
                if guest_id is None:  # guest cap reached
                    tmp.unlink(missing_ok=True)
                    continue
                ref_path = guest_dir / f"{guest_id}.wav"
                tmp.replace(ref_path)
                self.guests.guests[guest_id]["reference_path"] = str(ref_path)
                created = True
            if label:
                label_to_guest[label] = guest_id
                guest_to_label[guest_id] = label
            self.guests.add_utterance(guest_id, text, duration,
                                      embedding=emb)
            self._guest_count = len(self.guests.guests)
            tr["guest_id"] = guest_id
            tr["guest_created"] = created
            tr["guest_match_score"] = score
            captured.append(guest_id)
        return captured

    def list_guests(self):
        with self._state_lock:
            guests = [GuestStore.public(gid, rec)
                      for gid, rec in sorted(self.guests.guests.items())]
        return {"guests": guests, "count": len(guests)}

    def delete_guest(self, guest_id):
        def do_delete():
            rec = self.guests.remove(guest_id)
            if rec is None:
                raise ApiError(404, "guest_not_found",
                               f"guest_id {guest_id} 不存在")
            self._guest_count = len(self.guests.guests)
            ref = Path(rec.get("reference_path") or "")
            removed = False
            try:
                if ref.parent.resolve() == \
                        (self.cfg.data_dir / "guests").resolve() \
                        and ref.exists():
                    ref.unlink()
                    removed = True
            except OSError:
                pass
            return {"deleted": True, "guest_id": guest_id,
                    "reference_file_removed": removed}
        return self._run_gated(do_delete)

    def claim_guest(self, guest_id, fields):
        """Bind a guest to a speaker_id (new, or append reference to an
        existing speaker); optionally write stashed transcripts to
        EverOS (write_memory=true; utterances <3s stay unwritten per
        the short-utterance policy). Guest record is removed either
        way; stashed texts are returned so nothing is silently lost."""
        fields = fields or {}
        speaker_id = str(fields.get("speaker_id") or "").strip()
        if not SPEAKER_ID_RE.match(speaker_id):
            raise ApiError(400, "bad_speaker_id",
                           "speaker_id 需为 1–64 位字母/数字/._- 且以字母或数字开头")
        name = str(fields.get("name") or speaker_id).strip()[:100]
        sex = str(fields.get("sex") or "").strip().lower() or None
        if sex not in ALLOWED_SEX:
            raise ApiError(400, "bad_sex", "sex 只能是 male/female/other/unknown")
        write_memory = fields.get("write_memory") in (True, "true", "1")
        strategy = str(fields.get("session_strategy") or "per_user").strip()
        if strategy not in ("per_user", "shared"):
            raise ApiError(400, "bad_session_strategy",
                           "session_strategy 只能是 per_user 或 shared")

        def do_claim():
            rec = self.guests.guests.get(guest_id)
            if rec is None:
                raise ApiError(404, "guest_not_found",
                               f"guest_id {guest_id} 不存在")
            samples, sr = load_audio(rec["reference_path"])
            quality = check_enrollment(samples, sr)
            existed = speaker_id in self.registry.speakers
            ref_dir = self.cfg.data_dir / "references"
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_path = (ref_dir / f"{speaker_id}__{uuid.uuid4().hex[:8]}.wav"
                        if existed else ref_dir / f"{speaker_id}.wav")
            write_audio(ref_path, samples, sr)
            self.engine.evict_denoiser(speaker_id)
            result = self.registry.register_samples(
                self.engine, speaker_id, samples, sr, ref_path,
                sex=sex, display_name=name, quality=quality,
                append=existed)
            self._speaker_count = len(self.registry.speakers)
            utterances = list(rec.get("utterances") or [])
            memory = None
            if write_memory:
                adapter = self._get_everos_adapter()
                session_id = (str(fields.get("session_id") or "").strip()
                              or f"sherpa-shared-{uuid.uuid4().hex[:8]}") \
                    if strategy == "shared" else f"sherpa-{speaker_id}"
                memory = {"requested": True,
                          "enabled": True,
                          "everos_configured": adapter is not None,
                          "mode": "async" if self.cfg.write_async
                          or adapter is None else "sync",
                          "session_strategy": strategy,
                          "session_id": session_id,
                          "written": 0, "queued": 0,
                          "skipped": 0, "errors": []}
                if adapter is None:
                    memory["reason"] = ("EverOS 未配置：暂存文本已写入"
                                        "本地队列缓存，Ask 可立刻答")
                if True:
                    for utt in utterances:
                        if utt.get("duration_s", 0) < 3.0:
                            memory["skipped"] += 1
                            continue
                        if self.cfg.write_async or adapter is None:
                            res = self.write_queue.enqueue(
                                speaker_id, utt["text"], session_id,
                                speaker_name=name)
                            if res["queued"]:
                                memory["queued"] += 1
                            else:
                                memory["skipped"] += 1
                            continue
                        try:
                            res = adapter.write_utterance(
                                speaker_id, utt["text"], True, session_id,
                                sender_name=name)
                            if res["written"]:
                                memory["written"] += 1
                            else:
                                memory["skipped"] += 1
                        except EverOSError as e:
                            memory["errors"].append(str(e))
                    if memory["written"]:
                        try:
                            adapter.flush(session_id)
                        except EverOSError as e:
                            memory["errors"].append(f"flush: {e}")
            self.guests.remove(guest_id)
            self._guest_count = len(self.guests.guests)
            guest_ref = Path(rec.get("reference_path") or "")
            try:
                if guest_ref.parent.resolve() == \
                        (self.cfg.data_dir / "guests").resolve() \
                        and guest_ref.exists():
                    guest_ref.unlink()
            except OSError:
                pass
            return {"claimed": True, "guest_id": guest_id,
                    "speaker_id": speaker_id,
                    "created_speaker": not existed,
                    "appended_reference": bool(result.get("appended")),
                    "reference_count": result.get("reference_count", 1),
                    "speaker": self._speaker_public(
                        speaker_id, self.registry.speakers[speaker_id]),
                    "quality": quality,
                    "utterances": utterances,
                    "memory": memory}
        return self._run_gated(do_claim)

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
                       else "energy-fallback",
                       "diarization": "pyannote-segmentation-3.0 ONNX"
                       if self.orch.diarizer.available() else None},
            "registered_speakers": self._speaker_count,
            "pending_guests": self._guest_count,
            "write_async": self.cfg.write_async,
            "write_queue": self.write_queue.stats(),
            "parallel_workers": self.orch.cfg.parallel_workers,
            "auth_enabled": bool(self.cfg.token),
            "everos_write_configured": bool(self.cfg.everos_api_key
                                            or self.cfg.everos_mock
                                            or self.everos_adapter),
            "everos_ask_configured": bool(self.cfg.everos_api_key
                                          or self.cfg.everos_mock
                                          or self.everos_adapter),
            "reply_llm_configured": bool(
                (self.cfg.reply_base_url and self.cfg.reply_model)
                or self.cfg.reply_mock),
            "retention_days": self.cfg.retention_days,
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
            self._capture_guests([seg], samples)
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
            self._capture_guests(segments, samples)
            speakers = {}
            for seg in segments:
                for tr in seg["tracks"]:
                    if tr["speaker_id"] and not tr.get("boundary_suspect"):
                        speakers.setdefault(tr["speaker_id"], {
                            "name": tr["name"], "utterances": []}
                        )["utterances"].append({
                            "start_s": seg["start_s"], "end_s": seg["end_s"],
                            "text": tr["text"],
                            "memory_eligible": tr["memory_eligible"]})
            guest_id_by_label = {}
            for seg in segments:
                for tr in seg["tracks"]:
                    if tr.get("guest_label") and tr.get("guest_id"):
                        guest_id_by_label[tr["guest_label"]] = tr["guest_id"]
            timeline = []
            for e in result.get("timeline", []):
                info = self.registry.speakers.get(e["speaker"]) or {}
                timeline.append({
                    **e,
                    "speaker_id": e["speaker"],
                    "name": (info.get("name") or e["speaker"])
                    if e["speaker"] else e["label"],
                    "guest_id": guest_id_by_label.get(e["label"])
                    if not e["speaker"] else None})
            out = {"vad_backend": result["vad_backend"],
                   "segmentation_backend": result["segmentation_backend"],
                   "diarization": result["diarization"],
                   "timeline": timeline,
                   "duration_s": result["duration_s"],
                   "segments": segments, "speakers": speakers,
                   "recognized_speaker_ids": result["recognized_speakers"],
                   "elapsed_s": result["elapsed_s"]}
            memory = self._write_memory(segments, fields or {})
            if memory is not None:
                out["memory"] = memory
            return out
        return {"audio": meta, **self._run_gated(do)}

    # -- Ask: memory retrieval Q&A (+ optional LLM synthesis) --------------
    def _get_llm_client(self):
        if getattr(self, "_llm_client", None) is not None:
            return self._llm_client
        if self.cfg.reply_mock:
            def transport(url, headers, payload, timeout):
                if self.cfg.reply_mock_fail:
                    return 500, {"error": "mock failure"}
                return 200, {"choices": [{"message": {"content":
                    "根据你的记忆，你的空调偏好是二十一度，"
                    "平时喝无糖黑咖啡。（mock LLM 综合）"}}]}
            def transport_stream(url, headers, payload, timeout):
                if self.cfg.reply_mock_fail:
                    return 500, []
                parts = ["根据你的记忆，", "你的空调偏好是二十一度，",
                         "平时喝无糖黑咖啡。", "（mock LLM 综合）"]
                lines = ["data: " + json.dumps(
                    {"choices": [{"delta": {"content": part}}]},
                    ensure_ascii=False) for part in parts]
                lines.append("data: [DONE]")
                return 200, lines
            self._llm_client = LLMReplyClient(
                base_url="http://mock.invalid/v1", model="mock-model",
                transport=transport, transport_stream=transport_stream)
            return self._llm_client
        client = LLMReplyClient(base_url=self.cfg.reply_base_url,
                                model=self.cfg.reply_model,
                                api_key=self.cfg.reply_api_key or "")
        self._llm_client = client if client.configured else None
        return self._llm_client

    def _ask_prepare(self, fields, audio_bytes=None):
        """Ask 前半段：认人 + 检索 + 门控。

        返回 (final, ctx)：final 非 None 时是可直接返回的完整结果
        （拒答/未启用）；否则 ctx 含证据等，等待生成答案。
        POST /api/ask 与 /api/ask/stream 共用，保证判定一致。
        """
        return self._ask_prepare_impl(fields, audio_bytes)

    def _ask_prepare_impl(self, fields, audio_bytes=None):
        """POST /api/ask: audio (voiceprint routes the memory) or text.

        Audio mode: orchestrate first; no verified speaker (visitor /
        unknown / degraded) -> refused, memory is NOT searched.
        Text mode: speaker_id + question required, speaker must be
        registered (voiceprint score is routing, not auth -- text mode
        trusts the caller, keep token auth on when exposed).
        previous_question: follow-up context, folded into the search
        query and the LLM prompt.
        """
        fields = fields or {}
        question = (fields.get("question") or fields.get("text") or "").strip()
        previous = (fields.get("previous_question") or "").strip() or None
        recognition = None
        if audio_bytes is not None:
            samples, meta = decode_audio(audio_bytes,
                                         self.cfg.max_utterance_s, "提问音频")
            if meta["duration_s"] < 0.3:
                raise ApiError(422, "audio_too_short",
                               "音频短于 0.3s，无法识别")
            def do():
                self._require_speakers()
                return self._shape_segment(
                    self.orch.process_segment(samples, SR))
            seg = self._run_gated(do)
            recognition = {"audio": meta, "path": seg["path"],
                           "degraded": seg["degraded"],
                           "tracks": seg["tracks"],
                           "raw_scores": seg["raw_scores"]}
            verified = [t for t in seg["tracks"]
                        if t["verified"] and t["speaker_id"]]
            if not verified:
                return {"enabled": True, "refused": True,
                        "reason": "未识别为已注册说话人（访客/认不准），"
                                  "不检索个人记忆",
                        "speaker_id": None, "question": question or None,
                        "answer": None, "evidence": [],
                        "recognition": recognition}, None
            # dual verified: answer for the dominant track, list both
            track = max(verified, key=lambda t: t["self_score"] or 0)
            speaker_id = track["speaker_id"]
            if not question:
                question = (track["text"] or "").strip()
            if not question:
                raise ApiError(422, "empty_question",
                               "转写为空，无法作为问题检索")
        else:
            speaker_id = (fields.get("speaker_id") or "").strip()
            if not speaker_id:
                raise ApiError(400, "missing_speaker_id",
                               "文本提问需指定 speaker_id")
            if not question:
                raise ApiError(400, "missing_question",
                               "文本提问需提供 question")
            with self._state_lock:
                known = speaker_id in self.registry.speakers
            if not known:
                raise ApiError(404, "speaker_not_found",
                               f"speaker_id {speaker_id} 未注册")
        info = self.registry.speakers.get(speaker_id) or {}
        name = info.get("name") or speaker_id
        search_query = f"{previous} {question}" if previous else question
        # local recent-originals cache: just-spoken facts that EverOS
        # extraction has not digested yet are answerable immediately
        local_evidence = self.write_queue.cache_evidence(
            speaker_id, search_query)
        adapter = self._get_everos_adapter()
        if adapter is None and not local_evidence:
            return {"enabled": False, "refused": False,
                    "reason": ("EverOS 未配置且本地缓存无相关原文："
                               "先勾选“写入记忆”说一遍，入本地队列后"
                               "即可立刻问；长期记忆需配置 EverOS"),
                    "speaker_id": speaker_id, "name": name,
                    "question": question, "answer": None, "evidence": [],
                    "recognition": recognition}, None
        raw_evidence, search_elapsed, search_error = [], None, None
        if adapter is not None:
            try:
                result = adapter.search_memory(speaker_id, search_query,
                                               method="hybrid", top_k=5)
                search_elapsed = result.get("elapsed_s")
                raw_evidence = extract_evidence(result)
                for e in raw_evidence:
                    e.setdefault("source", "everos")
            except EverOSError as e:
                if not local_evidence:
                    raise ApiError(502, "everos_error",
                                   f"EverOS 检索失败：{e}")
                search_error = str(e)  # local cache still answers
        evidence, gated_out, top_score = gate_evidence(
            raw_evidence, self.cfg.ask_min_evidence_score)
        # merge: local originals first (freshest), drop EverOS items
        # that merely restate a cached original
        local_texts = [e["text"] for e in local_evidence]
        merged = local_evidence + [
            e for e in evidence
            if not any(e["text"] in t or t in e["text"]
                       for t in local_texts)]
        ctx = {"speaker_id": speaker_id, "name": name,
               "question": question, "previous": previous,
               "merged": merged, "raw_evidence": raw_evidence,
               "local_evidence": local_evidence, "evidence": evidence,
               "gated_out": gated_out, "top_score": top_score,
               "search_elapsed": search_elapsed,
               "search_error": search_error, "recognition": recognition}
        return None, ctx

    def _ask_result(self, ctx, answer, source, extra=None):
        out = {"enabled": True, "refused": False,
               "speaker_id": ctx["speaker_id"], "name": ctx["name"],
               "question": ctx["question"],
               "previous_question": ctx["previous"],
               "answer": answer, "answer_source": source,
               "evidence": ctx["merged"],
               "local_cache_used": len(ctx["local_evidence"]),
               "evidence_gate": {
                   "min_score": self.cfg.ask_min_evidence_score,
                   "top_score": ctx["top_score"],
                   "kept": len(ctx["evidence"]),
                   "gated_out": ctx["gated_out"],
                   "local_cache_kept": len(ctx["local_evidence"])},
               "search_elapsed_s": ctx["search_elapsed"],
               "search_error": ctx["search_error"],
               "recognition": ctx["recognition"]}
        if extra:
            out.update(extra)
        return out

    def ask(self, fields, audio_bytes=None):
        """POST /api/ask（非流式，兼容原接口）。"""
        final, ctx = self._ask_prepare(fields, audio_bytes)
        if final is not None:
            return final
        if ctx["merged"]:
            # gate already applied to EverOS evidence; local evidence
            # passed its own relevance filter, so do not re-gate
            answer, source = build_answer(
                ctx["question"], ctx["merged"],
                llm_client=self._get_llm_client(),
                previous_question=ctx["previous"],
                speaker_name=ctx["name"], min_evidence_score=0)
        elif ctx["raw_evidence"]:
            answer, source = build_answer(
                ctx["question"], ctx["raw_evidence"],
                min_evidence_score=self.cfg.ask_min_evidence_score)
        else:
            answer, source = build_answer(ctx["question"], [])
        return self._ask_result(ctx, answer, source)

    def ask_stream(self, fields, audio_bytes=None):
        """POST /api/ask/stream：SSE 事件生成器 (event, data)。

        meta: 认人/检索结果（answer 为空，含证据）；delta: 答案文本
        增量（LLM 流式逐段，无 LLM/拒答/门控时整段一次）；done:
        与 /api/ask 相同的完整结果（另带 llm_ttft_s/llm_total_s）。
        LLM 首增量前失败回退摘要拼接；中途失败以已生成部分收尾
        （answer_source="llm_partial"），不编造后半段。
        """
        final, ctx = self._ask_prepare(fields, audio_bytes)
        if final is not None:
            yield "meta", final
            if final.get("answer"):
                yield "delta", {"text": final["answer"]}
            yield "done", final
            return
        meta_source = ("pending" if ctx["merged"]
                       else "gated" if ctx["raw_evidence"] else "none")
        yield "meta", self._ask_result(ctx, None, meta_source)
        answer, source, extra = None, None, {}
        if ctx["merged"]:
            client = self._get_llm_client()
            if client is not None:
                parts, t0, ttft = [], time.perf_counter(), None
                try:
                    for delta in client.generate_stream(
                            ctx["question"], ctx["merged"],
                            previous_question=ctx["previous"],
                            speaker_name=ctx["name"]):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(delta)
                        yield "delta", {"text": delta}
                except LLMStreamError:
                    pass  # handled below by parts emptiness
                extra = {"llm_ttft_s": (round(ttft, 3)
                                        if ttft is not None else None),
                         "llm_total_s": round(time.perf_counter() - t0, 3)}
                if parts:
                    answer = "".join(parts).strip()
                    source = "llm"
            if answer is None:
                answer = summarize_answer(ctx["question"], ctx["merged"])
                source = "summary"
                yield "delta", {"text": answer}
        elif ctx["raw_evidence"]:
            answer, source = build_answer(
                ctx["question"], ctx["raw_evidence"],
                min_evidence_score=self.cfg.ask_min_evidence_score)
            yield "delta", {"text": answer}
        else:
            answer, source = build_answer(ctx["question"], [])
            yield "delta", {"text": answer}
        yield "done", self._ask_result(ctx, answer, source, extra)

    # -- Data governance: delete person / export / retention -------------
    # EverOS self-hosted 1.8.0 measured 2026-12-27: delete by user_id
    # wipes episodes+facts+profile (no resurrection after restart);
    # input_log originals linger up to its 30-day retention. Voiceprint
    # is memory routing, NOT authorization: these endpoints rely on the
    # Bearer token plus an explicit confirmation parameter.
    @staticmethod
    def _episode_ts_ms(item):
        """episode timestamp -> epoch ms (int ms/s or ISO string)."""
        if not isinstance(item, dict):
            return None
        for key in ("timestamp", "created_at", "time", "ts"):
            v = item.get(key)
            if v is None:
                continue
            if isinstance(v, (int, float)):
                return int(v) if v > 1e11 else int(v * 1000)
            if isinstance(v, str):
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
                    return int(dt.timestamp() * 1000)
                except ValueError:
                    continue
        return None

    def _remove_speaker_local(self, speaker_id):
        """注册表+参考音删除（调用方持有 state lock）。返回计数 dict。"""
        info = self.registry.speakers.get(speaker_id)
        if info is None:
            return {"registered": False, "reference_files_removed": 0}
        ref_paths = [r.get("path") for r in info.get("references") or []]
        if info.get("reference_path") not in ref_paths:
            ref_paths.append(info.get("reference_path"))
        self.registry.remove(speaker_id)
        self.engine.evict_denoiser(speaker_id)
        self._speaker_count = len(self.registry.speakers)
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
        return {"registered": True, "reference_files_removed": removed}

    def delete_person(self, speaker_id, fields=None):
        """删人全链路：队列 → EverOS 记忆 → 注册表/参考音 → 访客暂存。

        必须二次确认：confirm_speaker_id 与 speaker_id 一致，或
        confirm=true。顺序不可换：先停 worker 并删队列行，否则
        pending 行会把记忆写回 EverOS、本地缓存 Ask 还能答。
        EverOS 删除失败时保留注册表（可重试），队列行已删会在
        错误 details 里报告。未注册的 user_id 也可删（清孤儿记忆）。
        """
        fields = fields or {}
        if not SPEAKER_ID_RE.match(speaker_id or ""):
            raise ApiError(400, "bad_speaker_id",
                           "speaker_id 需为 1–64 位字母/数字/._-")
        confirmed = str(fields.get("confirm_speaker_id") or "") \
            == speaker_id or fields.get("confirm") in (
                True, "true", "1", 1)
        if not confirmed:
            raise ApiError(
                400, "confirmation_required",
                "删人不可逆：请传 confirm_speaker_id=<speaker_id> "
                "或 confirm=true 二次确认")

        def do_delete():
            counts = {}
            idle = self.write_queue.pause_and_wait(timeout=30.0)
            counts["queue_worker_idle"] = idle
            try:
                counts["queue_rows_deleted"] = \
                    self.write_queue.delete_speaker(speaker_id)
                adapter = self._get_everos_adapter()
                counts["everos_configured"] = adapter is not None
                counts["everos_deleted"] = 0
                if adapter is not None:
                    try:
                        result = adapter.delete_user(speaker_id)
                    except EverOSError as e:
                        raise ApiError(
                            502, "everos_delete_failed",
                            f"EverOS 删除失败，注册表保留可重试：{e}",
                            details={"counts_so_far": counts})
                    data = result.get("data") or {}
                    if isinstance(data, dict):
                        n = data.get("count", data.get("deleted"))
                        counts["everos_deleted"] = int(n) \
                            if isinstance(n, (int, float)) else 0
                counts.update(self._remove_speaker_local(speaker_id))
                # guests explicitly bound to this speaker (claim removes
                # the record, so normally none; future bindings covered)
                guest_removed = 0
                for gid, rec in list(self.guests.guests.items()):
                    bound = rec.get("claimed_speaker_id") \
                        or rec.get("speaker_id") \
                        or rec.get("bound_speaker_id")
                    if bound == speaker_id:
                        self.guests.remove(gid)
                        guest_removed += 1
                        ref = Path(rec.get("reference_path") or "")
                        try:
                            if ref.parent.resolve() == (
                                    self.cfg.data_dir / "guests").resolve() \
                                    and ref.exists():
                                ref.unlink()
                        except OSError:
                            pass
                counts["guests_removed"] = guest_removed
                self._guest_count = len(self.guests.guests)
            finally:
                self.write_queue.resume()
            return {"deleted": True, "speaker_id": speaker_id,
                    "counts": counts,
                    "residual_note": "EverOS input_log 原文默认保留 "
                                     "30 天自动清；索引二进制物理残留"
                                     "不保证擦除"}
        return self._run_gated(do_delete)

    def export_speaker(self, speaker_id, fmt="json"):
        """导出某人全部记忆：EverOS episode+profile + 本地队列原文。

        fmt=json 返回 dict；fmt=md 返回 Markdown 字符串。atomic
        facts 无法单独 get（服务端 422），不在导出内，note 里说明。
        """
        if not SPEAKER_ID_RE.match(speaker_id or ""):
            raise ApiError(400, "bad_speaker_id",
                           "speaker_id 需为 1–64 位字母/数字/._-")
        if fmt not in ("json", "md"):
            raise ApiError(400, "bad_format", "format 只能是 json 或 md")

        def do_export():
            info = self.registry.speakers.get(speaker_id)
            adapter = self._get_everos_adapter()
            episodes, profiles, error = [], [], None
            if adapter is not None:
                try:
                    episodes = adapter.get_all(
                        speaker_id, "episode")["items"]
                    profiles = adapter.get_all(
                        speaker_id, "profile")["items"]
                except EverOSError as e:
                    error = str(e)
            queue_rows = self.write_queue.rows_for_speaker(speaker_id)
            bundle = {
                "speaker_id": speaker_id,
                "speaker": self._speaker_public(speaker_id, info)
                if info else None,
                "exported_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "everos_configured": adapter is not None,
                "episodes": episodes,
                "profiles": profiles,
                "local_queue_rows": queue_rows,
                "counts": {"episodes": len(episodes),
                           "profiles": len(profiles),
                           "local_queue_rows": len(queue_rows)},
                "note": "atomic facts 无法单独导出（EverOS get 不支持"
                        "该类型）；episode 内含合并内容",
            }
            if error:
                bundle["everos_error"] = error
            if fmt == "json":
                return bundle
            lines = [f"# 记忆导出：{speaker_id}", "",
                     f"- 导出时间：{bundle['exported_at']}",
                     f"- episode {len(episodes)} 条 / profile "
                     f"{len(profiles)} 条 / 本地队列原文 "
                     f"{len(queue_rows)} 条", ""]
            if error:
                lines += [f"> EverOS 读取失败：{error}", ""]
            lines.append("## 画像 profile")
            lines += [f"- {json.dumps(p, ensure_ascii=False)}"
                      for p in profiles] or ["（无）"]
            lines += ["", "## 记忆 episode"]
            for ep in episodes:
                text = ep.get("episode") or ep.get("summary") \
                    or ep.get("content") or json.dumps(
                        ep, ensure_ascii=False) if isinstance(ep, dict) \
                    else str(ep)
                lines.append(f"- {text}")
            if not episodes:
                lines.append("（无）")
            lines += ["", "## 本地队列原文"]
            lines += [f"- [{r['status']}] {r['text']}"
                      for r in queue_rows] or ["（无）"]
            return "\n".join(lines) + "\n"
        return self._run_gated(do_export)

    def retention_status(self):
        return {"retention_days": self.cfg.retention_days,
                "enabled": bool(self.cfg.retention_days
                                and self.cfg.retention_days > 0),
                "check_interval_s": self.cfg.retention_check_interval_s,
                "last_run": self._retention_last}

    def run_retention(self, fields=None):
        """清理超期 episode（手动触发或定时任务共用）。

        days 缺省用配置 RETENTION_DAYS；dry_run=true 只计数不删；
        真删必须 confirm=true。画像不自动删，只在报告里计数。
        只扫已注册说话人（孤儿 user_id 用删人接口清）。
        """
        fields = fields or {}
        raw_days = fields.get("days", self.cfg.retention_days)
        try:
            days = float(raw_days)
        except (TypeError, ValueError):
            raise ApiError(400, "bad_retention_days", "days 需为数字")
        if days <= 0:
            raise ApiError(400, "retention_not_configured",
                           "保留期限未配置：传 days 或设 RETENTION_DAYS")
        dry_run = fields.get("dry_run") in (True, "true", "1", 1)
        if not dry_run and fields.get("confirm") not in (
                True, "true", "1", 1):
            raise ApiError(400, "confirmation_required",
                           "保留期限清理不可逆：请传 confirm=true，"
                           "或 dry_run=true 先看计数")

        def do_run():
            adapter = self._get_everos_adapter()
            cutoff_ms = int((time.time() - days * 86400) * 1000)
            report = {"retention_days": days, "dry_run": dry_run,
                      "cutoff_ms": cutoff_ms,
                      "everos_configured": adapter is not None,
                      "speakers": {}, "expired_episodes": 0,
                      "deleted_episodes": 0, "profiles_kept": 0,
                      "errors": []}
            if adapter is None:
                report["errors"].append("EverOS 未配置，未清理")
                self._retention_last = report
                return report
            for sid in sorted(self.registry.speakers):
                try:
                    episodes = adapter.get_all(sid, "episode")["items"]
                    profiles = adapter.get_all(sid, "profile")["items"]
                except EverOSError as e:
                    report["errors"].append(f"{sid}: {e}")
                    continue
                expired = [ep for ep in episodes
                           if (self._episode_ts_ms(ep) or 0) < cutoff_ms
                           and self._episode_ts_ms(ep) is not None]
                ids = [ep.get("id") or ep.get("memory_id")
                       for ep in expired if isinstance(ep, dict)]
                ids = [i for i in ids if i]
                deleted = 0
                if ids and not dry_run:
                    try:
                        deleted = adapter.delete_by_ids(
                            ids, user_id=sid)["deleted"]
                    except EverOSError as e:
                        report["errors"].append(f"{sid} delete: {e}")
                report["speakers"][sid] = {
                    "episodes": len(episodes),
                    "expired": len(expired),
                    "expired_with_id": len(ids),
                    "deleted": deleted,
                    "profiles_kept": len(profiles)}
                report["expired_episodes"] += len(expired)
                report["deleted_episodes"] += deleted
                report["profiles_kept"] += len(profiles)
            self._retention_last = report
            return report
        return self._run_gated(do_run)

    def _retention_loop(self):
        while not self._retention_stop.wait(
                self.cfg.retention_check_interval_s):
            try:
                self.run_retention({"confirm": True})
            except Exception as e:  # never kill the loop silently
                print(f"[retention] run failed: {e!r}",
                      file=sys.stderr, flush=True)

    # -- Handoff: per-speaker memory summary as Markdown --------------------
    def handoff(self, fields):
        """POST /api/handoff: {speaker_ids: [...], query?: str}.

        Summarizes each speaker's EverOS memories (search when query
        given, else get) into a Markdown handoff. Personal memories
        only -- no team knowledge base / agent-case source is wired,
        and the document says so instead of pretending otherwise.
        """
        fields = fields or {}
        raw = fields.get("speaker_ids") or fields.get("speaker_id") or []
        if isinstance(raw, str):
            speaker_ids = [x.strip() for x in raw.split(",") if x.strip()]
        elif isinstance(raw, list):
            speaker_ids = [str(x).strip() for x in raw if str(x).strip()]
        else:
            speaker_ids = []
        if not speaker_ids:
            raise ApiError(400, "missing_speaker_ids",
                           "需提供 speaker_ids 列表")
        if len(speaker_ids) > 20:
            raise ApiError(400, "too_many_speakers",
                           "speaker_ids 最多 20 个")
        query = (fields.get("query") or "").strip() or None
        adapter = self._get_everos_adapter()
        if adapter is None:
            return {"enabled": False,
                    "reason": "EVEROS_API_KEY 未设置，交接单未启用",
                    "markdown": None, "speakers": []}
        sections, summaries = [], []
        for sid in speaker_ids:
            info = self.registry.speakers.get(sid) or {}
            name = info.get("name") or sid
            try:
                if query:
                    result = adapter.search_memory(sid, query,
                                                   method="hybrid", top_k=10)
                else:
                    result = adapter.get_memories(sid, page_size=20)
                evidence = extract_evidence(result, limit=20)
                error = None
            except EverOSError as e:
                evidence, error = [], str(e)
            summaries.append({"speaker_id": sid, "name": name,
                              "evidence_count": len(evidence),
                              "error": error})
            lines = [f"## {name}（{sid}）", ""]
            if error:
                lines.append(f"> 记忆读取失败：{error}")
            elif not evidence:
                lines.append("（暂无相关记忆）")
            else:
                lines.append("### 要点")
                lines += [f"- {e['text']}" for e in evidence]
                lines += ["", "### 依据"]
                for e in evidence:
                    meta = []
                    if e.get("timestamp"):
                        meta.append(f"时间 {e['timestamp']}")
                    if e.get("score") is not None:
                        meta.append(f"相关度 {e['score']}")
                    suffix = f"（{'，'.join(meta)}）" if meta else ""
                    lines.append(f"- {e['text']}{suffix}")
            sections.append("\n".join(lines))
        title = "# 交接单" + (f"：{query}" if query else "")
        markdown = "\n\n".join(
            [title, "> 由 sherpa_voice 按说话人汇总 EverOS 个人记忆生成；"
                    "团队知识库/Agent 案例暂无数据源，未包含。"]
            + sections) + "\n"
        return {"enabled": True, "query": query, "markdown": markdown,
                "speakers": summaries}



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

    def _send_download(self, status, body, content_type, filename,
                       request_id):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition",
                         f'attachment; filename="{filename}"')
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


    def _read_json_fields(self, max_bytes):
        body = self._read_body(max_bytes)
        if not body:
            return {}
        try:
            obj = json.loads(body.decode("utf-8"))
        except Exception:
            raise ApiError(400, "bad_json", "JSON 解析失败")
        if not isinstance(obj, dict):
            raise ApiError(400, "bad_json", "请求体需为 JSON 对象")
        return obj

    def _ask_dispatch(self, svc, small, stream=False):
        """Ask accepts multipart audio, JSON audio_base64, or JSON text."""
        ask = svc.ask_stream if stream else svc.ask
        ctype = self.headers.get("Content-Type", "")
        if ctype.startswith("multipart/form-data"):
            fields, audio = parse_request_audio(
                self, self._read_body(small), small)
            return ask(fields, audio)
        obj = self._read_json_fields(small)
        if obj.get("audio_base64"):
            try:
                audio = base64.b64decode(obj.pop("audio_base64"),
                                         validate=True)
            except (binascii.Error, ValueError):
                raise ApiError(400, "bad_base64",
                               "audio_base64 不是合法 base64")
            fields = {k: (str(v).lower() if isinstance(v, bool) else str(v))
                      for k, v in obj.items() if v is not None}
            return ask(fields, audio)
        return ask(obj, None)

    def _send_sse(self, events, request_id):
        """SSE 流式响应：逐事件 flush；返回总字节数（日志用）。"""
        events = iter(events)
        first = next(events, None)  # prepare errors raise pre-headers
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Request-Id", request_id)
        self.end_headers()
        size = 0
        try:
            stream = ([first] if first is not None else [])
            for event, data in _iter_chain(stream, events):
                chunk = (f"event: {event}\n"
                         f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                         ).encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
                size += len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client went away mid-stream
        except Exception as e:  # headers sent: report as SSE error event
            print(f"[service] sse error: {e!r}", file=sys.stderr,
                  flush=True)
            try:
                chunk = ("event: error\n"
                         "data: {\"error\": {\"code\": \"internal_error\", "
                         "\"message\": \"服务器内部错误\"}}\n\n"
                         ).encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
                size += len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass
        return size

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
        if path == "/api/write_queue" and method == "GET":
            from urllib.parse import parse_qs
            qs = parse_qs(urlparse(self.path).query)
            status = (qs.get("status") or [None])[0]
            if status not in (None, "pending", "processing",
                              "done", "dead"):
                raise ApiError(400, "bad_status",
                               "status 只能是 pending/processing/done/dead")
            try:
                limit = int((qs.get("limit") or ["20"])[0])
            except ValueError:
                raise ApiError(400, "bad_limit", "limit 需为整数")
            return 200, svc.write_queue_status(status, limit)
        if path == "/api/guests" and method == "GET":
            return 200, svc.list_guests()
        if path.startswith("/api/guests/") and method == "DELETE":
            guest_id = unquote(path[len("/api/guests/"):])
            if "/" in guest_id or not guest_id:
                raise ApiError(404, "not_found", f"未知路径 {path}")
            return 200, svc.delete_guest(guest_id)
        if path.startswith("/api/guests/") and path.endswith("/claim") \
                and method == "POST":
            guest_id = unquote(path[len("/api/guests/"):-len("/claim")])
            if "/" in guest_id or not guest_id:
                raise ApiError(404, "not_found", f"未知路径 {path}")
            return 200, svc.claim_guest(
                guest_id, self._read_json_fields(small))
        if path == "/api/governance/retention" and method == "GET":
            return 200, svc.retention_status()
        if path == "/api/governance/retention/run" and method == "POST":
            return 200, svc.run_retention(self._read_json_fields(small))
        if path == "/api/governance/delete_person" and method == "POST":
            fields = self._read_json_fields(small)
            speaker_id = str(fields.get("speaker_id") or "").strip()
            return 200, svc.delete_person(speaker_id, fields)
        if path.startswith("/api/speakers/") and method == "GET" \
                and path.endswith("/export"):
            from urllib.parse import parse_qs
            speaker_id = unquote(
                path[len("/api/speakers/"):-len("/export")])
            if "/" in speaker_id or not speaker_id:
                raise ApiError(404, "not_found", f"未知路径 {path}")
            fmt = (parse_qs(urlparse(self.path).query).get("format")
                   or ["json"])[0]
            result = svc.export_speaker(speaker_id, fmt)
            if fmt == "md":
                return 200, ("__download__", result.encode("utf-8"),
                             "text/markdown; charset=utf-8",
                             f"{speaker_id}-memory-export.md")
            body = json.dumps(result, ensure_ascii=False,
                              indent=2).encode("utf-8")
            return 200, ("__download__", body,
                         "application/json; charset=utf-8",
                         f"{speaker_id}-memory-export.json")
        if path.startswith("/api/speakers/") and method == "DELETE" \
                and path.endswith("/memory"):
            from urllib.parse import parse_qs
            speaker_id = unquote(
                path[len("/api/speakers/"):-len("/memory")])
            if "/" in speaker_id or not speaker_id:
                raise ApiError(404, "not_found", f"未知路径 {path}")
            qs = parse_qs(urlparse(self.path).query)
            fields = {k: v[0] for k, v in qs.items()}
            return 200, svc.delete_person(speaker_id, fields)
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
        if method == "POST" and path == "/api/ask":
            return 200, self._ask_dispatch(svc, small)
        if method == "POST" and path == "/api/ask/stream":
            return 200, ("__sse__", self._ask_dispatch(svc, small,
                                                       stream=True))
        if method == "POST" and path == "/api/handoff":
            return 200, svc.handoff(self._read_json_fields(small))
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
            elif isinstance(obj, tuple) and obj and obj[0] == "__sse__":
                size = self._send_sse(obj[1], request_id)
            elif isinstance(obj, tuple) and obj \
                    and obj[0] == "__download__":
                size = self._send_download(status, obj[1], obj[2], obj[3],
                                           request_id)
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
