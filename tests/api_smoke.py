#!/usr/bin/env python3
"""End-to-end API smoke test against a running sherpa_voice service.

Assumes a FRESH registry (visitor case needs Maya unregistered), e.g.:
  SHERPA_VOICE_TOKEN=test-token sherpa_voice/run_service.sh --port 18766 \
      --registry /tmp/api_registry.json --data-dir /tmp/api_data --log off
  .venv/bin/python sherpa_voice/tests/api_smoke.py \
      --base http://127.0.0.1:18766 --token test-token

Registers A/B, then: health, quality gate reject, solo, dual mix,
long audio, visitor, duplicate, oversize, bad format, unauthorized,
delete. Prints one line per case with status + elapsed; exits nonzero
on any failed expectation. Cleans up its speakers at the end.
"""
import argparse
import base64
import io
import wave
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
FAILURES = []


def multipart(fields, file_field, filename, data):
    boundary = "----sherpa" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                     f'name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{file_field}"; filename="{filename}"\r\n'
                 "Content-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class Client:
    def __init__(self, base, token=None):
        self.base, self.token = base.rstrip("/"), token

    def call(self, method, path, body=None, ctype=None, auth=True):
        req = urllib.request.Request(self.base + path, data=body,
                                     method=method)
        if ctype:
            req.add_header("Content-Type", ctype)
        if auth and self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.status, json.loads(resp.read()), \
                    time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read()), time.perf_counter() - t0

    def call_sse(self, path, body, ctype="application/json"):
        """POST and collect SSE events [(event, data_dict), ...]."""
        req = urllib.request.Request(self.base + path, data=body,
                                     method="POST")
        req.add_header("Content-Type", ctype)
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        t0 = time.perf_counter()
        events = []
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                status, event = resp.status, None
                while True:
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        events.append((event, json.loads(line[5:].strip())))
            return status, events, time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            return e.code, [], time.perf_counter() - t0

    def upload(self, path, fields, wav_path):
        body, ctype = multipart(fields, "audio", Path(wav_path).name,
                                Path(wav_path).read_bytes())
        return self.call("POST", path, body, ctype)


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        FAILURES.append(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8766")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    c = Client(args.base, args.token)

    # demo page (static HTML, public; API still enforces auth)
    try:
        with urllib.request.urlopen(args.base.rstrip("/") + "/",
                                    timeout=30) as resp:
            page = resp.read().decode("utf-8", "replace")
            page_st, page_ct = resp.status, resp.headers.get_content_type()
    except urllib.error.HTTPError as e:
        page, page_st, page_ct = "", e.code, ""
    check("demo page", page_st == 200 and page_ct == "text/html"
          and "sherpa_voice" in page and "getUserMedia" in page,
          f"{page_st} {page_ct} {len(page)}B")

    st, r, dt = c.call("GET", "/health", auth=False)
    check("health", st == 200 and r["models_ready"],
          f"{st} {dt:.2f}s speakers={r.get('registered_speakers')}")

    if args.token:
        st, r, dt = c.call("GET", "/api/speakers", auth=False)
        check("unauthorized", st == 401, f"{st} code={r['error']['code']}")

    st, r, dt = c.upload("/api/quality", {},
                         BASE / "results/factor_tests/audio/"
                                "g3_f8_enroll_A_male_noise_snr10db.wav")
    check("quality rejects noisy", st == 200 and not r["passed"],
          f"{st} {dt:.2f}s rejects={[x['code'] for x in r['rejects']]}")

    for sid, enroll, sex in [("apiA", "aishell/A_enroll.wav", "male"),
                             ("apiB", "aishell/B_enroll.wav", "female")]:
        st, r, dt = c.upload("/api/register",
                             {"speaker_id": sid, "name": sid, "sex": sex},
                             BASE / enroll)
        check(f"register {sid}", st == 201 and r["registered"],
              f"{st} {dt:.2f}s")

    st, r, dt = c.upload("/api/register", {"speaker_id": "apiA"},
                         BASE / "aishell/A_enroll.wav")
    check("duplicate register 409", st == 409, f"{st}")

    # multi-reference: append a second utterance to apiA
    st, r, dt = c.upload("/api/register",
                         {"speaker_id": "apiA", "append": "true"},
                         BASE / "aishell/A_test.wav")
    check("append reference", st == 200 and r.get("appended")
          and r.get("reference_count") == 2
          and r["speaker"].get("reference_count") == 2,
          f"{st} {dt:.2f}s refs={r.get('reference_count')}")

    st, r, dt = c.upload(
        "/api/register", {"speaker_id": "apiNoisy"},
        BASE / "results/factor_tests/audio/g3_f8_enroll_A_male_noise_snr10db.wav")
    check("register quality gate 422", st == 422
          and r["error"]["code"] == "quality_gate_rejected", f"{st}")

    st, r, dt = c.call("GET", "/api/speakers")
    ids = [s["speaker_id"] for s in r["speakers"]]
    check("list speakers", st == 200 and ids == ["apiA", "apiB"]
          and all("embedding" not in s for s in r["speakers"]),
          f"{st} {ids}")

    st, r, dt = c.upload("/api/utterance", {}, BASE / "aishell/A_test.wav")
    tr = r["tracks"][0] if r.get("tracks") else {}
    check("solo utterance", st == 200 and r["path"] == "single"
          and tr.get("speaker_id") == "apiA" and r["memory_eligible"],
          f"{st} {dt:.2f}s path={r.get('path')} text={tr.get('text')}")

    st, r, dt = c.upload("/api/utterance", {}, BASE / "aishell/mix_AB_0dB.wav")
    got = sorted(t["speaker_id"] for t in r.get("tracks", []))
    check("dual mix utterance", st == 200 and got == ["apiA", "apiB"],
          f"{st} {dt:.2f}s path={r.get('path')} tracks={got} "
          f"rtf={r.get('rtf')}")

    # eligible gate: enrolled A followed by 3s of unregistered Maya in
    # one segment must not be memory-eligible (unregistered voice)
    def wav_frames(path):
        with wave.open(str(path), "rb") as w:
            return w.getparams(), w.readframes(w.getnframes())
    params, frames_a = wav_frames(BASE / "aishell/A_test.wav")
    _, frames_m = wav_frames(BASE / "demo_wav/voxlock-v1-room-maya.wav")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams(params)
        w.writeframes(frames_a + frames_m[:48000 * params.sampwidth])
    body, ctype = multipart({}, "audio", "contaminated.wav", buf.getvalue())
    st, r, dt = c.call("POST", "/api/utterance", body, ctype)
    check("eligible gate blocks unregistered contamination",
          st == 200 and not r["memory_eligible"]
          and r.get("degraded_reason") == "unregistered_voice",
          f"{st} {dt:.2f}s path={r.get('path')} "
          f"reason={r.get('degraded_reason')} "
          f"gate={(r.get('eligible_gate') or {}).get('reasons')}")

    # base64 JSON variant
    payload = json.dumps({"audio_base64": base64.b64encode(
        (BASE / "aishell/B_test.wav").read_bytes()).decode()}).encode()
    st, r, dt = c.call("POST", "/api/utterance", payload, "application/json")
    tr = r["tracks"][0] if r.get("tracks") else {}
    check("base64 utterance", st == 200 and tr.get("speaker_id") == "apiB",
          f"{st} {dt:.2f}s text={tr.get('text')}")

    # WebM/Opus 32kbps upload (demo page recording format): server
    # decodes via ffmpeg pipe; volume ~1/8 of WAV, recognition intact.
    if shutil.which("ffmpeg"):
        for src, want in [("aishell/B_test.wav", ["apiB"]),
                          ("aishell/mix_AB_0dB.wav", ["apiA", "apiB"])]:
            wav = (BASE / src).read_bytes()
            webm = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "pipe:0", "-c:a", "libopus",
                 "-b:a", "32k", "-ac", "1", "-ar", "16000",
                 "-f", "webm", "pipe:1"],
                input=wav, capture_output=True).stdout
            body, ctype = multipart({}, "audio", "utterance.webm", webm)
            st, r, dt = c.call("POST", "/api/utterance", body, ctype)
            got = sorted(t["speaker_id"] for t in r.get("tracks", []))
            check(f"webm/opus 32k utterance {src}",
                  st == 200 and got == want
                  and len(webm) < len(wav) / 4,
                  f"{st} {dt:.2f}s tracks={got} webm={len(webm)}B "
                  f"wav={len(wav)}B ratio={len(webm)/len(wav):.3f}")
    else:
        print("SKIP webm/opus utterance (no ffmpeg)")

    st, r, dt = c.upload("/api/utterance", {},
                         BASE / "demo_wav/voxlock-v1-room-maya.wav")
    tr = r["tracks"][0] if r.get("tracks") else {}
    check("visitor", st == 200 and r["path"] == "visitor"
          and not r["memory_eligible"] and tr.get("guest_id"),
          f"{st} {dt:.2f}s raw={r.get('raw_scores')} "
          f"guest={tr.get('guest_id')}")

    st, r, dt = c.upload("/api/process_long", {},
                         BASE / "results/four_person/audio/mix4_staggered.wav")
    check("process_long staggered", st == 200 and len(r["segments"]) >= 2
          and r.get("segmentation_backend") in ("diarization", "vad")
          and len(r.get("timeline") or []) >= 2,
          f"{st} {dt:.2f}s backend={r.get('segmentation_backend')} "
          f"diarization={r.get('diarization')} "
          f"recognized={r.get('recognized_speaker_ids')} "
          f"segments={len(r.get('segments', []))} "
          f"timeline={[(e['label'], e['start_s']) for e in r.get('timeline', [])]}")

    # Long single dictation with one transient weak/noisy stretch
    # must stay eligible (eligible-gate persistence fix): A_test x4
    # with the second copy attenuated + noise (single low window)
    import struct as _struct
    def read_pcm(path):
        with wave.open(str(path), "rb") as w:
            return w.getparams(), _struct.unpack(
                f"<{w.getnframes()}h", w.readframes(w.getnframes()))
    _params, _a = read_pcm(BASE / "aishell/A_test.wav")
    import random as _random
    _rng = _random.Random(0)
    _weak = [int(v * 0.15 + _rng.gauss(0, 0.02) * 32767) for v in _a]
    _long = list(_a) + _weak + list(_a) + list(_a)
    _buf = io.BytesIO()
    with wave.open(_buf, "wb") as w:
        w.setparams(_params)
        w.writeframes(_struct.pack(f"<{len(_long)}h", *_long))
    _body, _ctype = multipart({}, "audio", "long_single.wav",
                              _buf.getvalue())
    st, r, dt = c.call("POST", "/api/utterance", _body, _ctype)
    check("long single transient low window not blocked",
          st == 200 and r.get("memory_eligible") is True
          and r.get("degraded_reason") != "unregistered_voice",
          f"{st} {dt:.2f}s path={r.get('path')} "
          f"gate={(r.get('eligible_gate') or {}).get('reasons')} "
          f"ignored={(r.get('eligible_gate') or {}).get('ignored_low_windows')}")

    # EverOS memory write (mock transport when service started with
    # SHERPA_VOICE_EVEROS_MOCK=1; without EverOS the eligible text
    # still lands in the local queue/cache and Ask answers from it)
    st, r, dt = c.upload("/api/utterance", {"write_memory": "true"},
                         BASE / "aishell/A_test.wav")
    mem = r.get("memory") or {}
    tr = r["tracks"][0] if r.get("tracks") else {}
    if mem.get("everos_configured"):
        # async write queue: enqueue returns immediately, worker
        # drains to (mock) EverOS in the background
        check("memory write solo queued (mock)", st == 200
              and mem.get("mode") == "async" and mem.get("queued") == 1
              and tr.get("memory_queued") is True
              and tr.get("memory_queue_id")
              and tr.get("memory_session_id") == "sherpa-apiA",
              f"{st} {dt:.2f}s memory={mem}")
        # Ask hits the local cache: the just-written original is
        # answerable before extraction (transcript mentions 产品线)
        payload = json.dumps({"speaker_id": "apiA",
                              "question": "产品线怎么应对利润率滑坡？"}).encode()
        st2, r2, dt2 = c.call("POST", "/api/ask", payload,
                              "application/json")
        local_ev = [e for e in (r2.get("evidence") or [])
                    if e.get("source") == "local_cache"]
        check("ask local cache hit (mock)", st2 == 200
              and r2.get("local_cache_used", 0) >= 1 and local_ev
              and "产品线" in local_ev[0]["text"] and r2.get("answer"),
              f"{st2} {dt2:.2f}s local={local_ev} "
              f"answer={r2.get('answer')}")
        st, r, dt = c.upload(
            "/api/utterance",
            {"write_memory": "true", "session_strategy": "shared",
             "session_id": "smoke-shared"},
            BASE / "aishell/mix_AB_0dB.wav")
        mem = r.get("memory") or {}
        check("memory write shared dual queued (mock)",
              st == 200 and mem.get("queued") == 2
              and mem.get("sessions") == ["smoke-shared"]
              and all(t.get("memory_queued") for t in r["tracks"]),
              f"{st} {dt:.2f}s memory={mem}")
        st, r, dt = c.upload("/api/utterance", {"write_memory": "true"},
                             BASE / "demo_wav/voxlock-v1-room-maya.wav")
        mem = r.get("memory") or {}
        check("memory write visitor skipped (mock)",
              st == 200 and mem.get("queued") == 0
              and not r["tracks"][0].get("memory_queued"),
              f"{st} memory={mem}")
        # sync mode still available per request
        st, r, dt = c.upload(
            "/api/utterance",
            {"write_memory": "true", "write_mode": "sync"},
            BASE / "aishell/B_test.wav")
        mem = r.get("memory") or {}
        check("memory write sync mode (mock)", st == 200
              and mem.get("mode") == "sync" and mem.get("written") == 1
              and r["tracks"][0].get("memory_written") is True,
              f"{st} {dt:.2f}s memory={mem}")
        # worker drains the queue; status endpoint reports it
        deadline = time.time() + 30
        q = {}
        while time.time() < deadline:
            st, q, dt = c.call("GET", "/api/write_queue")
            if q.get("pending", 1) == 0 and q.get("processing", 1) == 0:
                break
            time.sleep(0.2)
        check("write queue drained (mock)", st == 200
              and q.get("async") is True and q.get("done", 0) >= 3
              and q.get("dead", 1) == 0 and q.get("worker_running"),
              f"{st} pending={q.get('pending')} done={q.get('done')} "
              f"dead={q.get('dead')}")
        st, q, dt = c.call("GET", "/api/write_queue?status=dead")
        check("write queue dead filter", st == 200
              and q.get("recent") == [], f"{st} recent={q.get('recent')}")
        st, q, dt = c.call("GET", "/api/write_queue?status=bogus")
        check("write queue bad status 400", st == 400, f"{st}")
    else:
        check("memory write local queue without EverOS",
              st == 200 and mem.get("requested") and mem.get("enabled")
              and mem.get("everos_configured") is False
              and mem.get("mode") == "async" and mem.get("queued") == 1
              and tr.get("memory_queued") is True,
              f"{st} memory={mem}")
        # Ask answers from local cache immediately, no EverOS needed
        payload = json.dumps({"speaker_id": "apiA",
                              "question": "产品线怎么应对利润率滑坡？"}
                             ).encode()
        st2, r2, dt2 = c.call("POST", "/api/ask", payload,
                              "application/json")
        local_ev = [e for e in (r2.get("evidence") or [])
                    if e.get("source") == "local_cache"]
        check("ask local cache hit without EverOS",
              st2 == 200 and r2.get("enabled")
              and r2.get("local_cache_used", 0) >= 1 and local_ev
              and "产品线" in local_ev[0]["text"]
              and r2.get("answer"),
              f"{st2} {dt2:.2f}s local={local_ev} "
              f"answer={r2.get('answer')}")
        st, q, dt = c.call("GET", "/api/write_queue")
        check("write queue pending without EverOS (not dead)",
              st == 200 and q.get("pending", 0) >= 1
              and q.get("dead", 1) == 0,
              f"{st} pending={q.get('pending')} dead={q.get('dead')}")

    # Ask: memory retrieval Q&A (mock EverOS/LLM when service started
    # with SHERPA_VOICE_EVEROS_MOCK=1 / SHERPA_VOICE_REPLY_MOCK=1)
    payload = json.dumps({"speaker_id": "apiA",
                          "question": "我空调喜欢多少度？"}).encode()
    st, r, dt = c.call("POST", "/api/ask", payload, "application/json")
    if r.get("enabled"):
        check("ask text hit (mock)", st == 200 and not r["refused"]
              and r["speaker_id"] == "apiA" and r.get("answer")
              and len(r.get("evidence") or []) >= 1
              and r.get("answer_source") in ("llm", "summary"),
              f"{st} {dt:.2f}s source={r.get('answer_source')} "
              f"answer={r.get('answer')}")
        payload = json.dumps(
            {"speaker_id": "apiA", "question": "那咖啡呢？",
             "previous_question": "我空调喜欢多少度？"}).encode()
        st, r, dt = c.call("POST", "/api/ask", payload, "application/json")
        check("ask follow-up context (mock)", st == 200
              and r.get("previous_question") == "我空调喜欢多少度？"
              and r.get("answer"), f"{st} {dt:.2f}s")
        payload = json.dumps({"speaker_id": "apiA",
                              "question": "我的护照号码是多少？"}).encode()
        st, r, dt = c.call("POST", "/api/ask", payload, "application/json")
        check("ask evidence hard gate (mock)", st == 200
              and r.get("answer_source") == "gated"
              and r.get("answer") == "我还没有这条记忆。"
              and not r.get("evidence")
              and (r.get("evidence_gate") or {}).get("gated_out") == 1,
              f"{st} {dt:.2f}s gate={r.get('evidence_gate')}")
    else:
        check("ask disabled without key", st == 200
              and r.get("enabled") is False and r.get("answer") is None,
              f"{st} {r.get('reason')}")

    # Ask streaming (SSE): meta -> delta* -> done, deltas join to answer
    payload = json.dumps({"speaker_id": "apiA",
                          "question": "我空调喜欢多少度？"}).encode()
    st, events, dt = c.call_sse("/api/ask/stream", payload)
    kinds = [e for e, _ in events]
    deltas = "".join(d.get("text", "") for e, d in events if e == "delta")
    done = next((d for e, d in events if e == "done"), {})
    if done.get("enabled"):
        check("ask stream sse (mock)",
              st == 200 and kinds[0] == "meta" and kinds[-1] == "done"
              and "delta" in kinds and deltas == done.get("answer")
              and done.get("answer_source") in ("llm", "summary"),
              f"{st} {dt:.2f}s events={kinds} "
              f"source={done.get('answer_source')} "
              f"ttft={done.get('llm_ttft_s')}")
    else:
        check("ask stream disabled without key",
              st == 200 and kinds == ["meta", "done"]
              and done.get("enabled") is False,
              f"{st} events={kinds}")

    st, r, dt = c.upload("/api/ask", {}, BASE / "aishell/A_test.wav")
    check("ask audio routes speaker", st == 200
          and r.get("speaker_id") == "apiA" and not r.get("refused"),
          f"{st} {dt:.2f}s enabled={r.get('enabled')} "
          f"q={r.get('question')}")

    st, r, dt = c.upload("/api/ask", {},
                         BASE / "demo_wav/voxlock-v1-room-maya.wav")
    check("ask visitor refused", st == 200 and r.get("refused") is True
          and r.get("answer") is None and not r.get("evidence"),
          f"{st} {dt:.2f}s reason={r.get('reason')}")

    payload = json.dumps({"question": "我空调喜欢多少度？"}).encode()
    st, r, dt = c.call("POST", "/api/ask", payload, "application/json")
    check("ask text missing speaker 400", st == 400, f"{st}")
    payload = json.dumps({"speaker_id": "nobody",
                          "question": "我空调喜欢多少度？"}).encode()
    st, r, dt = c.call("POST", "/api/ask", payload, "application/json")
    check("ask unknown speaker 404", st == 404, f"{st}")

    # Handoff: per-speaker Markdown summary
    payload = json.dumps({"speaker_ids": ["apiA", "apiB"],
                          "query": "空调偏好"}).encode()
    st, r, dt = c.call("POST", "/api/handoff", payload, "application/json")
    if r.get("enabled"):
        md = r.get("markdown") or ""
        check("handoff markdown (mock)", st == 200
              and md.startswith("# 交接单") and "## apiA（apiA）" in md
              and "## apiB（apiB）" in md and "### 要点" in md
              and "### 依据" in md and "暂无数据源" in md,
              f"{st} {dt:.2f}s speakers={r.get('speakers')}")
    else:
        check("handoff disabled without key", st == 200
              and r.get("enabled") is False and r.get("markdown") is None,
              f"{st} {r.get('reason')}")
    payload = json.dumps({"speaker_ids": []}).encode()
    st, r, dt = c.call("POST", "/api/handoff", payload, "application/json")
    check("handoff empty 400", st == 400, f"{st}")

    # Guests: visitor utterances above were stashed; claim binds them
    st, r, dt = c.call("GET", "/api/guests")
    guests = r.get("guests") or []
    # diarization long-audio path also stashes unregistered clusters as
    # separate guests, so count is >=1 (visitor utterance + long audio)
    check("list guests", st == 200 and len(guests) >= 1
          and guests[0]["utterance_count"] >= 1
          and "embedding" not in guests[0],
          f"{st} guests={[(g['guest_id'], g['utterance_count']) for g in guests]}")
    guest_id = guests[0]["guest_id"] if guests else "guest-none"
    payload = json.dumps({"speaker_id": "apiMaya", "name": "Maya",
                          "sex": "female", "write_memory": True}).encode()
    st, r, dt = c.call("POST", f"/api/guests/{guest_id}/claim",
                       payload, "application/json")
    mem = r.get("memory") or {}
    check("claim guest new speaker", st == 200 and r.get("claimed")
          and r.get("created_speaker") and r.get("utterances")
          and (mem.get("queued", 0) + mem.get("written", 0)) >= 1,
          f"{st} {dt:.2f}s memory={mem}")
    st, r, dt = c.call("GET", "/api/guests")
    check("guest gone after claim", st == 200
          and r.get("count") == len(guests) - 1,
          f"{st} count={r.get('count')}")
    st, r, dt = c.call("POST", f"/api/guests/{guest_id}/claim",
                       payload, "application/json")
    check("claim missing guest 404", st == 404, f"{st}")
    # claimed speaker is now recognized (no longer a visitor)
    st, r, dt = c.upload("/api/utterance", {},
                         BASE / "demo_wav/voxlock-v1-room-maya.wav")
    tr = r["tracks"][0] if r.get("tracks") else {}
    check("claimed speaker recognized", st == 200
          and tr.get("speaker_id") == "apiMaya",
          f"{st} {dt:.2f}s path={r.get('path')} track={tr.get('speaker_id')}")
    # delete-guest path with a fresh stranger
    st, r, dt = c.upload("/api/utterance", {},
                         BASE / "audio_v2/aishell_S0739_stranger.wav")
    tr = r["tracks"][0] if r.get("tracks") else {}
    stranger_guest = tr.get("guest_id")
    check("stranger stashed as guest", st == 200 and bool(stranger_guest),
          f"{st} path={r.get('path')} guest={stranger_guest}")
    if stranger_guest:
        st, r, dt = c.call("DELETE", f"/api/guests/{stranger_guest}")
        check("delete guest", st == 200 and r.get("deleted"), f"{st}")
        st, r, dt = c.call("DELETE", f"/api/guests/{stranger_guest}")
        check("delete missing guest 404", st == 404, f"{st}")

    # Data governance: export / retention / delete-person (mock EverOS)
    st, r, dt = c.call("GET", "/api/speakers/apiA/export?format=json")
    counts = r.get("counts") or {}
    check("export json", st == 200 and r.get("speaker_id") == "apiA"
          and counts.get("episodes", 0) >= 1
          and "local_queue_rows" in r,
          f"{st} counts={counts}")
    req = urllib.request.Request(
        c.base + "/api/speakers/apiA/export?format=md", method="GET")
    if c.token:
        req.add_header("Authorization", f"Bearer {c.token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            md = resp.read().decode("utf-8")
            md_st, md_disp = resp.status, resp.headers.get(
                "Content-Disposition", "")
    except urllib.error.HTTPError as e:
        md, md_st, md_disp = "", e.code, ""
    check("export markdown download", md_st == 200
          and md.startswith("# 记忆导出：apiA")
          and "attachment" in md_disp, f"{md_st} {md_disp}")
    st, r, dt = c.call("GET", "/api/governance/retention")
    check("retention status", st == 200 and "retention_days" in r,
          f"{st} {r}")
    payload = json.dumps({"days": 365, "dry_run": True}).encode()
    st, r, dt = c.call("POST", "/api/governance/retention/run",
                       payload, "application/json")
    check("retention dry run counts expired", st == 200
          and r.get("dry_run") is True
          and r.get("deleted_episodes") == 0
          and (not r.get("everos_configured")
               or r.get("expired_episodes", 0) >= 1),
          f"{st} expired={r.get('expired_episodes')}")
    payload = json.dumps({"days": 365}).encode()
    st, r, dt = c.call("POST", "/api/governance/retention/run",
                       payload, "application/json")
    check("retention run needs confirm", st == 400, f"{st}")
    payload = json.dumps({"days": 365, "confirm": True}).encode()
    st, r, dt = c.call("POST", "/api/governance/retention/run",
                       payload, "application/json")
    check("retention run deletes expired, keeps profile", st == 200
          and (not r.get("everos_configured")
               or (r.get("deleted_episodes", 0) >= 1
                   and r.get("profiles_kept", 0) >= 1)),
          f"{st} deleted={r.get('deleted_episodes')} "
          f"profiles={r.get('profiles_kept')}")
    payload = json.dumps({"speaker_id": "apiMaya"}).encode()
    st, r, dt = c.call("POST", "/api/governance/delete_person",
                       payload, "application/json")
    check("delete person needs confirm", st == 400, f"{st}")
    payload = json.dumps({"speaker_id": "apiMaya",
                          "confirm_speaker_id": "apiMaya"}).encode()
    st, r, dt = c.call("POST", "/api/governance/delete_person",
                       payload, "application/json")
    counts = r.get("counts") or {}
    check("delete person full chain", st == 200 and r.get("deleted")
          and counts.get("registered") is True
          and counts.get("reference_files_removed", 0) >= 1
          and "queue_rows_deleted" in counts
          and "everos_deleted" in counts,
          f"{st} counts={counts}")
    st, r, dt = c.call("GET", "/api/speakers")
    ids = [s["speaker_id"] for s in r.get("speakers") or []]
    check("deleted person gone from registry", "apiMaya" not in ids,
          f"ids={ids}")

    body, ctype = multipart({}, "audio", "big.wav", b"\0" * 11_000_000)
    st, r, dt = c.call("POST", "/api/utterance", body, ctype)
    check("oversize 413", st == 413, f"{st} code={r['error']['code']}")

    body, ctype = multipart({}, "audio", "junk.wav", b"not audio at all")
    st, r, dt = c.call("POST", "/api/utterance", body, ctype)
    check("bad format 415", st == 415, f"{st} code={r['error']['code']}")

    for sid in ("apiA", "apiB"):
        st, r, dt = c.call("DELETE", f"/api/speakers/{sid}")
        check(f"delete {sid}", st == 200 and r["deleted"]
              and r.get("reference_files_removed", 0) >= (2 if sid == "apiA" else 1),
              f"{st} refs_removed={r.get('reference_files_removed')}")
    st, r, dt = c.call("DELETE", "/api/speakers/apiA")
    check("delete missing 404", st == 404, f"{st}")

    print("FAILURES:", FAILURES or "none")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
