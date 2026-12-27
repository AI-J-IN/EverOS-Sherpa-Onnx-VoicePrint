#!/usr/bin/env python3
"""LLM 综合回复单元测试：本地 mock HTTP 服务（OpenAI 兼容端点）。

覆盖：成功综合、HTTP 500 回退、连接失败回退、未配置回退、
无证据不调 LLM、证据抽取（嵌套/去重/时间/分数）。
无真实 LLM 端点时用此脚本验证请求与回退路径。

  .venv/bin/python sherpa_voice/tests/reply_mock.py
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# import replies.py directly (stdlib-only) so this runs in CI without
# sherpa-onnx/models: package __init__ pulls the inference engine.
for _cand in (Path(__file__).resolve().parents[1],
              Path(__file__).resolve().parents[1] / "sherpa_voice"):
    if (_cand / "replies.py").exists():
        sys.path.insert(0, str(_cand))
        break
from replies import (  # noqa: E402
    LLMReplyClient, LLMStreamError, build_answer, extract_evidence,
    gate_evidence, NO_MEMORY_ANSWER)

FAILURES = []
SEEN = {}


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        FAILURES.append(label)


class MockLLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(
            int(self.headers["Content-Length"])))
        SEEN["path"] = self.path
        SEEN["auth"] = self.headers.get("Authorization")
        SEEN["model"] = body.get("model")
        SEEN["prompt"] = body["messages"][0]["content"]
        SEEN["stream"] = bool(body.get("stream"))
        SEEN["max_tokens"] = body.get("max_tokens")
        if body.get("model") == "fail-model":
            self.send_response(500)
            payload = b'{"error":"boom"}'
        elif body.get("stream"):
            self.send_response(200)
            parts = ["你的空调偏好", "是二十一度，", "平时喝无糖黑咖啡。"]
            lines = ["data: " + json.dumps(
                {"choices": [{"delta": {"reasoning_content": "想一想"}}]},
                ensure_ascii=False)]
            lines += ["data: " + json.dumps(
                {"choices": [{"delta": {"content": part}}]},
                ensure_ascii=False) for part in parts]
            lines.append("data: [DONE]")
            payload = ("\n\n".join(lines) + "\n\n").encode()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        else:
            self.send_response(200)
            payload = json.dumps({"choices": [{"message": {
                "content": "你的空调偏好是二十一度。"}}]}).encode()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    evidence = [
        {"text": "空调偏好二十一度", "timestamp": 1, "score": 0.9},
        {"text": "平时喝无糖黑咖啡", "timestamp": 2, "score": 0.8},
    ]

    client = LLMReplyClient(base_url=base, model="mock-model",
                            api_key="test-key-not-real")
    answer, source = build_answer("我空调喜欢多少度？", evidence,
                                  llm_client=client,
                                  previous_question="我平时喝什么？",
                                  speaker_name="小丽")
    check("llm synthesis", source == "llm" and "二十一度" in answer,
          f"source={source} answer={answer}")
    check("llm request shape",
          SEEN["path"] == "/v1/chat/completions"
          and SEEN["auth"] == "Bearer test-key-not-real"
          and SEEN["model"] == "mock-model"
          and "空调偏好二十一度" in SEEN["prompt"]
          and "我平时喝什么" in SEEN["prompt"],
          f"path={SEEN.get('path')}")

    failing = LLMReplyClient(base_url=base, model="fail-model")
    answer, source = build_answer("我空调喜欢多少度？", evidence,
                                  llm_client=failing)
    check("llm http500 fallback", source == "summary"
          and "空调偏好二十一度" in answer, f"source={source}")

    dead = LLMReplyClient(base_url="http://127.0.0.1:9/v1",
                          model="mock-model", timeout=2)
    answer, source = build_answer("我空调喜欢多少度？", evidence,
                                  llm_client=dead)
    check("llm conn-fail fallback", source == "summary",
          f"source={source}")

    answer, source = build_answer("我空调喜欢多少度？", evidence,
                                  llm_client=None)
    check("no llm summary", source == "summary"
          and answer.startswith("根据你的记忆"), f"source={source}")

    answer, source = build_answer("我养了什么宠物？", [],
                                  llm_client=client)
    check("no evidence no llm", source == "none"
          and answer == NO_MEMORY_ANSWER, f"source={source}")

    # hard gate: all evidence below 0.15 -> gated refusal, LLM untouched
    SEEN.clear()
    low = [{"text": "空调偏好二十一度", "timestamp": 1, "score": 0.063},
           {"text": "负责崩溃率", "timestamp": 2, "score": 0.041}]
    answer, source = build_answer("我的护照号码是多少？", low,
                                  llm_client=client)
    check("evidence hard gate", source == "gated"
          and answer == NO_MEMORY_ANSWER and "prompt" not in SEEN,
          f"source={source}")
    kept, gated_out, top = gate_evidence(
        [{"text": "a", "score": 0.626}, {"text": "b", "score": 0.045},
         {"text": "c", "score": None}])
    check("gate filters low, keeps unscored",
          [e["text"] for e in kept] == ["a", "c"] and gated_out == 1
          and top == 0.626, f"kept={kept} gated_out={gated_out}")
    answer, source = build_answer(
        "我空调喜欢多少度？",
        [{"text": "空调偏好二十一度", "timestamp": 1, "score": 0.318}],
        llm_client=None)
    check("hit above gate passes", source == "summary"
          and "二十一度" in answer, f"source={source}")

    ev = extract_evidence({"data": {"episodes": [
        {"episode": "事实一", "timestamp": 111, "score": 0.9,
         "summary": "不应重复计数"},
        {"summary": "事实二"},
        {"episode": "事实一"},
        {"atomic_facts": ["事实三", "事实四"]},
    ]}})
    check("evidence extract", [e["text"] for e in ev] ==
          ["事实一", "事实二", "事实三", "事实四"]
          and ev[0]["timestamp"] == 111 and ev[0]["score"] == 0.9,
          f"{ev}")

    # streaming: deltas in order, reasoning not emitted, params sent
    deltas = list(client.generate_stream("我空调喜欢多少度？", evidence))
    check("llm stream deltas",
          deltas == ["你的空调偏好", "是二十一度，", "平时喝无糖黑咖啡。"]
          and SEEN.get("stream") is True
          and SEEN.get("max_tokens") == 200,
          f"deltas={deltas} max_tokens={SEEN.get('max_tokens')}")
    try:
        list(failing.generate_stream("我空调喜欢多少度？", evidence))
        stream_err = False
    except LLMStreamError:
        stream_err = True
    check("llm stream http500 raises", stream_err)
    check("llm stream no evidence empty",
          list(client.generate_stream("q", [])) == [])

    server.shutdown()
    print("FAILURES:", FAILURES or "none")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
