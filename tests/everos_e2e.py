"""语音端到端：叠音拆轨 -> EverOS 记忆写入 -> 按人召回验证。

链路：demo_wav 会议室叠音（6.77s）+ 座舱叠音（6.02s）
  -> sherpa_voice Orchestrator（probe 策略拆轨/声纹/ASR/memory_eligible）
  -> eligible 的轨按 per-user session 写 EverOS（共享 session 会互相
     可见，见 everos_shared_session.py 实测，故端到端用 per-user）
  -> flush -> 分别 search 验证召回与串话：
     Maya 应召回安卓崩溃率 + 空调 21 度；Jules 应召回安卓十四闪退
     + 空调 23 度；对方温度不应出现。数字双查（EverOS 抽取把中文
     数字归一成阿拉伯数字）。

key 来源：环境变量 EVEROS_API_KEY，或 stdin 第一行：
    echo '<key>' | .venv/bin/python tests/everos_e2e.py
注意必须用 venv python（sherpa_onnx 在 .venv 里），系统 python3 跑不了
语音部分。key 不进命令行参数、不写进结果 JSON。

--dry-run：语音部分真跑（真拆轨真转写），EverOS 部分用内存 mock
（per-user 隔离语义），自测脚本逻辑，不发真实请求。
结果写 sherpa_voice/EVEROS_E2E.json（dry-run 写 .dryrun.json），
含全链路耗时拆分。user_id/session_id 带 test_e2e 前缀+时间戳；
测完数据留在空间里，可用 delete/purge 清理。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from sherpa_voice import Engine, Orchestrator, Registry  # noqa: E402
from sherpa_voice.audio_utils import load_audio  # noqa: E402
from sherpa_voice.everos_adapter import (  # noqa: E402
    EverOSAdapter, EverOSError, episode_texts)

MIXES = [
    ("room_mix", "demo_wav/voxlock-v1-room-mix.wav"),
    ("drive_mix", "demo_wav/voxlock-v1-drive-mix.wav"),
]
NAMES = {"maya": "Maya", "jules": "Jules"}
# 数字判定双查：EverOS 抽取把中文数字归一成阿拉伯数字
NEEDLES = {
    "maya_work": ("崩溃率",),
    "jules_work": ("闪退",),
    "ac_maya": ("21", "二十一"),
    "ac_jules": ("23", "二十三"),
}
QUERIES = {
    "maya": [("work", "安卓崩溃率跟进", NEEDLES["maya_work"]),
             ("ac", "空调温度设置", NEEDLES["ac_maya"])],
    "jules": [("work", "安卓十四闪退跟进", NEEDLES["jules_work"]),
              ("ac", "空调温度设置", NEEDLES["ac_jules"])],
}


class FakeTransport:
    """内存 mock，per-user 隔离语义：search 只回该 user 自己写的消息，
    带说话人名字前缀（模拟抽取后的归属表述）。"""

    def __init__(self):
        self.messages = []  # (sender_id, sender_name, content)

    def __call__(self, method, url, headers, payload, timeout):
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("/memory/add"):
            for m in payload["messages"]:
                self.messages.append(
                    (m["sender_id"],
                     m.get("sender_name", m["sender_id"]), m["content"]))
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/flush"):
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/search"):
            eps = [{"episode": f"{name}说：{c}", "summary": f"{name}说：{c}"}
                   for sid, name, c in self.messages
                   if sid == payload["user_id"]]
            return 200, {"data": {"episodes": eps, "profiles": []}}
        return 404, {"error": "unknown path"}


def _any_needle(needles, texts):
    if isinstance(needles, str):
        needles = (needles,)
    return any(n in t for n in needles for t in texts)


def search_until(adapter, user_id, query, needles, timeout_s=60,
                 interval_s=5):
    """轮询 search 直到命中 needles 或超时（索引滞后抽取数秒）。"""
    started = time.time()
    last_texts, attempts = [], 0
    while True:
        attempts += 1
        result = adapter.search_memory(user_id, query, method="hybrid",
                                       top_k=10)
        last_texts = episode_texts(result)
        if _any_needle(needles, last_texts):
            break
        if time.time() - started >= timeout_s:
            break
        time.sleep(interval_s)
    return {"texts": last_texts, "attempts": attempts,
            "elapsed_s": round(time.time() - started, 3),
            "hit": _any_needle(needles, last_texts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--poll-timeout", type=int, default=60)
    args = ap.parse_args()

    if not os.environ.get("EVEROS_API_KEY") and not args.dry_run \
            and not sys.stdin.isatty():
        line = sys.stdin.readline().strip()
        if line:
            os.environ["EVEROS_API_KEY"] = line
    if args.dry_run:
        os.environ.setdefault("EVEROS_API_KEY", "dry-run-dummy")
        adapter = EverOSAdapter(transport=FakeTransport())
    else:
        if not os.environ.get("EVEROS_API_KEY"):
            print("缺 key：设 EVEROS_API_KEY 或 echo key | 本脚本",
                  file=sys.stderr)
            return 2
        adapter = EverOSAdapter(timeout=90)

    ts = int(time.time())
    users = {name: f"test_e2e_{name}_{ts}" for name in NAMES}
    sessions = {name: f"test_e2e_session_{name}_{ts}" for name in NAMES}
    steps, checks = [], {}
    voice, search_texts = {}, {}
    timings = {"voice_s": 0.0, "write_s": 0.0, "flush_s": 0.0,
               "search_s": 0.0}
    error = None
    total_t0 = time.time()

    def record(step, elapsed, detail=None):
        steps.append({"step": step, "elapsed_s": round(elapsed, 3),
                      "detail": detail})
        print(f"[{step}] {elapsed:.2f}s {detail or ''}")

    try:
        # ---- 1. 语音：两段叠音拆轨 ----
        t0 = time.time()
        engine = Engine()
        registry = Registry(
            Path(__file__).resolve().parents[1] / "sherpa_voice/registry.json")
        orch = Orchestrator(engine, registry)
        record("model_load", time.time() - t0,
               f"load_times={engine.load_times}")

        tracks = []  # (mix, speaker_name, track_dict, eligible)
        for mix_name, rel_path in MIXES:
            samples, sr = load_audio(BASE / rel_path)
            t0 = time.time()
            result = orch.process_segment(samples, sr)
            elapsed = time.time() - t0
            timings["voice_s"] += elapsed
            voice[mix_name] = {
                "path": result["path"], "degraded": result["degraded"],
                "memory_eligible": result["memory_eligible"],
                "duration_s": result["duration_s"],
                "elapsed_s": result["elapsed_s"], "rtf": result["rtf"],
                "raw_scores": result["raw_scores"],
                "speakers": [
                    {"speaker": sp["speaker"], "text": sp["text"],
                     "self_score": sp["self_score"],
                     "margin": sp["margin"]}
                    for sp in result["speakers"]],
            }
            record(f"voice_{mix_name}", elapsed,
                   f"path={result['path']} "
                   f"speakers={[sp['speaker'] for sp in result['speakers']]} "
                   f"eligible={result['memory_eligible']}")
            for sp in result["speakers"]:
                if sp["speaker"] in NAMES.values():
                    tracks.append((mix_name, sp, result["memory_eligible"]))

        recognized = {(m, sp["speaker"]) for m, sp, _ in tracks}
        checks["voice_recognized_both_mixes"] = recognized == {
            (m, n) for m, _ in MIXES for n in NAMES.values()}
        checks["voice_all_eligible"] = bool(tracks) and all(
            e for _, _, e in tracks)

        # ---- 2. 写入：eligible 轨按 per-user session ----
        base_ts = int(time.time() * 1000)
        written = 0
        for i, (mix_name, sp, eligible) in enumerate(tracks):
            key = sp["speaker"].lower()
            t0 = time.time()
            r = adapter.write_utterance(
                users[key], sp["text"], memory_eligible=eligible,
                session_id=sessions[key], sender_name=sp["speaker"],
                timestamp_ms=base_ts + i * 60_000)
            elapsed = time.time() - t0
            timings["write_s"] += elapsed
            written += bool(r["written"])
            record(f"write_{mix_name}_{key}", elapsed,
                   f"written={r['written']} text={sp['text'][:30]}")
        checks["all_eligible_written"] = (
            written == sum(1 for _, _, e in tracks if e) and written > 0)

        # ---- 3. flush ----
        for key in NAMES:
            t0 = time.time()
            adapter.flush(sessions[key])
            elapsed = time.time() - t0
            timings["flush_s"] += elapsed
            record(f"flush_{key}", elapsed)

        # ---- 4. 按人 search 验证召回 + 串话 ----
        results = {}
        for key, queries in QUERIES.items():
            for qkey, query, needles in queries:
                res = search_until(adapter, users[key], query, needles,
                                   args.poll_timeout)
                results[(key, qkey)] = res
                search_texts[f"{key}_{qkey}"] = res["texts"]
                timings["search_s"] += res["elapsed_s"]
                record(f"search_{key}_{qkey}", res["elapsed_s"],
                       f"hit={res['hit']} attempts={res['attempts']}")

        checks["maya_recall_crash_rate"] = results[("maya", "work")]["hit"]
        checks["maya_recall_ac_21"] = results[("maya", "ac")]["hit"]
        checks["jules_recall_flash"] = results[("jules", "work")]["hit"]
        checks["jules_recall_ac_23"] = results[("jules", "ac")]["hit"]
        # 串话：per-user session 下对方温度不应出现在自己空调结果里
        checks["no_crosstalk_maya"] = not _any_needle(
            NEEDLES["ac_jules"], results[("maya", "ac")]["texts"])
        checks["no_crosstalk_jules"] = not _any_needle(
            NEEDLES["ac_maya"], results[("jules", "ac")]["texts"])
    except EverOSError as e:
        error = {"message": str(e), "status": e.status, "body": e.body}
        print(f"ERROR: {e} status={e.status}", file=sys.stderr)

    timings = {k: round(v, 3) for k, v in timings.items()}
    timings["total_s"] = round(time.time() - total_t0, 3)
    passed = bool(checks) and all(checks.values()) and error is None
    result = {
        "dry_run": args.dry_run, "timestamp": ts,
        "users": users, "sessions": sessions,
        "voice": voice, "steps": steps, "checks": checks,
        "timings": timings, "search_texts": search_texts,
        "error": error, "passed": passed,
        "note": "per-user session 隔离；search 耗时含轮询等待",
    }
    out = args.out or str(Path(__file__).resolve().parents[1] / (
        "EVEROS_E2E.dryrun.json" if args.dry_run else "EVEROS_E2E.json"))
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": checks,
                      "timings": timings, "out": out},
                     ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
