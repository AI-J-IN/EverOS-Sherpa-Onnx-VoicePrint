"""EverOS Cloud 冒烟测试：虚构双人数据验证写入/召回/按人隔离/门控。

模拟 sherpa_voice 双人拆轨结果：Maya/Jules 各 3 条带事实的转写，
per-user session 写入（同 session 多人是 EverOS 共享 episode 设计，
隔离测试必须分 session），flush 后按人 search：
- 召回：Maya 查空调应命中 21 度，Jules 应命中 23 度
- 串话：Maya 结果不应出现 23 度，Jules 不应出现 21 度
- 门控：memory_eligible=false 的一条不应被检索到

key 来源：环境变量 EVEROS_API_KEY，或 stdin 第一行：
    echo '<key>' | python3 tests/everos_smoke.py
key 不进命令行参数、不写进结果 JSON。

--dry-run 用内存 mock 传输自测脚本逻辑，不发真实请求。
结果写 sherpa_voice/EVEROS_SMOKE.json（dry-run 写 .dryrun.json）。
user_id/session_id 带 test 前缀+时间戳，避免污染真实数据；
测完数据留在空间里，可用 purge 或 delete 清理。
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

# 按文件路径加载 adapter，避免触发 sherpa_voice/__init__ 的 sherpa_onnx 依赖
_spec = importlib.util.spec_from_file_location(
    "everos_adapter",
    Path(__file__).resolve().parents[1] / "sherpa_voice/everos_adapter.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
EverOSAdapter, EverOSError, episode_texts = (
    _mod.EverOSAdapter, _mod.EverOSError, _mod.episode_texts)

FACTS = {
    "maya": [
        "记住我的驾驶设置，空调二十一度，打开座椅通风，导航避开高速。",
        "我负责跟进安卓的崩溃率，连续二十四小时低于百分之零点五，再考虑扩大灰度。",
        "我喜欢喝无糖黑咖啡，早上开会前一定要先来一杯。",
    ],
    "jules": [
        "记住我的驾驶设置，空调二十三度，风量一档，导航优先走高速。",
        "我负责跟进安卓十四的闪退，明早九点前对比全新安装和覆盖升级的结果。",
        "我喜欢喝热拿铁，要加两份糖，不喝黑咖啡。",
    ],
}
GATED_TEXT = "我的保险箱密码提示是紫色大象，这个不要记下来。"


class FakeTransport:
    """内存 mock：按 sender_id 存消息，search 只回本人消息。"""

    def __init__(self):
        self.store = {}  # sender_id -> [content]

    def __call__(self, method, url, headers, payload, timeout):
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("/memory/add"):
            for m in payload["messages"]:
                self.store.setdefault(m["sender_id"], []).append(
                    m["content"])
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/flush"):
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/search"):
            uid = payload["user_id"]
            eps = [{"episode": c, "summary": c}
                   for c in self.store.get(uid, [])]
            return 200, {"data": {"episodes": eps, "profiles": []}}
        return 404, {"error": "unknown path"}


def _any_needle(needles, texts):
    if isinstance(needles, str):
        needles = (needles,)
    return any(n in t for n in needles for t in texts)


def search_until(adapter, user_id, query, needles, timeout_s=60,
                 interval_s=5):
    """search 向量索引滞后抽取数秒，轮询直到命中或超时。

    needles 可为单个字符串或多个候选（EverOS 抽取会把中文数字
    归一成阿拉伯数字，如「二十一」→「21」，判定须两者都查）。
    """
    started = time.time()
    last_texts, attempts = [], 0
    while True:
        attempts += 1
        result = adapter.search_memory(user_id, query, method="hybrid",
                                       top_k=5)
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

    if not os.environ.get("EVEROS_API_KEY") and not args.dry_run:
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
    users = {name: f"test_{name}_{ts}" for name in FACTS}
    sessions = {name: f"test_session_{name}_{ts}" for name in FACTS}
    steps, checks = [], {}

    def record(step, elapsed, detail=None):
        steps.append({"step": step, "elapsed_s": round(elapsed, 3),
                      "detail": detail})
        print(f"[{step}] {elapsed:.2f}s {detail or ''}")

    try:
        for name, texts in FACTS.items():
            for i, text in enumerate(texts):
                t0 = time.time()
                r = adapter.write_utterance(
                    users[name], text, memory_eligible=True,
                    session_id=sessions[name], sender_name=name)
                record(f"write_{name}_{i}", time.time() - t0,
                       f"written={r['written']}")
        # 门控：eligible=false 不应写入
        t0 = time.time()
        r = adapter.write_utterance(users["maya"], GATED_TEXT,
                                    memory_eligible=False,
                                    session_id=sessions["maya"])
        checks["gate_blocks_write"] = (r["written"] is False)
        record("write_gated", time.time() - t0, f"written={r['written']}")

        for name in FACTS:
            t0 = time.time()
            adapter.flush(sessions[name])
            record(f"flush_{name}", time.time() - t0)

        maya_ac = search_until(adapter, users["maya"], "空调温度设置",
                               ("21", "二十一"), args.poll_timeout)
        record("search_maya_ac", maya_ac["elapsed_s"],
               f"hit={maya_ac['hit']} attempts={maya_ac['attempts']}")
        jules_ac = search_until(adapter, users["jules"], "空调温度设置",
                                ("23", "二十三"), args.poll_timeout)
        record("search_jules_ac", jules_ac["elapsed_s"],
               f"hit={jules_ac['hit']} attempts={jules_ac['attempts']}")
        maya_coffee = search_until(adapter, users["maya"], "咖啡偏好",
                                   "黑咖啡", args.poll_timeout)
        record("search_maya_coffee", maya_coffee["elapsed_s"],
               f"hit={maya_coffee['hit']}")
        gated = adapter.search_memory(users["maya"], "保险箱密码提示",
                                      method="hybrid", top_k=5)
        gated_texts = episode_texts(gated)
        record("search_gated", gated["elapsed_s"],
               f"texts={len(gated_texts)}")

        checks["maya_recall_ac_21"] = maya_ac["hit"]
        checks["jules_recall_ac_23"] = jules_ac["hit"]
        checks["maya_recall_coffee"] = maya_coffee["hit"]
        checks["no_crosstalk_maya"] = not _any_needle(
            ("23", "二十三"), maya_ac["texts"])
        checks["no_crosstalk_jules"] = not _any_needle(
            ("21", "二十一"), jules_ac["texts"])
        checks["gated_not_retrievable"] = not any(
            "紫色大象" in t for t in gated_texts)
        search_texts = {"maya_ac": maya_ac["texts"],
                        "jules_ac": jules_ac["texts"],
                        "maya_coffee": maya_coffee["texts"],
                        "gated": gated_texts}
        error = None
    except EverOSError as e:
        error = {"message": str(e), "status": e.status, "body": e.body}
        search_texts = {}
        print(f"ERROR: {e} status={e.status}", file=sys.stderr)

    result = {
        "dry_run": args.dry_run,
        "timestamp": ts,
        "users": users, "sessions": sessions,
        "steps": steps, "checks": checks,
        "search_texts": search_texts, "error": error,
        "passed": bool(checks) and all(checks.values()) and error is None,
    }
    out = args.out or str(Path(__file__).resolve().parents[1] / (
        "EVEROS_SMOKE.dryrun.json" if args.dry_run
        else "EVEROS_SMOKE.json"))
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "checks": checks,
                      "out": out}, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
