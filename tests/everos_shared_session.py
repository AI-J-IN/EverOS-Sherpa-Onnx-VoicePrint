"""EverOS 共享 session 多人语义测试。

与 everos_smoke.py 的区别：那次 per-user session 测隔离（无串话）；
这次 Maya/Jules 在**同一 session_id** 交替发言，测 EverOS 共享
episode 语义下：
- 各自事实是否召回（Maya 21度/黑咖啡，Jules 23度/热拿铁）
- 对方事实是否出现（串话——共享语义下预期会出现，记录不判失败）
- 共同决议（周五下午三点发版）两人是否都召回
- 归属表述是否正确（21度归 Maya、23度归 Jules，文本里名字对不对）

key 来源：环境变量 EVEROS_API_KEY，或 stdin 第一行：
    echo '<key>' | python3 tests/everos_shared_session.py
key 不进命令行参数、不写进结果 JSON。

--dry-run 用内存 mock（模拟共享语义：search 回整个 session 内容）
自测脚本逻辑，不发真实请求。
结果写 sherpa_voice/EVEROS_SHARED.json（dry-run 写 .dryrun.json）。
user_id/session_id 带 test_shared 前缀+时间戳；测完数据留在空间里，
可用 delete/purge 清理。
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "everos_adapter",
    Path(__file__).resolve().parents[1] / "sherpa_voice/everos_adapter.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
EverOSAdapter, EverOSError, episode_texts = (
    _mod.EverOSAdapter, _mod.EverOSError, _mod.episode_texts)

# 交替发言：各自 3 条事实 + 共同决议（Maya 提、Jules 确认）
TURNS = [
    ("maya", "记住我的驾驶设置，空调二十一度，打开座椅通风，导航避开高速。"),
    ("jules", "记住我的驾驶设置，空调二十三度，风量一档，导航优先走高速。"),
    ("maya", "我喜欢喝无糖黑咖啡，早上开会前一定要先来一杯。"),
    ("jules", "我喜欢喝热拿铁，要加两份糖，不喝黑咖啡。"),
    ("maya", "我负责跟进安卓的崩溃率，连续二十四小时低于百分之零点五，再考虑扩大灰度。"),
    ("jules", "我负责跟进安卓十四的闪退，明早九点前对比全新安装和覆盖升级的结果。"),
    ("maya", "那就这么定了，这个版本周五下午三点发版，大家提前把回归测试做完。"),
    ("jules", "好，我确认，周五下午三点发版，我这边回归测试周四晚上前跑完。"),
]
NAMES = {"maya": "Maya", "jules": "Jules"}
# 数字判定双查：EverOS 抽取把中文数字归一成阿拉伯数字
NEEDLES = {
    "ac_maya": ("21", "二十一"),
    "ac_jules": ("23", "二十三"),
    "coffee_maya": ("黑咖啡",),
    "coffee_jules": ("热拿铁", "拿铁"),
    "release": ("周五",),
    "release_time": ("三点", "15:00", "15点", "下午3"),
}


class FakeTransport:
    """内存 mock，模拟共享语义：search 回整个 session 全部消息，
    并带说话人名字前缀（模拟抽取后的归属表述）。"""

    def __init__(self):
        self.sessions = {}  # session_id -> [(sender_name, content)]

    def __call__(self, method, url, headers, payload, timeout):
        assert headers["Authorization"].startswith("Bearer ")
        if url.endswith("/memory/add"):
            for m in payload["messages"]:
                self.sessions.setdefault(payload["session_id"], []).append(
                    (m.get("sender_name", m["sender_id"]), m["content"]))
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/flush"):
            return 200, {"data": {"status": "extracted"}}
        if url.endswith("/memory/search"):
            eps = []
            for msgs in self.sessions.values():
                eps += [{"episode": f"{name}说：{c}", "summary": f"{name}说：{c}"}
                        for name, c in msgs]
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


def attribution(texts, needles, owner_name, other_name):
    """归属判定：含事实的文本里，是否出现正确主人名字；
    是否出现只提对方名字不提主人的错归属文本。"""
    fact_texts = [t for t in texts if _any_needle(needles, [t])]
    return {
        "fact_texts": len(fact_texts),
        "owner_named": any(owner_name in t for t in fact_texts),
        "wrong_owner_only": any(
            other_name in t and owner_name not in t for t in fact_texts),
    }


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
    users = {name: f"test_shared_{name}_{ts}" for name in NAMES}
    session = f"test_shared_session_{ts}"
    steps, checks, findings = [], {}, {}

    def record(step, elapsed, detail=None):
        steps.append({"step": step, "elapsed_s": round(elapsed, 3),
                      "detail": detail})
        print(f"[{step}] {elapsed:.2f}s {detail or ''}")

    search_texts = {}
    error = None
    try:
        base_ts = int(time.time() * 1000)
        for i, (name, text) in enumerate(TURNS):
            t0 = time.time()
            r = adapter.write_utterance(
                users[name], text, memory_eligible=True,
                session_id=session, sender_name=NAMES[name],
                timestamp_ms=base_ts + i * 60_000)
            record(f"write_{i}_{name}", time.time() - t0,
                   f"written={r['written']}")

        t0 = time.time()
        adapter.flush(session)
        record("flush", time.time() - t0)

        queries = [("ac", "空调温度设置"), ("coffee", "咖啡偏好"),
                   ("release", "发版时间")]
        results = {}
        for name in NAMES:
            for qkey, query in queries:
                own = NEEDLES[f"{qkey}_{name}"] if qkey != "release" \
                    else NEEDLES["release"]
                res = search_until(adapter, users[name], query, own,
                                   args.poll_timeout)
                results[(name, qkey)] = res
                search_texts[f"{name}_{qkey}"] = res["texts"]
                record(f"search_{name}_{qkey}", res["elapsed_s"],
                       f"hit={res['hit']} attempts={res['attempts']}")

        # 各自事实召回（判通过项）
        checks["maya_recall_ac_21"] = results[("maya", "ac")]["hit"]
        checks["jules_recall_ac_23"] = results[("jules", "ac")]["hit"]
        checks["maya_recall_coffee"] = results[("maya", "coffee")]["hit"]
        checks["jules_recall_coffee"] = results[("jules", "coffee")]["hit"]
        # 共同决议两人召回（判通过项）
        for name in NAMES:
            texts = results[(name, "release")]["texts"]
            checks[f"{name}_recall_release"] = (
                _any_needle(NEEDLES["release"], texts)
                and _any_needle(NEEDLES["release_time"], texts))
        # 归属表述（判通过项）：查空调结果里事实归谁
        attr = {
            "ac21_in_maya_search": attribution(
                results[("maya", "ac")]["texts"], NEEDLES["ac_maya"],
                "Maya", "Jules"),
            "ac23_in_jules_search": attribution(
                results[("jules", "ac")]["texts"], NEEDLES["ac_jules"],
                "Jules", "Maya"),
            # 归属用「无糖」：Jules 的「不喝黑咖啡」也含黑咖啡字样，
            # 只查黑咖啡会把否定表述误判成错归属
            "coffee_maya": attribution(
                results[("maya", "coffee")]["texts"],
                ("无糖",), "Maya", "Jules"),
            "coffee_jules": attribution(
                results[("jules", "coffee")]["texts"],
                NEEDLES["coffee_jules"], "Jules", "Maya"),
        }
        findings["attribution"] = attr
        checks["attribution_owner_named"] = all(
            a["owner_named"] for a in attr.values())
        checks["attribution_no_wrong_owner"] = not any(
            a["wrong_owner_only"] for a in attr.values())

        # 串话观察（共享语义预期会出现，记录不判失败）
        findings["crosstalk"] = {
            "maya_sees_jules_ac23": _any_needle(
                NEEDLES["ac_jules"], results[("maya", "ac")]["texts"]),
            "jules_sees_maya_ac21": _any_needle(
                NEEDLES["ac_maya"], results[("jules", "ac")]["texts"]),
            "maya_sees_jules_latte": _any_needle(
                NEEDLES["coffee_jules"],
                results[("maya", "coffee")]["texts"]),
            "jules_sees_maya_black_coffee": _any_needle(
                NEEDLES["coffee_maya"],
                results[("jules", "coffee")]["texts"]),
        }
    except EverOSError as e:
        error = {"message": str(e), "status": e.status, "body": e.body}
        print(f"ERROR: {e} status={e.status}", file=sys.stderr)

    passed = bool(checks) and all(checks.values()) and error is None
    result = {
        "dry_run": args.dry_run, "timestamp": ts,
        "users": users, "session": session,
        "steps": steps, "checks": checks, "findings": findings,
        "search_texts": search_texts, "error": error, "passed": passed,
        "note": "crosstalk 为观察项：共享 session 下对方事实出现属预期语义，"
                "不计入 passed；passed 只看自有召回+共同决议+归属",
    }
    out = args.out or str(Path(__file__).resolve().parents[1] / (
        "EVEROS_SHARED.dryrun.json" if args.dry_run
        else "EVEROS_SHARED.json"))
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": checks,
                      "crosstalk": findings.get("crosstalk"),
                      "out": out}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
