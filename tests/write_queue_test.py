#!/usr/bin/env python3
"""WriteQueue unit test (mock adapter, no models, no network).

Covers: enqueue latency + dedupe, worker drain (batch add+flush),
failure backoff retry -> success, retry exhaustion -> dead,
restart recovery (processing -> pending), local-cache evidence
relevance + speaker isolation. Run: python tests/write_queue_test.py
"""
import sys
import tempfile
import time
from pathlib import Path

# import write_queue.py directly (stdlib-only) so this runs in CI
# without sherpa-onnx/models: package __init__ pulls the engine.
for _cand in (Path(__file__).resolve().parents[1],
              Path(__file__).resolve().parents[1] / "sherpa_voice"):
    if (_cand / "write_queue.py").exists():
        sys.path.insert(0, str(_cand))
        break
from write_queue import WriteQueue, cache_relevance  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {label} {detail}")
    if not cond:
        FAILURES.append(label)


class MockAdapter:
    def __init__(self, fail_times=0):
        self.calls = []
        self.fail_times = fail_times

    def write_messages(self, session_id, messages, async_mode=False):
        self.calls.append(("add", session_id,
                           [m["content"] for m in messages]))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("mock everos down")
        return {"written": True, "count": len(messages)}

    def flush(self, session_id):
        self.calls.append(("flush", session_id))
        return {"status": 200}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="wq-test-"))
    db = tmp / "queue.db"
    q = WriteQueue(db, max_retries=2, backoff_base_s=0.05,
                   batch_size=10, poll_interval_s=0.05)

    # enqueue is fast + dedupe within window
    t0 = time.perf_counter()
    r1 = q.enqueue("apiA", "我的空调偏好是十九度", "sherpa-apiA",
                   speaker_name="apiA")
    dt_ms = (time.perf_counter() - t0) * 1000
    check("enqueue fast", r1["queued"] and dt_ms < 50,
          f"{dt_ms:.2f}ms id={r1['id']}")
    r2 = q.enqueue("apiA", "我的空调偏好是十九度", "sherpa-apiA")
    check("enqueue dedupe", r2["deduped"] and r2["id"] == r1["id"],
          f"{r2}")
    r3 = q.enqueue("apiA", "我的空调偏好是十九度", "shared-room")
    check("dedupe is per-session", not r3["deduped"]
          and r3["id"] != r1["id"], f"{r3}")
    # remove the shared-session row again for the counts below
    with q._lock:
        q._conn.execute("DELETE FROM write_queue WHERE id=?", (r3["id"],))
        q._conn.commit()
    q.enqueue("apiA", "我平时喝无糖黑咖啡", "sherpa-apiA")
    q.enqueue("apiB", "我的空调偏好是二十三度", "sherpa-apiB")
    check("stats pending", q.stats()["pending"] == 3, f"{q.stats()}")

    # local cache before any drain: relevant hit, speaker-isolated
    ev = q.cache_evidence("apiA", "我的空调喜欢多少度？")
    check("cache hit pre-drain", len(ev) == 1
          and "十九度" in ev[0]["text"]
          and ev[0]["source"] == "local_cache"
          and ev[0]["queue_status"] == "pending", f"{ev}")
    ev_b = q.cache_evidence("apiB", "我的空调喜欢多少度？")
    check("cache speaker isolation", len(ev_b) == 1
          and "二十三度" in ev_b[0]["text"], f"{ev_b}")
    ev_none = q.cache_evidence("apiA", "我的护照号码是多少？")
    check("cache irrelevant filtered", ev_none == [], f"{ev_none}")
    check("relevance sanity",
          cache_relevance("空调多少度", "空调偏好十九度") > 0.15
          and cache_relevance("护照号码", "空调偏好十九度") < 0.15)

    # worker drain with mock adapter: batch per session + flush
    mock = MockAdapter()
    q._adapter_provider = lambda: mock
    check("drain once", q.drain_once() is True)
    st = q.stats()
    check("drained done", st["done"] == 3 and st["pending"] == 0, f"{st}")
    adds = [c for c in mock.calls if c[0] == "add"]
    flushes = [c for c in mock.calls if c[0] == "flush"]
    check("batch add per session", len(adds) == 2
          and sorted(len(c[2]) for c in adds) == [1, 2], f"{mock.calls}")
    check("flush per session", len(flushes) == 2, f"{mock.calls}")
    check("drain empty", q.drain_once() is False)

    # failure -> backoff retry -> success
    q.enqueue("apiA", "座椅通风打开", "sherpa-apiA")
    flaky = MockAdapter(fail_times=1)
    q._adapter_provider = lambda: flaky
    q.drain_once()
    st = q.stats()
    row = q.recent_rows(limit=1)[0]
    check("failure back to pending", st["pending"] == 1
          and row["retries"] == 1 and row["last_error"], f"{row}")
    check("backoff not yet due", q.drain_once() is False)
    time.sleep(0.08)
    check("retry drains", q.drain_once() is True
          and q.stats()["done"] == 4, f"{q.stats()}")

    # exhaustion -> dead, visible in stats/recent
    q.enqueue("apiA", "这条永远写不进去", "sherpa-apiA")
    q._adapter_provider = lambda: MockAdapter(fail_times=99)
    for _ in range(4):
        q.drain_once()
        time.sleep(0.15)
    st = q.stats()
    dead = q.recent_rows(status="dead")
    check("dead after max retries", st["dead"] == 1
          and dead and dead[0]["retries"] == 3
          and "mock everos down" in (dead[0]["last_error"] or ""),
          f"{st} {dead}")
    # dead rows do not serve as cache evidence
    check("dead not cached",
          q.cache_evidence("apiA", "这条永远写不进去吗") == [])

    # restart recovery: processing rows return to pending
    q.enqueue("apiA", "重启后还要继续写", "sherpa-apiA")
    with q._lock:
        q._conn.execute(
            "UPDATE write_queue SET status='processing' "
            "WHERE text='重启后还要继续写'")
        q._conn.commit()
    q.close()
    q2 = WriteQueue(db, backoff_base_s=0.05, poll_interval_s=0.05)
    st = q2.stats()
    check("restart recovery", st["processing"] == 0
          and st["pending"] == 1 and st["done"] == 4
          and st["dead"] == 1, f"{st}")

    # background worker thread digests on its own
    mock2 = MockAdapter()
    q2.start_worker(lambda: mock2)
    q2.enqueue("apiA", "后台线程消化这条", "sherpa-apiA")
    deadline = time.time() + 5
    while time.time() < deadline and q2.stats()["pending"] > 0:
        time.sleep(0.05)
    st = q2.stats()
    check("worker thread drains", st["pending"] == 0
          and st["done"] == 6 and st["worker_running"], f"{st}")
    q2.close()

    print("FAILURES:", FAILURES or "none")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
