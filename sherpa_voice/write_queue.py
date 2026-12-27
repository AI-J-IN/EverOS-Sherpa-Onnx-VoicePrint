"""异步记忆写入队列 + 本地最近原文缓存（SQLite，零依赖标准库）。

为什么需要它：EverOS 自托管抽取要多轮串行调用远程 LLM，实测
100 条事实写入 930s（glm 抽取）/1455s（deepseek-flash 抽取），
而 Cloud 只要 98s。同步写会把分钟级延迟压到语音请求上。
改成：转写完先落本地 SQLite 队列（毫秒返回），后台 worker
批量调 EverOS add+flush 慢慢消化，失败指数退避重试。

本地缓存：队列表本身就是最近原文缓存。Ask 时合并本地未抽取
（pending/processing，及刚 done 的）原文与 EverOS 证据，刚说
的话还没被抽取成长期记忆也能立刻答出来，证据标注
source="local_cache"。

语义与边界：
- enqueue 去重：同 speaker + 同 session + 同文本 + 时间窗内
  已有未 dead 记录
  时返回已有 id，不重复入队（防客户端重试/重复投递）。
- worker 按 session 分组批量 add（一次请求多条 message）+
  flush 一次；整组失败则整组重试。EverOS 抽取管线非原子，
  部分成功后重试可能产生重复 episode——这是 at-least-once
  语义，靠去重窗和 EverOS 侧合并兜底，不承诺 exactly-once。
- 重启恢复：启动时 processing 状态（上次进程死在半路）回滚
  为 pending 重新消化；done/dead 记录保留可查。
- 超过 max_retries 的记录标 dead 并保留 last_error，
  GET /api/write_queue 可查，不静默丢弃。
"""
import re
import sqlite3
import threading
import time
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS write_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id TEXT NOT NULL,
    speaker_name TEXT,
    text TEXT NOT NULL,
    session_id TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    retries INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_wq_status
    ON write_queue(status, next_attempt_at, id);
CREATE INDEX IF NOT EXISTS idx_wq_speaker
    ON write_queue(speaker_id, id DESC);
"""

_CJK = re.compile(r"[一-鿿]")
_WORD = re.compile(r"[a-z0-9]+")


def _bigrams(text):
    """中文字符 bigram + 英文/数字词集合，用于本地缓存相关性。"""
    text = (text or "").lower()
    grams = set(_WORD.findall(text))
    cjk = "".join(_CJK.findall(text))
    grams.update(cjk[i:i + 2] for i in range(len(cjk) - 1))
    if len(cjk) == 1:
        grams.add(cjk)
    return grams


def cache_relevance(question, text):
    """问题与缓存原文的重叠系数 0..1（overlap coefficient）。"""
    q, t = _bigrams(question), _bigrams(text)
    if not q or not t:
        return 0.0
    return len(q & t) / min(len(q), len(t))


class WriteQueue:
    def __init__(self, db_path, max_retries=5, backoff_base_s=2.0,
                 backoff_cap_s=300.0, batch_size=20,
                 dedupe_window_s=600.0, poll_interval_s=1.0,
                 cache_per_speaker=50, cache_min_relevance=0.15):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_cap_s = backoff_cap_s
        self.batch_size = batch_size
        self.dedupe_window_s = dedupe_window_s
        self.poll_interval_s = poll_interval_s
        self.cache_per_speaker = cache_per_speaker
        self.cache_min_relevance = cache_min_relevance
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path),
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            # restart recovery: a previous process may have died
            # mid-batch; those rows go back to pending
            self._conn.execute(
                "UPDATE write_queue SET status='pending', "
                "next_attempt_at=0 WHERE status='processing'")
            self._conn.commit()
        self._worker = None
        self._stop = threading.Event()
        self._adapter_provider = None
        self._wake = threading.Event()
        # governance: pause gate so delete-person cannot race a batch
        # that would write the speaker back into EverOS after deletion
        self._paused = threading.Event()
        self._active_batches = 0
        self._active_cond = threading.Condition()

    # -- enqueue ---------------------------------------------------------
    def enqueue(self, speaker_id, text, session_id, speaker_name=None,
                ts_ms=None):
        """落盘入队，毫秒返回。返回 {id, queued, deduped, elapsed_ms}."""
        started = time.perf_counter()
        text = (text or "").strip()
        if not speaker_id or not text:
            return {"id": None, "queued": False, "deduped": False,
                    "reason": "empty", "elapsed_ms": 0.0}
        now = time.time()
        ts_ms = ts_ms or int(now * 1000)
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM write_queue WHERE speaker_id=? "
                "AND session_id=? AND text=? "
                "AND status!='dead' AND created_at>=? "
                "ORDER BY id DESC LIMIT 1",
                (speaker_id, session_id, text,
                 now - self.dedupe_window_s)).fetchone()
            if row is not None:
                return {"id": row["id"], "queued": True, "deduped": True,
                        "elapsed_ms": round(
                            (time.perf_counter() - started) * 1000, 2)}
            cur = self._conn.execute(
                "INSERT INTO write_queue (speaker_id, speaker_name, text, "
                "session_id, ts_ms, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,'pending',?,?)",
                (speaker_id, speaker_name, text, session_id, ts_ms,
                 now, now))
            self._conn.commit()
            row_id = cur.lastrowid
        self._wake.set()
        return {"id": row_id, "queued": True, "deduped": False,
                "elapsed_ms": round(
                    (time.perf_counter() - started) * 1000, 2)}

    # -- status / cache ----------------------------------------------------
    def stats(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM write_queue "
                "GROUP BY status").fetchall()
        out = {"pending": 0, "processing": 0, "done": 0, "dead": 0}
        for r in rows:
            out[r["status"]] = r["n"]
        out["total"] = sum(out.values())
        out["worker_running"] = bool(
            self._worker and self._worker.is_alive())
        return out

    def recent_rows(self, status=None, limit=20):
        q = "SELECT * FROM write_queue"
        args = []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 200)))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._public(r) for r in rows]

    @staticmethod
    def _public(row):
        return {"id": row["id"], "speaker_id": row["speaker_id"],
                "text": row["text"], "session_id": row["session_id"],
                "status": row["status"], "retries": row["retries"],
                "last_error": row["last_error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"]}

    def cache_evidence(self, speaker_id, question, limit=3):
        """最近原文里与问题相关的条目 -> evidence 列表。

        只看该说话人最近 cache_per_speaker 条未 dead 记录
        （pending/processing 优先，刚 done 的也算——EverOS 索引
        可能还没跟上）。相关性用 bigram 重叠系数，低于
        cache_min_relevance 的不进证据，避免无关原文污染答案。
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM write_queue WHERE speaker_id=? "
                "AND status!='dead' ORDER BY id DESC LIMIT ?",
                (speaker_id, self.cache_per_speaker)).fetchall()
        scored = []
        for r in rows:
            rel = cache_relevance(question, r["text"])
            if rel >= self.cache_min_relevance:
                scored.append((rel, r))
        # pending first (not yet in EverOS), then relevance, then recency
        scored.sort(key=lambda x: (x[1]["status"] == "done",
                                   -x[0], -x[1]["id"]))
        return [{"text": r["text"], "timestamp": r["ts_ms"],
                 "score": round(rel, 4), "source": "local_cache",
                 "queue_status": r["status"]}
                for rel, r in scored[:limit]]

    # -- data governance ---------------------------------------------------
    def rows_for_speaker(self, speaker_id):
        """该说话人全部队列行（导出用，含 done 原文缓存）。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM write_queue WHERE speaker_id=? ORDER BY id",
                (speaker_id,)).fetchall()
        return [{**self._public(r), "speaker_name": r["speaker_name"],
                 "ts_ms": r["ts_ms"]} for r in rows]

    def delete_speaker(self, speaker_id):
        """删该说话人全部队列行，返回删除行数。

        删人全链路的第一步：pending 行不删，worker 会把已删记忆
        写回 EverOS；done 行不删，本地缓存 Ask 还能答出来。
        调用方应先 pause_and_wait() 停住在途批次。
        """
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM write_queue WHERE speaker_id=?",
                (speaker_id,))
            self._conn.commit()
            return cur.rowcount

    def pause_and_wait(self, timeout=30.0):
        """暂停 worker 消化并等在途批次结束。返回是否等到空闲。

        暂停期间 drain_once 直接返回 False；已在跑的批次跑完才
        算空闲。超时仍返回（调用方决定是否继续），不死等。
        """
        self._paused.set()
        deadline = time.time() + timeout
        with self._active_cond:
            while self._active_batches > 0:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False
                self._active_cond.wait(remaining)
        return True

    def resume(self):
        self._paused.clear()
        self._wake.set()

    # -- worker --------------------------------------------------------------
    def start_worker(self, adapter_provider):
        """adapter_provider: callable() -> EverOSAdapter | None。

        每次消化前现取 adapter（服务层懒创建/mock 注入都兼容）；
        返回 None 时 worker 空等，不标失败。"""
        if self._worker and self._worker.is_alive():
            return False
        self._adapter_provider = adapter_provider
        self._stop.clear()
        self._worker = threading.Thread(
            target=self._run, name="sherpa-write-queue", daemon=True)
        self._worker.start()
        return True

    def stop_worker(self, timeout=5.0):
        self._stop.set()
        self._wake.set()
        if self._worker:
            self._worker.join(timeout=timeout)
            self._worker = None

    def _run(self):
        while not self._stop.is_set():
            try:
                worked = self.drain_once()
            except Exception as e:  # worker must never die silently
                print(f"[write_queue] worker error: {e!r}", flush=True)
                worked = False
            if not worked:
                self._wake.wait(self.poll_interval_s)
                self._wake.clear()

    def drain_once(self):
        """消化一批到期 pending。返回是否处理了任何记录。

        测试可直接调用（不起线程）。adapter 为 None 时不处理。
        """
        if self._paused.is_set():
            return False
        adapter = self._adapter_provider() if self._adapter_provider \
            else None
        if adapter is None:
            return False
        with self._active_cond:
            self._active_batches += 1
        try:
            return self._drain_batch(adapter)
        finally:
            with self._active_cond:
                self._active_batches -= 1
                self._active_cond.notify_all()

    def _drain_batch(self, adapter):
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM write_queue WHERE status='pending' "
                "AND next_attempt_at<=? ORDER BY id LIMIT ?",
                (now, self.batch_size)).fetchall()
            if not rows:
                return False
            ids = [r["id"] for r in rows]
            self._conn.execute(
                f"UPDATE write_queue SET status='processing', "
                f"updated_at=? WHERE id IN ({','.join('?' * len(ids))})",
                [now] + ids)
            self._conn.commit()
        # group by session: one add (multi-message) + one flush each
        by_session = {}
        for r in rows:
            by_session.setdefault(r["session_id"], []).append(r)
        for session_id, group in by_session.items():
            messages = []
            for r in group:
                msg = {"sender_id": r["speaker_id"], "role": "user",
                       "timestamp": r["ts_ms"], "content": r["text"]}
                if r["speaker_name"]:
                    msg["sender_name"] = r["speaker_name"]
                messages.append(msg)
            try:
                if hasattr(adapter, "write_messages"):
                    adapter.write_messages(session_id, messages)
                else:
                    for r in group:
                        adapter.write_utterance(
                            r["speaker_id"], r["text"], True, session_id,
                            sender_name=r["speaker_name"],
                            timestamp_ms=r["ts_ms"])
                adapter.flush(session_id)
            except Exception as e:
                self._fail(group, e)
            else:
                self._succeed(group)
        return True

    def _succeed(self, group):
        now = time.time()
        with self._lock:
            self._conn.executemany(
                "UPDATE write_queue SET status='done', last_error=NULL, "
                "updated_at=? WHERE id=?",
                [(now, r["id"]) for r in group])
            self._conn.commit()

    def _fail(self, group, error):
        now = time.time()
        with self._lock:
            for r in group:
                retries = r["retries"] + 1
                if retries > self.max_retries:
                    self._conn.execute(
                        "UPDATE write_queue SET status='dead', retries=?, "
                        "last_error=?, updated_at=? WHERE id=?",
                        (retries, str(error)[:500], now, r["id"]))
                else:
                    backoff = min(self.backoff_cap_s,
                                  self.backoff_base_s * (2 ** (retries - 1)))
                    self._conn.execute(
                        "UPDATE write_queue SET status='pending', "
                        "retries=?, next_attempt_at=?, last_error=?, "
                        "updated_at=? WHERE id=?",
                        (retries, now + backoff, str(error)[:500],
                         now, r["id"]))
            self._conn.commit()

    def close(self):
        self.stop_worker()
        with self._lock:
            self._conn.close()
