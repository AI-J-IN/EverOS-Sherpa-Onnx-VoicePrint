"""EverOS Cloud 记忆适配层（零依赖标准库）。

把 sherpa_voice 编排结果按 memory_eligible 门控写入 EverOS，
并提供按人检索。API 契约核对自 docs.evermind.ai（2026-12-26）：
- base https://api.evermind.ai，Bearer 鉴权
- POST /api/v2/memory/add：session_id + messages[]（sender_id/role/
  timestamp 毫秒/content 裸 HTTP 全必填）；async_mode=false 同步写
- POST /api/v2/memory/flush：session_id，强制抽取
- POST /api/v2/memory/search：query + 恰好 user_id/agent_id 之一，
  method keyword/vector/hybrid/agentic，top_k
- POST /api/v2/memory/get：memory_type + user_id/agent_id

key 只从环境变量 EVEROS_API_KEY 读，不记录、不进日志。
base URL 可用 EVEROS_BASE_URL 覆盖（自托管时指向本地服务）。

注意 EverOS 多人语义：同一 session_id 多 sender 是共享 episode，
参与者都能检索到。要按人隔离记忆，应 per-user session（每人一个
session_id），本适配层不替调用方决定，session_id 由调用方传入。
"""
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "https://api.evermind.ai"
SEARCH_METHODS = ("keyword", "vector", "hybrid", "agentic")


class EverOSError(RuntimeError):
    """EverOS 调用失败。message 不含 key。"""

    def __init__(self, message, status=None, body=None):
        super().__init__(message)
        self.status = status
        self.body = body


class EverOSAdapter:
    def __init__(self, base_url=None, timeout=60, transport=None):
        """
        transport: 可选注入的 callable(method, url, headers, body_dict,
        timeout) -> (status, response_dict)，仅供测试 mock；
        默认走 urllib 真实 HTTP。
        """
        self.api_key = os.environ.get("EVEROS_API_KEY", "").strip()
        if not self.api_key and transport is None:
            raise EverOSError("EVEROS_API_KEY 环境变量未设置")
        self.base_url = (base_url or os.environ.get(
            "EVEROS_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeout = timeout
        self._transport = transport

    # ---------- 底层 ----------
    def _post(self, path, payload):
        url = self.base_url + path
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        started = time.time()
        if self._transport is not None:
            status, resp = self._transport(
                "POST", url, headers, payload, self.timeout)
        else:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    status = r.status
                    raw = r.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                status = e.code
                raw = e.read().decode("utf-8", "replace")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise EverOSError(
                    f"EverOS 请求失败（网络/超时）: {type(e).__name__}: {e}"
                ) from e
            try:
                resp = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                resp = {"raw": raw[:1000]}
        elapsed = time.time() - started
        if status >= 400:
            raise EverOSError(
                f"EverOS {path} 返回 HTTP {status}",
                status=status, body=str(resp)[:1000])
        return {"status": status, "elapsed_s": round(elapsed, 3),
                "data": resp.get("data", resp) if isinstance(resp, dict)
                else resp,
                "request_id": resp.get("request_id")
                if isinstance(resp, dict) else None}

    # ---------- 业务 ----------
    def write_utterance(self, speaker_id, text, memory_eligible,
                        session_id, sender_name=None, timestamp_ms=None,
                        async_mode=False):
        """写一条拆轨转写。memory_eligible=False 时不发请求。

        返回 {written, reason, elapsed_s, data}。
        """
        if not memory_eligible:
            return {"written": False, "reason": "memory_eligible=false",
                    "elapsed_s": 0.0, "data": None}
        if not text or not text.strip():
            return {"written": False, "reason": "empty_text",
                    "elapsed_s": 0.0, "data": None}
        message = {
            "sender_id": speaker_id,
            "role": "user",
            "timestamp": timestamp_ms or int(time.time() * 1000),
            "content": text,
        }
        if sender_name:
            message["sender_name"] = sender_name
        result = self._post("/api/v2/memory/add", {
            "session_id": session_id,
            "messages": [message],
            "async_mode": async_mode,
        })
        return {"written": True, "reason": None,
                "elapsed_s": result["elapsed_s"], "data": result["data"]}

    def write_messages(self, session_id, messages, async_mode=False):
        """批量写同一 session 的多条消息（异步队列 worker 用）。

        messages: [{sender_id, role, timestamp, content, sender_name?}]
        一次 add 请求带多条，减少抽取调用轮次；flush 由调用方做。
        """
        if not messages:
            return {"written": False, "reason": "empty",
                    "elapsed_s": 0.0, "data": None}
        result = self._post("/api/v2/memory/add", {
            "session_id": session_id,
            "messages": messages,
            "async_mode": async_mode,
        })
        return {"written": True, "reason": None, "count": len(messages),
                "elapsed_s": result["elapsed_s"], "data": result["data"]}

    def flush(self, session_id):
        """强制抽取该 session 的缓冲消息（会话结束时调用）。"""
        return self._post("/api/v2/memory/flush",
                          {"session_id": session_id})

    def search_memory(self, user_id, query, method="hybrid", top_k=5,
                      include_profile=False):
        if method not in SEARCH_METHODS:
            raise ValueError(f"method 必须是 {SEARCH_METHODS} 之一")
        payload = {"query": query, "user_id": user_id,
                   "method": method, "top_k": top_k}
        if include_profile:
            payload["include_profile"] = True
        return self._post("/api/v2/memory/search", payload)

    def get_memories(self, user_id, memory_type="episode", page=1,
                     page_size=20):
        return self._post("/api/v2/memory/get", {
            "memory_type": memory_type, "user_id": user_id,
            "page": page, "page_size": page_size})

    # ---------- 数据治理（2026-12-27 自托管 1.8.0 实测） ----------
    def delete_user(self, user_id):
        """删一个人的全部记忆（episode+atomic facts+profile）。

        实测删后 search/get 全空、重启不复活。残留：EverOS
        input_log 原文默认 30 天 retention 自动清，索引二进制
        物理残留不保证擦除。返回 _post 结果，data 含 count。
        """
        return self._post("/api/v2/memory/delete", {"user_id": user_id})

    def delete_by_ids(self, memory_ids, user_id=None,
                      memory_type="episode"):
        """按 episode id 批量删（服务端 ≤50/次，自动分批）。

        只删条目及其 atomic facts，不删画像——删人请用 delete_user。
        返回 {deleted, batches}。
        """
        ids = [str(i) for i in memory_ids if i]
        deleted, batches = 0, 0
        for start in range(0, len(ids), 50):
            payload = {"memory_type": memory_type,
                       "memory_ids": ids[start:start + 50]}
            if user_id:
                payload["user_id"] = user_id
            result = self._post("/api/v2/memory/delete_by_ids", payload)
            batches += 1
            data = result.get("data") or {}
            if isinstance(data, dict):
                n = data.get("deleted", data.get("count"))
                deleted += int(n) if isinstance(n, (int, float)) \
                    else len(ids[start:start + 50])
            else:
                deleted += len(ids[start:start + 50])
        return {"deleted": deleted, "batches": batches}

    def get_all(self, user_id, memory_type="episode", page_size=50,
                max_pages=200):
        """分页拉全某类记忆，返回 {items, total_count, pages}。

        memory_type 只接受 episode/profile（atomic_fact 单独 get
        服务端 422，实测）。total_count 缺失时以短页判尾。
        """
        items, total, page = [], None, 1
        while page <= max_pages:
            result = self.get_memories(user_id, memory_type, page=page,
                                       page_size=page_size)
            data = result.get("data") or {}
            batch = []
            if isinstance(data, dict):
                for key in ("episodes", "profiles", "items", "memories",
                            "results", "list"):
                    if isinstance(data.get(key), list):
                        batch = data[key]
                        break
                if total is None and isinstance(
                        data.get("total_count"), (int, float)):
                    total = int(data["total_count"])
            elif isinstance(data, list):
                batch = data
            items.extend(batch)
            if not batch or len(batch) < page_size:
                break
            if total is not None and len(items) >= total:
                break
            page += 1
        return {"items": items,
                "total_count": total if total is not None else len(items),
                "pages": page}


def episode_texts(search_result):
    """从 search 返回里抽可读文本（episode/summary/atomic_facts/profile）。

    容忍 data 直接是 dict 或嵌套结构；抽不到返回空列表。
    """
    data = search_result.get("data") or {}
    texts = []

    def collect(obj):
        if isinstance(obj, dict):
            for k in ("episode", "summary", "subject", "content"):
                v = obj.get(k)
                if isinstance(v, str) and v:
                    texts.append(v)
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)

    collect(data)
    # 去重保序
    seen, out = set(), []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
