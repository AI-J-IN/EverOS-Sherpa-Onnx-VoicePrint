"""记忆问答回复生成：证据抽取 + 可选 LLM 综合（零依赖标准库）。

对齐官方 EverOS-VoicePrint 的 replies 思路：
- Ask 先按 user_id 检索 EverOS 记忆，答案必须带依据（episodes）。
- 配置了 REPLY_BASE_URL / REPLY_MODEL（OpenAI 兼容 Chat Completions
  端点，如本机 Ollama）时，用多条记忆综合生成自然回复；
  未配置或调用失败时回退为摘要拼接，绝不编造记忆里没有的内容。
- REPLY_API_KEY 只从环境变量读，不记录、不进日志。

无记忆命中时统一回复「我还没有这条记忆」，与官方行为一致。

证据硬门控（2026-12-26 P0）：EverOS hybrid search 对无命中问题也会
返回低分依据，此前拒答只能靠 LLM 自觉。校准数据（真实全链路实测
results/real_test_ask）：命中问题 top 相关度 0.318 / 0.626 / 0.933，
无命中问题（护照号码）top 仅 0.063、次条 0.041。门控线取 0.15：
top 低于线直接拒答、不调 LLM（answer_source="gated"）；过线时低于
线的依据条目也不进 LLM 提示词/摘要。无 score 的依据无法门控、保留
（EverOS get 路径可能无分）。线可用 ASK_MIN_EVIDENCE_SCORE 覆盖；
样本仅 4 问，换记忆规模/检索方法后须复核。

门控线随后端/抽取模型变（2026-12-26 自托管对比实测）：
- EverOS Cloud：默认 0.15（上文校准）。
- 自托管 + deepseek-flash 抽取：命中 top 最低 0.207、无答案
  top 最高 0.148，分离干净，建议 ASK_MIN_EVIDENCE_SCORE=0.17~0.18。
- 自托管 + glm 抽取：命中 top 低至 0.129，0.15 会误拦，
  需降到约 0.10~0.12 量级并扩样复核。
本地缓存证据（source="local_cache"）不走这条线：它按原文
bigram 相关性单独过滤（write_queue.cache_min_relevance）。
"""
import json
import os
import time
import urllib.error
import urllib.request

NO_MEMORY_ANSWER = "我还没有这条记忆。"

# Evidence hard gate: see module docstring for calibration data.
DEFAULT_MIN_EVIDENCE_SCORE = 0.15


def gate_evidence(evidence, min_score=None):
    """相关度硬门控 -> (kept, gated_out_count, top_score).

    Scored entries below min_score are dropped; unscored entries are
    kept (cannot judge). top_score is the max scored value or None.
    """
    if min_score is None:
        min_score = DEFAULT_MIN_EVIDENCE_SCORE
    scored = [e["score"] for e in evidence
              if isinstance(e.get("score"), (int, float))]
    top = max(scored) if scored else None
    kept = [e for e in evidence
            if not isinstance(e.get("score"), (int, float))
            or e["score"] >= min_score]
    return kept, len(evidence) - len(kept), top

_TEXT_KEYS = ("episode", "summary", "content", "subject", "text")
_TIME_KEYS = ("timestamp", "created_at", "time", "start_time", "date")
_SCORE_KEYS = ("score", "similarity", "relevance", "_score")


def extract_evidence(search_result, limit=10):
    """EverOS search/get 返回 -> [{text, timestamp, score}]（去重保序）。

    容忍 data 为 dict/list 及多层嵌套；同一 dict 里优先 episode，
    其次 summary/content。timestamp/score 有则带上，没有为 None。
    """
    data = (search_result or {}).get("data")
    evidence, seen = [], set()

    def visit(obj):
        if len(evidence) >= limit:
            return
        if isinstance(obj, dict):
            text = next((obj[k] for k in _TEXT_KEYS
                         if isinstance(obj.get(k), str) and obj[k].strip()),
                        None)
            # atomic_facts 可能是字符串列表，逐条算依据
            facts = obj.get("atomic_facts")
            if text is None and isinstance(facts, list):
                for f in facts:
                    if isinstance(f, str) and f.strip() and f not in seen:
                        seen.add(f)
                        evidence.append({"text": f, "timestamp": None,
                                         "score": None})
            if text and text not in seen:
                seen.add(text)
                ts = next((obj[k] for k in _TIME_KEYS if obj.get(k)), None)
                score = next((obj[k] for k in _SCORE_KEYS
                              if isinstance(obj.get(k), (int, float))), None)
                evidence.append({"text": text, "timestamp": ts,
                                 "score": score})
                # 已取到本层文本就不再下钻，避免 summary/episode 重复计数
                return
            for v in obj.values():
                visit(v)
        elif isinstance(obj, list):
            for v in obj:
                visit(v)

    visit(data)
    return evidence[:limit]


def summarize_answer(question, evidence):
    """无 LLM 时的回退答案：只复述检索到的记忆，不做推断。"""
    if not evidence:
        return NO_MEMORY_ANSWER
    if len(evidence) == 1:
        return f"根据你的记忆：{evidence[0]['text']}"
    lines = [f"根据你的记忆，找到 {len(evidence)} 条相关记录："]
    lines += [f"{i}. {e['text']}" for i, e in enumerate(evidence, 1)]
    return "\n".join(lines)


class LLMStreamError(Exception):
    """流式生成失败（首个 content delta 之前或之中）。"""


def _env_float(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name, default):
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


class LLMReplyClient:
    """OpenAI 兼容 Chat Completions 客户端（urllib，零依赖）。

    base_url 形如 http://127.0.0.1:11434/v1（Ollama）或
    https://api.openai.com/v1；请求 POST {base}/chat/completions。
    transport 可注入供测试 mock：
    callable(url, headers, payload, timeout) -> (status, dict)。
    transport_stream 同理，返回 (status, iterable_of_sse_lines)。

    延迟相关配置（2026-12-27 某 OpenAI 兼容中转的 deepseek-flash 实测，
    见 results/llm_latency/REPORT.md）：
    - REPLY_MAX_TOKENS：默认 200。短答上限防跑飞；注意推理模型
      的 max_tokens 含 reasoning，太小会截断正文。
    - REPLY_TEMPERATURE：默认 0.2（对延迟无显著影响）。
    - REPLY_THINKING=disabled 时发送 thinking.type=disabled；
      部分中转/模型会忽略该参数（实测 deepseek-flash 经
      该中转忽略，reasoning 照常），支持的端点可关思考提速。
    """

    def __init__(self, base_url=None, model=None, api_key=None,
                 timeout=60, transport=None, transport_stream=None,
                 max_tokens=None, temperature=None, thinking=None):
        self.base_url = (base_url or os.environ.get(
            "REPLY_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("REPLY_MODEL", "")
        self.api_key = api_key if api_key is not None else os.environ.get(
            "REPLY_API_KEY", "")
        self.timeout = timeout
        self._transport = transport
        self._transport_stream = transport_stream
        self.max_tokens = (max_tokens if max_tokens is not None
                           else _env_int("REPLY_MAX_TOKENS", 200))
        self.temperature = (temperature if temperature is not None
                            else _env_float("REPLY_TEMPERATURE", 0.2))
        self.thinking = (thinking if thinking is not None
                         else os.environ.get("REPLY_THINKING", ""))

    @property
    def configured(self):
        return bool(self.base_url and self.model)

    def _prompt(self, question, evidence, previous_question, speaker_name):
        who = f"（提问者：{speaker_name}）" if speaker_name else ""
        memories = "\n".join(
            f"{i}. {e['text']}" for i, e in enumerate(evidence, 1))
        context = (f"\n上一句问题：{previous_question}"
                   if previous_question else "")
        return (
            "你是长期记忆助手。下面是提问者本人的记忆记录，"
            "只能依据这些记录回答，不要编造记录里没有的内容；"
            "记录不足以回答时直说不知道。回答简洁自然，一两句话。\n"
            f"记忆记录：\n{memories}{context}\n"
            f"问题{who}：{question}")

    def _payload(self, question, evidence, previous_question,
                 speaker_name, stream=False):
        payload = {"model": self.model,
                   "messages": [{"role": "user", "content": self._prompt(
                       question, evidence, previous_question,
                       speaker_name)}],
                   "temperature": self.temperature}
        if self.max_tokens and self.max_tokens > 0:
            payload["max_tokens"] = self.max_tokens
        if (self.thinking or "").lower() == "disabled":
            payload["thinking"] = {"type": "disabled"}
        if stream:
            payload["stream"] = True
        return payload

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def generate_stream(self, question, evidence, previous_question=None,
                        speaker_name=None):
        """流式生成，逐个 yield content 文本增量。

        未配置/无证据时直接结束（零增量）；HTTP/网络失败抛
        LLMStreamError，调用方据已收到增量决定回退或收尾。
        reasoning_content 不外发（只等正文）。
        """
        if not self.configured or not evidence:
            return
        payload = self._payload(question, evidence, previous_question,
                                speaker_name, stream=True)
        headers = self._headers()
        url = self.base_url + "/chat/completions"
        if self._transport_stream is not None:
            status, lines = self._transport_stream(
                url, headers, payload, self.timeout)
            if status >= 400:
                raise LLMStreamError(f"LLM HTTP {status}")
            yield from self._parse_sse(lines)
            return
        if self._transport is not None:
            # 只有非流式 mock 时退化为整段一次 yield
            status, resp = self._transport(url, headers, payload,
                                           self.timeout)
            if status >= 400 or not isinstance(resp, dict):
                raise LLMStreamError(f"LLM HTTP {status}")
            choices = resp.get("choices") or []
            content = ((choices[0].get("message") or {}).get("content")
                       if choices else None)
            if isinstance(content, str) and content.strip():
                yield content.strip()
            return
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise LLMStreamError(f"LLM HTTP {e.code}") from None
        except Exception as e:
            raise LLMStreamError(f"LLM 连接失败：{e}") from None
        with resp:
            def lines():
                while True:
                    raw = resp.readline()
                    if not raw:
                        return
                    yield raw.decode("utf-8", "replace")
            yield from self._parse_sse(lines())

    @staticmethod
    def _parse_sse(lines):
        for line in lines:
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                obj = json.loads(data)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                yield content

    def generate(self, question, evidence, previous_question=None,
                 speaker_name=None):
        """综合多条记忆生成回复；未配置/失败/空返回 None（调用方回退）。"""
        if not self.configured or not evidence:
            return None
        payload = self._payload(question, evidence, previous_question,
                                speaker_name)
        headers = self._headers()
        url = self.base_url + "/chat/completions"
        try:
            if self._transport is not None:
                status, resp = self._transport(url, headers, payload,
                                               self.timeout)
            else:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"),
                    headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req,
                                                timeout=self.timeout) as r:
                        status = r.status
                        resp = json.loads(r.read().decode("utf-8", "replace"))
                except urllib.error.HTTPError as e:
                    status = e.code
                    resp = {}
            if status >= 400 or not isinstance(resp, dict):
                return None
            choices = resp.get("choices") or []
            if not choices:
                return None
            content = (choices[0].get("message") or {}).get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            return None
        except Exception:
            # 网络/解析失败一律回退摘要；不抛错、不记录 key
            return None


def build_answer(question, evidence, llm_client=None,
                 previous_question=None, speaker_name=None,
                 min_evidence_score=None):
    """返回 (answer, source)；source ∈ llm | summary | none | gated。

    gated = 有依据但全部低于相关度门控线，直接拒答、不调 LLM。
    """
    if not evidence:
        return NO_MEMORY_ANSWER, "none"
    evidence, gated_out, _top = gate_evidence(evidence, min_evidence_score)
    if not evidence:
        return NO_MEMORY_ANSWER, "gated"
    if llm_client is not None:
        started = time.time()
        answer = llm_client.generate(question, evidence,
                                     previous_question=previous_question,
                                     speaker_name=speaker_name)
        if answer:
            return answer, "llm"
        _ = started  # 耗时由调用方整体计时
    return summarize_answer(question, evidence), "summary"
