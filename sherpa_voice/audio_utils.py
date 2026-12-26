"""Audio IO and text metrics. normalize_text/cer keep the exact semantics of
run_sherpa_onnx_test.py so numbers stay comparable with historical reports."""
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path):
    samples, sr = sf.read(str(path), always_2d=True, dtype="float32")
    return np.ascontiguousarray(samples[:, 0]), sr


def write_audio(path, samples, sr=SR):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(samples, dtype=np.float32), sr, subtype="PCM_16")


def pcm16_roundtrip(samples):
    """Quantize to PCM16 and back. Historical CER numbers were measured on
    PCM16-saved isolated tracks; float32 tracks flip borderline characters."""
    x = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 32767.0 / 32768.0)
    return (np.round(x * 32768.0) / 32768.0).astype(np.float32)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def _int_to_cn(n):
    digits = "零一二三四五六七八九"
    if n < 10:
        return digits[n]
    if n < 20:
        return "十" + (digits[n - 10] if n > 10 else "")
    if n < 100:
        return digits[n // 10] + "十" + (digits[n % 10] if n % 10 else "")
    return "".join(digits[int(c)] for c in str(n))


def normalize_text(text):
    text = (text or "").strip().lower()

    def repl_decimal(m):
        left, right = m.group(1), m.group(2)
        return _int_to_cn(int(left)) + "点" + "".join(
            "零一二三四五六七八九"[int(c)] for c in right)

    text = re.sub(r"(\d+(?:\.\d+)?)%", r"百分之\1", text)
    text = re.sub(r"(\d+)\.(\d+)", repl_decimal, text)
    text = re.sub(r"\d+", lambda m: _int_to_cn(int(m.group(0))), text)
    text = re.sub(r"[\s，。！？、；：,.!?;:%％\-—_·\"'“”‘’（）()\[\]【】]", "", text)
    return text


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference, hypothesis):
    r, h = normalize_text(reference), normalize_text(hypothesis)
    dist = levenshtein(r, h)
    return {
        "reference_normalized": r,
        "hypothesis_normalized": h,
        "edit_distance": dist,
        "reference_chars": len(r),
        "cer": round(dist / len(r), 4) if r else None,
    }


def text_similarity(a, b):
    """0..1 similarity of normalized transcripts; fake-track evidence."""
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    return round(SequenceMatcher(None, na, nb).ratio(), 4)


# Legitimate adjacent reduplications that must survive ASR dedupe:
# kinship terms and common emphatic repeats. Single-char reduplication
# （看看/谢谢/慢慢 is 2-char segment "慢慢" -- whitelisted below) is
# mostly excluded by the >=2-char segment rule already.
_DEDUPE_WHITELIST = {
    "妈妈", "爸爸", "哥哥", "姐姐", "弟弟", "妹妹", "爷爷", "奶奶",
    "真的", "好好", "慢慢", "快快", "天天", "年年", "人人", "处处",
    "时时", "常常", "刚刚", "明明", "偏偏", "渐渐", "悄悄", "默默",
}
_CJK = r"[\u4e00-\u9fff]"


def dedupe_asr_text(text):
    """Remove adjacent repeated CJK segments (ASR stutter on isolated
    tracks, e.g. 驾驶设置设置 -> 驾驶设置， 避开高速高速 -> 避开高速）.

    Conservative rules, measured against historical problem tracks:
    - segment length 2..6 CJK chars, immediately repeated (optional
      punctuation between copies is dropped with the repeat);
    - single-char reduplication （看看/谢谢） never touched;
    - whitelisted legit repeats （妈妈妈妈/真的真的/慢慢...) kept;
    - digits/letters segments untouched (2024 2024, very very).
    Returns (clean_text, removed_segments list)."""
    if not text:
        return text, []
    removed = []
    # longest segment first so 驾驶设置驾驶设置 collapses in one pass
    for seg_len in range(6, 1, -1):
        pattern = re.compile(
            rf"({_CJK}{{{seg_len}}})[，。、；：,.!?;:]?\1")

        def repl(m):
            if m.group(1) in _DEDUPE_WHITELIST or m.group(1)[:2] in _DEDUPE_WHITELIST:
                return m.group(0)
            removed.append(m.group(1))
            return m.group(1)

        prev = None
        while prev != text:
            prev = text
            text = pattern.sub(repl, text)
    return text, removed
