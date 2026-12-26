"""Orchestration: multi-candidate probe isolation (strategy c, revised
2026-12-26 after audio_v2; see results/audio_v2/FIX_REPORT.md).

Why revised: with a 7-person registry the single second-place probe
probes the wrong person (the true second speaker is often 3rd/4th by raw
score, and same-sex/same-corpus registrants inflate clean singles'
second scores), and a dominant-speaker mix can push the true second
speaker's raw score to 0.20, below the old 0.29 gate (silent miss,
eligible=true). True strangers also reach raw top 0.47-0.50, so the raw
single-accept line (0.55/0.20) is split from the isolation-track
verification line (0.45/0.08).

Paths:
- single: raw top >= single_threshold and margin >= single_margin, and
  either no non-top candidate reaches the probe gate, or every probed
  candidate failed verification without suspicious unexplained content
  (see _suspicious) and residual energy is explained. Eligible.
- single_degraded: no candidate over gate but raw top/margin below the
  single-accept line (possible stranger / noisy self): speaker unknown,
  not eligible.
- probe: top >= voiceprint_threshold, candidates over gate probed in
  raw-score order (parallel chunks, early stop on first verified);
  a verified probe + verified top track => both speakers.
- probe_degraded: probes all failed but single-accept line not met
  (margin too small), or suspicious unexplained probe content, or
  residual/truncation concerns: speaker unknown or dominant-only,
  not eligible.
- multi: top >= threshold but margin < margin_threshold, or top below
  threshold with candidates over gate: isolate top + candidates, verify
  each, dedupe by transcript similarity. A failed candidate degrades
  only with suspicious content or raw score >= threshold (plausible
  unseparated person); weak failed candidates are just absent people.
- visitor: nobody plausibly matches (top below single line after probes,
  or top below threshold with no candidate over gate, or multi kept
  nothing): speaker unknown, no memory.
Short utterances (<3s) are flagged and never memory-eligible.

Every decision is appended to a structured log (scores, path, timings,
probe candidates and their verification evidence).

Parallelism (P1): track-level worker pool (cfg.parallel_workers).
Probe candidates run in parallel chunks of pool size in raw-score order
with early stop once a probe verifies; the dominant track rides in the
first chunk when cfg.speculative_probe (discarded if no probe verifies
and the segment resolves to single/visitor/degraded -- wasted CPU is
logged). multi candidates are independent, always parallel.
parallel_workers=1 reproduces serial behaviour (same decisions).
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .audio_utils import SR, cosine, normalize_text, text_similarity
from .config import Config
from .vad import segment_audio


class Orchestrator:
    def __init__(self, engine, registry, cfg=None, log_path=None):
        self.engine = engine
        self.registry = registry
        self.cfg = cfg or Config()
        self.log_path = Path(log_path) if log_path else None
        self.log = []
        self._log_lock = threading.Lock()
        workers = max(1, self.cfg.parallel_workers)
        self._pool = (ThreadPoolExecutor(max_workers=workers,
                                         thread_name_prefix="sherpa-track")
                      if workers > 1 else None)

    def close(self):
        if self._pool:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- helpers ---------------------------------------------------------
    def _scores(self, samples):
        emb, t = self.engine.embedding(samples)
        scores = {name: round(cosine(emb, info["embedding"]), 4)
                  for name, info in self.registry.speakers.items()}
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return scores, ranked, t

    def _verify(self, target, scores, asr_text):
        others = [v for k, v in scores.items() if k != target]
        margin = round(scores[target] - max(others), 4) if others else scores[target]
        chars = len(normalize_text(asr_text))
        ok = (scores[target] >= self.cfg.voiceprint_threshold
              and margin >= self.cfg.margin_threshold
              and chars >= self.cfg.probe_min_asr_chars
              and max(scores, key=scores.get) == target)
        return ok, margin, chars

    def _isolate_and_analyze(self, name, samples):
        info = self.registry.speakers[name]
        isolated, timing = self.engine.isolate(name, info["reference_path"], samples)
        scores, ranked, emb_t = self._scores(isolated)
        text, asr_t = self.engine.asr(isolated)
        dedupe = self.engine.last_asr_dedupe()
        ok, margin, chars = self._verify(name, scores, text)
        return {
            "speaker": name, "text": text, "scores": scores,
            "self_score": scores[name], "margin": margin, "asr_chars": chars,
            "verified": ok, "isolated_samples": isolated,
            "asr_dedupe": dedupe,
            "timing": {**timing, "embedding_s": emb_t, "asr_s": asr_t},
        }

    def _run_tracks(self, names, samples):
        """Isolate+analyze each named speaker; parallel when pool exists.
        Order of results matches `names` regardless of completion order."""
        if self._pool and len(names) > 1:
            futures = [self._pool.submit(self._isolate_and_analyze, n, samples)
                       for n in names]
            return [f.result() for f in futures]
        return [self._isolate_and_analyze(n, samples) for n in names]

    def _fast_single_check(self, top, samples):
        """Isolate dominant speaker on loudest window; residual energy
        ratio decides whether a second speaker can be present. See
        Config.fast_single_residual_max for measured separation."""
        n = int(self.cfg.fast_single_window_s * SR)
        if len(samples) <= n:
            window, start = samples, 0
        else:
            energy = np.convolve(samples.astype(np.float64) ** 2,
                                 np.ones(n), "valid")
            start = int(np.argmax(energy))
            window = samples[start:start + n]
        info = self.registry.speakers[top]
        isolated, timing = self.engine.isolate(
            top, info["reference_path"], window)
        scores, ranked, emb_t = self._scores(isolated)
        others = [v for k, v in scores.items() if k != top]
        margin = round(scores[top] - max(others), 4) if others else scores[top]
        residual = self._residual_ratio(window, [isolated])
        passed = (residual is not None
                  and residual <= self.cfg.fast_single_residual_max
                  and scores[top] >= self.cfg.voiceprint_threshold
                  and margin >= self.cfg.margin_threshold)
        return {"passed": passed, "residual_ratio": residual,
                "self_score": scores[top], "margin": margin,
                "window_start_s": round(start / SR, 3),
                "timing": {**timing, "embedding_s": emb_t}}

    def _suspicious(self, track, reference_texts):
        """Failed track that still carries unexplained speech content:
        self score at verification level and a transcript unlike every
        accepted/dominant text. Evidence (probe_explore.json): fake probes
        on clean singles extract the dominant speaker (text similarity
        ~0.94-1.0 to raw, self <=0.41 except same-sex solo_A 0.464 at
        similarity 1.0); a true unseparated second speaker (historical
        male-male A track) shows self 0.483 with similarity 0.667."""
        if track["verified"] or track["self_score"] < self.cfg.voiceprint_threshold:
            return False
        if track["asr_chars"] < self.cfg.probe_min_asr_chars:
            return False
        return all(text_similarity(track["text"], ref) <= self.cfg.text_similarity_max
                   for ref in reference_texts if ref)

    @staticmethod
    def _track_summary(track):
        return {k: track[k] for k in
                ("speaker", "self_score", "margin", "asr_chars", "verified")}

    def _residual_ratio(self, mix, tracks):
        if not tracks:
            return None
        n = len(mix)
        total = np.zeros(n, dtype=np.float64)
        for tr in tracks:
            x = np.asarray(tr, dtype=np.float64)
            total[:min(n, len(x))] += x[:min(n, len(x))]
        denom = float(np.dot(total, total))
        if denom == 0:
            return None
        alpha = float(np.dot(mix, total) / denom)
        resid = np.asarray(mix, dtype=np.float64) - alpha * total
        return round(float(np.mean(resid ** 2) / max(np.mean(np.asarray(mix, dtype=np.float64) ** 2), 1e-12)), 4)

    def _emit_log(self, entry):
        with self._log_lock:
            self.log.append(entry)
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ---- main entry: one segment -----------------------------------------
    def process_segment(self, samples, sr=SR, start_s=0.0):
        cfg = self.cfg
        t0 = time.perf_counter()
        samples = np.asarray(samples, dtype=np.float32)
        duration = round(len(samples) / sr, 3)
        short = duration < cfg.short_utterance_s
        scores, ranked, emb_t = self._scores(samples)
        top, top_score = ranked[0]
        second, second_score = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = round(top_score - second_score, 4)
        single_accept = (top_score >= cfg.single_threshold
                         and margin >= cfg.single_margin)
        # non-top candidates over the probe gate, raw-score order
        over_gate = [n for n, s in ranked[1:] if s >= cfg.second_gate]
        probe_candidates = over_gate[:cfg.max_probe_candidates]
        probe_truncated = len(over_gate) > len(probe_candidates)
        result = {
            "start_s": round(start_s, 3), "end_s": round(start_s + duration, 3),
            "duration_s": duration, "path": None, "speakers": [],
            "raw_scores": scores, "top": top, "top_score": top_score,
            "second": second, "second_score": second_score, "margin": margin,
            "short_utterance": short, "degraded": False, "degrade_reasons": [],
            "memory_eligible": False, "residual_ratio": None,
            "probe_candidates": probe_candidates, "single_accept": single_accept,
        }
        timings = {"raw_embedding_s": emb_t}

        def finish(path):
            result["path"] = path
            result["elapsed_s"] = round(time.perf_counter() - t0, 3)
            result["rtf"] = round(result["elapsed_s"] / duration, 3) if duration else None
            result["timings"] = timings
            for sp in result["speakers"]:
                sp.pop("isolated_samples", None)
            self._emit_log({k: v for k, v in result.items()})
            return result

        def speaker_entry(name, text, self_score, mgn, verified=True,
                          dedupe=None):
            entry = {"speaker": name, "text": text, "self_score": self_score,
                     "margin": mgn, "verified": verified}
            if dedupe:
                entry["text_raw"] = dedupe["text_raw"]
                entry["deduped_segments"] = dedupe["deduped_segments"]
            return entry

        def unknown_entry(text):
            return {"speaker": None, "text": text, "self_score": top_score,
                    "margin": margin, "verified": False, "visitor": True}

        def raw_asr():
            text, asr_t = self.engine.asr(samples)
            timings["asr_s"] = asr_t
            dedupe = self.engine.last_asr_dedupe()
            if dedupe:
                result["asr_dedupe"] = dedupe
            return text

        # visitor: top below isolation line and nobody else over gate
        if top_score < cfg.voiceprint_threshold and not probe_candidates:
            result["speakers"] = [unknown_entry(raw_asr())]
            return finish("visitor")

        # no second-speaker evidence: single accept line decides
        if not probe_candidates:
            text = raw_asr()
            if single_accept:
                result["speakers"] = [speaker_entry(top, text, top_score, margin)]
                result["memory_eligible"] = not short
                return finish("single")
            result["degraded"] = True
            result["degrade_reasons"].append(
                f"原始最高分 {top_score}/margin {margin} 未达单人接受线 "
                f"{cfg.single_threshold}/{cfg.single_margin}，疑似陌生人或噪声下本人，不归属")
            result["speakers"] = [unknown_entry(text)]
            return finish("single_degraded")

        # multi: top below isolation line, or margin too small to name a
        # dominant speaker -> isolate top + all candidates, verify each
        if top_score < cfg.voiceprint_threshold or margin < cfg.margin_threshold:
            candidates = [top] + probe_candidates
            if len(candidates) > cfg.max_candidates:
                candidates = candidates[:cfg.max_candidates]
                probe_truncated = True
            tracks = self._run_tracks(candidates, samples)
            for tr in tracks:
                timings[f"isolate_{tr['speaker']}"] = tr["timing"]
            result["candidate_tracks"] = [self._track_summary(tr) for tr in tracks]
            verified = [tr for tr in tracks if tr["verified"]]
            kept = []
            for tr in sorted(verified, key=lambda x: -x["self_score"]):
                if any(text_similarity(tr["text"], k["text"]) > cfg.text_similarity_max
                       for k in kept):
                    result["degraded"] = True
                    result["degrade_reasons"].append(
                        f"{tr['speaker']} 轨转写与已保留轨高度相似，判为假轨丢弃")
                    continue
                kept.append(tr)
            result["residual_ratio"] = self._residual_ratio(
                samples, [tr["isolated_samples"] for tr in kept])
            if not kept:
                result["speakers"] = [unknown_entry(raw_asr())]
                return finish("visitor")
            kept_texts = [tr["text"] for tr in kept]
            for tr in tracks:
                if tr in kept or tr["verified"]:
                    continue
                if scores[tr["speaker"]] >= cfg.voiceprint_threshold or \
                        self._suspicious(tr, kept_texts):
                    result["degraded"] = True
                    result["degrade_reasons"].append(
                        f"候选 {tr['speaker']} 原始分 {scores[tr['speaker']]} 过线但隔离"
                        "验证未通过，疑似多人未完全分离")
            if len(kept) >= 3:
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"{len(kept)} 条轨验证通过，疑似 3 人以上同时说话")
            if probe_truncated:
                result["degraded"] = True
                result["degrade_reasons"].append("过门控候选超过探针上限，未全部排查")
            if result["residual_ratio"] is not None and \
                    result["residual_ratio"] > cfg.residual_ratio_max:
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
            result["speakers"] = [
                speaker_entry(tr["speaker"], tr["text"], tr["self_score"],
                              tr["margin"], dedupe=tr.get("asr_dedupe"))
                for tr in kept]
            result["memory_eligible"] = not short and not result["degraded"]
            return finish("multi")

        # probe: dominant speaker plausible; probe every candidate over
        # gate in raw-score order, parallel chunks, early stop on verified.
        # Dominant track rides in the first chunk when speculative.
        workers = max(1, cfg.parallel_workers)
        tracks_by_name = {}
        # Fast single check: only when it can save >=1 probe chunk
        # (>=2 candidates) and the raw single-accept line is met.
        # Runs first (window isolation ~1.5s): clean singles return
        # without any full probe; mixes pay that 1.5s, then the
        # dominant full track is scheduled into the probe chunks.
        fast_ran = False
        if single_accept and len(probe_candidates) >= 2:
            fast_ran = True
            fast = self._fast_single_check(top, samples)
            timings["fast_single_check"] = fast["timing"]
            result["fast_single_check"] = {
                k: fast[k] for k in ("passed", "residual_ratio",
                                     "self_score", "margin",
                                     "window_start_s")}
            if fast["passed"] and not probe_truncated:
                text = raw_asr()
                result["residual_ratio"] = fast["residual_ratio"]
                result["speakers"] = [
                    speaker_entry(top, text, top_score, margin)]
                result["memory_eligible"] = not short
                return finish("single")
        remaining = [n for n in probe_candidates if n not in tracks_by_name]
        if cfg.speculative_probe and top not in tracks_by_name:
            # dominant track rides along: first slot normally, second
            # slot after a fast check (first probe already done)
            pos = 1 if fast_ran and remaining else 0
            queue = remaining[:pos] + [top] + remaining[pos:]
        else:
            queue = remaining
        verified_probe = None
        for i in range(0, len(queue), workers):
            chunk = queue[i:i + workers]
            for tr in self._run_tracks(chunk, samples):
                tracks_by_name[tr["speaker"]] = tr
                timings[f"isolate_{tr['speaker']}"] = tr["timing"]
            done_probes = [tracks_by_name[n] for n in probe_candidates
                           if n in tracks_by_name]
            verified = [tr for tr in done_probes if tr["verified"]]
            if verified:
                verified_probe = max(verified, key=lambda x: x["self_score"])
                break
        probed = [tracks_by_name[n] for n in probe_candidates
                  if n in tracks_by_name]
        result["probes"] = [self._track_summary(tr) for tr in probed]
        # legacy single-probe field: the chosen / highest-self probe
        legacy = verified_probe or (max(probed, key=lambda x: x["self_score"])
                                    if probed else None)
        if legacy is not None:
            result["probe"] = self._track_summary(legacy)

        if verified_probe is not None:
            first = tracks_by_name.get(top)
            if first is None:
                first = self._isolate_and_analyze(top, samples)
                timings[f"isolate_{top}"] = first["timing"]
            sim = text_similarity(first["text"], verified_probe["text"])
            result["track_text_similarity"] = sim
            result["residual_ratio"] = self._residual_ratio(
                samples, [first["isolated_samples"],
                          verified_probe["isolated_samples"]])
            # other verified probes with distinct content => 3+ speakers
            extra = [tr for tr in probed
                     if tr["verified"] and tr is not verified_probe
                     and text_similarity(tr["text"], first["text"]) <= cfg.text_similarity_max
                     and text_similarity(tr["text"], verified_probe["text"]) <= cfg.text_similarity_max]
            if extra:
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"另有探针 {[tr['speaker'] for tr in extra]} 验证通过且内容不同，"
                    "疑似 3 人以上同时说话")
            for tr in probed:
                if not tr["verified"] and self._suspicious(
                        tr, [first["text"], verified_probe["text"]]):
                    result["degraded"] = True
                    result["degrade_reasons"].append(
                        f"探针 {tr['speaker']} 有未解释内容，疑似还有未拆出说话人")
            if probe_truncated:
                result["degraded"] = True
                result["degrade_reasons"].append("过门控候选超过探针上限，未全部排查")
            if result["residual_ratio"] is not None and \
                    result["residual_ratio"] > cfg.residual_ratio_max:
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
            if sim > cfg.text_similarity_max or not first["verified"]:
                # probe verified but dominant track is a fake / unverified:
                # keep only the verified probe speaker, never label the top
                result["degraded"] = True
                result["degrade_reasons"].append(
                    "探针验证通过但占优轨未验证或两轨转写高度相似，只保留探针说话人")
                result["speakers"] = [speaker_entry(
                    verified_probe["speaker"], verified_probe["text"],
                    verified_probe["self_score"], verified_probe["margin"],
                    dedupe=verified_probe.get("asr_dedupe"))]
                return finish("probe_degraded")
            result["speakers"] = [
                speaker_entry(top, first["text"], first["self_score"],
                              first["margin"], dedupe=first.get("asr_dedupe")),
                speaker_entry(verified_probe["speaker"], verified_probe["text"],
                              verified_probe["self_score"], verified_probe["margin"],
                              dedupe=verified_probe.get("asr_dedupe")),
            ]
            result["memory_eligible"] = not short and not result["degraded"]
            return finish("probe")

        # all probes failed: clean single vs stranger vs unseparated overlap.
        # Clean single evidence: raw top/margin over the single-accept line,
        # every probe track either low-self or just re-extracting the
        # dominant content (not suspicious), residual explained by the
        # dominant track. Strangers fail the accept line (top 0.47-0.50).
        text = raw_asr()
        first = tracks_by_name.get(top)
        if first is None and fast_ran:
            # fast check failed: need full-track residual before any
            # clean-single accept (noisy singles pass on full residual)
            first = self._isolate_and_analyze(top, samples)
            timings[f"isolate_{top}"] = first["timing"]
        if first is not None:
            result["residual_ratio"] = self._residual_ratio(
                samples, [first["isolated_samples"]])
            timings["speculative_wasted_s"] = round(
                first["timing"]["isolation_s"] + first["timing"]["embedding_s"]
                + first["timing"]["asr_s"], 3)
        suspicious = [tr for tr in probed if self._suspicious(tr, [text])]
        if single_accept and not suspicious and not probe_truncated and \
                (result["residual_ratio"] is None
                 or result["residual_ratio"] <= cfg.residual_ratio_max):
            result["speakers"] = [speaker_entry(top, text, top_score, margin)]
            result["memory_eligible"] = not short
            return finish("single")
        result["degraded"] = True
        if top_score < cfg.single_threshold:
            result["degrade_reasons"].append(
                f"探针全失败且原始最高分 {top_score} 未达单人接受线 "
                f"{cfg.single_threshold}，疑似陌生人，不归属")
            result["speakers"] = [unknown_entry(text)]
            return finish("visitor")
        if suspicious:
            result["degrade_reasons"].append(
                f"探针 {[tr['speaker'] for tr in suspicious]} 有未解释内容，"
                "疑似多人重叠未分离")
        if probe_truncated:
            result["degrade_reasons"].append("过门控候选超过探针上限，未全部排查")
        if result["residual_ratio"] is not None and \
                result["residual_ratio"] > cfg.residual_ratio_max:
            result["degrade_reasons"].append(
                f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
        if margin < cfg.single_margin:
            result["degrade_reasons"].append(
                f"原始 margin {margin} 未达单人接受线 {cfg.single_margin}，"
                "探针全失败但不能确认单人")
        result["speakers"] = [unknown_entry(text)]
        return finish("probe_degraded")

    # ---- long audio: VAD segment -> per-segment orchestration -------------
    def process_long(self, samples, sr=SR):
        t0 = time.perf_counter()
        seg = segment_audio(samples, sr, self.cfg)
        results = [self.process_segment(s["samples"], sr, start_s=s["start_s"])
                   for s in seg["segments"]]
        speakers = {}
        for r in results:
            for sp in r["speakers"]:
                if sp["speaker"]:
                    speakers.setdefault(sp["speaker"], []).append(
                        {"start_s": r["start_s"], "end_s": r["end_s"], "text": sp["text"]})
        return {
            "vad_backend": seg["backend"],
            "duration_s": round(len(samples) / sr, 3),
            "segments": results,
            "speakers": speakers,
            "recognized_speakers": sorted(speakers),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
