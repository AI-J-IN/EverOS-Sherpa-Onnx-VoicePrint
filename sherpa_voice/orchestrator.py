"""Orchestration: residual-first multi-candidate probe isolation
(strategy c, revised 2026-12-26 after audio_v2, then again after the
10-person complex_test; see results/audio_v2/FIX_REPORT.md and
results/complex_test/FIX_REPORT.md).

Why revised: with a 7-person registry the single second-place probe
probes the wrong person (the true second speaker is often 3rd/4th by raw
score, and same-sex/same-corpus registrants inflate clean singles'
second scores), and a dominant-speaker mix can push the true second
speaker's raw score to 0.20, below the old 0.29 gate (silent miss,
eligible=true). True strangers also reach raw top 0.47-0.50, so the raw
single-accept line (0.55/0.20) is split from the isolation-track
verification line (0.45/0.08).

10-person revision: at 10 registrants clean singles' second scores reach
0.42-0.50, >4 candidates pass the gate (probe truncation degraded even
0.91-self singles), and the true second speaker's raw rank runs to 6th+
(raw 0.019 in one case) so raw-order probing capped at 4 misses them.
Raw scores answer "who is dominant", not "how many speakers", so
speaker-count evidence is now residual-first: isolate the dominant
speaker on the loudest window; low residual energy => single (over-gate
撞脸 candidates are cleared without probing); high residual => probe
candidates ordered by the residual waveform's embedding scores (true
second ranked first in 19/20 complex_test mixes), expanding below the
adaptive gate. Third-speaker suspicion after a verified pair likewise
rests on unexplained residual energy, not fake-probe residue or
truncation alone. The probe gate adapts to registry size
(Config.gate_for_registry) as fallback when residual is inconclusive.

Paths:
- single: raw single-accept line met and window residual explained, or
  every probed candidate failed verification and full-track residual
  is explained. Eligible.
- single_degraded: no candidate over gate but raw top/margin below the
  single-accept line (possible stranger / noisy self): speaker unknown,
  not eligible.
- probe: top >= voiceprint_threshold, candidates probed in residual-
  score order when residual evidence exists, else raw-score order
  (parallel chunks, early stop on first verified); a verified probe +
  verified top track => both speakers.
- probe_degraded: probes all failed but single-accept line not met
  (margin too small), or unexplained residual energy remains: speaker
  unknown or dominant-only, not eligible.
- multi: top >= threshold but margin < margin_threshold, or top below
  threshold with candidates over gate: isolate top + candidates, verify
  each, dedupe by transcript similarity. Failed candidates / truncation
  degrade only when residual energy stays unexplained.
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
from .diarization import Diarizer
from .vad import segment_audio


class Orchestrator:
    def __init__(self, engine, registry, cfg=None, log_path=None):
        self.engine = engine
        self.registry = registry
        self.cfg = cfg or Config()
        self.log_path = Path(log_path) if log_path else None
        self.log = []
        self._log_lock = threading.Lock()
        self.diarizer = Diarizer(self.cfg)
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
        ratio decides whether a second speaker can be present, and the
        residual waveform's embedding ranks the other registrants as
        second-speaker candidates. See Config.fast_single_residual_max
        for measured separation."""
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
        # residual waveform embedding -> candidate ranking
        win = np.asarray(window, dtype=np.float64)
        iso = np.asarray(isolated, dtype=np.float64)
        denom = float(np.dot(iso, iso))
        alpha = float(np.dot(win, iso) / denom) if denom else 0.0
        resid_wave = (win - alpha * iso).astype(np.float32)
        resid_scores, resid_ranked, resid_t = self._scores(resid_wave)
        residual_ranked = [(name, s) for name, s in resid_ranked if name != top]
        passed = (residual is not None
                  and residual <= self.cfg.fast_single_residual_max
                  and scores[top] >= self.cfg.voiceprint_threshold
                  and margin >= self.cfg.margin_threshold)
        return {"passed": passed, "residual_ratio": residual,
                "self_score": scores[top], "margin": margin,
                "window_start_s": round(start / SR, 3),
                "residual_ranked": residual_ranked,
                "timing": {**timing, "embedding_s": emb_t,
                           "residual_embedding_s": resid_t}}

    def _suspicious(self, track, reference_texts):
        """Failed track that still carries unexplained speech content:
        self score at verification level and a transcript very unlike
        every accepted/dominant text. Evidence: fake probes on clean
        singles extract the dominant speaker (similarity 0.94-1.0 in
        10-person diagnose.json, even at self 0.53); fakes in mixes
        extract one of the true texts. Similarity threshold recalibrated
        0.70 -> 0.60 (Config.suspicious_similarity_max); callers only let
        this degrade when residual energy is also unexplained."""
        if track["verified"] or track["self_score"] < self.cfg.voiceprint_threshold:
            return False
        if track["asr_chars"] < self.cfg.probe_min_asr_chars:
            return False
        return all(text_similarity(track["text"], ref)
                   <= self.cfg.suspicious_similarity_max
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

    def _window_tops(self, samples):
        """2s windows (hop 1s) of raw segment: registry top per window."""
        cfg = self.cfg
        win = int(cfg.eligible_gate_window_s * SR)
        hop = int(cfg.eligible_gate_hop_s * SR)
        if len(samples) <= win:
            starts = [0]
        else:
            starts = list(range(0, len(samples) - win + 1, hop))
            if starts[-1] + win < len(samples):
                starts.append(len(samples) - win)
        seg_rms = float(np.sqrt(np.mean(
            np.asarray(samples, dtype=np.float64) ** 2))) or 1e-9
        # 20ms frame RMS for voiced ratio: pause-dominated windows
        # are not speaker evidence
        frame = SR // 50
        n_frames = len(samples) // frame
        if n_frames:
            fr = np.asarray(samples[:n_frames * frame],
                            dtype=np.float64).reshape(n_frames, frame)
            frame_rms = np.sqrt(np.mean(fr ** 2, axis=1))
            voiced_thresh = 0.12 * float(np.percentile(frame_rms, 90))
        else:
            frame_rms, voiced_thresh = np.zeros(0), 0.0
        out = []
        for st in starts:
            w = samples[st:st + win]
            scores, ranked, _ = self._scores(w)
            rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
            f0, f1 = st // frame, min(n_frames, (st + win) // frame)
            voiced = (float(np.mean(frame_rms[f0:f1] >= voiced_thresh))
                      if f1 > f0 and voiced_thresh > 0 else 0.0)
            # median frame spectral flatness: noise-like windows
            # (flat spectrum) are not speaker evidence
            flats = []
            for i in range(0, len(w) - 1024, 1024):
                spec = np.abs(np.fft.rfft(
                    w[i:i + 1024].astype(np.float64)
                    * np.hanning(1024))) + 1e-9
                flats.append(float(np.exp(np.mean(np.log(spec)))
                                   / np.mean(spec)))
            out.append({"t": round(st / SR, 2), "top": ranked[0][0],
                        "top_score": ranked[0][1],
                        "rms_ratio": round(rms / seg_rms, 2),
                        "voiced_ratio": round(voiced, 2),
                        "flatness": round(float(np.median(flats)), 3)
                        if flats else 0.0})
        return out

    def _eligible_gate(self, samples, accepted, tracks=None):
        """Block memory_eligible when windowed evidence shows a voice
        that is not among the accepted speakers (unregistered
        contamination / missed speaker). See Config.eligible_gate_*.
        Returns evidence dict; caller applies block to result."""
        cfg = self.cfg
        evidence = {"blocked": False, "reasons": []}
        if not cfg.eligible_gate_enabled:
            evidence["disabled"] = True
            return evidence
        if len(samples) / SR < cfg.eligible_gate_min_duration_s:
            evidence["skipped_short"] = True
            return evidence
        windows = self._window_tops(samples)
        evidence["windows"] = windows
        loud = [w for w in windows
                if w["rms_ratio"] >= cfg.eligible_gate_window_rms_ratio_min
                and w.get("voiced_ratio", 1.0)
                >= cfg.eligible_gate_window_voiced_ratio_min
                and w.get("flatness", 0.0)
                <= cfg.eligible_gate_window_flatness_max]
        if loud:
            evidence["min_window_top"] = min(w["top_score"] for w in loud)
        low_windows = [w for w in loud
                       if w["top_score"] < cfg.eligible_gate_min_window_top]
        # persistence of low windows (see Config): lone transient
        # low window in a long segment must not block
        max_run, run, prev_t = 0, 0, None
        for w in low_windows:
            run = run + 1 if prev_t is not None and \
                w["t"] - prev_t <= cfg.eligible_gate_hop_s * 1.5 else 1
            max_run = max(max_run, run)
            prev_t = w["t"]
        low_share = len(low_windows) / len(loud) if loud else 0.0
        evidence["loud_window_count"] = len(loud)
        evidence["low_window_count"] = len(low_windows)
        evidence["low_max_consecutive"] = max_run
        evidence["low_share"] = round(low_share, 3)
        for w in loud:
            if w["top"] not in accepted and \
                    w["top_score"] >= cfg.eligible_gate_identity_min:
                evidence["reasons"].append(
                    f"{w['t']}s 窗口说话人疑似 {w['top']}"
                    f"（{w['top_score']}），不在已认出说话人内")
        if low_windows and not tracks:
            if max_run >= cfg.eligible_gate_low_min_consecutive or \
                    low_share >= cfg.eligible_gate_low_min_share:
                for w in low_windows:
                    evidence["reasons"].append(
                        f"{w['t']}s 窗口声纹最高分 {w['top_score']} 低于 "
                        f"{cfg.eligible_gate_min_window_top}，疑似未注册说话人")
            else:
                evidence["ignored_low_windows"] = [
                    {"t": w["t"], "top_score": w["top_score"],
                     "rms_ratio": w["rms_ratio"],
                     "voiced_ratio": w.get("voiced_ratio")}
                    for w in low_windows]
        # isolated-track windows: extraction pulling a loud voice that
        # does not embed as the target speaker
        seg_rms = float(np.sqrt(np.mean(
            np.asarray(samples, dtype=np.float64) ** 2))) or 1e-9
        track_evidence = {}
        for name, tr in (tracks or {}).items():
            iso = tr.get("isolated_samples")
            if iso is None:
                continue
            win = int(cfg.eligible_gate_window_s * SR)
            hop = int(cfg.eligible_gate_hop_s * SR)
            if len(iso) <= win:
                starts = [0]
            else:
                starts = list(range(0, len(iso) - win + 1, hop))
                if starts[-1] + win < len(iso):
                    starts.append(len(iso) - win)
            rows = []
            for st in starts:
                w = iso[st:st + win]
                scores, _, _ = self._scores(w)
                rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
                rows.append({"t": round(st / SR, 2),
                             "self": scores[name],
                             "rms_ratio": round(rms / seg_rms, 2)})
            track_evidence[name] = rows
            weak_reported = False
            for r in rows:
                if r["self"] < cfg.eligible_gate_track_self_min and \
                        r["rms_ratio"] >= cfg.eligible_gate_track_rms_ratio_min:
                    evidence["reasons"].append(
                        f"{name} 隔离轨 {r['t']}s 窗口自分数 {r['self']} "
                        f"且能量高，疑似抽入未注册人声")
                elif low_windows and not weak_reported and \
                        r["self"] < cfg.eligible_gate_track_weak_self_min and \
                        r["rms_ratio"] >= cfg.eligible_gate_track_weak_rms_ratio_min:
                    weak_reported = True
                    evidence["reasons"].append(
                        f"窗口声纹最高分 {evidence['min_window_top']} 偏低且 "
                        f"{name} 隔离轨 {r['t']}s 窗口自分数 {r['self']}，"
                        "疑似未注册说话人污染")
        if track_evidence:
            evidence["track_windows"] = track_evidence
        evidence["blocked"] = bool(evidence["reasons"])
        return evidence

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
        # non-top candidates: floor gate (safety) and registry-adaptive
        # gate (initial suspicion; residual evidence overrides both ways)
        n_registry = len(ranked)
        adaptive_gate = cfg.gate_for_registry(n_registry)
        floor_candidates = [n for n, s in ranked[1:] if s >= cfg.second_gate]
        over_gate = [n for n, s in ranked[1:] if s >= adaptive_gate]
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
            "registry_size": n_registry, "probe_gate": adaptive_gate,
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

        def apply_eligible_gate(accepted, tracks=None):
            """Final contamination gate before memory_eligible=True."""
            if not result["memory_eligible"]:
                return
            gate = self._eligible_gate(samples, accepted, tracks)
            result["eligible_gate"] = gate
            if gate["blocked"]:
                result["memory_eligible"] = False
                result["degraded"] = True
                result["degraded_reason"] = "unregistered_voice"
                result["degrade_reasons"].extend(gate["reasons"])

        # residual-first speaker-count evidence: whenever a dominant
        # speaker is plausible, isolate them on the loudest window.
        # Low residual + raw single-accept => single, clearing any
        # over-gate撞脸 candidates without probing (the 10-person
        # truncation degradation). High residual => probe candidates in
        # residual-score order, expanding below the adaptive gate (true
        # second speakers can rank 6th+ by raw score). Expansion is
        # gated on top >= single_threshold so strangers (top 0.47-0.50)
        # keep the capped floor-candidate probing.
        fast = None
        if top_score >= cfg.voiceprint_threshold and \
                (single_accept or floor_candidates):
            fast = self._fast_single_check(top, samples)
            timings["fast_single_check"] = fast["timing"]
            result["fast_single_check"] = {
                k: fast[k] for k in ("passed", "residual_ratio",
                                     "self_score", "margin",
                                     "window_start_s")}
            result["residual_ranked"] = [
                [n, s] for n, s in fast["residual_ranked"][:4]]
            if single_accept and fast["passed"]:
                text = raw_asr()
                result["residual_ratio"] = fast["residual_ratio"]
                result["speakers"] = [
                    speaker_entry(top, text, top_score, margin)]
                result["memory_eligible"] = not short
                apply_eligible_gate([top])
                return finish("single")
            resid_high = (fast["residual_ratio"] is not None
                          and fast["residual_ratio"]
                          > cfg.fast_single_residual_max)
            if resid_high and top_score >= cfg.single_threshold:
                expanded = [n for n, s in fast["residual_ranked"]
                            if s >= cfg.residual_candidate_min]
                if len(expanded) < 2:
                    expanded = [n for n, s in fast["residual_ranked"][:2]]
                probe_candidates = expanded[:cfg.max_probe_candidates_expanded]
                probe_truncated = len(expanded) > len(probe_candidates)
                result["probe_order"] = "residual_expanded"
            elif not single_accept and floor_candidates:
                # order floor candidates by residual score, capped
                rscore = dict(fast["residual_ranked"])
                probe_candidates = sorted(
                    floor_candidates,
                    key=lambda n: -rscore.get(n, -1.0))[:cfg.max_probe_candidates]
                probe_truncated = len(floor_candidates) > len(probe_candidates)
                result["probe_order"] = "residual"
            result["probe_candidates"] = probe_candidates
        elif not single_accept and floor_candidates:
            # no residual evidence (top below isolation line): floor
            # candidates still get probed / multi-isolated
            probe_candidates = floor_candidates[:cfg.max_probe_candidates]
            probe_truncated = len(floor_candidates) > len(probe_candidates)
            result["probe_candidates"] = probe_candidates

        # visitor: top below isolation line and nobody else over gate
        if top_score < cfg.voiceprint_threshold and not floor_candidates:
            result["speakers"] = [unknown_entry(raw_asr())]
            return finish("visitor")

        # no second-speaker evidence: single accept line decides
        if not probe_candidates:
            text = raw_asr()
            if single_accept:
                result["speakers"] = [speaker_entry(top, text, top_score, margin)]
                result["memory_eligible"] = not short
                apply_eligible_gate([top])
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
            # residual is primary: failed candidates / truncation only
            # degrade when kept tracks leave unexplained energy
            resid_unexplained = (result["residual_ratio"] is not None
                                 and result["residual_ratio"]
                                 > cfg.residual_ratio_max)
            if resid_unexplained:
                for tr in tracks:
                    if tr in kept or tr["verified"]:
                        continue
                    if scores[tr["speaker"]] >= cfg.voiceprint_threshold or \
                            self._suspicious(tr, kept_texts):
                        result["degraded"] = True
                        result["degrade_reasons"].append(
                            f"候选 {tr['speaker']} 原始分 {scores[tr['speaker']]} 过线但隔离"
                            "验证未通过，疑似多人未完全分离")
                if probe_truncated:
                    result["degraded"] = True
                    result["degrade_reasons"].append("过门控候选超过探针上限，未全部排查")
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
            if len(kept) >= 3:
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"{len(kept)} 条轨验证通过，疑似 3 人以上同时说话")
            result["speakers"] = [
                speaker_entry(tr["speaker"], tr["text"], tr["self_score"],
                              tr["margin"], dedupe=tr.get("asr_dedupe"))
                for tr in kept]
            result["memory_eligible"] = not short and not result["degraded"]
            apply_eligible_gate([tr["speaker"] for tr in kept],
                                {tr["speaker"]: tr for tr in kept})
            return finish("multi")

        # probe: dominant speaker plausible; probe candidates in
        # residual-score order (residual evidence) or raw-score order,
        # parallel chunks, early stop on verified. Dominant track rides
        # in the first chunk when speculative (residual ordering puts
        # the likely true second in the same chunk).
        workers = max(1, cfg.parallel_workers)
        tracks_by_name = {}
        remaining = [n for n in probe_candidates if n not in tracks_by_name]
        if cfg.speculative_probe and top not in tracks_by_name:
            queue = [top] + remaining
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
            # third-speaker suspicion rests on unexplained residual
            # energy after removing both tracks, not fake-probe residue
            # or truncation alone (10-person fix)
            if result["residual_ratio"] is not None and \
                    result["residual_ratio"] > cfg.residual_ratio_max:
                for tr in probed:
                    if not tr["verified"] and self._suspicious(
                            tr, [first["text"], verified_probe["text"]]):
                        result["degrade_reasons"].append(
                            f"探针 {tr['speaker']} 有未解释内容，疑似还有未拆出说话人")
                if probe_truncated:
                    result["degrade_reasons"].append(
                        "过门控候选超过探针上限，未全部排查")
                result["degraded"] = True
                result["degrade_reasons"].append(
                    f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
            if sim > cfg.text_similarity_max and single_accept \
                    and first["verified"] and not extra:
                # verified probe re-extracting the dominant content is a
                # fake (residual expansion can surface a撞脸 candidate
                # whose isolation verifies, e.g. solo Jules -> Maya);
                # if the dominant track alone explains the energy, this
                # is a single speaker
                top_residual = self._residual_ratio(
                    samples, [first["isolated_samples"]])
                if top_residual is not None and \
                        top_residual <= cfg.residual_ratio_max:
                    result["degraded"] = False
                    result["degrade_reasons"] = []
                    result["residual_ratio"] = top_residual
                    result["speakers"] = [speaker_entry(
                        top, first["text"], first["self_score"],
                        first["margin"], dedupe=first.get("asr_dedupe"))]
                    result["memory_eligible"] = not short
                    apply_eligible_gate([top], {top: first})
                    return finish("single")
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
            apply_eligible_gate(
                [top, verified_probe["speaker"]],
                {top: first, verified_probe["speaker"]: verified_probe})
            return finish("probe")

        # all probes failed: clean single vs stranger vs unseparated
        # overlap. Residual is primary: raw single-accept line met and
        # full-track residual explained => single, regardless of
        # suspicious fake-probe residue or truncation (isolation-poor /
        # noisy singles land here). Strangers fail the accept line
        # (top 0.47-0.50).
        text = raw_asr()
        first = tracks_by_name.get(top)
        if first is None and single_accept:
            # need full-track residual before any clean-single accept
            first = self._isolate_and_analyze(top, samples)
            timings[f"isolate_{top}"] = first["timing"]
        if first is not None:
            result["residual_ratio"] = self._residual_ratio(
                samples, [first["isolated_samples"]])
            timings["speculative_wasted_s"] = round(
                first["timing"]["isolation_s"] + first["timing"]["embedding_s"]
                + first["timing"]["asr_s"], 3)
        suspicious = [tr for tr in probed if self._suspicious(tr, [text])]
        if single_accept and result["residual_ratio"] is not None and \
                result["residual_ratio"] <= cfg.residual_ratio_max:
            result["speakers"] = [speaker_entry(top, text, top_score, margin)]
            result["memory_eligible"] = not short
            apply_eligible_gate([top], {top: first} if first else None)
            return finish("single")
        result["degraded"] = True
        if top_score < cfg.single_threshold:
            result["degrade_reasons"].append(
                f"探针全失败且原始最高分 {top_score} 未达单人接受线 "
                f"{cfg.single_threshold}，疑似陌生人，不归属")
            result["speakers"] = [unknown_entry(text)]
            return finish("visitor")
        if result["residual_ratio"] is not None and \
                result["residual_ratio"] > cfg.residual_ratio_max:
            if suspicious:
                result["degrade_reasons"].append(
                    f"探针 {[tr['speaker'] for tr in suspicious]} 有未解释内容，"
                    "疑似多人重叠未分离")
            if probe_truncated:
                result["degrade_reasons"].append(
                    "过门控候选超过探针上限，未全部排查")
            result["degrade_reasons"].append(
                f"残差能量比 {result['residual_ratio']} 过高，疑似还有未拆出说话人")
        if margin < cfg.single_margin:
            result["degrade_reasons"].append(
                f"原始 margin {margin} 未达单人接受线 {cfg.single_margin}，"
                "探针全失败但不能确认单人")
        result["speakers"] = [unknown_entry(text)]
        return finish("probe_degraded")

    # ---- long audio: diarization/VAD segment -> per-segment orchestration --
    def _diarization_chunks(self, samples, sr):
        """Diarization segments merged/chunked for process_segment, or
        None to fall back to VAD (model missing, disabled, or failure).
        Overlapping clusters keep separate chunks (marked overlap);
        identity/eligibility is still decided per chunk downstream."""
        diar = self.diarizer.process(samples, sr)
        if not diar:
            return None, None
        cfg = self.cfg
        merged = []
        for s in diar["segments"]:
            if (merged and merged[-1]["cluster"] == s["cluster"]
                    and s["start_s"] - merged[-1]["end_s"]
                    <= cfg.diarization_merge_gap_s):
                merged[-1]["end_s"] = max(merged[-1]["end_s"], s["end_s"])
            else:
                merged.append(dict(s))
        chunks = []
        for s in merged:
            t = s["start_s"]
            while s["end_s"] - t > cfg.diarization_max_chunk_s:
                chunks.append({"start_s": t,
                               "end_s": t + cfg.diarization_max_chunk_s,
                               "cluster": s["cluster"]})
                t += cfg.diarization_max_chunk_s
            if s["end_s"] - t >= 0.2:
                chunks.append({"start_s": t, "end_s": s["end_s"],
                               "cluster": s["cluster"]})
        for c in chunks:
            c["overlap"] = any(
                o is not c and o["cluster"] != c["cluster"]
                and o["start_s"] < c["end_s"] and c["start_s"] < o["end_s"]
                for o in chunks)
            c["samples"] = np.asarray(
                samples[int(c["start_s"] * sr):int(c["end_s"] * sr)],
                dtype=np.float32)
        return chunks, diar

    def _interior_support(self, samples, sr, name):
        """Max raw window score for `name` over interior 1s windows
        (edges excluded). True second speakers keep support away from
        segment edges; boundary-tail / extraction fakes do not.
        See Config.boundary_* for measured separation."""
        cfg = self.cfg
        win = int(cfg.boundary_support_window_s * sr)
        hop = int(cfg.boundary_support_hop_s * sr)
        edge = int(cfg.boundary_edge_window_s * sr)
        if len(samples) < win + 2 * edge:
            return None
        seg_rms = float(np.sqrt(np.mean(
            np.asarray(samples, dtype=np.float64) ** 2))) or 1e-9
        best = None
        for st in range(edge, len(samples) - win - edge + 1, hop):
            w = samples[st:st + win]
            if float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) \
                    < 0.3 * seg_rms:
                continue
            scores, _, _ = self._scores(w)
            best = scores[name] if best is None else max(best, scores[name])
        return best

    def _boundary_guard(self, chunks, results, sr):
        """Process_long boundary-tail guard (Config.boundary_*):
        (1) non-dominant verified tracks without interior window
        support are extraction/boundary fakes -> suspect, never
        eligible, excluded from timeline/recognized;
        (2) eligible single-speaker segments whose edge window tops a
        different speaker (facing a different-speaker neighbour) are
        edge-trimmed and reprocessed, or degraded if the rerun is not
        a clean single of the same speaker."""
        cfg = self.cfg
        if not cfg.boundary_guard_enabled:
            return results
        for idx, (chunk, r) in enumerate(zip(chunks, results)):
            samples = chunk["samples"]
            verified = [sp for sp in r["speakers"]
                        if sp["speaker"] and sp["verified"]]
            if len(verified) >= 2:
                dominant = r["top"] if any(
                    sp["speaker"] == r["top"] for sp in verified) \
                    else max(verified, key=lambda s: s["self_score"])["speaker"]
                for sp in verified:
                    if sp["speaker"] == dominant:
                        continue
                    support = self._interior_support(
                        samples, sr, sp["speaker"])
                    if support is None:
                        continue
                    sp["boundary_support"] = support
                    if support < cfg.boundary_support_min:
                        sp["boundary_suspect"] = True
                        sp["memory_eligible"] = False
                        r["degraded"] = True
                        r.setdefault("degraded_reason", "boundary_tail")
                        r["degrade_reasons"].append(
                            f"{sp['speaker']} 轨内部窗口声纹支持 {support} "
                            f"低于 {cfg.boundary_support_min}，疑似段边界尾音/"
                            "抽取假轨，不入记忆")
                continue
            if not (r["memory_eligible"] and len(verified) == 1
                    and len(r["speakers"]) == 1):
                continue
            speaker = verified[0]["speaker"]

            def neighbour_differs(other_idx):
                if not 0 <= other_idx < len(results):
                    return False
                oc, orr = chunks[other_idx], results[other_idx]
                if (chunk.get("cluster") is not None
                        and oc.get("cluster") is not None):
                    return oc["cluster"] != chunk["cluster"]
                # dominant speaker differs (a neighbour segment may
                # carry a suspect fake track of this speaker; that
                # must not suppress the edge check)
                return orr["top"] != speaker

            seg_rms = float(np.sqrt(np.mean(
                np.asarray(samples, dtype=np.float64) ** 2))) or 1e-9
            win = int(cfg.boundary_edge_window_s * sr)
            suspect = {}
            for side, other_idx, edge_audio in (
                    ("head", idx - 1, samples[:win]),
                    ("tail", idx + 1, samples[-win:])):
                if len(edge_audio) < win or not neighbour_differs(other_idx):
                    continue
                other = chunks[other_idx]
                gap = (chunk["start_s"] - other["end_s"] if side == "head"
                       else other["start_s"] - chunk["end_s"])
                if gap > cfg.boundary_adjacent_gap_s:
                    continue
                if float(np.sqrt(np.mean(
                        edge_audio.astype(np.float64) ** 2))) < 0.3 * seg_rms:
                    continue
                scores, ranked, _ = self._scores(edge_audio)
                top, top_score = ranked[0]
                neighbour_speakers = [sp["speaker"] for sp in
                                      results[other_idx]["speakers"]
                                      if sp["speaker"] and sp["verified"]]
                top_min = (cfg.boundary_edge_top_min
                           if top in neighbour_speakers
                           else cfg.boundary_edge_top_min_unmatched)
                if (top != speaker
                        and top_score >= top_min
                        and top_score - scores[speaker]
                        >= cfg.boundary_edge_margin_min):
                    suspect[side] = {"edge_top": top,
                                     "edge_top_score": top_score,
                                     "speaker_score": scores[speaker]}
            if not suspect:
                continue
            trim = int(cfg.boundary_trim_s * sr)
            lo = trim if "head" in suspect else 0
            hi = len(samples) - trim if "tail" in suspect else len(samples)
            rerun = None
            if hi - lo >= int(1.0 * sr):
                rerun = self.process_segment(
                    samples[lo:hi], sr,
                    start_s=chunk["start_s"] + lo / sr)
            if (rerun is not None and len(rerun["speakers"]) == 1
                    and rerun["speakers"][0]["speaker"] == speaker
                    and rerun["speakers"][0]["verified"]):
                keep = {k: r[k] for k in
                        ("cluster", "overlap", "guest_label") if k in r}
                rerun.update(keep)
                rerun["boundary_trimmed"] = {
                    "sides": sorted(suspect), "trim_s": cfg.boundary_trim_s,
                    "evidence": suspect}
                results[idx] = rerun
            else:
                r["memory_eligible"] = False
                r["degraded"] = True
                r.setdefault("degraded_reason", "boundary_tail")
                r["degrade_reasons"].append(
                    f"段{'/'.join(sorted(suspect))}边缘窗口疑似邻段说话人"
                    f"尾音（{suspect}），裁剪重跑未确认干净单人，不入记忆")
                r["boundary_suspect"] = suspect
        return results

    def process_long(self, samples, sr=SR, use_diarization=None):
        """Long audio -> per-segment orchestration + timeline.

        Segmentation: speaker diarization when available (turn-taking
        without pauses still splits; unregistered clusters get stable
        访客N labels within the recording), else Silero/energy VAD.
        use_diarization=False forces the VAD path. The utterance path
        is untouched. New fields (segmentation_backend, diarization,
        timeline, per-segment cluster/guest_label/overlap) are additive.
        """
        t0 = time.perf_counter()
        if use_diarization is None:
            use_diarization = self.cfg.diarization_enabled
        chunks, diar = (self._diarization_chunks(samples, sr)
                        if use_diarization else (None, None))
        if chunks:
            backend, vad_backend = "diarization", None
        else:
            seg = segment_audio(samples, sr, self.cfg)
            chunks, backend = seg["segments"], "vad"
            vad_backend = seg["backend"]
        results = []
        guest_labels = {}  # cluster -> 访客N, first-appearance order
        for s in chunks:
            r = self.process_segment(s["samples"], sr, start_s=s["start_s"])
            r["cluster"] = s.get("cluster")
            r["overlap"] = bool(s.get("overlap"))
            r["guest_label"] = None
            if (r["cluster"] is not None
                    and any(not sp["speaker"] for sp in r["speakers"])):
                if r["cluster"] not in guest_labels:
                    guest_labels[r["cluster"]] = f"访客{len(guest_labels) + 1}"
                r["guest_label"] = guest_labels[r["cluster"]]
            results.append(r)
        results = self._boundary_guard(chunks, results, sr)
        speakers, timeline = {}, []
        for r in results:
            for sp in r["speakers"]:
                if sp.get("boundary_suspect"):
                    continue
                label = sp["speaker"] or r["guest_label"] or "访客"
                entry = {"start_s": r["start_s"], "end_s": r["end_s"],
                         "speaker": sp["speaker"], "label": label,
                         "cluster": r["cluster"], "overlap": r["overlap"],
                         "text": sp["text"],
                         "memory_eligible": bool(r["memory_eligible"]
                                                 and sp["verified"]
                                                 and sp["speaker"]
                                                 and sp.get("memory_eligible")
                                                 is not False)}
                # Overlapping chunks are processed independently and can
                # both surface the same verified track; keep one copy.
                if any(e["speaker"] and e["speaker"] == entry["speaker"]
                       and e["text"] == entry["text"]
                       and e["start_s"] < entry["end_s"]
                       and entry["start_s"] < e["end_s"] for e in timeline):
                    continue
                timeline.append(entry)
                if sp["speaker"]:
                    speakers.setdefault(sp["speaker"], []).append(
                        {"start_s": r["start_s"], "end_s": r["end_s"],
                         "text": sp["text"]})
        timeline.sort(key=lambda e: (e["start_s"], e["end_s"]))
        return {
            "vad_backend": vad_backend,
            "segmentation_backend": backend,
            "diarization": ({"clusters": diar["clusters"],
                             "elapsed_s": diar["elapsed_s"],
                             "guest_labels": {str(k): v for k, v
                                              in guest_labels.items()}}
                            if diar else None),
            "duration_s": round(len(samples) / sr, 3),
            "segments": results,
            "timeline": timeline,
            "speakers": speakers,
            "recognized_speakers": sorted(speakers),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
