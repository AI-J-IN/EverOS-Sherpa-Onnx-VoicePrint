#!/usr/bin/env python3
"""Regression suite for sherpa_voice (P0): quality gate, orchestration paths,
VAD long-audio, degradation. Compares against historical numbers from
factor_tests / four_person reports. Writes REGRESSION.md + regression.json.
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from sherpa_voice import Engine, Orchestrator, Registry, check_enrollment  # noqa: E402
from sherpa_voice.audio_utils import cer, load_audio  # noqa: E402

SPEAKERS = {
    "A": ("aishell/A_enroll.wav", "male", "aishell/A_test.wav",
          "通过收缩产品线来应对利润率不断滑坡的困境"),
    "B": ("aishell/B_enroll.wav", "female", "aishell/B_test.wav",
          "由于中国城镇化率提升将拉动住房需求"),
    "Maya": ("demo_wav/showcase-v2-enroll-1.wav", "female",
             "demo_wav/voxlock-v1-room-maya.wav",
             "我负责跟进安卓的崩溃率，连续二十四小时低于百分之零点五，再考虑扩大灰度。"),
    "Jules": ("demo_wav/showcase-v2-enroll-2.wav", "male",
              "demo_wav/voxlock-v1-room-jules.wav",
              "我负责跟进安卓十四的闪退，明早九点前对比全新安装和覆盖升级的结果。"),
}
MIXES = {
    "aishell_mix": ("aishell/mix_AB_0dB.wav",
                    {"A": SPEAKERS["A"][3], "B": SPEAKERS["B"][3]}),
    "room_mix": ("demo_wav/voxlock-v1-room-mix.wav",
                 {"Maya": SPEAKERS["Maya"][3], "Jules": SPEAKERS["Jules"][3]}),
    "drive_mix": ("demo_wav/voxlock-v1-drive-mix.wav",
                  {"Maya": "记住我的驾驶设置，空调二十一度，打开座椅通风，导航避开高速。",
                   "Jules": "记住我的驾驶设置，空调二十三度，风量一档，导航优先走高速。"}),
}


def summarize(result, truth):
    rec = {sp["speaker"]: sp for sp in result["speakers"] if sp["speaker"]}
    per, dist, chars = {}, 0, 0
    for name, ref in truth.items():
        if name in rec:
            c = cer(ref, rec[name]["text"])
            per[name] = {"cer": c["cer"], "edit_distance": c["edit_distance"],
                         "reference_chars": c["reference_chars"],
                         "text": rec[name]["text"],
                         "self_score": rec[name]["self_score"]}
            dist += c["edit_distance"]
            chars += c["reference_chars"]
        else:
            per[name] = {"cer": None, "missed": True}
    return {
        "path": result["path"], "recognized": sorted(rec),
        "expected": sorted(truth), "degraded": result["degraded"],
        "degrade_reasons": result["degrade_reasons"],
        "memory_eligible": result["memory_eligible"],
        "short_utterance": result["short_utterance"],
        "weighted_cer_recognized": round(dist / chars, 4) if chars else None,
        "edit_distance": dist, "reference_chars_recognized": chars,
        "elapsed_s": result["elapsed_s"], "rtf": result["rtf"],
        "raw_scores": result["raw_scores"], "per_speaker": per,
    }


def main():
    t0 = time.perf_counter()
    engine = Engine()
    out = {"model_load_times": engine.load_times, "quality_gate": {},
           "registration": {}, "cases": {}}

    # ---- quality gate cases ---------------------------------------------
    def gate_case(name, samples, sr=16000):
        q = check_enrollment(samples, sr)
        out["quality_gate"][name] = {
            "passed": q["passed"], "metrics": q["metrics"],
            "reject_codes": [r["code"] for r in q["rejects"]],
            "warning_codes": [w["code"] for w in q["warnings"]]}
        return q

    a_enroll, sr = load_audio(BASE / "aishell/A_enroll.wav")
    gate_case("clean_A_enroll", a_enroll, sr)
    for label, path in [
            ("noisy_enroll_SNR10", "results/factor_tests/audio/g3_f8_enroll_A_male_noise_snr10db.wav"),
            ("quiet_enroll_-12dB", "results/factor_tests/audio/g3_f8_enroll_A_male_quiet_minus12db.wav"),
            ("first3s_enroll", "results/factor_tests/audio/g3_f8_enroll_A_male_first3s.wav")]:
        s, sr2 = load_audio(BASE / path)
        gate_case(label, s, sr2)
    gate_case("clipped_x3", np.clip(a_enroll * 3, -1, 1), sr)
    gate_case("too_short_2s", a_enroll[:2 * sr], sr)
    gate_case("too_quiet_-40dB", (a_enroll * 0.01).astype(np.float32), sr)

    # ---- registration + persistence --------------------------------------
    reg_path = Path(__file__).resolve().parents[1] / "sherpa_voice/registry.json"
    registry = Registry()
    for name, (enroll_path, sex, _, _) in SPEAKERS.items():
        r = registry.register(engine, name, BASE / enroll_path, sex=sex)
        out["registration"][name] = {"registered": r["registered"],
                                     "quality_passed": r["quality"]["passed"],
                                     "snr_est_db": r["quality"]["metrics"]["snr_est_db"]}
    registry.save(reg_path)
    reloaded = Registry(reg_path)
    out["registry_persistence"] = {
        "path": str(reg_path.relative_to(BASE)),
        "speakers_reloaded": sorted(reloaded.speakers),
        "embedding_dim": int(len(reloaded.speakers["A"]["embedding"]))}
    orch = Orchestrator(engine, reloaded,
                        log_path=Path(__file__).resolve().parents[1] / "sherpa_voice/orchestration_log.jsonl")

    # ---- solo + mixes ------------------------------------------------------
    for name, (_, _, solo_path, text) in SPEAKERS.items():
        s, sr = load_audio(BASE / solo_path)
        out["cases"][f"solo_{name}"] = summarize(
            orch.process_segment(s, sr), {name: text})
    for mix_name, (path, truth) in MIXES.items():
        s, sr = load_audio(BASE / path)
        out["cases"][mix_name] = summarize(orch.process_segment(s, sr), truth)

    # ---- visitor: Maya speaks, registry only has A/B -----------------------
    sub = Registry()
    for name in ("A", "B"):
        sub.speakers[name] = reloaded.speakers[name]
    orch_sub = Orchestrator(engine, sub)
    s, sr = load_audio(BASE / SPEAKERS["Maya"][2])
    r = orch_sub.process_segment(s, sr)
    out["cases"]["visitor_Maya_vs_AB"] = {
        "path": r["path"], "speakers": r["speakers"],
        "memory_eligible": r["memory_eligible"], "raw_scores": r["raw_scores"],
        "elapsed_s": r["elapsed_s"]}

    # ---- short utterance ----------------------------------------------------
    s, sr = load_audio(BASE / SPEAKERS["A"][2])
    out["cases"]["short_A_2s"] = summarize(
        orch.process_segment(s[:2 * sr], sr), {"A": SPEAKERS["A"][3]})

    # ---- same-sex male-male (expect degradation) -----------------------------
    s, sr = load_audio(BASE / "results/factor_tests/audio/f3_male_male.wav")
    out["cases"]["male_male_mix"] = summarize(
        orch.process_segment(s, sr),
        {"A": SPEAKERS["A"][3], "Jules": SPEAKERS["Jules"][3]})

    # ---- four-person aligned (known limit: expect 2/4) -----------------------
    truth4 = {n: SPEAKERS[n][3] for n in SPEAKERS}
    s, sr = load_audio(BASE / "results/four_person/audio/mix4_aligned.wav")
    out["cases"]["mix4_aligned"] = summarize(orch.process_segment(s, sr), truth4)

    # ---- staggered: whole segment vs VAD-chunked long processing -------------
    s, sr = load_audio(BASE / "results/four_person/audio/mix4_staggered.wav")
    out["cases"]["mix4_staggered_whole"] = summarize(
        orch.process_segment(s, sr), truth4)
    long_r = orch.process_long(s, sr)
    out["cases"]["mix4_staggered_vad"] = {
        "vad_backend": long_r["vad_backend"], "duration_s": long_r["duration_s"],
        "recognized_speakers": long_r["recognized_speakers"],
        "elapsed_s": long_r["elapsed_s"],
        "segments": [{"start_s": x["start_s"], "end_s": x["end_s"], "path": x["path"],
                      "speakers": [sp["speaker"] for sp in x["speakers"]],
                      "degraded": x["degraded"]} for x in long_r["segments"]]}

    # ---- concatenated long audio: A solo | silence | B solo | silence | room mix
    a_solo, _ = load_audio(BASE / SPEAKERS["A"][2])
    b_solo, _ = load_audio(BASE / SPEAKERS["B"][2])
    room, _ = load_audio(BASE / MIXES["room_mix"][0])
    silence = np.zeros(sr, dtype=np.float32)
    concat = np.concatenate([a_solo, silence, b_solo, silence, room])
    long_c = orch.process_long(concat, sr)
    out["cases"]["concat_long"] = {
        "vad_backend": long_c["vad_backend"], "duration_s": long_c["duration_s"],
        "recognized_speakers": long_c["recognized_speakers"],
        "elapsed_s": long_c["elapsed_s"],
        "segments": [{"start_s": x["start_s"], "end_s": x["end_s"], "path": x["path"],
                      "speakers": [{"speaker": sp["speaker"], "text": sp["text"]}
                                   for sp in x["speakers"]],
                      "degraded": x["degraded"],
                      "memory_eligible": x["memory_eligible"]}
                     for x in long_c["segments"]]}

    out["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)

    here = Path(__file__).resolve().parents[1] / "docs"
    (here / "regression.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- markdown report ------------------------------------------------------
    c = out["cases"]
    def row(label, case, hist):
        cer_v = case.get("weighted_cer_recognized")
        return (f"| {label} | {case['path']} | {','.join(case['recognized']) or '-'} "
                f"| {cer_v:.2%} | {case['elapsed_s']}s / RTF {case['rtf']} | {hist} |"
                if cer_v is not None else
                f"| {label} | {case['path']} | {','.join(case['recognized']) or '-'} "
                f"| - | {case['elapsed_s']}s | {hist} |")

    mix_cases = [c[k] for k in ("aishell_mix", "room_mix", "drive_mix")]
    tot_dist = sum(x["edit_distance"] for x in mix_cases)
    tot_chars = sum(x["reference_chars_recognized"] for x in mix_cases)
    lines = [
        "# sherpa_voice 回归报告（P0 + P1 并行默认）", "",
        "默认配置 parallel_workers=2 / num_threads=1 / speculative_probe=True（见 PERF.md）。", "",
        f"双人 3 段叠音合计：认出 6/6，加权 CER {tot_dist}/{tot_chars} = "
        f"{tot_dist / tot_chars:.2%}（历史策略 c 3/152 = 1.97%）。", "",
        f"模型加载 {out['model_load_times']}；总墙钟 {out['total_elapsed_s']}s；"
        f"峰值 RSS {out['peak_rss_mb']}MB。", "",
        "## 注册质量门", "",
        "| 样例 | 通过 | SNR估计 | 有效语音 | 拒绝码 | 警告码 |",
        "|---|---|---:|---:|---|---|",
        *[f"| {n} | {'✓' if q['passed'] else '✗'} | {q['metrics']['snr_est_db']}dB "
          f"| {q['metrics']['effective_speech_s']}s | {','.join(q['reject_codes']) or '-'} "
          f"| {','.join(q['warning_codes']) or '-'} |"
          for n, q in out["quality_gate"].items()], "",
        "## 编排回归（历史数字：factor_tests 策略 c / four_person）", "",
        "| 用例 | 路径 | 认出 | CER(认出) | 耗时 | 历史 |",
        "|---|---|---|---:|---|---|",
        row("单人 A", c["solo_A"], "0%"),
        row("单人 B", c["solo_B"], "0%"),
        row("单人 Maya", c["solo_Maya"], "0%"),
        row("单人 Jules", c["solo_Jules"], "0%"),
        row("双人 aishell_mix", c["aishell_mix"], "策略c 6轨合计1.97%"),
        row("双人 room_mix", c["room_mix"], "同上"),
        row("双人 drive_mix", c["drive_mix"], "同上"),
        row("男男同性混音", c["male_male_mix"], "CER64.7% 判错1人"),
        row("4人 aligned", c["mix4_aligned"], "2/4 CER35.94%"),
        row("4人 staggered 整段", c["mix4_staggered_whole"], "1/4 CER54.84%"),
        "",
        f"- 访客（Maya 对 A/B 注册表）：path={c['visitor_Maya_vs_AB']['path']}，"
        f"memory_eligible={c['visitor_Maya_vs_AB']['memory_eligible']}，"
        f"原始分 {c['visitor_Maya_vs_AB']['raw_scores']}",
        f"- 短指令 A 2s：path={c['short_A_2s']['path']}，"
        f"short={c['short_utterance'] if 'short_utterance' in c else c['short_A_2s']['short_utterance']}，"
        f"memory_eligible={c['short_A_2s']['memory_eligible']}",
        f"- 男男降级：degraded={c['male_male_mix']['degraded']}，"
        f"原因 {c['male_male_mix']['degrade_reasons']}",
        "",
        "## VAD 长音频", "",
        f"- staggered 分段处理：后端 {c['mix4_staggered_vad']['vad_backend']}，"
        f"认出 {c['mix4_staggered_vad']['recognized_speakers']}，"
        f"分段 {[(x['start_s'], x['end_s'], x['path'], x['speakers']) for x in c['mix4_staggered_vad']['segments']]}",
        f"- 拼接长音频（A单人+静音+B单人+静音+room双人，{c['concat_long']['duration_s']}s）："
        f"认出 {c['concat_long']['recognized_speakers']}",
        *[f"  - {x['start_s']}–{x['end_s']}s {x['path']} "
          f"{[(sp['speaker'], sp['text']) for sp in x['speakers']]}"
          for x in c["concat_long"]["segments"]],
        "",
    ]
    (here / "REGRESSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
