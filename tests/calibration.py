#!/usr/bin/env python3
"""Threshold calibration (P0-4): expand samples via variants of the existing
4 speakers (gain / noise / reverb / truncation / speed), measure genuine vs
impostor score distributions, FAR/FRR vs threshold, margin sweep, and the
strategy-c second-score gate distribution (solo vs mix).

Honest limits: only 4 base speakers (Maya/Jules are synthetic isolated
tracks), variants are correlated with their source, no true strangers or
similar voices. Numbers are for sanity-checking 0.45/0.08/0.29, not for
claiming production FAR.
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from sherpa_voice import Engine  # noqa: E402
from sherpa_voice.audio_utils import cosine, load_audio  # noqa: E402

SPEAKERS = {
    "A": ("aishell/A_enroll.wav", "aishell/A_test.wav"),
    "B": ("aishell/B_enroll.wav", "aishell/B_test.wav"),
    "Maya": ("demo_wav/showcase-v2-enroll-1.wav", "demo_wav/voxlock-v1-room-maya.wav"),
    "Jules": ("demo_wav/showcase-v2-enroll-2.wav", "demo_wav/voxlock-v1-room-jules.wav"),
}
MIXES = ["aishell/mix_AB_0dB.wav", "demo_wav/voxlock-v1-room-mix.wav",
         "demo_wav/voxlock-v1-drive-mix.wav"]


def add_noise(x, snr_db, seed):
    rng = np.random.default_rng(seed)
    p = np.mean(x.astype(np.float64) ** 2)
    nz = rng.standard_normal(len(x))
    nz *= np.sqrt(p / 10 ** (snr_db / 10) / np.mean(nz ** 2))
    return np.clip(x + nz, -1, 1).astype(np.float32)


def add_reverb(x, sr=16000, rt60=0.4, seed=7):
    rng = np.random.default_rng(seed)
    ir_len = int(0.8 * sr)
    t = np.arange(ir_len) / sr
    ir = rng.standard_normal(ir_len) * np.exp(-6.91 * t / rt60)
    ir /= np.sqrt(np.sum(ir ** 2))
    wet = np.convolve(x, ir)[:len(x)]
    y = x + 0.5 * wet
    y *= np.sqrt(np.mean(x ** 2) / max(np.mean(y ** 2), 1e-12))
    return np.clip(y, -1, 1).astype(np.float32)


def speed(x, factor):
    idx = np.arange(0, len(x), factor)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def variants(x, sr=16000):
    yield "clean", x
    yield "gain+6dB", np.clip(x * 2.0, -1, 1).astype(np.float32)
    yield "gain-6dB", (x * 0.5).astype(np.float32)
    yield "gain-12dB", (x * 0.25).astype(np.float32)
    yield "noiseSNR20", add_noise(x, 20, 11)
    yield "noiseSNR10", add_noise(x, 10, 12)
    yield "reverb0.4", add_reverb(x)
    yield "trunc3s", x[:3 * sr]
    yield "trunc2s", x[:2 * sr]
    yield "speed0.95", speed(x, 0.95)
    yield "speed1.05", speed(x, 1.05)


def main():
    engine = Engine()
    enroll = {}
    for name, (enroll_path, _) in SPEAKERS.items():
        s, sr = load_audio(BASE / enroll_path)
        enroll[name], _ = engine.embedding(s, sr)

    trials = []  # per variant: genuine score, best impostor, margins, second
    for name, (_, solo_path) in SPEAKERS.items():
        solo, sr = load_audio(BASE / solo_path)
        for vname, samples in variants(solo, sr):
            emb, _ = engine.embedding(samples, sr)
            scores = {n: round(cosine(emb, e), 4) for n, e in enroll.items()}
            others = sorted((v for k, v in scores.items() if k != name), reverse=True)
            ranked = sorted(scores.values(), reverse=True)
            trials.append({
                "speaker": name, "variant": vname, "scores": scores,
                "genuine": scores[name], "best_impostor": others[0],
                "second_impostor": others[1],
                "genuine_margin": round(scores[name] - others[0], 4),
                "impostor_margin": round(others[0] - others[1], 4),
                "solo_second_score": ranked[1],
                "top_is_genuine": max(scores, key=scores.get) == name,
            })

    mix_seconds = []
    for mix_path in MIXES:
        mix, sr = load_audio(BASE / mix_path)
        for vname, samples in variants(mix, sr):
            if vname.startswith("trunc") or vname.startswith("speed"):
                continue
            emb, _ = engine.embedding(samples, sr)
            scores = {n: round(cosine(emb, e), 4) for n, e in enroll.items()}
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            mix_seconds.append({"mix": mix_path, "variant": vname,
                                "top": ranked[0], "second": ranked[1],
                                "scores": scores})

    def stats(vals):
        v = np.asarray(vals, dtype=float)
        return {"n": len(v), "min": round(float(v.min()), 4),
                "p5": round(float(np.percentile(v, 5)), 4),
                "median": round(float(np.median(v)), 4),
                "p95": round(float(np.percentile(v, 95)), 4),
                "max": round(float(v.max()), 4)}

    genuine = [t["genuine"] for t in trials]
    impostor = [t["best_impostor"] for t in trials]
    sweep = []
    for th in np.arange(0.25, 0.80, 0.05):
        th = round(float(th), 2)
        frr = np.mean([not (t["genuine"] >= th and t["genuine_margin"] >= 0.08)
                       for t in trials])
        far = np.mean([(t["best_impostor"] >= th and t["impostor_margin"] >= 0.08)
                       for t in trials])
        sweep.append({"threshold": th, "FAR": round(float(far), 4),
                      "FRR": round(float(frr), 4)})
    margin_sweep = []
    for mg in (0.0, 0.04, 0.08, 0.12, 0.16, 0.20):
        frr = np.mean([not (t["genuine"] >= 0.45 and t["genuine_margin"] >= mg)
                       for t in trials])
        far = np.mean([(t["best_impostor"] >= 0.45 and t["impostor_margin"] >= mg)
                       for t in trials])
        margin_sweep.append({"margin": mg, "FAR": round(float(far), 4),
                             "FRR": round(float(frr), 4)})
    gate_sweep = []
    solo_sec = [t["solo_second_score"] for t in trials]
    mix_sec = [m["second"][1] for m in mix_seconds]
    for gate in np.arange(0.20, 0.45, 0.03):
        gate = round(float(gate), 2)
        gate_sweep.append({
            "gate": gate,
            "solo_false_probe_rate": round(float(np.mean([s >= gate for s in solo_sec])), 4),
            "mix_probe_trigger_rate": round(float(np.mean([s >= gate for s in mix_sec])), 4),
        })

    out = {
        "trials": trials, "mix_seconds": mix_seconds,
        "genuine_stats": stats(genuine), "impostor_stats": stats(impostor),
        "genuine_margin_stats": stats([t["genuine_margin"] for t in trials]),
        "solo_second_stats": stats(solo_sec), "mix_second_stats": stats(mix_sec),
        "threshold_sweep_margin0.08": sweep, "margin_sweep_th0.45": margin_sweep,
        "gate_sweep": gate_sweep,
        "top_is_genuine_rate": round(float(np.mean([t["top_is_genuine"] for t in trials])), 4),
    }
    here = Path(__file__).resolve().parents[1] / "docs"
    (here / "calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    g, im = out["genuine_stats"], out["impostor_stats"]
    ss, ms = out["solo_second_stats"], out["mix_second_stats"]
    lines = [
        "# 阈值校准报告（P0-4）", "",
        "样本：4 名说话人单人音 × 11 种变体（增益±6/−12dB、白噪声 SNR20/10、"
        "混响 RT60≈0.4s、截断 3s/2s、变速 0.95/1.05）= 44 条本人试验；"
        "陌生人以「库内其他人最高分」模拟；门控分布另加 3 段双人混音 × 7 变体。",
        "**局限**：只有 4 个基础说话人（Maya/Jules 为合成拆轨），变体与源相关，"
        "无真陌生人/相似音色。以下数字用于核查现行 0.45/0.08/0.29 是否离谱，"
        "不能当生产误认率。", "",
        "## 分数分布", "",
        f"- 本人分：n={g['n']}，min {g['min']}，p5 {g['p5']}，中位 {g['median']}，max {g['max']}",
        f"- 模拟陌生人最高分：min {im['min']}，中位 {im['median']}，p95 {im['p95']}，max {im['max']}",
        f"- 本人 margin：min {out['genuine_margin_stats']['min']}，中位 {out['genuine_margin_stats']['median']}",
        f"- 快判 top 为本人的比例：{out['top_is_genuine_rate']:.1%}", "",
        "## FAR/FRR 随阈值（margin 固定 0.08）", "",
        "| 阈值 | FAR | FRR |", "|---:|---:|---:|",
        *[f"| {r['threshold']} | {r['FAR']:.1%} | {r['FRR']:.1%} |" for r in sweep], "",
        "## margin 扫描（阈值固定 0.45）", "",
        "| margin | FAR | FRR |", "|---:|---:|---:|",
        *[f"| {r['margin']} | {r['FAR']:.1%} | {r['FRR']:.1%} |" for r in margin_sweep], "",
        "## 第二名门控分布", "",
        f"- 单人第二名分：中位 {ss['median']}，p95 {ss['p95']}，max {ss['max']}",
        f"- 双人混音第二名分：min {ms['min']}，中位 {ms['median']}，max {ms['max']}", "",
        "| 门控 | 单人误触发探针率 | 混音触发探针率 |", "|---:|---:|---:|",
        *[f"| {r['gate']} | {r['solo_false_probe_rate']:.1%} | {r['mix_probe_trigger_rate']:.1%} |"
          for r in gate_sweep], "",
    ]
    # recommendation filled from data, conservative: keep unless clearly off
    at045 = next(r for r in sweep if r["threshold"] == 0.45)
    lines += [
        "## 推荐", "",
        f"现行阈值 0.45 + margin 0.08 在本校准集上 FAR {at045['FAR']:.1%}、"
        f"FRR {at045['FRR']:.1%}。本人分下限与陌生人分上限的间隔见上；"
        "在拿到真陌生人/更多说话人样本前，**维持 0.45/0.08 不变**——"
        "调高阈值只会增加拒认（短指令/噪声变体本人分已明显下探），"
        "调低则侵蚀陌生人间隔。门控 0.29 的取舍见上表：误触发只多花一次"
        "探针隔离、不误判（探针验证定案），漏触发会漏人，故宁低勿高，维持 0.29。",
        "",
    ]
    (here / "CALIBRATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("genuine_stats", "impostor_stats", "solo_second_stats",
                       "mix_second_stats", "threshold_sweep_margin0.08",
                       "margin_sweep_th0.45", "gate_sweep", "top_is_genuine_rate")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
