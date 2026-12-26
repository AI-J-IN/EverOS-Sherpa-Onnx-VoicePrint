#!/usr/bin/env python3
"""P1 parallelism benchmark: serial vs track-parallel, thread configs.

Each config runs in a fresh subprocess so peak RSS is per-config. Cases are
warmed once (denoiser creation excluded) then run ROUNDS times; median wall
time reported. Output consistency (recognized speakers + transcripts + CER)
is checked against the serial baseline. Writes PERF.md + perf.json.

Usage: .venv/bin/python tests/perf.py
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROUNDS = 3
CONFIGS = [
    # name, parallel_workers, num_threads(per model), speculative_probe
    ("serial_w1_nt1", 1, 1, True),
    ("parallel_w2_nt1", 2, 1, True),
    ("parallel_w2_nt1_nospec", 2, 1, False),
    ("parallel_w3_nt1", 3, 1, True),
    ("serial_w1_nt2", 1, 2, True),
    ("parallel_w2_nt2", 2, 2, True),
]
CASES = {  # name -> (path, mode)  mode: segment | long
    "solo_A": ("aishell/A_test.wav", "segment"),
    "aishell_mix": ("aishell/mix_AB_0dB.wav", "segment"),
    "room_mix": ("demo_wav/voxlock-v1-room-mix.wav", "segment"),
    "drive_mix": ("demo_wav/voxlock-v1-drive-mix.wav", "segment"),
    "male_male": ("results/factor_tests/audio/f3_male_male.wav", "segment"),
    "staggered_long": ("results/four_person/audio/mix4_staggered.wav", "long"),
}
TRUTH = {
    "aishell_mix": {"A": "通过收缩产品线来应对利润率不断滑坡的困境",
                    "B": "由于中国城镇化率提升将拉动住房需求"},
    "room_mix": {"Maya": "我负责跟进安卓的崩溃率，连续二十四小时低于百分之零点五，再考虑扩大灰度。",
                 "Jules": "我负责跟进安卓十四的闪退，明早九点前对比全新安装和覆盖升级的结果。"},
    "drive_mix": {"Maya": "记住我的驾驶设置，空调二十一度，打开座椅通风，导航避开高速。",
                  "Jules": "记住我的驾驶设置，空调二十三度，风量一档，导航优先走高速。"},
}


def child(workers, num_threads, speculative):
    import resource
    import time
    sys.path.insert(0, str(BASE))
    from sherpa_voice import Config, Engine, Orchestrator, Registry
    from sherpa_voice.audio_utils import cer, load_audio

    cfg = Config(parallel_workers=workers, num_threads=num_threads,
                 speculative_probe=bool(speculative))
    engine = Engine(cfg)
    registry = Registry(BASE / "sherpa_voice/registry.json")
    orch = Orchestrator(engine, registry, cfg)
    audio = {n: load_audio(BASE / p) for n, (p, _) in CASES.items()}

    def run(name):
        samples, sr = audio[name]
        if CASES[name][1] == "long":
            r = orch.process_long(samples, sr)
            speakers = {sp: [x["text"] for x in v]
                        for sp, v in r["speakers"].items()}
            return {"recognized": r["recognized_speakers"], "texts": speakers,
                    "path": "+".join(s["path"] for s in r["segments"]),
                    "duration_s": r["duration_s"]}
        r = orch.process_segment(samples, sr)
        speakers = {sp["speaker"]: [sp["text"]] for sp in r["speakers"]
                    if sp["speaker"]}
        out = {"recognized": sorted(speakers), "texts": speakers,
               "path": r["path"], "duration_s": r["duration_s"],
               "degraded": r["degraded"]}
        if name in TRUTH:
            dist = chars = 0
            for sp, ref in TRUTH[name].items():
                if sp in speakers:
                    c = cer(ref, speakers[sp][0])
                    dist += c["edit_distance"]; chars += c["reference_chars"]
            out["cer_recognized"] = round(dist / chars, 4) if chars else None
            out["edit_distance"] = dist
            out["reference_chars"] = chars
        return out

    for name in CASES:  # warmup: denoiser creation, model paging
        run(name)
    results = {}
    for name in CASES:
        walls, cpus, last = [], [], None
        for _ in range(ROUNDS):
            w0, c0 = time.perf_counter(), time.process_time()
            last = run(name)
            walls.append(time.perf_counter() - w0)
            cpus.append(time.process_time() - c0)
        wall = statistics.median(walls)
        results[name] = {
            **last,
            "wall_median_s": round(wall, 3),
            "wall_rounds_s": [round(w, 3) for w in walls],
            "cpu_median_s": round(statistics.median(cpus), 3),
            "cpu_util": round(statistics.median(cpus) / wall, 2),
            "rtf": round(wall / last["duration_s"], 3),
        }
    orch.close()
    print(json.dumps({
        "config": {"parallel_workers": workers, "num_threads": num_threads,
                   "speculative_probe": bool(speculative)},
        "model_load_times": engine.load_times,
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "cases": results}, ensure_ascii=False))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        return
    all_results = {}
    for name, workers, nt, spec in CONFIGS:
        print(f"running {name} ...", file=sys.stderr, flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, "child", str(workers), str(nt),
             str(int(spec))], capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"config {name} failed")
        all_results[name] = json.loads(proc.stdout.strip().splitlines()[-1])

    base = all_results["serial_w1_nt1"]["cases"]
    consistency = {}
    for cfg_name, res in all_results.items():
        diffs = []
        for case, c in res["cases"].items():
            b = base[case]
            if (c["recognized"] != b["recognized"] or c["texts"] != b["texts"]
                    or c["path"] != b["path"]):
                diffs.append(case)
        consistency[cfg_name] = diffs

    here = Path(__file__).resolve().parents[1] / "docs"
    (here / "perf.json").write_text(json.dumps(
        {"rounds": ROUNDS, "results": all_results,
         "consistency_diffs_vs_serial": consistency},
        ensure_ascii=False, indent=2), encoding="utf-8")

    def cell(cfg_name, case):
        c = all_results[cfg_name]["cases"][case]
        return f"{c['wall_median_s']}s / RTF {c['rtf']}"

    lines = [
        "# sherpa_voice 并行优化基准（P1）", "",
        "VM 1.5 共享 CPU / 6GB。热缓存（denoiser 已创建），每用例 "
        f"{ROUNDS} 轮取中位墙钟；每配置独立进程测峰值 RSS。", "",
        "## 墙钟 / RTF", "",
        "| 用例(时长/路径) | " + " | ".join(n for n, *_ in CONFIGS) + " |",
        "|---|" + "---|" * len(CONFIGS),
    ]
    for case in CASES:
        b = base[case]
        lines.append(f"| {case} ({b['duration_s']}s/{b['path']}) | "
                     + " | ".join(cell(n, case) for n, *_ in CONFIGS) + " |")
    lines += ["", "## CPU 利用与内存", "",
              "| 配置 | 双人混音 CPU 利用(核) | 峰值 RSS | 模型加载 |",
              "|---|---:|---:|---|"]
    for name, *_ in CONFIGS:
        r = all_results[name]
        utils = [r["cases"][c]["cpu_util"]
                 for c in ("aishell_mix", "room_mix", "drive_mix")]
        lines.append(f"| {name} | {min(utils)}–{max(utils)} | "
                     f"{r['peak_rss_mb']}MB | {r['model_load_times']} |")
    lines += ["", "## 输出一致性（vs 串行基线：认出/转写/路径）", ""]
    for name, diffs in consistency.items():
        lines.append(f"- {name}: {'完全一致' if not diffs else '差异用例 ' + str(diffs)}")
    mix = [base[c] for c in TRUTH]
    lines.append(f"- 串行基线双人 CER 合计 "
                 f"{sum(c['edit_distance'] for c in mix)}/"
                 f"{sum(c['reference_chars'] for c in mix)}")
    lines.append("")
    analysis = Path(__file__).resolve().parents[1] / "docs/perf_analysis.md"
    if analysis.exists():
        lines.append(analysis.read_text(encoding="utf-8"))
    (here / "PERF.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
