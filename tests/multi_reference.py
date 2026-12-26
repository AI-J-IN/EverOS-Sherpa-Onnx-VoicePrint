#!/usr/bin/env python3
"""Multi-reference evaluation + ASR dedupe historical-track check.

Multi-reference design (held-out, no same-utterance leakage into eval):
for each of 5 AISHELL speakers, single = enroll only; multi = enroll +
first half of test utterance; both evaluated on the SECOND half of the
test utterance (full ~2.5s and a 2s short crop). Strangers: 4 unseen
female AISHELL speakers scored against both registries (max score).
Note the extra reference comes from the same recording session as the
eval half, so gains are an upper bound vs cross-session enrollment.

ASR dedupe: re-transcribe the saved isolated drive tracks (historical
"驾驶设置设置" stutter) with dedupe on/off and compare CER vs truth.
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from sherpa_voice import Config, Engine, Registry  # noqa: E402
from sherpa_voice.audio_utils import cer, cosine, load_audio  # noqa: E402

SPEAKERS = {
    "A": ("aishell/A_enroll.wav", "aishell/A_test.wav"),
    "B": ("aishell/B_enroll.wav", "aishell/B_test.wav"),
    "S0735": ("audio_v2/aishell_S0735_enroll.wav",
              "audio_v2/aishell_S0735_test.wav"),
    "S0736": ("audio_v2/aishell_S0736_enroll.wav",
              "audio_v2/aishell_S0736_test.wav"),
    "S0738": ("audio_v2/aishell_S0738_enroll.wav",
              "audio_v2/aishell_S0738_test.wav"),
}
STRANGERS = [f"audio_v2/aishell_S0739_stranger.wav",
             "audio_v2/aishell_S0740_stranger.wav",
             "audio_v2/aishell_S0741_stranger.wav",
             "audio_v2/aishell_S0742_stranger.wav"]
DRIVE_TRUTH = {
    "Maya": "记住我的驾驶设置，空调二十一度，打开座椅通风，导航避开高速。",
    "Jules": "记住我的驾驶设置，空调二十三度，风量一档，导航优先走高速。",
}


def build_registry(engine, multi):
    reg = Registry()
    for sid, (enroll, test) in SPEAKERS.items():
        reg.register(engine, sid, BASE / enroll, force=True)
        if multi:
            samples, sr = load_audio(BASE / test)
            half = samples[:len(samples) // 2]
            reg.register_samples(engine, sid, half, sr, BASE / test,
                                 append=True)
    return reg


def score_all(engine, reg, samples):
    emb, _ = engine.embedding(samples)
    return {sid: round(cosine(emb, info["embedding"]), 4)
            for sid, info in reg.speakers.items()}


def main():
    engine = Engine()
    out = {}
    regs = {"single": build_registry(engine, multi=False),
            "multi": build_registry(engine, multi=True)}
    for label, reg in regs.items():
        own, own_short, margins, stranger_max = [], [], [], []
        correct = correct_short = 0
        for sid, (_, test) in SPEAKERS.items():
            samples, sr = load_audio(BASE / test)
            eval_half = samples[len(samples) // 2:]
            scores = score_all(engine, reg, eval_half)
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            own.append(scores[sid])
            margins.append(round(scores[sid] - ranked[1][1]
                                 if ranked[0][0] == sid else
                                 scores[sid] - ranked[0][1], 4))
            correct += ranked[0][0] == sid
            short = eval_half[:2 * sr]
            s_scores = score_all(engine, reg, short)
            own_short.append(s_scores[sid])
            correct_short += max(s_scores, key=s_scores.get) == sid
        for path in STRANGERS:
            samples, _ = load_audio(BASE / path)
            stranger_max.append(max(score_all(engine, reg, samples).values()))
        out[label] = {
            "own_score_mean": round(float(np.mean(own)), 4),
            "own_score_min": min(own),
            "margin_mean": round(float(np.mean(margins)), 4),
            "correct": f"{correct}/{len(SPEAKERS)}",
            "short2s_own_mean": round(float(np.mean(own_short)), 4),
            "short2s_own_min": min(own_short),
            "short2s_correct": f"{correct_short}/{len(SPEAKERS)}",
            "stranger_max_mean": round(float(np.mean(stranger_max)), 4),
            "stranger_max_max": max(stranger_max),
            "per_speaker_own": own, "per_speaker_short": own_short,
            "stranger_maxes": stranger_max,
        }
        print(label, json.dumps(out[label], ensure_ascii=False))

    # ASR dedupe on historical isolated drive tracks
    dedupe_out = {}
    for name, truth in DRIVE_TRUTH.items():
        path = BASE / f"results/sherpa_onnx/everos_demo_drive_mix_isolated_{name}.wav"
        samples, _ = load_audio(path)
        engine.cfg.asr_dedupe = False
        raw, _ = engine.asr(samples)
        engine.cfg.asr_dedupe = True
        clean, _ = engine.asr(samples)
        dedupe_out[name] = {
            "raw": raw, "clean": clean,
            "removed": (engine.last_asr_dedupe() or {}).get("deduped_segments"),
            "cer_raw": cer(truth, raw)["cer"],
            "cer_clean": cer(truth, clean)["cer"],
        }
        print("dedupe", name, json.dumps(dedupe_out[name], ensure_ascii=False))
    out["asr_dedupe_drive"] = dedupe_out
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
