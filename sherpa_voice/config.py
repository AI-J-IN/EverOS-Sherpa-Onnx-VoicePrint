"""Central configuration. Thresholds are config, not constants buried in code,
so calibration results can be applied without editing logic."""
from dataclasses import dataclass, field
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent  # voiceprint-test/
MODELS = BASE / "models"


@dataclass
class Config:
    # model paths (defaults per DEFAULTS.md: VoxLock v2 sherpa export)
    campplus_model: Path = MODELS / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
    sensevoice_dir: Path = MODELS / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
    voxlock_dir: Path = MODELS / "voxlock-v2-sherpa"
    silero_vad_model: Path = MODELS / "silero_vad.onnx"
    # Speaker diarization for long audio (2026-12-27): pyannote
    # segmentation-3.0 ONNX (k2-fsa conversion, MIT, 5.8MB) + CAM++
    # embedding + FastClustering. Threshold 0.5 measured on AliMeeting
    # 60s far-field: 4/4 clusters, DER 29.0% (21.9% collar 0.25);
    # 0.3 over-splits (9 clusters), 0.7 merges to 3. Missing model or
    # diarization_enabled=False -> process_long falls back to VAD.
    diarization_model: Path = (MODELS / "sherpa-onnx-pyannote-"
                               "segmentation-3-0" / "model.onnx")
    diarization_enabled: bool = True
    diarization_clustering_threshold: float = 0.5
    diarization_min_duration_on_s: float = 0.3
    diarization_min_duration_off_s: float = 0.5
    diarization_merge_gap_s: float = 0.5   # merge same-cluster neighbours
    diarization_max_chunk_s: float = 6.0  # same as VAD max_chunk_s: segment semantics unchanged  # split long diar segments
    num_threads: int = 1
    # per-model ONNX intra-op threads; None -> num_threads. On the 1.5-CPU
    # VM, parallel tracks (below) already use the quota, so 1/model wins;
    # see PERF.md for the 1-vs-2 measurements.
    campplus_threads: int = None
    asr_threads: int = None
    voxlock_threads: int = None

    # P1 parallelism: track-level worker pool (probe speculative + multi
    # candidates). 1 = fully serial (P0 behaviour). Default 2 matches the
    # 1.5-CPU quota; raise on bigger machines (see PERF.md).
    parallel_workers: int = 2
    # probe path: isolate the dominant speaker concurrently with the probe
    # instead of waiting for probe verification. Result semantics unchanged;
    # if the probe is rejected the speculative isolation is discarded
    # (wasted CPU, logged as timings.speculative_wasted_s).
    speculative_probe: bool = True

    # voiceprint decision thresholds (calibration: see CALIBRATION.md)
    # Isolation-track verification line (probe/multi tracks): unchanged.
    voiceprint_threshold: float = 0.45   # isolated track self score must reach this
    margin_threshold: float = 0.08       # isolated track must beat others by this
    # Raw fast-judge single-accept line, split from the isolation line after
    # audio_v2 (2026-12-26): 2/4 true strangers scored raw top 0.471/0.498
    # with margin 0.117/0.133 (would false-accept at 0.45/0.08), while true
    # singles scored >=0.785 with margin >=0.35 (new 3) and historical
    # calibration variants min 0.653. 0.55/0.20 sits between; sample is
    # small (4 female strangers, same corpus) -- config, revisit on扩样.
    single_threshold: float = 0.55       # raw top score for single accept
    single_margin: float = 0.20          # raw margin for single accept
    # Probe trigger gate floor, lowered 0.29 -> 0.20 after audio_v2: a true
    # second speaker's raw score can be 0.2025 (hetero_new, silently
    # missed at 0.29 with eligible=true).
    second_gate: float = 0.20            # probe trigger floor
    # Adaptive gate (10-person fix, 2026-12-26): clean singles' second
    # score rises with registry size (4-person max ~0.28, 7-person
    # 0.31-0.42, 10-person 0.21-0.50; complex_test diagnose.json), so the
    # initial suspicion gate rises 0.015/person above 4, capped at the old
    # 0.29: gate(4)=0.20, gate(7)=0.245, gate(10)=0.29. The gate alone
    # cannot separate撞脸 from a true second (true-second raw scores in
    # complex_test run 0.019-0.55), so it is only the fallback when
    # residual evidence is inconclusive: low residual clears over-gate
    # candidates, high residual expands probing below the gate in
    # residual-score order (see Orchestrator).
    second_gate_per_speaker: float = 0.015
    second_gate_max: float = 0.29
    max_probe_candidates: int = 4        # cap without residual evidence
    # Residual-guided expansion cap: high residual + residual-score
    # ordering puts the true second first in 19/20 complex_test mixes
    # (diagnose_residual.json), so early stop usually probes 1 candidate;
    # the cap only bounds the all-fail (noise/single) worst case.
    max_probe_candidates_expanded: int = 8
    residual_candidate_min: float = 0.15  # residual-score floor when expanding

    def gate_for_registry(self, n_speakers: int) -> float:
        return round(min(self.second_gate_max,
                         max(self.second_gate,
                             self.second_gate + self.second_gate_per_speaker
                             * max(0, n_speakers - 4))), 4)
    # Residual check (P0 latency, promoted to primary speaker-count
    # evidence in the 10-person fix): isolate the dominant speaker on the
    # loudest 3s window; residual energy ratio decides whether a second
    # speaker can be present, and the residual waveform's embedding ranks
    # candidates. Measured window residuals: complex_test clean singles
    # 0.0001-0.063 except S0724 0.126 / S0726 0.274 (isolation-poor
    # singles; they fall through to probing + full-track residual),
    # hetero 0dB mixes 0.43-0.56, +/-6dB mixes 0.17-0.19, historical
    # -9dB weak second 0.090/0.112; a -12dB weak second (0.044/0.068)
    # slips through -- documented boundary. Noisy singles (MUSAN SNR10,
    # 0.13) fail the check and fall back to probing, so failure only
    # costs time. Threshold kept at 0.08: raising it toward the mix
    # range would swallow -6/-9dB weak seconds.
    fast_single_window_s: float = 3.0
    fast_single_residual_max: float = 0.08
    probe_min_asr_chars: int = 4         # content evidence for isolated track
    text_similarity_max: float = 0.70    # two tracks more similar => fake/crosstalk
    # Unexplained-content similarity, recalibrated on 10-person data:
    # fake probes with self >=0.45 on clean singles re-extract the
    # dominant text (similarity 0.94-1.0); fakes in mixes extract one of
    # the two true texts. Only a transcript very unlike every accepted
    # text (<0.60, was 0.70) counts as unexplained, and it only degrades
    # when residual energy is also unexplained (residual is primary).
    suspicious_similarity_max: float = 0.60
    # Mix energy unexplained by accepted tracks. Tightened 0.20 -> 0.15
    # in the 10-person fix: true pairs in complex_test leave residual
    # <=0.1215, isolation-poor singles <=0.036 full-track, while the
    # 4-person aligned mix (2 of 4 recognized) leaves 0.1566 and
    # same-sex/noise failures leave >=0.21.
    residual_ratio_max: float = 0.15

    # Eligible gate vs unregistered-voice contamination (real-meeting
    # fix, 2026-12-26): AliMeeting far-field, 2 of 4 speakers enrolled,
    # 4/7 eligible segments contained >=1s of unregistered speech --
    # whole-segment scores and residual energy (<=0.15) did not catch
    # it, and the residual waveform still embeds as the enrolled
    # speaker (far-field isolation leakage), so residual embedding/ASR
    # is not discriminative. Windowed evidence is: 2s windows (hop 1s)
    # of the raw segment -- polluted eligible segments had a loud
    # window whose registry top score was 0.411/0.435/0.491 (3/4; the
    # 4th, unregistered overlap under a dominant enrolled speaker,
    # min 0.549) or an isolated-track window with self score
    # 0.105-0.282 at track RMS >= segment RMS (extraction pulled the
    # unregistered voice); clean AliMeeting singles min window top
    # 0.788, synthetic clean mixes (aishell/room/drive) min 0.457-0.602
    # and track-window self >=0.322 only at RMS ratio <1.0. A loud
    # window whose top speaker is not among the accepted speakers
    # (>=0.55) is a missed/contaminating voice by identity. Small
    # calibration sample -- all lines are config; disable with
    # eligible_gate_enabled=False. Noise/reverb can depress window
    # scores: gate may trade eligible recall for contamination safety
    # there (measured in complex_test rerun, see FIX report).
    eligible_gate_enabled: bool = True
    eligible_gate_window_s: float = 2.0
    eligible_gate_hop_s: float = 1.0
    eligible_gate_min_duration_s: float = 4.0
    eligible_gate_min_window_top: float = 0.50
    eligible_gate_window_rms_ratio_min: float = 0.4
    eligible_gate_identity_min: float = 0.55
    eligible_gate_track_self_min: float = 0.35
    eligible_gate_track_rms_ratio_min: float = 1.0
    # Weak combination (room_mix calibration): a clean synthetic pair
    # can dip one raw window to 0.457, so when isolated tracks exist a
    # low raw window only blocks together with a low-self track window
    # (polluted AliMeeting pair: raw 0.4915 + track self 0.094-0.198;
    # room_mix track self min 0.68; complex_test clean hetero/noise
    # pairs that false-blocked at weak-self 0.45 had track self
    # 0.326/0.328, hence 0.30). Single paths without a full track
    # keep raw-window-only blocking (raw transcript is written as-is).
    eligible_gate_track_weak_self_min: float = 0.30
    eligible_gate_track_weak_rms_ratio_min: float = 0.3
    # Raw-low-window-only blocking (single path, no isolated track)
    # needs persistence: real-device long single dictation (20.2s,
    # whole-segment top 0.902) false-blocked on ONE transient low
    # window (0.2818 at 4.0s -- pause/weak-voice/noise burst), while
    # true unregistered interjections produce runs of low windows
    # (3s interjection in 18s segment: 4 consecutive low windows
    # 0.07-0.28; 6s: 8). So a lone low window in a long segment is
    # ignored; block only on >=2 consecutive low loud windows or
    # low windows >=20% of loud windows (short segments). Identity
    # and isolated-track rules above are unchanged (AliMeeting
    # polluted segments were caught by those, not raw-low alone).
    # Windows also need voiced frames: a mostly-pause window is not
    # speaker evidence even if a burst lifts its RMS.
    eligible_gate_low_min_consecutive: int = 2
    eligible_gate_low_min_share: float = 0.2
    eligible_gate_window_voiced_ratio_min: float = 0.3
    # Spectral flatness (median frame): speech 0.15-0.30, AliMeeting
    # far-field windows <=0.47, white-noise burst 0.84. A loud
    # noise-like window is not speaker evidence.
    eligible_gate_window_flatness_max: float = 0.6

    # Boundary guard for process_long (2026-12-27): diarization/VAD
    # segment boundaries carry ~0.1-0.5s error, so a segment can start
    # with the previous speaker's tail (or end with the next speaker's
    # head). Two measured failure modes (results/boundary_tail/):
    # (1) probe fake track: a pure Jules 6s chunk (adjacent to Maya)
    #     verified a Maya track (self 0.57-0.67, garbled Jules text,
    #     eligible) -- VoxLock extraction of the dominant speaker can
    #     embed as the neighbour. Raw 1s-window support separates it:
    #     fake Maya interior-window max 0.133 vs true second speakers
    #     >=0.344 (aishell mix, A at -6dB; room/drive >=0.58).
    #     Non-dominant verified tracks in process_long with interior
    #     support below boundary_support_min are marked suspect and
    #     never memory-eligible (text kept in segment detail, excluded
    #     from timeline/recognized).
    # (2) single-track edge contamination: 0.5-0.8s of neighbour speech
    #     at a segment edge lands in the eligible transcript (e.g.
    #     "的困境，" attributed to B). The 0.5s edge window's top
    #     speaker flips to the neighbour (score 0.38-0.64, margin over
    #     the segment speaker >=0.10) while clean edges top the segment
    #     speaker. Suspect edges facing a different-speaker neighbour
    #     are trimmed by boundary_trim_s and reprocessed; if the rerun
    #     is not a clean single of the same speaker, eligibility is
    #     dropped instead (degrade, never fake-attribute).
    boundary_guard_enabled: bool = True
    boundary_support_min: float = 0.22
    boundary_support_window_s: float = 1.0
    boundary_support_hop_s: float = 0.5
    boundary_edge_window_s: float = 0.5
    # Edge top matching the adjacent segment's speaker: 0.30 (true
    # contamination measured 0.334-0.64). Edge top not matching any
    # adjacent identity needs 0.45: a clean Jules head window tops
    # Maya at 0.360 (similar opening phrase), which must not trim.
    boundary_edge_top_min: float = 0.30
    boundary_edge_top_min_unmatched: float = 0.45
    boundary_edge_margin_min: float = 0.10
    boundary_trim_s: float = 0.5
    boundary_adjacent_gap_s: float = 1.0

    # ASR post-processing: remove adjacent repeated CJK segments
    # (isolated-track stutter: 驾驶设置设置/高速高速). Conservative
    # rules + whitelist in audio_utils.dedupe_asr_text; removals are
    # logged per track (text_raw/deduped_segments). Default on.
    asr_dedupe: bool = True

    # policy
    short_utterance_s: float = 3.0       # below this: no long-term memory write
    max_candidates: int = 4              # cap on per-speaker isolation attempts
    # LRU cap (memory guard). Raised 4 -> 8 for 10-person registries:
    # measured ~140MB RSS per cached denoiser (diagnose_residual.json:
    # 456MB base -> 1872MB at 10 cached), so 8 costs ~+560MB vs 4 and
    # roughly halves cache-thrash recreations (~0.56s each) when probing
    # across a 10-person registry. Lower it on memory-tight hosts.
    denoiser_cache_size: int = 8

    # VAD / long-audio segmentation
    vad_threshold: float = 0.5
    vad_min_silence_s: float = 0.5
    vad_min_speech_s: float = 0.25
    segment_pad_s: float = 0.30          # expand VAD segments both sides
    max_chunk_s: float = 6.0             # split longer VAD segments into chunks
    min_chunk_s: float = 1.0             # merge/drop chunks shorter than this


@dataclass
class QualityGateConfig:
    """Registration quality gate thresholds.

    Evidence (factor_tests #8): enrollment with white noise SNR=10dB makes
    VoxLock lock onto the wrong speaker (CER 2.7% -> 54%). Our frame-energy
    SNR estimator reads ~4.5dB above true SNR on synthetic mixes
    (true 10 -> est 14.5, true 15 -> 19.3, true 20 -> 24.0), while clean
    enrollments read 31-43dB. Reject below est 18dB (~true 13.5dB) keeps a
    safety margin above the collapse point without rejecting clean audio.
    Volume itself is not a failure mode (-12dB variant was fine), so the
    loudness floor is deliberately very low.
    """
    min_duration_s: float = 3.0
    recommend_duration_s: float = 5.0    # warn below this (VoxLock picks loudest 3s)
    min_effective_speech_s: float = 1.5
    snr_reject_db: float = 18.0          # estimated SNR
    snr_warn_db: float = 22.0
    clip_reject_frac: float = 0.001      # >0.1% samples at full scale
    clip_warn_frac: float = 0.0001
    rms_reject_dbfs: float = -45.0
    rms_warn_dbfs: float = -35.0
    silence_reject_frac: float = 0.70
    silence_warn_frac: float = 0.40
