"""sherpa_voice: VoxLock v2 + CAM++ + SenseVoice orchestration package.

P0 upgrades over the test scripts: strategy-c orchestration with visitor /
degradation / short-utterance policy, registration quality gate, Silero VAD
segmentation for long audio, calibrated thresholds (see CALIBRATION.md),
P1 track-level parallelism (see PERF.md).
"""
__version__ = "0.3.0"

from .config import Config, QualityGateConfig
from .engine import Engine
from .orchestrator import Orchestrator
from .quality import check_enrollment, check_enrollment_file, quality_metrics
from .registry import Registry
from .vad import segment_audio

__all__ = ["Config", "QualityGateConfig", "Engine", "Orchestrator",
           "Registry", "check_enrollment", "check_enrollment_file",
           "quality_metrics", "segment_audio"]
