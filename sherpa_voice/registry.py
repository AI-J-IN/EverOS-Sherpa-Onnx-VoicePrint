"""Speaker registry with JSON persistence: embedding + reference path +
enrollment quality report. Registration runs the quality gate first."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .audio_utils import load_audio
from .quality import check_enrollment


class Registry:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.speakers = {}  # name -> {embedding(np), reference_path, sex, quality, enrolled_at}
        if self.path and self.path.exists():
            self.load(self.path)

    def register(self, engine, name, wav_path, sex=None, force=False,
                 display_name=None):
        samples, sr = load_audio(wav_path)
        quality = check_enrollment(samples, sr)
        if not quality["passed"] and not force:
            return {"registered": False, "speaker": name, "quality": quality}
        return self.register_samples(
            engine, name, samples, sr, wav_path, sex=sex,
            display_name=display_name, quality=quality)

    def register_samples(self, engine, speaker_id, samples, sr, reference_path,
                         sex=None, display_name=None, quality=None):
        """Register already-decoded samples; quality gate is caller's job
        (service layer checks before persisting the reference file)."""
        emb, _ = engine.embedding(samples, sr)
        self.speakers[speaker_id] = {
            "embedding": emb,
            "reference_path": str(Path(reference_path).resolve()),
            "name": display_name or speaker_id,
            "sex": sex,
            "quality": quality,
            "enrolled_at": datetime.now(timezone.utc).isoformat(),
        }
        if self.path:
            self.save(self.path)
        return {"registered": True, "speaker": speaker_id, "quality": quality}

    def remove(self, name):
        existed = self.speakers.pop(name, None) is not None
        if existed and self.path:
            self.save(self.path)
        return existed

    def save(self, path):
        data = {"speakers": {
            name: {
                "embedding": [round(float(x), 6) for x in info["embedding"]],
                "reference_path": info["reference_path"],
                "name": info.get("name") or name,
                "sex": info["sex"],
                "quality": info["quality"],
                "enrolled_at": info["enrolled_at"],
            } for name, info in self.speakers.items()}}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    def load(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.speakers = {
            name: {**info, "embedding": np.asarray(info["embedding"], dtype=np.float32)}
            for name, info in data["speakers"].items()}
        self.path = Path(path)
