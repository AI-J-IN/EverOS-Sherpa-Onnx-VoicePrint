"""Speaker registry with JSON persistence: embedding + reference path +
enrollment quality report. Registration runs the quality gate first.

Multi-reference (2026-12-26): a speaker may accumulate several
reference utterances (register with append=True / API append=true).
The stored embedding is the L2-normalized mean of per-reference
embeddings; the VoxLock reference_path points at the best-quality
reference (quality-gate pass first, then estimated SNR, then
effective speech). Old single-reference registry files load unchanged
(their one reference is synthesized in memory); save() always writes
the old fields (embedding/reference_path/quality) plus `references`,
so older code can still read the file (it just sees the mean
embedding and best reference)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .audio_utils import load_audio
from .quality import check_enrollment


def _quality_rank(quality):
    q = quality or {}
    m = q.get("metrics") or {}
    return (1 if q.get("passed") else 0,
            m.get("snr_est_db") or -999,
            m.get("effective_speech_s") or 0)


def _mean_embedding(embeddings):
    mean = np.mean([np.asarray(e, dtype=np.float64) for e in embeddings],
                   axis=0)
    norm = np.linalg.norm(mean)
    if norm:
        mean = mean / norm
    return mean.astype(np.float32)


class Registry:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        # id -> {embedding(np, mean), reference_path(best), references[
        #   {path, embedding(np), quality, enrolled_at}], name, sex,
        #   quality(best), enrolled_at}
        self.speakers = {}
        if self.path and self.path.exists():
            self.load(self.path)

    def register(self, engine, name, wav_path, sex=None, force=False,
                 display_name=None, append=False):
        samples, sr = load_audio(wav_path)
        quality = check_enrollment(samples, sr)
        if not quality["passed"] and not force:
            return {"registered": False, "speaker": name, "quality": quality}
        return self.register_samples(
            engine, name, samples, sr, wav_path, sex=sex,
            display_name=display_name, quality=quality, append=append)

    def register_samples(self, engine, speaker_id, samples, sr, reference_path,
                         sex=None, display_name=None, quality=None,
                         append=False):
        """Register already-decoded samples; quality gate is caller's job
        (service layer checks before persisting the reference file).
        append=True adds a reference to an existing speaker instead of
        replacing it."""
        emb, _ = engine.embedding(samples, sr)
        now = datetime.now(timezone.utc).isoformat()
        new_ref = {"path": str(Path(reference_path).resolve()),
                   "embedding": emb, "quality": quality,
                   "enrolled_at": now}
        existing = self.speakers.get(speaker_id)
        if append and existing is not None:
            references = list(existing.get("references") or []) + [new_ref]
            enrolled_at = existing.get("enrolled_at") or now
            name = display_name or existing.get("name") or speaker_id
            sex = sex if sex is not None else existing.get("sex")
        else:
            references = [new_ref]
            enrolled_at = now
            name = display_name or speaker_id
        best = max(references, key=lambda r: _quality_rank(r.get("quality")))
        self.speakers[speaker_id] = {
            "embedding": _mean_embedding([r["embedding"] for r in references]),
            "reference_path": best["path"],
            "references": references,
            "name": name,
            "sex": sex,
            "quality": best.get("quality"),
            "enrolled_at": enrolled_at,
        }
        if self.path:
            self.save(self.path)
        return {"registered": True, "speaker": speaker_id, "quality": quality,
                "reference_count": len(references),
                "appended": bool(append and existing is not None)}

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
                "references": [{
                    "path": r["path"],
                    "embedding": [round(float(x), 6) for x in r["embedding"]],
                    "quality": r.get("quality"),
                    "enrolled_at": r.get("enrolled_at"),
                } for r in info.get("references") or []],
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
        speakers = {}
        for name, info in data["speakers"].items():
            emb = np.asarray(info["embedding"], dtype=np.float32)
            refs = info.get("references")
            if refs:
                references = [{
                    "path": r["path"],
                    "embedding": np.asarray(r["embedding"], dtype=np.float32),
                    "quality": r.get("quality"),
                    "enrolled_at": r.get("enrolled_at"),
                } for r in refs]
            else:
                # legacy single-reference format
                references = [{"path": info["reference_path"],
                               "embedding": emb,
                               "quality": info.get("quality"),
                               "enrolled_at": info.get("enrolled_at")}]
            speakers[name] = {**info, "embedding": emb,
                              "references": references}
        self.speakers = speakers
        self.path = Path(path)
