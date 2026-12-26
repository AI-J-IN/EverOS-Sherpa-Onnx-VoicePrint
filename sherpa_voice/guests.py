"""Temporary guest (visitor) records pending claim.

When orchestration resolves a segment to an unknown speaker
(path=visitor / single_degraded, single unknown track), the service
stashes a guest record instead of dropping the utterance: voiceprint
embedding + reference clip + transcript texts. Guests never search or
write long-term memory. After a human confirms who the guest is,
POST /api/guests/{id}/claim binds the guest to a speaker_id (new or
existing, appended as an extra reference) and optionally writes the
stashed transcripts to EverOS under that speaker.

Matching a new unknown utterance to an existing guest uses the same
0.55 line as single-speaker accept (calibration: true singles scored
>=0.785, strangers vs registry max 0.499; guest-vs-guest same-corpus
scores are unmeasured, so the line is config). A wrong merge only
mixes two guests' stashed texts -- claim review shows the texts, and
nothing reaches memory before claim.

Persistence: one JSON file (embeddings + utterances) next to the
registry data dir; reference clips under data_dir/guests/. Caps bound
growth on an unattended mic: max guests, max stashed utterances each.
"""
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MAX_GUESTS = 50
MAX_UTTERANCES_PER_GUEST = 50


def _now():
    return datetime.now(timezone.utc).isoformat()


class GuestStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.guests = {}  # id -> record (embedding as np array)
        if self.path and self.path.exists():
            self.load(self.path)

    def load(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.guests = {}
        for gid, rec in (data.get("guests") or {}).items():
            rec = dict(rec)
            rec["embedding"] = np.asarray(rec["embedding"], dtype=np.float32)
            self.guests[gid] = rec
        self.path = Path(path)

    def save(self):
        if not self.path:
            return
        data = {"guests": {
            gid: {**rec,
                  "embedding": [round(float(x), 6)
                                for x in rec["embedding"]]}
            for gid, rec in self.guests.items()}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    def find_match(self, embedding, threshold):
        """Best existing guest at/above threshold -> (guest_id, score)."""
        emb = np.asarray(embedding, dtype=np.float32)
        best_id, best_score = None, None
        for gid, rec in self.guests.items():
            score = float(np.dot(emb, rec["embedding"]))
            if best_score is None or score > best_score:
                best_id, best_score = gid, score
        if best_id is not None and best_score >= threshold:
            return best_id, round(best_score, 4)
        return None, (round(best_score, 4) if best_score is not None else None)

    def create(self, embedding, reference_path, quality=None):
        if len(self.guests) >= MAX_GUESTS:
            return None
        gid = "guest-" + secrets.token_hex(3)
        while gid in self.guests:
            gid = "guest-" + secrets.token_hex(3)
        self.guests[gid] = {
            "embedding": np.asarray(embedding, dtype=np.float32),
            "reference_path": str(reference_path),
            "quality": quality,
            "created_at": _now(), "last_seen_at": _now(),
            "utterances": [], "utterance_total": 0,
        }
        return gid

    def add_utterance(self, guest_id, text, duration_s, embedding=None):
        rec = self.guests[guest_id]
        rec["utterances"].append({
            "text": text, "duration_s": round(float(duration_s), 3),
            "at": _now()})
        rec["utterances"] = rec["utterances"][-MAX_UTTERANCES_PER_GUEST:]
        rec["utterance_total"] = rec.get("utterance_total", 0) + 1
        rec["last_seen_at"] = _now()
        if embedding is not None:
            # running mean keeps the guest centroid current without
            # letting one noisy clip replace the reference
            n = rec["utterance_total"]
            mean = (rec["embedding"].astype(np.float64) * (n - 1)
                    + np.asarray(embedding, dtype=np.float64)) / n
            norm = np.linalg.norm(mean)
            if norm:
                mean = mean / norm
            rec["embedding"] = mean.astype(np.float32)
        self.save()
        return rec

    def remove(self, guest_id):
        rec = self.guests.pop(guest_id, None)
        if rec is not None:
            self.save()
        return rec

    @staticmethod
    def public(guest_id, rec):
        """API shape: never exposes the embedding or file path."""
        return {
            "guest_id": guest_id,
            "created_at": rec.get("created_at"),
            "last_seen_at": rec.get("last_seen_at"),
            "utterance_count": len(rec.get("utterances") or []),
            "utterance_total": rec.get("utterance_total", 0),
            "utterances": rec.get("utterances") or [],
            "quality_passed": (rec.get("quality") or {}).get("passed"),
        }
