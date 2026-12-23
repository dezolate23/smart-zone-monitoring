"""Стратегии выбора момента распознавания лица.

* ``every_frame`` — детекция лица и embedding на каждом обработанном кадре для каждого трека;
* ``on_entry``    — попытка в момент входа в зону (ENTERING) + ограниченные повторы при неудаче;
* ``best_frame``  — на каждом кадре только дешёвая детекция лица и оценка качества; дорогой
  embedding запускается для лучшего кадра трека (при достижении «хорошего» качества или когда
  нужен вердикт по зоне), не чаще ``max_recognitions_per_track`` раз.

Итоговая личность трека агрегируется одинаково для всех стратегий (голосование), чтобы
сравнение стратегий было честным.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from src.core.settings import RecognitionSettings
from src.core.types import (
    FaceDetection,
    FaceQuality,
    FrameData,
    RecognitionResult,
    RecognitionStatus,
    Track,
)
from src.recognition.face_recognizer import FaceRecognizer, MatchDetails

logger = logging.getLogger(__name__)

STRATEGIES = ("every_frame", "on_entry", "best_frame")


@dataclass
class BestFrame:
    quality: FaceQuality
    crop: np.ndarray  # область вокруг лица (копия), координаты лица — относительно crop
    face: FaceDetection
    timestamp_s: float
    used: bool = False


@dataclass
class _TrackRecState:
    results: list[RecognitionResult] = field(default_factory=list)
    attempts: int = 0
    next_attempt_at: float = 0.0
    entry_pending: bool = False
    best: BestFrame | None = None
    last_attempt_quality: float = -1.0
    face_seen: bool = False


@dataclass
class SchedulerStats:
    face_detections: int = 0
    embeddings: int = 0
    face_detect_ms: float = 0.0
    embed_ms: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "face_detections": self.face_detections,
            "embeddings": self.embeddings,
            "face_detect_ms_total": round(self.face_detect_ms, 2),
            "embed_ms_total": round(self.embed_ms, 2),
            "embed_ms_mean": round(self.embed_ms / self.embeddings, 2) if self.embeddings else 0.0,
        }


DecisionHook = Callable[[RecognitionResult, MatchDetails, FaceQuality | None], None]


def _crop_face(
    image: np.ndarray, face: FaceDetection, pad: float = 0.6
) -> tuple[np.ndarray, FaceDetection]:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = face.bbox
    fw, fh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - pad * fw)), max(0, int(y1 - pad * fh))
    cx2, cy2 = min(w, int(x2 + pad * fw)), min(h, int(y2 + pad * fh))
    crop = image[cy1:cy2, cx1:cx2].copy()
    raw = None
    if face.raw is not None:
        raw = face.raw.copy()
        raw[0] -= cx1
        raw[1] -= cy1
        raw[4:14:2] -= cx1
        raw[5:14:2] -= cy1
    shifted = FaceDetection(
        bbox=(x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1),
        score=face.score,
        landmarks=face.landmarks - np.array([cx1, cy1], dtype=np.float32),
        raw=raw,
    )
    return crop, shifted


def aggregate(
    results: list[RecognitionResult], track_id: int, model: str = ""
) -> RecognitionResult:
    """Итог по всем попыткам трека: голосование по распознанным, затем unknown, затем uncertain."""
    if not results:
        return RecognitionResult(
            track_id, RecognitionStatus.PENDING, model=model, reason="not_attempted"
        )
    recognized = [r for r in results if r.status == RecognitionStatus.RECOGNIZED]
    if recognized:
        votes = Counter(r.employee_id for r in recognized)
        (top_id, top_n), *rest = votes.most_common()
        if rest and rest[0][1] >= 0.6 * top_n:
            return RecognitionResult(
                track_id, RecognitionStatus.UNCERTAIN, model=model, reason="conflicting_identities"
            )
        best = max(
            (r for r in recognized if r.employee_id == top_id), key=lambda r: r.confidence or 0.0
        )
        return RecognitionResult(
            track_id,
            RecognitionStatus.RECOGNIZED,
            top_id,
            best.employee_name,
            best.confidence,
            model,
            f"votes={top_n}/{len(results)}",
            best.quality,
            best.timestamp_s,
        )
    unknown = [r for r in results if r.status == RecognitionStatus.UNKNOWN]
    if unknown:
        best = max(unknown, key=lambda r: r.quality or 0.0)
        return RecognitionResult(
            track_id,
            RecognitionStatus.UNKNOWN,
            None,
            None,
            best.confidence,
            model,
            best.reason,
            best.quality,
            best.timestamp_s,
        )
    last = results[-1]
    return RecognitionResult(
        track_id,
        RecognitionStatus.UNCERTAIN,
        None,
        None,
        last.confidence,
        model,
        last.reason,
        last.quality,
        last.timestamp_s,
    )


class RecognitionScheduler:
    def __init__(
        self,
        settings: RecognitionSettings,
        recognizer: FaceRecognizer | None,
        strategy: str | None = None,
        on_decision: DecisionHook | None = None,
    ):
        self.settings = settings
        self.recognizer = recognizer if settings.enabled else None
        self.strategy = strategy or settings.strategy
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Неизвестная стратегия распознавания: {self.strategy}")
        self.on_decision = on_decision
        self.stats = SchedulerStats()
        self._state: dict[int, _TrackRecState] = {}

    @property
    def model_name(self) -> str:
        return self.recognizer.model_name if self.recognizer else "disabled"

    # ------------------------------------------------------------------
    def identity(self, track_id: int) -> RecognitionResult:
        if self.recognizer is None:
            return RecognitionResult(
                track_id,
                RecognitionStatus.UNCERTAIN,
                model="disabled",
                reason="biometrics_disabled",
            )
        st = self._state.get(track_id)
        res = aggregate(st.results if st else [], track_id, self.model_name)
        if res.status == RecognitionStatus.PENDING and st and st.attempts == 0 and not st.face_seen:
            res.reason = "no_face_observed"
        return res

    def best_frame(self, track_id: int) -> BestFrame | None:
        st = self._state.get(track_id)
        return st.best if st else None

    def inherit(self, old_track_id: int, new_track_id: int) -> None:
        old = self._state.get(old_track_id)
        if old is None:
            return
        new = self._state.setdefault(new_track_id, _TrackRecState())
        new.results = old.results + new.results
        new.attempts = max(new.attempts, old.attempts)
        if old.best and (new.best is None or old.best.quality.score > new.best.quality.score):
            new.best = old.best

    def forget(self, track_ids: set[int]) -> None:
        for tid in track_ids:
            self._state.pop(tid, None)

    # ------------------------------------------------------------------
    def process(
        self,
        frame: FrameData,
        tracks: list[Track],
        entering: set[int],
        needs_verdict: set[int],
    ) -> list[RecognitionResult]:
        """Обрабатывает кадр.

        entering      — треки, только что вошедшие в зону (OUTSIDE → ENTERING) на этом кадре;
        needs_verdict — треки в ENTERING/INSIDE, для которых нужен вердикт допуска.
        """
        if self.recognizer is None:
            return []
        new_results: list[RecognitionResult] = []
        t = frame.timestamp_s
        for track in tracks:
            st = self._state.setdefault(track.track_id, _TrackRecState())
            if track.track_id in entering:
                st.entry_pending = True
            if self.strategy == "every_frame":
                res = self._attempt_live(frame, track, st)
                if res:
                    new_results.append(res)
            elif self.strategy == "on_entry":
                if (
                    st.entry_pending
                    and t >= st.next_attempt_at
                    and st.attempts < self.settings.max_recognitions_per_track
                ):
                    res = self._attempt_live(frame, track, st)
                    st.next_attempt_at = t + self.settings.retry_interval_seconds
                    if res:
                        new_results.append(res)
                        if res.status in (RecognitionStatus.RECOGNIZED, RecognitionStatus.UNKNOWN):
                            st.entry_pending = False
            else:
                res = self._best_frame_step(frame, track, st, track.track_id in needs_verdict)
                if res:
                    new_results.append(res)
        return new_results

    # ------------------------------------------------------------------
    def _find(self, frame: FrameData, track: Track) -> tuple[FaceDetection, FaceQuality] | None:
        assert self.recognizer is not None
        t0 = time.perf_counter()
        found = self.recognizer.find_face(frame.image, track.bbox)
        self.stats.face_detections += 1
        self.stats.face_detect_ms += (time.perf_counter() - t0) * 1000
        return found

    def _run(
        self,
        image: np.ndarray,
        face: FaceDetection,
        quality: FaceQuality,
        track_id: int,
        t: float,
        st: _TrackRecState,
    ) -> RecognitionResult:
        assert self.recognizer is not None
        res, details = self.recognizer.recognize(image, face, quality, track_id, t)
        if quality.acceptable:
            self.stats.embeddings += 1
            self.stats.embed_ms += details.embed_ms
        st.attempts += 1
        st.last_attempt_quality = quality.score
        st.results.append(res)
        if self.on_decision:
            self.on_decision(res, details, quality)
        return res

    def _no_face(
        self, track_id: int, t: float, st: _TrackRecState, reason: str = "no_face"
    ) -> RecognitionResult:
        res = RecognitionResult(
            track_id,
            RecognitionStatus.UNCERTAIN,
            model=self.model_name,
            reason=reason,
            timestamp_s=t,
        )
        st.attempts += 1
        st.results.append(res)
        if self.on_decision:
            self.on_decision(res, MatchDetails(), None)
        return res

    def _attempt_live(
        self, frame: FrameData, track: Track, st: _TrackRecState
    ) -> RecognitionResult | None:
        found = self._find(frame, track)
        if found is None:
            if self.strategy == "every_frame":
                return None  # отсутствие лица на отдельном кадре не считается попыткой
            return self._no_face(track.track_id, frame.timestamp_s, st)
        st.face_seen = True
        face, quality = found
        return self._run(frame.image, face, quality, track.track_id, frame.timestamp_s, st)

    def _best_frame_step(
        self, frame: FrameData, track: Track, st: _TrackRecState, needs_verdict: bool
    ) -> RecognitionResult | None:
        s = self.settings
        t = frame.timestamp_s
        found = self._find(frame, track)
        if found is not None:
            st.face_seen = True
            face, quality = found
            if st.best is None or quality.score > st.best.quality.score:
                crop, local_face = _crop_face(frame.image, face)
                st.best = BestFrame(quality, crop, local_face, t)
        if st.attempts >= s.max_recognitions_per_track or t < st.next_attempt_at:
            return None
        current = aggregate(st.results, track.track_id)
        resolved = current.status in (RecognitionStatus.RECOGNIZED, RecognitionStatus.UNKNOWN)
        best = st.best
        if best is None:
            if needs_verdict and not st.results:
                st.next_attempt_at = t + s.retry_interval_seconds
                return self._no_face(track.track_id, t, st)
            return None
        improved = best.quality.score > st.last_attempt_quality + 0.05
        good = best.quality.acceptable and best.quality.score >= s.good_quality_score
        trigger = (not best.used and good and not resolved) or (
            needs_verdict and not resolved and improved
        )
        if not trigger:
            return None
        best.used = True
        st.next_attempt_at = t + s.retry_interval_seconds
        return self._run(best.crop, best.face, best.quality, track.track_id, best.timestamp_s, st)
