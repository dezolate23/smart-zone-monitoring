from __future__ import annotations

import numpy as np
import pytest

from src.access.access_control import AccessControlManager
from src.core.settings import RecognitionSettings
from src.core.types import (
    AccessStatus,
    FaceDetection,
    FaceQuality,
    RecognitionResult,
    RecognitionStatus,
)
from src.recognition.face_recognizer import (
    FaceEmbedder,
    FaceRecognizer,
    GalleryEntry,
    ThresholdInfo,
)
from src.recognition.recognition_scheduler import aggregate

acm = AccessControlManager()


def rr(status, emp=None, conf=None, reason=""):
    return RecognitionResult(
        track_id=1,
        status=status,
        employee_id=emp,
        employee_name=f"Сотрудник {emp}",
        confidence=conf,
        reason=reason,
    )


def test_allowed(square_zone):
    d = acm.evaluate(rr(RecognitionStatus.RECOGNIZED, 1, 0.8), square_zone)
    assert d.status == AccessStatus.ALLOWED and not d.needs_review
    assert d.label_ru == "Допущен"


def test_denied(square_zone):
    d = acm.evaluate(rr(RecognitionStatus.RECOGNIZED, 2, 0.8), square_zone)
    assert d.status == AccessStatus.DENIED and d.needs_review
    assert d.label_ru == "Нет допуска"


def test_unknown(square_zone):
    d = acm.evaluate(rr(RecognitionStatus.UNKNOWN), square_zone)
    assert d.status == AccessStatus.UNKNOWN and d.needs_review


@pytest.mark.parametrize(
    "identity",
    [None, rr(RecognitionStatus.UNCERTAIN, reason="no_face"), rr(RecognitionStatus.PENDING)],
)
def test_uncertain_never_allowed(square_zone, identity):
    d = acm.evaluate(identity, square_zone)
    assert d.status == AccessStatus.UNCERTAIN and d.needs_review
    assert d.label_ru == "Неопределённо"


def test_access_is_per_zone(square_zone):
    other = square_zone.model_copy(update={"zone_id": 2, "allowed_employee_ids": [2]})
    ident = rr(RecognitionStatus.RECOGNIZED, 2, 0.9)
    assert acm.evaluate(ident, square_zone).status == AccessStatus.DENIED
    assert acm.evaluate(ident, other).status == AccessStatus.ALLOWED


# ---------- логика решения распознавателя (без нейросети) ----------
class _FakeEmbedder(FaceEmbedder):
    name = "fake"
    score_type = "cosine_similarity"

    def embed(self, image, face):
        return image.ravel().astype(np.float32)


class _FakeDistanceEmbedder(_FakeEmbedder):
    score_type = "euclidean_distance"


def make_recognizer(embedder: FaceEmbedder, threshold: float) -> FaceRecognizer:
    rec = FaceRecognizer.__new__(FaceRecognizer)
    rec.settings = RecognitionSettings(match_margin=0.05, uncertainty_band=0.08)
    rec.model_name = embedder.name
    rec.embedder = embedder
    rec.threshold = ThresholdInfo(threshold, embedder.score_type, "config")
    rec.gallery = []
    return rec


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


GOOD_Q = FaceQuality(100, 200, 0.05, 0.95, 0.9, True)
BAD_Q = FaceQuality(30, 10, 0.05, 0.95, 0.2, False, "face_too_small")
FACE = FaceDetection((0, 0, 10, 10), 0.95, np.zeros((5, 2), np.float32))


@pytest.fixture
def recognizer():
    rec = make_recognizer(_FakeEmbedder(), threshold=0.5)
    rec.set_gallery(
        [
            GalleryEntry(1, "Сотрудник 1", np.stack([unit([1, 0, 0])])),
            GalleryEntry(2, "Сотрудник 2", np.stack([unit([0, 1, 0])])),
        ]
    )
    return rec


def test_recognized_employee(recognizer):
    res, _ = recognizer.recognize(unit([0.95, 0.1, 0.0]), FACE, GOOD_Q, track_id=5)
    assert res.status == RecognitionStatus.RECOGNIZED and res.employee_id == 1
    assert res.employee_name == "Сотрудник 1"


def test_stranger_is_unknown(recognizer):
    res, _ = recognizer.recognize(unit([0, 0, 1]), FACE, GOOD_Q, track_id=5)
    assert res.status == RecognitionStatus.UNKNOWN and res.employee_id is None


def test_low_quality_is_uncertain_not_guessed(recognizer):
    res, _ = recognizer.recognize(unit([1, 0, 0]), FACE, BAD_Q, track_id=5)
    assert res.status == RecognitionStatus.UNCERTAIN and res.employee_id is None
    assert res.reason == "face_too_small"


def test_borderline_similarity_is_uncertain(recognizer):
    # сходство ≈ 0.45: ниже порога 0.5, но в полосе неопределённости 0.08
    res, _ = recognizer.recognize(unit([0.45, 0.0, 0.893]), FACE, GOOD_Q, track_id=5)
    assert res.status == RecognitionStatus.UNCERTAIN


def test_ambiguous_candidates_are_uncertain(recognizer):
    res, _ = recognizer.recognize(
        unit([1, 1, 0]), FACE, GOOD_Q, track_id=5
    )  # равное сходство с 1 и 2
    assert res.status == RecognitionStatus.UNCERTAIN and res.reason == "ambiguous_candidates"


def test_empty_gallery_unknown():
    rec = make_recognizer(_FakeEmbedder(), 0.5)
    res, _ = rec.recognize(unit([1, 0, 0]), FACE, GOOD_Q, track_id=1)
    assert res.status == RecognitionStatus.UNKNOWN


def test_distance_metric_threshold_direction():
    rec = make_recognizer(_FakeDistanceEmbedder(), threshold=0.6)
    rec.set_gallery(
        [
            GalleryEntry(1, "A", np.zeros((1, 3), np.float32)),
            GalleryEntry(2, "B", np.full((1, 3), 5.0, np.float32)),
        ]
    )
    near, _ = rec.recognize(np.array([0.1, 0.1, 0.1], np.float32), FACE, GOOD_Q, 1)
    far, _ = rec.recognize(np.array([2.0, 2.0, 2.0], np.float32), FACE, GOOD_Q, 1)
    assert near.status == RecognitionStatus.RECOGNIZED and near.employee_id == 1
    assert far.status == RecognitionStatus.UNKNOWN


def test_aggregate_voting():
    res = aggregate(
        [
            rr(RecognitionStatus.RECOGNIZED, 1, 0.7),
            rr(RecognitionStatus.UNCERTAIN),
            rr(RecognitionStatus.RECOGNIZED, 1, 0.8),
        ],
        track_id=1,
    )
    assert (
        res.status == RecognitionStatus.RECOGNIZED
        and res.employee_id == 1
        and res.confidence == 0.8
    )


def test_aggregate_conflict_is_uncertain():
    res = aggregate(
        [rr(RecognitionStatus.RECOGNIZED, 1, 0.7), rr(RecognitionStatus.RECOGNIZED, 2, 0.7)], 1
    )
    assert res.status == RecognitionStatus.UNCERTAIN


def test_aggregate_empty_pending():
    assert aggregate([], 1).status == RecognitionStatus.PENDING
