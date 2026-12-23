"""Раздел «Эксперименты»: журнал показателей, выбор лучшей модели, параметры зон, новые модели лиц."""

from __future__ import annotations

import typing
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.core.settings import (
    FaceModelName,
    RecognitionSettings,
    ZoneSettings,
    load_settings,
    reset_user_section,
    save_user_settings,
    user_settings_path,
)
from src.core.types import FaceDetection
from src.recognition.face_models_info import FACE_METRICS, FACE_MODEL_INFO, METRIC_BY_KEY
from src.recognition.face_recognizer import FACE_MODELS, create_embedder, model_path
from src.storage.database import Database
from src.storage.experiment_journal import delete_run, journal_rows, record_metrics

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- журнал
def test_journal_record_list_delete(tmp_settings):
    db = Database.from_settings(tmp_settings)
    rows = [
        {"method": "sface", "status": "ok", "tar_far1": np.float64(0.9), "eer": float("nan")},
        {"method": "auraface", "tar_far1": 0.8},
    ]
    run1 = record_metrics(
        db,
        "compare_faces",
        rows,
        dataset="v.yaml",
        data_kind="real",
        params={"gallery_identities": np.int64(2)},
    )
    run2 = record_metrics(db, "compare_faces", [{"method": "sface", "tar_far1": 0.95}])
    record_metrics(db, "other", [{"method": "x"}])

    got = journal_rows(db, "compare_faces")
    assert len(got) == 3
    assert {r["run_id"] for r in got} == {run1, run2}
    sface1 = next(r for r in got if r["run_id"] == run1 and r["method"] == "sface")
    assert sface1["tar_far1"] == 0.9 and sface1["eer"] is None  # numpy → float, NaN → None
    assert sface1["params"] == {"gallery_identities": 2}
    assert sface1["data_kind"] == "real"
    assert next(r for r in got if r["method"] == "auraface")["status"] == "ok"

    assert delete_run(db, run1) == 2
    assert [r["run_id"] for r in journal_rows(db, "compare_faces")] == [run2]
    assert len(journal_rows(db, "other")) == 1


# ---------------------------------------------------------------- выбор лучшей модели
def test_rank_and_verdict():
    from src.ui.views.exp_faces import _people, rank_models, verdict

    rows = [
        {
            "method": "arcface",
            "status": "ok",
            "tar_far1": 0.96,
            "eer": 0.04,
            "d_prime": 3.9,
            "embed_ms": 87,
            "genuine": 24,
            "impostor": 0,
            "params": {"gallery_identities": 2},
        },
        {
            "method": "sface",
            "status": "ok",
            "tar_far1": 0.96,
            "eer": 0.04,
            "d_prime": 3.9,
            "embed_ms": 7.7,
            "genuine": 24,
            "impostor": 0,
        },
        {
            "method": "intel0095",
            "status": "ok",
            "tar_far1": 0.12,
            "eer": 0.33,
            "d_prime": 1.1,
            "embed_ms": 4.3,
        },
        {"method": "dlib", "status": "не установлен"},
    ]
    ranked = rank_models(rows)
    assert [r["method"] for r in ranked] == [
        "sface",
        "arcface",
        "intel0095",
    ]  # равенство → скорость
    v = verdict(rows)
    assert v["best"]["method"] == "sface"
    assert v["best_commercial"]["method"] == "sface"
    assert v["fastest_commercial"]["method"] == "intel0095"
    text = " ".join(v["notes"])
    assert "FPIR" in text and "2 сотрудника" in text and "24" in text
    assert [_people(n) for n in (1, 2, 5, 11, 21, 22)] == [
        "1 сотрудник",
        "2 сотрудника",
        "5 сотрудников",
        "11 сотрудников",
        "21 сотрудник",
        "22 сотрудника",
    ]


def test_verdict_notes_close_research_and_commercial():
    from src.ui.views.exp_faces import verdict

    rows = [
        {"method": "arcface", "status": "ok", "tar_far1": 0.97, "genuine": 500, "impostor": 900},
        {"method": "sface", "status": "ok", "tar_far1": 0.96, "genuine": 500, "impostor": 900},
    ]
    v = verdict(rows)
    assert v["best"]["method"] == "arcface" and v["best_commercial"]["method"] == "sface"
    assert any("почти одинаково" in n for n in v["notes"])


def test_d_prime():
    from benchmarks.compare_faces import d_prime

    assert d_prime(np.array([0.8, 0.9]), np.array([0.1])) is None
    assert d_prime(np.array([0.5, 0.5]), np.array([0.5, 0.5])) is None  # нет разброса
    g, i = np.array([0.7, 0.9]), np.array([0.1, 0.3])
    assert d_prime(g, i) == pytest.approx((0.8 - 0.2) / 0.1)


# ---------------------------------------------------------------- параметры зон
def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("zones:\n  dwell_threshold_seconds: 3\n", encoding="utf-8")
    return cfg


def test_reset_user_section_keeps_other_sections(tmp_path):
    cfg = _config(tmp_path)
    save_user_settings({"zones": {"dwell_threshold_seconds": 7}}, cfg)
    save_user_settings({"benchmark": {"output_dir": "out/x"}}, cfg)
    assert load_settings(cfg).zones.dwell_threshold_seconds == 7

    s = reset_user_section("zones", cfg)
    assert s.zones.dwell_threshold_seconds == 3
    assert s.benchmark.output_dir == "out/x"
    assert "zones" not in yaml.safe_load(user_settings_path(cfg).read_text(encoding="utf-8"))

    reset_user_section("benchmark", cfg)
    assert not user_settings_path(cfg).exists()  # пустой файл не оставляем
    reset_user_section("zones", cfg)  # файла нет — без ошибок


def test_changed_params_and_param_names():
    from src.ui.views.exp_zones import MOTION_PARAMS, PARAMS, changed_params

    cur = ZoneSettings()
    for key in PARAMS:
        assert hasattr(cur, key), key
    for key in MOTION_PARAMS:
        assert hasattr(cur.motion, key), key

    values = {k: getattr(cur, k) for k in PARAMS}
    values["motion"] = {k: getattr(cur.motion, k) for k in MOTION_PARAMS}
    assert changed_params(cur, values) == {}
    values["dwell_threshold_seconds"] = cur.dwell_threshold_seconds + 1
    values["motion"]["max_features"] = cur.motion.max_features + 100
    assert changed_params(cur, values) == {
        "dwell_threshold_seconds": cur.dwell_threshold_seconds + 1,
        "motion": {"max_features": cur.motion.max_features + 100},
    }


# ---------------------------------------------------------------- модели лиц
def test_face_model_lists_consistent():
    assert set(typing.get_args(FaceModelName)) == set(FACE_MODELS)
    assert set(FACE_MODEL_INFO) == set(FACE_MODELS)
    assert sum(m.primary for m in FACE_METRICS) == 1
    assert METRIC_BY_KEY["tar_far1"].primary


@pytest.mark.parametrize(("name", "dim"), [("auraface", 512), ("intel0095", 256)])
def test_new_embedders(name, dim):
    rs = RecognitionSettings()
    path = ROOT / model_path(name, rs)
    if not path.exists():
        pytest.skip(f"нет файла модели {path.name} (scripts/download_models.py)")
    if name == "intel0095":
        pytest.importorskip("openvino")
    emb = create_embedder(name, rs)
    assert emb.name == name
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    face = FaceDetection(
        bbox=(50, 40, 150, 160),
        score=0.9,
        landmarks=np.array([[80, 85], [120, 85], [100, 105], [84, 130], [116, 130]], np.float32),
    )
    v = emb.embed(img, face)
    assert v.shape == (dim,)
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)
    assert emb.compare(v, v) == pytest.approx(1.0, abs=1e-4)


def test_crop_around_shifts_face():
    from benchmarks.face_data import crop_around

    img = np.zeros((300, 400, 3), np.uint8)
    lm = np.array([[210, 120], [240, 120], [225, 135], [212, 150], [238, 150]], np.float32)
    raw = np.zeros(15, np.float32)
    raw[:4] = [200, 100, 50, 60]
    raw[4:14] = lm.reshape(-1)
    face = FaceDetection(bbox=(200, 100, 250, 160), score=0.9, landmarks=lm, raw=raw)
    crop, f = crop_around(img, face, pad=1.0)
    # 50×60 лицо, по ширине лица с каждой стороны: x 150..301, y 40..221
    assert crop.shape[:2] == (181, 151)
    assert f.bbox == (50, 60, 100, 120)
    assert np.allclose(f.landmarks, lm - [150, 40])
    assert np.allclose(f.raw[:2], [50, 60]) and np.allclose(f.raw[4:14], (lm - [150, 40]).ravel())
