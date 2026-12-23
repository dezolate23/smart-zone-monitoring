"""Методы анализа качества моделей: IDF1, AP и полнота по размеру, ROC/EER, FPIR/FNIR, исходы по
правилам системы, кривая «ошибка — отказ», бутстреп, тест Макнемара, путаница статусов."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.metrics import (
    bootstrap_ci,
    decision_outcomes,
    detection_at,
    detection_pr,
    error_reject_curve,
    genuine_impostor,
    id_metrics,
    mcnemar,
    open_set_rates,
    precision_recall,
    recall_by_size,
    roc_curve,
    status_confusion,
)

A = (0.0, 0.0, 10.0, 100.0)
B = (50.0, 0.0, 60.0, 100.0)


def test_idf1_perfect_and_after_id_switch():
    gt = {f: [(1, A), (2, B)] for f in range(10)}
    same = {f: [(7, A), (8, B)] for f in range(10)}
    assert id_metrics(gt, same).idf1 == 1.0
    # на середине видео номер человека 1 меняется с 7 на 9 — половина кадров «не его» трека
    switched = {f: [(7 if f < 5 else 9, A), (8, B)] for f in range(10)}
    m = id_metrics(gt, switched)
    assert m.idtp == 15 and m.idfn == 5 and m.idfp == 5
    assert m.idf1 == pytest.approx(0.75)


def test_detection_ap_and_best_threshold():
    gt = {0: [A, B], 1: [A]}
    det = {
        0: [(A, 0.9), (B, 0.6), ((200.0, 0.0, 210.0, 50.0), 0.3)],  # третья — ложная
        1: [(A, 0.8)],
    }
    pr = detection_pr(gt, det)
    assert pr["n_gt"] == 3 and pr["ap"] == pytest.approx(1.0)
    assert pr["best_f1"] == pytest.approx(1.0) and pr["best_f1_confidence"] == pytest.approx(0.6)
    rows = detection_at(gt, det, confidence=0.25)
    assert precision_recall(rows) == pytest.approx((0.75, 1.0))
    assert precision_recall(detection_at(gt, det, confidence=0.7)) == pytest.approx((1.0, 2 / 3))


def test_recall_by_size_finds_lost_small_people():
    small = (0.0, 0.0, 10.0, 40.0)
    big = (100.0, 0.0, 150.0, 200.0)
    gt = {0: [small, big], 1: [small, big]}
    det = {0: [(big, 0.9)], 1: [(big, 0.9), (small, 0.5)]}
    res = {r["size"].split()[0]: r for r in recall_by_size(gt, det, confidence=0.35)}
    assert res["мелкий"]["recall"] == 0.5 and res["крупный"]["recall"] == 1.0
    assert res["средний"]["n"] == 0 and res["средний"]["recall"] is None


PROBES = [
    (1, [(1, 0.9), (2, 0.2)]),  # сотрудник 1 узнан уверенно
    (1, [(1, 0.5), (2, 0.48)]),  # похож на двоих — неопределённо
    (2, [(2, 0.3), (1, 0.1)]),  # своё сходство ниже порога
    (None, [(1, 0.6), (2, 0.1)]),  # посторонний принят за сотрудника 1
    (None, [(2, 0.1), (1, 0.05)]),  # посторонний отклонён
    (2, []),  # лицо не найдено
]


def test_genuine_impostor_and_roc():
    gen, imp = genuine_impostor(PROBES)
    assert sorted(gen) == [0.3, 0.5, 0.9]
    assert sorted(imp) == pytest.approx([0.1, 0.1, 0.2, 0.48, 0.6])
    roc = roc_curve(gen, imp)
    assert 0 <= roc["eer"] <= 1 and roc["tar_at_far"]["0.1"] == pytest.approx(1 / 3, abs=1e-4)
    perfect = roc_curve(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert perfect["eer"] == 0 and perfect["auc"] == pytest.approx(1.0)


def test_open_set_rates_split_errors():
    r = open_set_rates(PROBES, threshold=0.35)
    assert r["fpir"] == 0.5  # 1 из 2 посторонних принят
    assert r["fnir"] == pytest.approx(0.5)  # 2 из 4 сотрудников не найдены (0,3 и пустой)
    assert (r["mated"], r["non_mated"]) == (4, 2)
    # для евклидова расстояния (меньше — лучше) логика зеркальная
    dist = [(1, [(1, 0.4), (2, 0.9)]), (None, [(1, 0.5)])]
    assert open_set_rates(dist, 0.6, higher_better=False) == {
        "fpir": 1.0,
        "fnir": 0.0,
        "mated": 1,
        "non_mated": 1,
    }


def test_decision_outcomes_follow_system_rules():
    out = decision_outcomes(PROBES, threshold=0.35, margin=0.05, band=0.08)
    assert out["сотрудник"] == {
        "верно": 1,
        "другой сотрудник": 0,
        "неопределённо": 3,
        "неизвестный": 0,
    }
    # 0,3 попадает в полосу 0,27–0,35 → «неопределённо»; пустой список — тоже
    assert out["посторонний"] == {
        "верно": 1,
        "другой сотрудник": 1,
        "неопределённо": 0,
        "неизвестный": 0,
    }


def test_error_reject_curve_drops_when_quality_is_useful():
    q = [0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.95]
    err = [True, False, False, True, False, False, False, False]
    erc = error_reject_curve(q, err, steps=3, max_reject=0.5)  # отказ 0 %, 25 %, 50 %
    assert [p["error_rate"] for p in erc] == [0.25, pytest.approx(1 / 6, abs=1e-4), 0.0]
    assert erc[-1]["quality_threshold"] == 0.7 and erc[-1]["n"] == 4
    assert error_reject_curve([], []) == []


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    vals = [0, 1] * 50
    ci = bootstrap_ci(vals, lambda s: float(np.mean(s)), n_boot=500)
    assert ci[0] < 0.5 < ci[1] and ci == bootstrap_ci(vals, lambda s: float(np.mean(s)), n_boot=500)
    assert bootstrap_ci([1], np.mean) is None


def test_mcnemar():
    a = [True] * 20 + [False] * 5
    b = [True] * 5 + [False] * 15 + [True] * 5
    r = mcnemar(a, b)
    assert (r["only_a_correct"], r["only_b_correct"]) == (15, 5) and r["p_value"] < 0.05
    assert mcnemar([True, False], [True, False])["p_value"] == 1.0


def test_status_confusion_counts_missed_violations():
    pairs = [
        ("allowed", "allowed"),
        ("denied", "denied"),
        ("denied", "allowed"),  # нарушение пропущено — худшая ошибка
        ("unknown", "uncertain"),
        ("allowed", "denied"),  # ложная тревога
        ("allowed", None),  # вход не обнаружен
    ]
    r = status_confusion(pairs)
    assert r["total"] == 6 and r["accuracy"] == pytest.approx(2 / 6, abs=1e-4)
    assert r["missed_violations"] == 1 and r["false_alarms"] == 1
    assert r["table"]["allowed"]["пропущен"] == 1
