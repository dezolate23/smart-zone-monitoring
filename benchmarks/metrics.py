"""Метрики экспериментов.

* события входа: Precision / Recall / задержка; таблица путаницы статусов допуска;
* трекинг: CLEAR-MOT (MOTA, IDSW, Frag) и ID-метрики (IDF1, IDP, IDR);
* детекция людей: кривая точность–полнота, AP50, полнота по размеру человека;
* распознавание лиц: Rank-1, FAR, FRR; ROC и DET, EER, TAR при заданном FAR; ошибки открытого
  множества FPIR / FNIR (как в NIST FRVT 1:N); исходы по правилам системы; кривая «ошибка — отказ»;
* статистика: доверительные интервалы бутстрепом, парный тест Макнемара.

Всё считается локально средствами numpy и scipy (лицензия BSD) — без внешних сервисов и пакетов.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

from benchmarks.annotations import GTStay

BBox = tuple[float, float, float, float]


def iou(a: BBox, b: BBox) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _assign(
    gt: list[tuple[int, BBox]], hyp: list[tuple[int, BBox]], thr: float
) -> list[tuple[int, int]]:
    if not gt or not hyp:
        return []
    cost = np.ones((len(gt), len(hyp)))
    for i, (_, g) in enumerate(gt):
        for j, (_, h) in enumerate(hyp):
            v = iou(g, h)
            if v >= thr:
                cost[i, j] = 1 - v
    rows, cols = linear_sum_assignment(cost)
    return [(gt[r][0], hyp[c][0]) for r, c in zip(rows, cols, strict=False) if cost[r, c] < 1]


# ---------------------------------------------------------------- трекинг
@dataclass
class MotResult:
    mota: float
    idsw: int
    fragments: int
    fp: int
    fn: int
    matches: int
    gt_count: int
    frames: int
    precision: float
    recall: float


def clear_mot(
    gt_frames: dict[int, list[tuple[int, BBox]]],
    hyp_frames: dict[int, list[tuple[int, BBox]]],
    iou_thr: float = 0.5,
) -> tuple[MotResult, dict[int, int]]:
    """CLEAR-MOT по кадрам, где есть гипотезы (обработанные кадры). Возвращает также
    отображение hyp_id → gt_id (по большинству совпадений) для оценки событий."""
    frames = sorted(hyp_frames)
    last_match: dict[int, int] = {}  # gt → последний hyp
    prev_active: dict[int, int] = {}  # gt → hyp на предыдущем кадре
    tracked_state: dict[int, bool] = {}
    fragments = idsw = fp = fn = matches = gt_count = 0
    votes: dict[int, Counter] = defaultdict(Counter)
    for f in frames:
        gt = gt_frames.get(f, [])
        hyp = hyp_frames.get(f, [])
        gt_count += len(gt)
        pairs: list[tuple[int, int]] = []
        used_g, used_h = set(), set()
        hyp_box = dict(hyp)
        for g, gb in gt:  # сохранение соответствий с прошлого кадра (стандарт CLEAR)
            h = prev_active.get(g)
            if (
                h is not None
                and h in hyp_box
                and h not in used_h
                and iou(gb, hyp_box[h]) >= iou_thr
            ):
                pairs.append((g, h))
                used_g.add(g)
                used_h.add(h)
        rest = _assign(
            [x for x in gt if x[0] not in used_g], [x for x in hyp if x[0] not in used_h], iou_thr
        )
        pairs += rest
        active = {}
        for g, h in pairs:
            if g in last_match and last_match[g] != h:
                idsw += 1
            last_match[g] = h
            active[g] = h
            votes[h][g] += 1
        matches += len(pairs)
        fp += len(hyp) - len(pairs)
        fn += len(gt) - len(pairs)
        matched_g = set(active)
        for g, _ in gt:
            now = g in matched_g
            if tracked_state.get(g) and not now:
                tracked_state[g] = False
            elif now and tracked_state.get(g) is False:
                fragments += 1
                tracked_state[g] = True
            elif now:
                tracked_state[g] = True
        prev_active = active
    mota = 1 - (fn + fp + idsw) / gt_count if gt_count else 0.0
    mapping = {h: c.most_common(1)[0][0] for h, c in votes.items()}
    res = MotResult(
        round(mota, 4),
        idsw,
        fragments,
        fp,
        fn,
        matches,
        gt_count,
        len(frames),
        round(matches / (matches + fp), 4) if matches + fp else 0.0,
        round(matches / gt_count, 4) if gt_count else 0.0,
    )
    return res, mapping


# ---------------------------------------------------------------- события зон
@dataclass
class EventMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    fp_boundary: int  # ложное срабатывание, когда эталонного пребывания в зоне не было вовсе
    fp_short: int  # срабатывание на пребывание короче порога
    fp_duplicate: int  # повторное событие на одно пребывание (например, после смены ID)
    latency_mean_s: float | None
    latency_median_s: float | None
    positives: int

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class SysEvent:
    track_id: int
    zone_id: int
    enter_s: float  # начало пребывания по оценке системы
    detected_s: float  # момент подтверждения
    status: str | None = None


def match_zone_events(
    stays: list[GTStay],
    events: list[SysEvent],
    fps: float,
    n_frames: int,
    dwell_s: float,
    track_map: dict[int, int] | None,
    tolerance_s: float = 2.0,
) -> tuple[EventMetrics, list[tuple[GTStay, SysEvent]]]:
    """Сопоставление подтверждённых системой входов с эталонными пребываниями.

    Положительные примеры — эталонные пребывания длительностью ≥ dwell_s. Событие системы засчитывается
    как TP, если оно относится к тому же человеку (по отображению треков, если оно есть), той же зоне и
    его начало попадает в интервал пребывания ± tolerance_s.
    """
    positives = [s for s in stays if s.duration_s(fps, n_frames) >= dwell_s - 1e-6]
    used: set[int] = set()
    matched: list[tuple[GTStay, SysEvent]] = []
    fp_boundary = fp_short = fp_dup = 0
    latencies = []
    for ev in sorted(events, key=lambda e: e.detected_s):
        gt_tid = track_map.get(ev.track_id) if track_map else None
        cands = []
        for i, s in enumerate(stays):
            if s.zone_id != ev.zone_id:
                continue
            if track_map is not None and s.gt_track_id is not None and gt_tid != s.gt_track_id:
                continue
            start = s.enter_frame / fps - tolerance_s
            end = (s.exit_frame if s.exit_frame is not None else n_frames) / fps + tolerance_s
            if start <= ev.enter_s <= end or start <= ev.detected_s <= end:
                cands.append(i)
        pos_cands = [i for i in cands if stays[i] in positives]
        free = [i for i in pos_cands if i not in used]
        if free:
            i = min(free, key=lambda k: abs(stays[k].enter_frame / fps - ev.enter_s))
            used.add(i)
            matched.append((stays[i], ev))
            latencies.append(ev.detected_s - stays[i].enter_frame / fps)
        elif pos_cands:
            fp_dup += 1
        elif cands:
            fp_short += 1
        else:
            fp_boundary += 1
    tp = len(matched)
    fp = fp_boundary + fp_short + fp_dup
    fn = len(positives) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / len(positives) if positives else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return (
        EventMetrics(
            round(p, 4),
            round(r, 4),
            round(f1, 4),
            tp,
            fp,
            fn,
            fp_boundary,
            fp_short,
            fp_dup,
            round(float(np.mean(latencies)), 3) if latencies else None,
            round(float(np.median(latencies)), 3) if latencies else None,
            len(positives),
        ),
        matched,
    )


# ---------------------------------------------------------------- распознавание лиц
@dataclass
class FaceMetrics:
    rank1: float
    far: float
    frr: float
    threshold: float
    genuine_probes: int
    impostor_probes: int


def identification_metrics(
    probe_scores: list[tuple[int | None, list[tuple[int, float]]]],
    threshold: float,
    higher_better: bool = True,
) -> FaceMetrics:
    """probe_scores: (истинный id или None для человека вне галереи, отсортированные кандидаты)."""

    def passes(s: float) -> bool:
        return s >= threshold if higher_better else s <= threshold

    gen = [(t, c) for t, c in probe_scores if t is not None]
    imp = [(t, c) for t, c in probe_scores if t is None]
    rank1 = np.mean([bool(c) and c[0][0] == t for t, c in gen]) if gen else 0.0
    frr = np.mean([not (c and c[0][0] == t and passes(c[0][1])) for t, c in gen]) if gen else 0.0
    far_imp = [bool(c) and passes(c[0][1]) for _, c in imp]
    far_gen = [
        bool(c) and c[0][0] != t and passes(c[0][1]) for t, c in gen
    ]  # принят как ДРУГОЙ сотрудник
    far_all = far_imp + far_gen
    far = float(np.mean(far_all)) if far_all else 0.0
    return FaceMetrics(
        round(float(rank1), 4), round(far, 4), round(float(frr), 4), threshold, len(gen), len(imp)
    )


def select_threshold(
    probe_scores, higher_better: bool, target_far: float = 0.01
) -> tuple[float, list[dict]]:
    """Порог с минимальным FRR при FAR ≤ target_far (на валидационной части). Возвращает и кривую."""
    all_scores = sorted({round(c[0][1], 4) for _, c in probe_scores if c})
    curve = []
    best = None
    for thr in all_scores:
        m = identification_metrics(probe_scores, thr, higher_better)
        curve.append({"threshold": thr, "far": m.far, "frr": m.frr})
        if m.far > target_far:
            continue
        stricter = best is not None and ((thr > best[0]) if higher_better else (thr < best[0]))
        if best is None or m.frr < best[1] or (m.frr == best[1] and stricter):
            best = (thr, m.frr)
    if best is None:  # целевой FAR недостижим — берём точку равных ошибок
        eer = min(curve, key=lambda c: abs(c["far"] - c["frr"])) if curve else {"threshold": 0.5}
        return float(eer["threshold"]), curve
    return float(best[0]), curve


# ---------------------------------------------------------------- трекинг: ID-метрики
@dataclass
class IdMetrics:
    idf1: float
    idp: float
    idr: float
    idtp: int
    idfp: int
    idfn: int


def id_metrics(
    gt_frames: dict[int, list[tuple[int, BBox]]],
    hyp_frames: dict[int, list[tuple[int, BBox]]],
    iou_thr: float = 0.5,
) -> IdMetrics:
    """IDF1 (Ristani et al., 2016): каждому эталонному треку ставится в пару не больше одного трека
    системы на всё видео так, чтобы совпавших кадров (IoU ≥ порога) было больше всего. В отличие от
    MOTA показывает, держится ли за человеком один и тот же номер. Кадры — те, где есть гипотезы."""
    frames = sorted(hyp_frames)
    together: Counter = Counter()  # (gt, hyp) → число кадров, где рамки совпали
    n_gt = n_hyp = 0
    for f in frames:
        gt, hyp = gt_frames.get(f, []), hyp_frames.get(f, [])
        n_gt += len(gt)
        n_hyp += len(hyp)
        for g, gb in gt:
            for h, hb in hyp:
                if iou(gb, hb) >= iou_thr:
                    together[(g, h)] += 1
    if not together:
        return IdMetrics(0.0, 0.0, 0.0, 0, n_hyp, n_gt)
    g_ids = sorted({g for g, _ in together})
    h_ids = sorted({h for _, h in together})
    w = np.zeros((len(g_ids), len(h_ids)))
    gi, hi = {g: i for i, g in enumerate(g_ids)}, {h: j for j, h in enumerate(h_ids)}
    for (g, h), n in together.items():
        w[gi[g], hi[h]] = n
    rows, cols = linear_sum_assignment(-w)
    idtp = int(w[rows, cols].sum())
    idfp, idfn = n_hyp - idtp, n_gt - idtp
    idp = idtp / (idtp + idfp) if idtp + idfp else 0.0
    idr = idtp / (idtp + idfn) if idtp + idfn else 0.0
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if idtp else 0.0
    return IdMetrics(round(idf1, 4), round(idp, 4), round(idr, 4), idtp, idfp, idfn)


# ---------------------------------------------------------------- детекция людей
def _frame_matches(gt: list[BBox], det: list[tuple[BBox, float]], iou_thr: float) -> list[bool]:
    """Жадное сопоставление по убыванию уверенности (как в COCO / PASCAL VOC): для каждой детекции —
    совпала ли она с ещё не занятой эталонной рамкой."""
    used: set[int] = set()
    out = []
    for box, _ in sorted(det, key=lambda d: -d[1]):
        best, best_i = iou_thr, None
        for i, g in enumerate(gt):
            if i not in used and (v := iou(g, box)) >= best:
                best, best_i = v, i
        if best_i is not None:
            used.add(best_i)
        out.append(best_i is not None)
    return out


def detection_pr(
    gt_frames: dict[int, list[BBox]],
    det_frames: dict[int, list[tuple[BBox, float]]],
    iou_thr: float = 0.5,
    points: int = 21,
) -> dict:
    """Кривая точность–полнота по всем порогам уверенности и AP (площадь под огибающей, как в
    PASCAL VOC 2010+). Кадры — те, что есть в det_frames (обработанные)."""
    scored: list[tuple[float, bool]] = []
    n_gt = 0
    for f, det in det_frames.items():
        gt = gt_frames.get(f, [])
        n_gt += len(gt)
        flags = _frame_matches(gt, det, iou_thr)
        scored += list(zip(sorted((d[1] for d in det), reverse=True), flags, strict=True))
    if not scored or not n_gt:
        return {"ap": 0.0, "n_gt": n_gt, "n_det": len(scored), "curve": []}
    scored.sort(key=lambda x: -x[0])
    conf = np.array([s for s, _ in scored])
    tp = np.cumsum([t for _, t in scored])
    fp = np.cumsum([not t for _, t in scored])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    env = np.maximum.accumulate(precision[::-1])[::-1]  # огибающая сверху
    r = np.concatenate([[0.0], recall])
    ap = float(np.sum((r[1:] - r[:-1]) * env))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    best = int(np.argmax(f1))
    idx = np.unique(np.linspace(0, len(conf) - 1, points).astype(int))
    return {
        "ap": round(ap, 4),
        "n_gt": n_gt,
        "n_det": len(scored),
        "best_f1": round(float(f1[best]), 4),
        "best_f1_confidence": round(float(conf[best]), 3),
        "curve": [
            {
                "confidence": round(float(conf[i]), 3),
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
            }
            for i in idx
        ],
    }


def detection_at(
    gt_frames: dict[int, list[BBox]],
    det_frames: dict[int, list[tuple[BBox, float]]],
    confidence: float,
    iou_thr: float = 0.5,
) -> list[dict]:
    """Покадровые TP / FP / FN при рабочем пороге уверенности — для итогов и бутстрепа по кадрам."""
    rows = []
    for f, det in det_frames.items():
        gt = gt_frames.get(f, [])
        kept = [d for d in det if d[1] >= confidence]
        tp = sum(_frame_matches(gt, kept, iou_thr))
        rows.append({"frame": f, "tp": tp, "fp": len(kept) - tp, "fn": len(gt) - tp})
    return rows


def precision_recall(rows: Sequence[dict]) -> tuple[float, float]:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0)


SIZE_BINS: tuple[tuple[str, float, float], ...] = (
    ("мелкий (< 80 px)", 0, 80),
    ("средний (80–160 px)", 80, 160),
    ("крупный (≥ 160 px)", 160, float("inf")),
)


def recall_by_size(
    gt_frames: dict[int, list[BBox]],
    det_frames: dict[int, list[tuple[BBox, float]]],
    confidence: float,
    iou_thr: float = 0.5,
    bins: tuple[tuple[str, float, float], ...] = SIZE_BINS,
) -> list[dict]:
    """Полнота по высоте эталонной рамки человека: теряются ли дальние (мелкие) люди."""
    found = {name: [0, 0] for name, _, _ in bins}
    for f, det in det_frames.items():
        gt = gt_frames.get(f, [])
        kept = [d for d in det if d[1] >= confidence]
        hit = set()
        if gt and kept:
            cost = np.ones((len(gt), len(kept)))
            for i, g in enumerate(gt):
                for j, (b, _) in enumerate(kept):
                    if (v := iou(g, b)) >= iou_thr:
                        cost[i, j] = 1 - v
            r, c = linear_sum_assignment(cost)
            hit = {int(i) for i, j in zip(r, c, strict=True) if cost[i, j] < 1}
        for i, g in enumerate(gt):
            h = g[3] - g[1]
            for name, lo, hi in bins:
                if lo <= h < hi:
                    found[name][1] += 1
                    found[name][0] += i in hit
    return [
        {"size": name, "n": n, "recall": round(k / n, 4) if n else None}
        for name, (k, n) in found.items()
    ]


# ---------------------------------------------------------------- лица: кривые и открытое множество
def _hb(score: float, higher_better: bool) -> float:
    """Приводит оценку к виду «больше — лучше» (для евклидова расстояния dlib — со знаком минус)."""
    return score if higher_better else -score


def genuine_impostor(
    probe_scores: list[tuple[int | None, list[tuple[int, float]]]], higher_better: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Сходство «свой» (проба с шаблоном своего сотрудника) и «чужой» (лучшее сходство с не своим
    сотрудником: для сотрудника — лучший из чужих, для постороннего — лучший кандидат вообще).
    Оценки приведены к виду «больше — лучше»."""
    gen, imp = [], []
    for true, cands in probe_scores:
        if not cands:
            continue
        own = [s for pid, s in cands if pid == true]
        other = [s for pid, s in cands if pid != true]
        if true is not None and own:
            gen.append(_hb(own[0], higher_better))
        if other:
            imp.append(max(_hb(s, higher_better) for s in other))
    return np.array(gen, float), np.array(imp, float)


def roc_curve(
    genuine: np.ndarray,
    impostor: np.ndarray,
    far_targets: Sequence[float] = (0.001, 0.01, 0.1),
    points: int = 50,
) -> dict:
    """ROC / DET по оценкам «больше — лучше»: при пороге t TAR = доля «своих» ≥ t, FAR = доля
    «чужих» ≥ t. EER — точка, где FAR = FRR; TAR@FAR — лучшая доля «своих» при FAR не выше цели."""
    if len(genuine) == 0 or len(impostor) == 0:
        return {"eer": None, "eer_threshold": None, "auc": None, "tar_at_far": {}, "curve": []}
    thr = np.unique(np.concatenate([genuine, impostor]))[::-1]
    g, i = np.sort(genuine), np.sort(impostor)
    tar = 1 - np.searchsorted(g, thr, side="left") / len(g)
    far = 1 - np.searchsorted(i, thr, side="left") / len(i)
    frr = 1 - tar
    k = int(np.argmin(np.abs(far - frr)))
    auc = float(np.trapezoid(np.concatenate([[0], tar, [1]]), np.concatenate([[0], far, [1]])))
    tar_at = {}
    for target in far_targets:
        ok = far <= target
        tar_at[f"{target:g}"] = round(float(tar[ok].max()), 4) if ok.any() else 0.0
    idx = np.unique(np.linspace(0, len(thr) - 1, points).astype(int))
    return {
        "eer": round(float((far[k] + frr[k]) / 2), 4),
        "eer_threshold": round(float(thr[k]), 4),
        "auc": round(auc, 4),
        "tar_at_far": tar_at,
        "curve": [
            {
                "threshold": round(float(thr[j]), 4),
                "far": round(float(far[j]), 5),
                "tar": round(float(tar[j]), 5),
            }
            for j in idx
        ],
    }


def open_set_rates(
    probe_scores: list[tuple[int | None, list[tuple[int, float]]]],
    threshold: float,
    higher_better: bool = True,
) -> dict:
    """Ошибки поиска 1:N по NIST FRVT (ранг 1):
    FPIR — доля посторонних (их нет в базе), у которых лучший кандидат прошёл порог (приняты за
    сотрудника); FNIR — доля сотрудников, которые не найдены первым кандидатом с прохождением порога."""
    t = _hb(threshold, higher_better)
    mated = [(p, c) for p, c in probe_scores if p is not None]
    non = [c for p, c in probe_scores if p is None]
    fnir = (
        float(
            np.mean(
                [not (c and c[0][0] == p and _hb(c[0][1], higher_better) >= t) for p, c in mated]
            )
        )
        if mated
        else None
    )
    fpir = (
        float(np.mean([bool(c) and _hb(c[0][1], higher_better) >= t for c in non])) if non else None
    )
    return {
        "fpir": None if fpir is None else round(fpir, 4),
        "fnir": None if fnir is None else round(fnir, 4),
        "mated": len(mated),
        "non_mated": len(non),
    }


DECISION_OUTCOMES = ("верно", "другой сотрудник", "неопределённо", "неизвестный")


def decision_outcomes(
    probe_scores: list[tuple[int | None, list[tuple[int, float]]]],
    threshold: float,
    margin: float,
    band: float,
    higher_better: bool = True,
) -> dict[str, dict[str, int]]:
    """Исходы по правилам системы (порог, отрыв от второго, полоса неопределённости), отдельно для
    сотрудников и посторонних. Для постороннего «верно» — ответ «неизвестный»."""
    t = _hb(threshold, higher_better)
    res = {"сотрудник": Counter(), "посторонний": Counter()}
    for true, c in probe_scores:
        kind = "посторонний" if true is None else "сотрудник"
        if not c:
            res[kind]["неопределённо"] += 1  # лицо не найдено
            continue
        best = _hb(c[0][1], higher_better)
        second = _hb(c[1][1], higher_better) if len(c) > 1 else -np.inf
        if best >= t and best - second >= margin:
            decided = c[0][0]
            if true is None:
                res[kind]["другой сотрудник"] += 1
            else:
                res[kind]["верно" if decided == true else "другой сотрудник"] += 1
        elif best >= t - band:
            res[kind]["неопределённо"] += 1
        else:
            res[kind]["верно" if true is None else "неизвестный"] += 1
    return {k: {o: int(v.get(o, 0)) for o in DECISION_OUTCOMES} for k, v in res.items()}


def error_reject_curve(
    qualities: Sequence[float], errors: Sequence[bool], steps: int = 11, max_reject: float = 0.5
) -> list[dict]:
    """Кривая «ошибка — отказ» (ERC, ISO/IEC 29794-1): отбрасываем долю лиц с самым низким
    качеством и смотрим, как меняется доля ошибок на оставшихся. Падающая кривая — оценка качества
    полезна; плоская — отсев по качеству ничего не даёт."""
    q = np.asarray(qualities, float)
    e = np.asarray(errors, bool)
    if len(q) == 0:
        return []
    order = np.argsort(q, kind="stable")
    q, e = q[order], e[order]
    out = []
    for frac in np.linspace(0, max_reject, steps):
        k = int(round(frac * len(q)))
        rest = e[k:]
        out.append(
            {
                "rejected": round(float(frac), 3),
                "quality_threshold": round(float(q[k]), 3) if k < len(q) else None,
                "error_rate": round(float(rest.mean()), 4) if len(rest) else None,
                "n": int(len(rest)),
            }
        )
    return out


# ---------------------------------------------------------------- статистика
def bootstrap_ci(
    items: Sequence,
    stat: Callable[[Sequence], float | None],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Доверительный интервал (1 − alpha) процентильным бутстрепом: items выбираются с возвращением,
    stat считается по каждой выборке. Единица выборки — проба, кадр или видео."""
    items = list(items)
    if len(items) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(items), len(items))
        v = stat([items[i] for i in idx])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 4), round(float(hi), 4)


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Точный парный тест Макнемара: одни и те же пробы, модели A и B. b — A права, B ошиблась;
    c — наоборот. p < 0,05 — разница между моделями вряд ли случайна."""
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": round(p, 4)}


# ---------------------------------------------------------------- статусы допуска
STATUSES = ("allowed", "denied", "unknown", "uncertain")


def status_confusion(pairs: Sequence[tuple[str, str | None]]) -> dict:
    """Таблица путаницы «эталонный статус × статус системы» по подтверждённым входам.
    Статус системы None — вход пропущен системой. Главная для заказчика ошибка — эталон
    «denied»/«unknown», а система сказала «allowed» (пропуск нарушения)."""
    cols = (*STATUSES, "пропущен")
    table = {s: dict.fromkeys(cols, 0) for s in STATUSES}
    for truth, got in pairs:
        if truth not in table:
            continue
        table[truth]["пропущен" if got is None else (got if got in STATUSES else "uncertain")] += 1
    total = sum(sum(r.values()) for r in table.values())
    correct = sum(table[s][s] for s in STATUSES)
    missed_violation = sum(table[s]["allowed"] for s in ("denied", "unknown"))
    return {
        "table": table,
        "total": total,
        "accuracy": round(correct / total, 4) if total else None,
        "missed_violations": missed_violation,
        "false_alarms": sum(table["allowed"][s] for s in ("denied", "unknown")),
    }
