"""Генерация ДЕМОНСТРАЦИОННОГО синтетического набора с точной разметкой.

ВНИМАНИЕ: данные синтетические (data_kind = "demo"). Они нужны для проверки работоспособности
пайплайна и скриптов оценки, а НЕ для выводов о качестве алгоритмов: фигуры людей — вырезки из
стандартных тестовых изображений Ultralytics (bus.jpg, zidane.jpg), вставленные на искусственный фон;
лица на них для распознавания непригодны. Разметка «истинного» положения ног = нижняя кромка
вставленной фигуры, что заведомо благоприятствует методу bottom_center.

Создаёт:
  data/videos/demo/*.mp4
  data/annotations/demo/*.xml          — CVAT for video 1.1 (треки людей)
  data/annotations/demo/*_events.csv   — эталонные пребывания в зонах
  data/annotations/manifest.yaml       — описание набора (с пометкой demo)
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np
import yaml
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("make_demo_data")

W, H, FPS = 1280, 720, 25
ZONE_REL = [(0.36, 0.52), (0.66, 0.52), (0.72, 0.86), (0.30, 0.86)]
DEMO_ZONE = {
    "zone_id": 1,
    "name": "Демо-зона",
    "camera_id": 1,
    "polygon": [list(p) for p in ZONE_REL],
    "allowed_employee_ids": [1],
    "dwell_threshold_seconds": 3,
    "active": True,
}


# ---------------------------------------------------------------- спрайты
def load_sprites() -> list[np.ndarray]:
    import ultralytics
    from ultralytics import YOLO

    assets = Path(ultralytics.__file__).parent / "assets"
    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    sprites = []
    for name in ("bus.jpg", "zidane.jpg"):
        img = cv2.imread(str(assets / name))
        if img is None:
            continue
        res = model.predict(img, classes=[0], conf=0.6, verbose=False)[0]
        for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy().astype(int):
            crop = img[max(0, y1) : y2, max(0, x1) : x2]
            if crop.shape[0] > 150 and crop.shape[0] / max(1, crop.shape[1]) > 1.4:
                sprites.append(crop)
    # оставляем только фигуры, уверенно детектируемые на всех масштабах сцены (обрезанные краем кадра
    # фигуры YOLO находит нестабильно — это испортило бы демо-разметку)
    bg = background()
    good = []
    for sp in sprites:
        confs = []
        for y in (0.55, 0.7, 0.85, 0.95):
            frame = bg.copy()
            paste(frame, sp, 0.5 * W, y * H)
            r = model.predict(frame, classes=[0], conf=0.05, verbose=False)[0]
            confs.append(float(r.boxes.conf.max()) if len(r.boxes) else 0.0)
        if min(confs) >= 0.6:
            good.append(sp)
    if not good:
        raise RuntimeError("Не удалось получить фигуры людей из тестовых изображений Ultralytics")
    logger.info("Спрайтов людей: %d из %d прошли проверку детектируемости", len(good), len(sprites))
    return good


# ---------------------------------------------------------------- сцена
def background() -> np.ndarray:
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        v = int(70 + 90 * y / H)
        bg[y, :] = (v, v + 5, v + 10)
    horizon, vx = int(0.3 * H), W // 2
    for x in range(-W, 2 * W, 120):
        cv2.line(bg, (vx, horizon), (x, H), (110, 115, 120), 1)
    for k in range(1, 12):
        y = int(horizon + (H - horizon) * (k / 12) ** 1.6)
        cv2.line(bg, (0, y), (W, y), (110, 115, 120), 1)
    bg[:horizon] = (150, 140, 130)
    pts = np.array([[x * W, y * H] for x, y in ZONE_REL], np.int32)
    # «жёлто-чёрная» разметка опасной зоны на полу
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        n = int(np.linalg.norm(b - a) // 20)
        for k in range(n):
            p = a + (b - a) * k / n
            q = a + (b - a) * (k + 1) / n
            cv2.line(
                bg,
                tuple(p.astype(int)),
                tuple(q.astype(int)),
                (0, 220, 255) if k % 2 else (20, 20, 20),
                6,
            )
    return bg


def person_height(y_feet: float) -> float:
    """Перспектива: дальше от камеры (меньше y) — меньше рост."""
    return 120 + 260 * (y_feet - 0.3 * H) / (0.7 * H)


@dataclass
class Person:
    pid: int
    sprite: int
    waypoints: list[tuple[float, float, float]]  # (t, x_rel, y_rel) — положение ног
    employee_id: int | None = None
    # У синтетики нет достоверной разметки личности: эталонный статус допуска не задаётся,
    # и доля верных статусов (эксп. 4) считается только на реальной разметке.
    expected_status: str | None = None
    boxes: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)

    def feet(self, t: float) -> tuple[float, float] | None:
        wp = self.waypoints
        if t < wp[0][0] or t > wp[-1][0]:
            return None
        for (t0, x0, y0), (t1, x1, y1) in zip(wp, wp[1:], strict=False):
            if t0 <= t <= t1:
                a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return ((x0 + a * (x1 - x0)) * W, (y0 + a * (y1 - y0)) * H)
        return None


def paste(
    frame: np.ndarray, sprite: np.ndarray, fx: float, fy: float
) -> tuple[float, float, float, float] | None:
    h = person_height(fy)
    scale = h / sprite.shape[0]
    sp = cv2.resize(sprite, (max(8, int(sprite.shape[1] * scale)), max(8, int(h))))
    sh, sw = sp.shape[:2]
    x1, y1 = int(fx - sw / 2), int(fy - sh)
    x2, y2 = x1 + sw, y1 + sh
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    region = sp[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1].astype(np.float32)
    mask = np.ones(region.shape[:2], np.float32)
    feather = max(2, region.shape[1] // 12)
    for i in range(feather):
        a = (i + 1) / (feather + 1)
        mask[:, i] = np.minimum(mask[:, i], a)
        mask[:, -i - 1] = np.minimum(mask[:, -i - 1], a)
    roi = frame[cy1:cy2, cx1:cx2].astype(np.float32)
    frame[cy1:cy2, cx1:cx2] = (roi * (1 - mask[..., None]) + region * mask[..., None]).astype(
        np.uint8
    )
    return float(cx1), float(cy1), float(cx2), float(cy2)


# ---------------------------------------------------------------- сценарии
def scenario_basic() -> tuple[float, list[Person]]:
    return 60.0, [
        # входит, стоит ~8 с, выходит
        Person(
            1,
            0,
            [(0, 0.05, 0.75), (5, 0.45, 0.72), (13, 0.5, 0.70), (18, 0.95, 0.72)],
            employee_id=1,
        ),
        # идёт ВДОЛЬ границы снаружи (ноги чуть ниже нижнего края зоны)
        Person(2, 1, [(2, 0.08, 0.90), (20, 0.92, 0.90)]),
        # короткое вторжение ~1,5 с
        Person(3, 2, [(20, 0.15, 0.62), (24, 0.40, 0.62), (25.5, 0.42, 0.64), (29, 0.15, 0.66)]),
        # входит и стоит ~4 с
        Person(4, 3 % 6, [(30, 0.95, 0.80), (35, 0.62, 0.78), (39, 0.58, 0.76), (44, 0.95, 0.70)]),
        # два человека пересекаются (частичное перекрытие) внутри зоны
        Person(5, 4 % 6, [(44, 0.20, 0.70), (52, 0.80, 0.70)]),
        Person(6, 5 % 6, [(44, 0.80, 0.72), (52, 0.20, 0.72)]),
    ]


def scenario_crowd(n: int, seed: int) -> tuple[float, list[Person]]:
    rng = random.Random(seed)
    people = []
    for i in range(n):
        t0 = rng.uniform(0, 8)
        pts = [(t0, rng.choice([0.03, 0.97]), rng.uniform(0.55, 0.95))]
        t = t0
        for _ in range(rng.randint(2, 4)):
            t += rng.uniform(4, 9)
            pts.append((t, rng.uniform(0.25, 0.8), rng.uniform(0.5, 0.92)))
        pts.append(
            (min(40.0, t + rng.uniform(4, 8)), rng.choice([0.03, 0.97]), rng.uniform(0.55, 0.95))
        )
        people.append(Person(i + 1, i, pts))
    return 40.0, people


def scenario_robustness() -> tuple[float, list[Person]]:
    return 100.0, [
        Person(1, 0, [(0, 0.05, 0.78), (6, 0.45, 0.75), (80, 0.48, 0.74), (90, 0.95, 0.78)]),
        Person(2, 1, [(0, 0.95, 0.68), (8, 0.62, 0.66), (75, 0.60, 0.70), (85, 0.05, 0.70)]),
        Person(3, 2, [(10, 0.05, 0.95), (95, 0.95, 0.95)]),  # всё время вне зоны
    ]


# ---------------------------------------------------------------- рендер и разметка
def render(
    name: str,
    duration: float,
    people: list[Person],
    sprites: list[np.ndarray],
    out_dir: Path,
    ann_dir: Path,
) -> dict:
    bg = background()
    video_path = out_dir / f"{name}.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n_frames = int(duration * FPS)
    rng = np.random.default_rng(0)
    noises = [rng.normal(0, 3, (H, W, 3)).astype(np.int16) for _ in range(8)]
    for f in range(n_frames):
        t = f / FPS
        frame = bg.copy()
        visible = [(p, p.feet(t)) for p in people]
        for p, feet in sorted([v for v in visible if v[1]], key=lambda v: v[1][1]):
            box = paste(frame, sprites[p.sprite % len(sprites)], *feet)
            if box:
                p.boxes[f] = box
        writer.write(
            np.clip(frame.astype(np.int16) + noises[f % len(noises)], 0, 255).astype(np.uint8)
        )
    writer.release()

    poly = Polygon([(x * W, y * H) for x, y in ZONE_REL])
    stays = []
    for p in people:
        inside_frames = [f for f in sorted(p.boxes) if poly.covers(Point(*p.feet(f / FPS)))]
        if not inside_frames:
            continue
        start = prev = inside_frames[0]
        for f in inside_frames[1:] + [None]:
            if f is None or f != prev + 1:
                stays.append((p, start, prev))
                if f is not None:
                    start = f
            if f is not None:
                prev = f
    events_path = ann_dir / f"{name}_events.csv"
    with events_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "camera_id",
                "zone_id",
                "gt_track_id",
                "enter_frame",
                "exit_frame",
                "employee_id",
                "expected_status",
            ]
        )
        for p, s, e in stays:
            exit_frame = "" if e >= n_frames - 1 else e + 1
            w.writerow([1, 1, p.pid, s, exit_frame, p.employee_id or "", p.expected_status or ""])
    xml_path = ann_dir / f"{name}.xml"
    write_cvat_xml(xml_path, people, n_frames)
    return {
        "id": name,
        "video": video_path.relative_to(ROOT).as_posix(),
        "annotations": xml_path.relative_to(ROOT).as_posix(),
        "events": events_path.relative_to(ROOT).as_posix(),
        "camera_id": 1,
        "fps": FPS,
        "persons": len(people),
        "duration_s": duration,
        "data_kind": "demo",
        "zones": [DEMO_ZONE],
    }


def write_cvat_xml(path: Path, people: list[Person], n_frames: int) -> None:
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<annotations>",
        "  <version>1.1</version>",
        f"  <meta><task><size>{n_frames}</size><original_size><width>{W}</width><height>{H}</height>"
        "</original_size></task></meta>",
    ]
    for p in people:
        frames = sorted(p.boxes)
        if not frames:
            continue
        lines.append(f'  <track id="{p.pid}" label="person" source="synthetic">')
        for f in frames:
            x1, y1, x2, y2 = p.boxes[f]
            lines.append(
                f'    <box frame="{f}" outside="0" occluded="0" keyframe="1" xtl="{x1:.1f}" ytl="{y1:.1f}" '
                f'xbr="{x2:.1f}" ybr="{y2:.1f}" z_order="0">'
            )
            if p.employee_id:
                lines.append(f'      <attribute name="employee_id">{p.employee_id}</attribute>')
            if p.expected_status:
                lines.append(
                    f'      <attribute name="expected_status">{quoteattr(p.expected_status)[1:-1]}'
                    "</attribute>"
                )
            lines.append("    </box>")
        last = frames[-1]
        if last + 1 < n_frames:
            x1, y1, x2, y2 = p.boxes[last]
            lines.append(
                f'    <box frame="{last + 1}" outside="1" occluded="0" keyframe="1" xtl="{x1:.1f}" '
                f'ytl="{y1:.1f}" xbr="{x2:.1f}" ybr="{y2:.1f}" z_order="0"></box>'
            )
        lines.append("  </track>")
    lines.append("</annotations>")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    setup_logging("INFO", "text")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="basic,crowd,robustness")
    args = ap.parse_args()
    out_dir = ROOT / "data" / "videos" / "demo"
    ann_dir = ROOT / "data" / "annotations" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    sprites = load_sprites()
    entries = []
    groups = set(args.only.split(","))
    if "basic" in groups:
        entries.append(
            {
                **render("demo_basic", *scenario_basic(), sprites, out_dir, ann_dir),
                "tags": ["enter_exit", "boundary_walk", "short_incursion", "occlusion"],
            }
        )
    if "crowd" in groups:
        for n in (1, 3, 5, 8):
            entries.append(
                {
                    **render(
                        f"demo_crowd_{n}",
                        *scenario_crowd(n, args.seed + n),
                        sprites,
                        out_dir,
                        ann_dir,
                    ),
                    "tags": ["scalability"],
                }
            )
    if "robustness" in groups:
        entries.append(
            {
                **render("demo_robustness", *scenario_robustness(), sprites, out_dir, ann_dir),
                "tags": ["robustness"],
            }
        )
    manifest_path = ROOT / "data" / "annotations" / "manifest.yaml"
    manifest = {
        "description": "DEMO: синтетический набор, только для проверки работоспособности пайплайна",
        "seed": args.seed,
        "videos": entries,
    }
    if manifest_path.exists():
        old = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        keep = [v for v in old.get("videos", []) if v.get("data_kind") != "demo"]
        manifest["videos"] = keep + entries
    manifest_path.write_text(
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    logger.info(
        "Демо-набор создан: %d видео, %.0f с", len(entries), sum(e["duration_s"] for e in entries)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
