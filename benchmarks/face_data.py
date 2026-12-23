"""Наборы лиц для эксперимента 3 (сравнение моделей распознавания).

Два источника:

* **фото** — каталог с подкаталогами-личностями (``data/faces_eval/<person>/*.jpg``, формат LFW):
  часть личностей случайно попадает в галерею («сотрудники»), остальные — «посторонние»;
* **видео** — список записей с камер, где известно, кто в кадре
  (``data/annotations/faces_videos.yaml``). Лица ищутся так же, как в работе системы: детектор
  людей → YuNet в верхней части рамки человека → оценка качества. Шаблоны («регистрация»)
  берутся из начала записи, пробы — из её конца, чтобы шаблон и проба не были соседними кадрами.

Фотографии на диск не сохраняются: в памяти держится только область вокруг лица.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.core.settings import Settings, resolve_path
from src.core.types import FaceDetection
from src.recognition.face_detector import HEAD_ROI_TARGET, FaceDetector, assess_quality

logger = logging.getLogger("benchmarks")

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
Sample = tuple[np.ndarray, FaceDetection | None]  # изображение (или область вокруг лица) и лицо


@dataclass
class FaceSet:
    """enroll: личность → ключи шаблонов; probes: (личность или None для постороннего, ключ)."""

    kind: str  # photos / video
    source: str
    samples: dict[str, Sample] = field(default_factory=dict)
    enroll: dict[str, list[str]] = field(default_factory=dict)
    probes: list[tuple[str | None, str]] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def largest_face(detector: FaceDetector, img: np.ndarray) -> FaceDetection | None:
    """Наибольшее лицо; небольшое изображение (область вокруг лица) увеличивается перед поиском."""
    h, w = img.shape[:2]
    faces = detector.detect(img, upscale_to=HEAD_ROI_TARGET if max(h, w) < HEAD_ROI_TARGET else 0)
    return (
        max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        if faces
        else None
    )


def crop_around(img: np.ndarray, face: FaceDetection, pad: float = 1.0) -> Sample:
    """Область вокруг лица (по ``pad`` ширины лица с каждой стороны) и лицо в её координатах."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face.bbox
    fw, fh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - pad * fw)), max(0, int(y1 - pad * fh))
    cx2, cy2 = min(w, int(x2 + pad * fw) + 1), min(h, int(y2 + pad * fh) + 1)
    crop = img[cy1:cy2, cx1:cx2].copy()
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
        landmarks=(face.landmarks - np.array([cx1, cy1], dtype=np.float32)).astype(np.float32),
        raw=raw,
    )
    return crop, shifted


def from_photos(
    dataset: Path,
    detector: FaceDetector,
    gallery_fraction: float,
    enroll_per_id: int,
    seed: int,
) -> FaceSet:
    fs = FaceSet("photos", str(dataset))
    ids: dict[str, list[Path]] = {}
    for d in sorted(p for p in dataset.iterdir() if p.is_dir()):
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        if imgs:
            ids[d.name] = imgs
    rng = random.Random(seed)
    eligible = [i for i, imgs in ids.items() if len(imgs) > enroll_per_id]
    rng.shuffle(eligible)
    gallery_ids = set(eligible[: int(len(eligible) * gallery_fraction)])
    for pid, imgs in ids.items():
        keys = []
        for p in imgs:
            img = cv2.imread(str(p))
            if img is not None:
                fs.samples[str(p)] = (img, largest_face(detector, img))
                keys.append(str(p))
        if pid in gallery_ids:
            fs.enroll[pid] = keys[:enroll_per_id]
            fs.probes += [(pid, k) for k in keys[enroll_per_id:]]
        else:
            fs.probes += [(None, k) for k in keys]
    fs.info = {"identities": len(ids), "gallery_identities": len(fs.enroll)}
    return fs


def from_videos(
    spec_path: Path,
    settings: Settings,
    detector: FaceDetector,
    sample_fps: float = 5.0,
    enroll_share: float = 0.4,
    enroll_per_id: int = 3,
    include_low_quality: bool = False,
) -> FaceSet:
    """Лица из видео со списком «кто в кадре». Формат файла:

    videos:
      - video: data/videos/demo/sample.mp4
        person: employee_1        # метка личности (одна на видео)
        in_gallery: true          # true — сотрудник (есть шаблоны), false — посторонний
    """
    from src.detection.person_detector import PersonDetector

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    rs = settings.recognition
    persons = PersonDetector(settings.detection)
    fs = FaceSet("video", str(spec_path))
    found: dict[str, list[tuple[float, str, float]]] = {}  # личность → (время, ключ, качество)
    gallery: dict[str, bool] = {}
    per_video = []
    offset = 0.0  # записи одной личности идут подряд на общей шкале времени
    for item in spec.get("videos", []):
        path = resolve_path(item["video"])
        label = str(item["person"])
        gallery[label] = bool(item.get("in_gallery", True)) and gallery.get(label, True)
        if path is None or not path.exists():
            logger.warning("Видео не найдено: %s", path)
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / sample_fps))
        idx, n_faces, n_frames = 0, 0, 0
        while cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                n_frames += 1
                best = None
                for det in persons.detect(frame):
                    face = detector.detect_in_person(frame, det.bbox)
                    if face is None:
                        continue
                    area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
                    if best is None or area > best[0]:
                        best = (area, face)
                if best is not None:
                    face = best[1]
                    q = assess_quality(frame, face, rs)
                    if q.acceptable or include_low_quality:
                        key = f"{item['video']}#{idx}"
                        fs.samples[key] = crop_around(frame, face)
                        found.setdefault(label, []).append((offset + idx / fps, key, q.score))
                        n_faces += 1
            idx += 1
        cap.release()
        offset += idx / fps + 1.0
        per_video.append(
            {"video": item["video"], "person": label, "frames": n_frames, "faces": n_faces}
        )
    for label, items in found.items():
        items.sort()
        if not gallery.get(label, True):
            fs.probes += [(None, k) for _, k, _ in items]
            continue
        t_end = items[-1][0]
        t_split = items[0][0] + enroll_share * (t_end - items[0][0])
        head = [it for it in items if it[0] <= t_split]
        tail = [it for it in items if it[0] > t_split]
        if not head or not tail:
            logger.warning("Мало лиц у %s для шаблонов и проб", label)
            continue
        best = sorted(head, key=lambda it: -it[2])[:enroll_per_id]
        fs.enroll[label] = [k for _, k, _ in best]
        fs.probes += [(label, k) for _, k, _ in tail]
    fs.info = {
        "identities": len(found),
        "gallery_identities": len(fs.enroll),
        "sample_fps": sample_fps,
        "enroll_share": enroll_share,
        "enroll_per_id": enroll_per_id,
        "include_low_quality": include_low_quality,
        "videos": per_video,
    }
    return fs
