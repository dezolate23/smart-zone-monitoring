"""Загрузка весов моделей в каталог models/.

Источники — официальные репозитории:
* RTMDet-tiny             — OpenMMLab mmdetection (Apache-2.0): детектор людей; скачиваются веса
  PyTorch, из них scripts/convert_rtmdet.py собирает models/rtmdet_tiny_coco.onnx;
* YOLO11n-pose            — Ultralytics (AGPL-3.0): поза для метода «щиколотки» (группа pose);
* YOLO11n                 — Ultralytics (AGPL-3.0): нужна только scripts/make_demo_data.py
  (группа yolo, по умолчанию не скачивается);
* YuNet, SFace            — OpenCV Zoo (Apache-2.0 / MIT);
* AuraFace v1             — fal.ai, Hugging Face fal/AuraFace-v1 (Apache-2.0): только glintr100.onnx,
  встроенный в репозиторий детектор SCRFD (некоммерческий) не скачивается (группа auraface);
* Intel face-reidentification-retail-0095 — Intel Open Model Zoo (Apache-2.0), формат OpenVINO
  (.xml + .bin), нужен пакет openvino: pip install -e .[intel] (группа intel);
* ArcFace R50, MobileFaceNet — InsightFace buffalo_l / buffalo_s (только некоммерческое исследовательское
  использование; для коммерческого применения нужна лицензия InsightFace).

Использование: python scripts/download_models.py [--only rtmdet,pose,faces,auraface,intel,insightface,yolo]
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.logging_setup import setup_logging  # noqa: E402

logger = logging.getLogger("download_models")
MODELS = ROOT / "models"

ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
RTMDET_ONNX = "rtmdet_tiny_coco.onnx"
DIRECT = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
INSIGHTFACE = {
    "w600k_r50.onnx": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "w600k_mbf.onnx": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
}
AURAFACE = {
    "auraface/glintr100.onnx": "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
    "auraface/LICENSE.md": "https://huggingface.co/fal/AuraFace-v1/resolve/main/LICENSE.md",
}
_OMZ = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/"
    "face-reidentification-retail-0095/FP32/"
)
INTEL = {
    "intel/face-reidentification-retail-0095.xml": _OMZ + "face-reidentification-retail-0095.xml",
    "intel/face-reidentification-retail-0095.bin": _OMZ + "face-reidentification-retail-0095.bin",
}
MIN_SIZE = 100_000  # защита от сохранения HTML-страницы ошибки вместо весов
SMALL_OK = {"auraface/LICENSE.md"}  # текстовые файлы меньше порога


def fetch(url: str, dest: Path, min_size: int = MIN_SIZE) -> None:
    logger.info("Загрузка", extra={"url": url, "dest": str(dest)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "smart-zone-monitoring/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    if tmp.stat().st_size < min_size:
        tmp.unlink()
        raise RuntimeError(f"Подозрительно маленький файл с {url}")
    tmp.replace(dest)


def fetch_from_zip(url: str, member_name: str, dest: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "pack.zip"
        fetch(url, archive)
        with zipfile.ZipFile(archive) as zf:
            member = next((m for m in zf.namelist() if m.endswith(member_name)), None)
            if member is None:
                raise RuntimeError(f"{member_name} не найден в архиве {url}")
            with zf.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)


def fetch_rtmdet(dest: Path) -> None:
    """Официальные веса RTMDet-tiny → проверка SHA-256 → ONNX (веса PyTorch затем удаляются)."""
    import hashlib

    from scripts.convert_rtmdet import CHECKPOINT_SHA256_PREFIX, CHECKPOINT_URL, export_onnx

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "rtmdet_tiny.pth"
        fetch(CHECKPOINT_URL, ckpt)
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if not digest.startswith(CHECKPOINT_SHA256_PREFIX):
            raise RuntimeError(f"Контрольная сумма весов RTMDet не совпала: {digest[:8]}")
        export_onnx(ckpt, dest)


def main() -> int:
    setup_logging("INFO", "text")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="rtmdet,pose,faces,auraface,intel,insightface")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    groups = set(args.only.split(","))
    MODELS.mkdir(exist_ok=True)
    jobs: list[tuple[str, callable]] = []
    if "rtmdet" in groups:
        jobs.append((RTMDET_ONNX, lambda: fetch_rtmdet(MODELS / RTMDET_ONNX)))
    if "pose" in groups:
        n = "yolo11n-pose.pt"
        jobs.append((n, lambda n=n: fetch(ULTRALYTICS_ASSETS + n, MODELS / n)))
    if "yolo" in groups:
        n = "yolo11n.pt"
        jobs.append((n, lambda n=n: fetch(ULTRALYTICS_ASSETS + n, MODELS / n)))
    if "faces" in groups:
        jobs += [(n, lambda n=n, u=u: fetch(u, MODELS / n)) for n, u in DIRECT.items()]
    for group, files in (("auraface", AURAFACE), ("intel", INTEL)):
        if group in groups:
            jobs += [
                (n, lambda n=n, u=u: fetch(u, MODELS / n, 0 if n in SMALL_OK else 10_000))
                for n, u in files.items()
            ]
    if "insightface" in groups:
        jobs += [
            (n, lambda n=n, u=u: fetch_from_zip(u, n, MODELS / n)) for n, u in INSIGHTFACE.items()
        ]
    failed = []
    for name, job in jobs:
        if (MODELS / name).exists() and not args.force:
            logger.info("Уже загружено", extra={"file": name})
            continue
        try:
            job()
        except Exception as exc:  # noqa: BLE001
            logger.error("Ошибка загрузки", extra={"file": name, "error": str(exc)})
            failed.append(name)
    if failed:
        logger.error("Не загружены: %s", ", ".join(failed))
        return 1
    logger.info("Все модели на месте", extra={"dir": str(MODELS)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
