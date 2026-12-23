"""Холст разметки зоны: точки контура можно перетаскивать мышью.

Свой компонент Streamlit (HTML + JS без сборки, папка ``frontend``). Кадр приходит картинкой,
контур рисуется поверх в SVG, поэтому перетаскивание идёт плавно, без перерисовки страницы;
в Python контур возвращается, когда кнопку мыши отпустили.

Мышь:
* навести на точку — курсор и стрелки в четыре стороны; зажать и тянуть — точка двигается;
* клик по пустому месту — новая точка в конец контура;
* клик по ребру (или потянуть за ребро) — новая точка на этом ребре;
* зажать внутри зоны и тянуть — сдвигается весь контур;
* правая кнопка по точке — удалить её.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit.components.v1 as components

_component = components.declare_component(
    "szm_zone_canvas", path=str(Path(__file__).parent / "frontend")
)


def image_data_url(rgb: np.ndarray, quality: int = 88) -> str:
    """RGB-кадр → data:URL JPEG для передачи в холст."""
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("Кадр не удалось закодировать")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def parse_value(value: Any) -> tuple[str, list[tuple[float, float]]] | None:
    """Значение холста → (id события, вершины). Испорченное значение — None."""
    if not isinstance(value, dict) or not value.get("event"):
        return None
    try:
        pts = [
            (round(min(1.0, max(0.0, float(x))), 4), round(min(1.0, max(0.0, float(y))), 4))
            for x, y in value.get("points") or []
        ]
    except (TypeError, ValueError):
        return None
    return str(value["event"]), pts


def zone_canvas(
    rgb: np.ndarray,
    points: list[tuple[float, float]],
    key: str,
    max_width: int | None = None,
) -> tuple[str, list[tuple[float, float]]] | None:
    """Показывает кадр с контуром; возвращает (id события, новые вершины) после действия мыши.

    Одно и то же событие возвращается и на следующих перерисовках — вызывающий код помнит
    последний обработанный id."""
    value = _component(
        image=image_data_url(rgb),
        points=[[float(x), float(y)] for x, y in points],
        max_width=max_width,
        key=key,
        default=None,
    )
    return parse_value(value)
