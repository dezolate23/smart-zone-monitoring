"""Журнал экспериментов (таблица ``experiment_metrics``): запись и чтение показателей методов.

Каждый запуск сравнения получает ``run_id``; для каждой модели (метода) пишется строка с её
показателями (``metrics``) и условиями запуска (``params``). Так результаты разных запусков не
затирают друг друга: в разделе «Эксперименты» видно, как менялись показатели от теста к тесту.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, select

from src.storage.database import Database
from src.storage.models import ExperimentMetric


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def record_metrics(
    db: Database,
    experiment: str,
    rows: list[dict[str, Any]],
    *,
    run_id: str | None = None,
    dataset: str = "",
    data_kind: str = "",
    params: dict[str, Any] | None = None,
) -> str:
    """Записывает показатели методов одного запуска. ``rows``: {"method", "status", **показатели}.
    Возвращает run_id запуска."""
    run_id = run_id or new_run_id()
    with db.session() as s:
        for row in rows:
            row = dict(row)
            method = str(row.pop("method"))
            status = str(row.pop("status", "ok"))[:200]
            s.add(
                ExperimentMetric(
                    run_id=run_id,
                    experiment=experiment,
                    method=method,
                    status=status,
                    dataset=dataset,
                    data_kind=data_kind,
                    metrics=_jsonable(row),
                    params=_jsonable(params or {}),
                )
            )
        s.commit()
    return run_id


def journal_rows(db: Database, experiment: str, limit: int = 2000) -> list[dict[str, Any]]:
    """Строки журнала, новые первыми: служебные поля + показатели в одном словаре."""
    with db.session() as s:
        recs = s.scalars(
            select(ExperimentMetric)
            .where(ExperimentMetric.experiment == experiment)
            .order_by(ExperimentMetric.created_at.desc(), ExperimentMetric.id)
            .limit(limit)
        ).all()
    return [
        {
            "id": r.id,
            "run_id": r.run_id,
            "created_at": r.created_at,
            "method": r.method,
            "status": r.status,
            "dataset": r.dataset,
            "data_kind": r.data_kind,
            "params": r.params or {},
            **(r.metrics or {}),
        }
        for r in recs
    ]


def delete_run(db: Database, run_id: str) -> int:
    """Удаляет строки одного запуска (например, пробного). Возвращает число удалённых строк."""
    with db.session() as s:
        n = s.execute(delete(ExperimentMetric).where(ExperimentMetric.run_id == run_id)).rowcount
        s.commit()
    return int(n or 0)


def _jsonable(value: Any) -> Any:
    """numpy-числа и прочее — в обычные типы JSON (NaN — в None)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
