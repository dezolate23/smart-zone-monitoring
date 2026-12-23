"""FastAPI: обработка видео, зоны, сотрудники, журнал событий.

Запуск: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.core.services import AppContext, get_context
from src.visualization.video_visualizer import video_mime
from src.zones.zone_manager import Zone, ZoneValidationError

app = FastAPI(
    title="Smart Zone Monitoring API",
    version="0.1.0",
    description="Контроль опасных зон: трекинг, распознавание лиц, проверка допуска (Кейс 3)",
)


def ctx_dep() -> AppContext:
    return get_context()


class EmployeeIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    position: str = ""
    consent_reference: str | None = Field(None, description="Номер/ссылка на письменное согласие")
    consent_date: str | None = None
    department_id: int | None = Field(None, description="Подразделение из справочника")


class ProcessParams(BaseModel):
    source: str | None = Field(
        None, description="Путь к файлу или RTSP URL (если не загружается файл)"
    )
    camera_id: int | None = None
    tracker: str | None = None
    zone_method: str | None = None
    recognition_model: str | None = None
    strategy: str | None = None
    recognition_enabled: bool | None = None
    process_fps: float | None = None
    max_seconds: float | None = None
    motion_compensation: Literal["auto", "on", "off"] | None = Field(
        None, description="Зоны следуют за движением камеры (auto — по справочнику камер)"
    )


@app.get("/health")
def health(ctx: AppContext = Depends(ctx_dep)) -> dict[str, Any]:
    return {
        "status": "ok",
        "zones": len(ctx.zones.list_zones()),
        "employees": len(ctx.employees.list()),
    }


# ---------------- зоны ----------------
@app.get("/zones")
def list_zones(camera_id: int | None = None, ctx: AppContext = Depends(ctx_dep)) -> list[dict]:
    ctx.zones.reload_if_changed()
    return [z.model_dump() for z in ctx.zones.list_zones(camera_id)]


@app.post("/zones", status_code=201)
def create_zone(zone: Zone, ctx: AppContext = Depends(ctx_dep)) -> dict:
    if ctx.zones.get(zone.zone_id):
        raise HTTPException(409, f"Зона {zone.zone_id} уже существует")
    try:
        return ctx.zones.upsert(zone).model_dump()
    except ZoneValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.put("/zones/{zone_id}")
def update_zone(zone_id: int, zone: Zone, ctx: AppContext = Depends(ctx_dep)) -> dict:
    if zone.zone_id != zone_id:
        raise HTTPException(400, "zone_id в пути и теле не совпадают")
    try:
        return ctx.zones.upsert(zone).model_dump()
    except ZoneValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/zones/{zone_id}", status_code=204)
def delete_zone(zone_id: int, ctx: AppContext = Depends(ctx_dep)) -> None:
    if not ctx.zones.delete(zone_id):
        raise HTTPException(404, "Зона не найдена")


# ---------------- справочники (только чтение) ----------------
@app.get("/cameras")
def list_cameras(ctx: AppContext = Depends(ctx_dep)) -> list[dict]:
    return [
        {"id": c.id, "name": c.name, "location": c.location, "active": bool(c.active)}
        for c in ctx.cameras.list()
    ]  # адрес потока не отдаётся: может содержать пароль камеры


@app.get("/permit-types")
def list_permit_types(ctx: AppContext = Depends(ctx_dep)) -> list[dict]:
    return [
        {"id": t.id, "name": t.name, "description": t.description} for t in ctx.permits.list_types()
    ]


@app.get("/permits")
def list_permits(employee_id: int | None = None, ctx: AppContext = Depends(ctx_dep)) -> list[dict]:
    return ctx.permits.list_permits(employee_id)


# ---------------- сотрудники ----------------
def _emp_dict(e, counts) -> dict:
    return {
        "id": e.id,
        "name": e.name,
        "position": e.position,
        "consent_reference": e.consent_reference,
        "consent_date": e.consent_date,
        "department_id": e.department_id,
        "templates": counts.get(e.id, {}),
    }


@app.get("/employees")
def list_employees(ctx: AppContext = Depends(ctx_dep)) -> list[dict]:
    counts = ctx.employees.template_counts()
    return [_emp_dict(e, counts) for e in ctx.employees.list()]


@app.post("/employees", status_code=201)
def create_employee(body: EmployeeIn, ctx: AppContext = Depends(ctx_dep)) -> dict:
    try:
        e = ctx.employees.create(
            body.name,
            body.position,
            body.consent_reference,
            body.consent_date,
            body.department_id,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _emp_dict(e, {})


@app.post("/employees/{employee_id}/faces")
async def upload_faces(
    employee_id: int,
    files: list[UploadFile] = File(...),
    models: str = Form(""),  # пусто — модель из настроек (recognition.model)
    consent_confirmed: bool = Form(False),
    ctx: AppContext = Depends(ctx_dep),
) -> dict:
    if not consent_confirmed:
        raise HTTPException(
            403, "Требуется подтверждение документированного согласия (consent_confirmed=true)"
        )
    data = [await f.read() for f in files]
    try:
        chosen = [m.strip() for m in models.split(",") if m.strip()]
        return ctx.enroll_photos(employee_id, data, chosen or [ctx.settings.recognition.model])
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc


@app.delete("/employees/{employee_id}", status_code=204)
def delete_employee(employee_id: int, ctx: AppContext = Depends(ctx_dep)) -> None:
    if not ctx.delete_employee(employee_id):
        raise HTTPException(404, "Сотрудник не найден")


# ---------------- обработка ----------------
@app.post("/process", status_code=202)
async def process(
    file: UploadFile | None = File(None),
    params: str = Form("{}"),
    ctx: AppContext = Depends(ctx_dep),
) -> dict:
    try:
        p = ProcessParams.model_validate(json.loads(params or "{}"))
    except ValueError as exc:
        raise HTTPException(422, f"Некорректные параметры: {exc}") from exc
    if file is not None:
        source = str(ctx.save_upload(file.filename or "upload.mp4", await file.read()))
    elif p.source:
        source = p.source
    else:
        raise HTTPException(400, "Нужно загрузить файл или указать source")
    job = ctx.submit_job(source, p.model_dump(exclude={"source"}, exclude_none=True))
    return {"job_id": job.job_id, "status": job.status}


@app.get("/jobs/{job_id}")
def job_status(
    job_id: str, include_events: bool = False, ctx: AppContext = Depends(ctx_dep)
) -> dict:
    job = ctx.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    data = job.public()
    if data.get("result") and not include_events:
        data["result"] = {k: v for k, v in data["result"].items() if k != "events"}
    return data


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, ctx: AppContext = Depends(ctx_dep)) -> dict:
    job = ctx.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Задача не найдена")
    job.cancel.set()
    return {"job_id": job_id, "status": "cancelling"}


@app.get("/jobs/{job_id}/video")
def job_video(job_id: str, ctx: AppContext = Depends(ctx_dep)):
    job = ctx.jobs.get(job_id)
    if job is None or not job.result or not job.result.get("output_video"):
        raise HTTPException(404, "Видео ещё не готово")
    video = Path(job.result["output_video"])
    return FileResponse(
        video, media_type=video_mime(video), filename=f"processed_{job_id[:8]}{video.suffix}"
    )


# ---------------- журнал ----------------
@app.get("/events")
def events(
    camera_id: int | None = None,
    zone_id: int | None = None,
    event_type: str | None = None,
    access_status: str | None = None,
    run_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 1000,
    format: str = "json",
    ctx: AppContext = Depends(ctx_dep),
):
    """date_from / date_to — местные сутки по часам сервера, включительно (ГГГГ-ММ-ДД)."""
    from src.storage.event_logger import period_bounds, query_events

    start = end = None
    if date_from or date_to:
        start, end = period_bounds(date_from or date_to, date_to or date_from)
        if not date_from:
            start = None
        if not date_to:
            end = None
    rows = query_events(
        ctx.db,
        camera_id=camera_id,
        zone_id=zone_id,
        event_type=event_type,
        access_status=access_status,
        run_id=run_id,
        start=start,
        end=end,
        limit=limit,
    )
    for r in rows:
        r["created_at"] = str(r["created_at"])
    if format == "csv":
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
                        for k, v in r.items()
                    }
                )
        return StreamingResponse(
            iter([buf.getvalue().encode("utf-8-sig")]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=events.csv"},
        )
    return rows
