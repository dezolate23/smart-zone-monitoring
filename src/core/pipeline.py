"""CV-пайплайн: видео → детекция → трекинг → зоны → FSM → распознавание → допуск → журнал/видео."""

from __future__ import annotations

import json
import logging
import math
import platform
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.access.access_control import AccessControlManager
from src.core.settings import Settings, resolve_path
from src.core.types import AccessStatus, EventType, FrameData, RecognitionStatus, Track, ZoneEvent
from src.core.video_processor import VideoProcessor, grab_preview_frame
from src.detection.person_detector import PersonDetector
from src.recognition.face_recognizer import FaceRecognizer, MatchDetails
from src.recognition.recognition_scheduler import RecognitionScheduler
from src.storage.database import Database, EmployeeRepository
from src.storage.directories import CameraRepository, PermitRepository
from src.storage.event_logger import (
    VIOLATION_STATUSES,
    EventLogger,
    RunContext,
    summarize_entries,
)
from src.storage.models import ProcessingRun
from src.tracking.botsort_tracker import create_tracker
from src.visualization.video_visualizer import TrackOverlay, VideoVisualizer, VideoWriter
from src.zones.event_detector import ZoneEventDetector, ZoneObservation, ZoneState
from src.zones.zone_checker import create_zone_checker, is_bottom_occluded
from src.zones.zone_manager import Zone, ZoneManager, to_pixel_polygon
from src.zones.zone_motion import ZonePositioner

logger = logging.getLogger(__name__)

_DETECTOR_CACHE: dict[tuple[str, bool, str], PersonDetector] = {}


def get_detector(settings: Settings, use_pose: bool) -> PersonDetector:
    key = (
        settings.detection.pose_model if use_pose else settings.detection.model,
        use_pose,
        settings.detection.device,
    )
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = PersonDetector(settings.detection, use_pose=use_pose)
    det = _DETECTOR_CACHE[key]
    det.settings = settings.detection
    return det


@dataclass
class PipelineOptions:
    tracker: str
    zone_method: str
    recognition_model: str
    strategy: str
    recognition_enabled: bool
    process_fps: float
    save_video: bool = True
    save_frames: bool = True
    save_tracks: bool = True
    max_seconds: float | None = None
    # компенсация движения камеры: auto — по признаку камеры в справочнике, on / off — явно
    motion_compensation: str = "auto"

    @classmethod
    def from_settings(cls, s: Settings, **overrides: Any) -> PipelineOptions:
        base = cls(
            tracker=s.tracking.algorithm,
            zone_method=s.zones.method,
            recognition_model=s.recognition.model,
            strategy=s.recognition.strategy,
            recognition_enabled=s.recognition.enabled,
            process_fps=s.video.process_fps,
            save_video=s.output.save_video,
            save_frames=s.output.save_frames,
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(base, k, v)
        return base


@dataclass
class StageTimer:
    totals: dict[str, float] = field(default_factory=dict)
    frames: int = 0

    def add(self, stage: str, ms: float) -> None:
        self.totals[stage] = self.totals.get(stage, 0.0) + ms

    def means(self) -> dict[str, float]:
        return {k: round(v / max(1, self.frames), 2) for k, v in self.totals.items()}


@dataclass
class RunResult:
    run_id: str
    source: str
    output_video: str | None
    events: list[dict[str, Any]]
    stats: dict[str, Any]
    tracks_path: str | None = None


def is_no_signal_frame(image: np.ndarray, max_std: float = 3.0) -> bool:
    """Однотонный кадр (заглушка «нет сигнала») — признак потери видеосигнала."""
    small = image[::16, ::16].reshape(-1, image.shape[2] if image.ndim == 3 else 1)
    return float(small.std(axis=0).max()) < max_std


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        info["cpu_count"] = psutil.cpu_count(logical=True)
    except ImportError:
        pass
    for mod in ("numpy", "cv2", "torch", "ultralytics", "onnxruntime", "shapely"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    return info


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        options: PipelineOptions | None = None,
        zone_manager: ZoneManager | None = None,
        db: Database | None = None,
        recognizer: FaceRecognizer | None = None,
        detector: PersonDetector | None = None,
        event_logger: EventLogger | None = None,
        output_dir: Path | None = None,
    ):
        self.settings = settings
        self.opt = options or PipelineOptions.from_settings(settings)
        self.zone_manager = zone_manager or ZoneManager(
            resolve_path(settings.zones.file), settings.zones.max_zones_per_camera
        )
        self.db = db
        self.output_dir = output_dir or resolve_path(settings.output.dir)
        assert self.output_dir is not None
        use_pose = self.opt.zone_method == "ankles"
        self.detector = detector or get_detector(settings, use_pose)
        self.checker = create_zone_checker(self.opt.zone_method, settings.zones)
        # снимок допусков на начало обработки; срок действия проверяется на текущую дату
        self.access = AccessControlManager(PermitRepository(db).index() if db is not None else None)
        self.visualizer = VideoVisualizer(settings.output.draw_history)
        self.recognizer = recognizer if self.opt.recognition_enabled else None
        if self.recognizer is None and self.opt.recognition_enabled:
            rec_settings = settings.recognition.model_copy(
                update={"model": self.opt.recognition_model}
            )
            self.recognizer = FaceRecognizer(rec_settings, self.opt.recognition_model)
        if self.recognizer is not None and db is not None and not self.recognizer.gallery:
            self.recognizer.set_gallery(
                EmployeeRepository(db, settings).load_gallery(self.recognizer.model_name)
            )
        self.event_logger = event_logger

    # ------------------------------------------------------------------
    def run(
        self,
        source: str | None = None,
        camera_id: int | None = None,
        progress: Callable[[float, dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        frame_transform: Callable[[FrameData], FrameData | None] | None = None,
        live: Callable[[dict[str, Any]], None] | None = None,
        live_frame_interval_s: float = 0.4,
    ) -> RunResult:
        """Обработка видео или потока.

        ``live`` — наблюдение во время обработки (страница «Анализ видео»): вызывается на каждом
        кадре со словарём ``t``, ``progress``, ``people``, ``events``, ``fps``, ``inside`` (кто
        сейчас в зоне: track_id, zone_id, zone, status, label), ``new_events`` (только что
        записанные события) и ``frame`` — кадр с разметкой не чаще раза в
        ``live_frame_interval_s`` секунд (иначе None)."""
        s = self.settings
        run_id = str(uuid.uuid4())
        video_settings = s.video.model_copy(update={"process_fps": self.opt.process_fps})
        vp = VideoProcessor(video_settings, source=source, camera_id=camera_id)
        cam = vp.camera_id
        run_dir = self.output_dir / "runs" / run_id[:8]
        run_dir.mkdir(parents=True, exist_ok=True)
        ev_logger = self.event_logger or EventLogger(
            self.db,
            resolve_path(s.storage.events_jsonl),
            resolve_path(s.storage.decisions_jsonl),
            (self.output_dir / "events") if self.opt.save_frames else None,
        )
        tracker = create_tracker(self.opt.tracker, s.tracking, self.opt.process_fps)
        fsm = ZoneEventDetector(s.zones)
        follow_motion = self.opt.motion_compensation == "on" or (
            self.opt.motion_compensation == "auto"
            and self.db is not None
            and CameraRepository(self.db).follows_motion(cam)
        )
        source_path = vp.source
        positioner = ZonePositioner(
            s.zones.motion,
            follow_motion,
            None if vp.is_stream else (lambda sec: grab_preview_frame(source_path, sec)),
            source=None if vp.is_stream else source_path,
            reference_root=resolve_path("data/videos"),  # эталонные видео разметки зон
        )
        last_wall: dict[str, Any] = {"t": None, "wall": None, "type": "video_position"}

        def to_wall(ts: float) -> datetime | None:
            if last_wall["wall"] is None:
                return None
            return last_wall["wall"] - timedelta(seconds=last_wall["t"] - ts)

        def on_decision(res, details: MatchDetails, quality) -> None:
            ev_logger.log_decision(
                {
                    "kind": "face_recognition",
                    "run_id": run_id,
                    "camera_id": cam,
                    "track_id": res.track_id,
                    "video_position_s": round(res.timestamp_s, 3),
                    "model": res.model,
                    "status": res.status.value,
                    "employee_id": res.employee_id,
                    "confidence": res.confidence,
                    "reason": res.reason,
                    "quality": None if quality is None else round(quality.score, 3),
                    "quality_reason": None if quality is None else quality.reason,
                    "candidates": [(eid, round(sc, 4)) for eid, sc in details.candidates],
                    "score_type": self.recognizer.threshold.score_type if self.recognizer else None,
                    "threshold": self.recognizer.threshold.value if self.recognizer else None,
                    "threshold_source": (
                        self.recognizer.threshold.source if self.recognizer else None
                    ),
                    "embed_ms": round(details.embed_ms, 2),
                }
            )

        scheduler = RecognitionScheduler(
            s.recognition, self.recognizer, self.opt.strategy, on_decision
        )
        ctx = RunContext(
            run_id,
            self.opt.zone_method,
            self.opt.tracker,
            scheduler.model_name,
            self.opt.strategy,
            to_wall=to_wall,
        )
        access_state: dict[tuple[int, int], AccessStatus] = {}
        writer: VideoWriter | None = None
        out_video = run_dir / "processed.mp4"
        tracks_fh = (
            (run_dir / "tracks.jsonl").open("w", encoding="utf-8") if self.opt.save_tracks else None
        )
        timer = StageTimer()
        events: list[dict[str, Any]] = []
        people: set[int] = set()
        fps_ema: float | None = None
        last_t: float | None = None
        no_signal_frames = 0
        wall_start = time.perf_counter()
        last_live_frame = -1e9
        total = vp.info.duration_s if not vp.is_stream else 0.0
        if self.opt.max_seconds:
            total = min(total, self.opt.max_seconds) if total else self.opt.max_seconds
        if self.db is not None:
            with self.db.session() as sess:
                sess.add(
                    ProcessingRun(
                        run_id=run_id, source=str(vp.source), camera_id=cam, params=asdict(self.opt)
                    )
                )
                sess.commit()
        logger.info(
            "Старт обработки", extra={"run_id": run_id, "source": vp.source, **asdict(self.opt)}
        )

        try:
            for frame in vp.frames(self.opt.max_seconds):
                if should_stop and should_stop():
                    logger.info("Обработка остановлена пользователем", extra={"run_id": run_id})
                    break
                if frame_transform is not None:
                    maybe = frame_transform(frame)
                    if maybe is None:  # имитация потери сигнала: кадр не поступил
                        continue
                    frame = maybe
                if is_no_signal_frame(
                    frame.image
                ):  # «чёрный/синий экран» регистратора — разрыв, а не пустая сцена
                    no_signal_frames += 1
                    continue
                f0 = time.perf_counter()
                t = frame.timestamp_s
                if last_t is not None and t - last_t > s.video.gap_threshold_seconds:
                    frame.gap_before_s = max(frame.gap_before_s, t - last_t)
                last_t = t
                last_wall.update(t=t, wall=frame.wall_time, type=frame.time_type)
                ctx.time_type = frame.time_type
                if frame.gap_before_s > 0:
                    fsm.notify_gap(cam, frame.gap_before_s)
                    ev_logger.log_decision(
                        {
                            "kind": "signal_gap",
                            "run_id": run_id,
                            "camera_id": cam,
                            "video_position_s": round(t, 3),
                            "gap_s": round(frame.gap_before_s, 2),
                        }
                    )
                self.zone_manager.reload_if_changed()
                zones = self.zone_manager.list_zones(camera_id=cam, active_only=True)
                zone_by_id = {z.zone_id: z for z in zones}

                a = time.perf_counter()
                detections = self.detector.detect(frame.image)
                b = time.perf_counter()
                tracks = tracker.update(detections, frame.image, t)
                c = time.perf_counter()
                timer.add("detection_ms", (b - a) * 1000)
                timer.add("tracking_ms", (c - b) * 1000)
                people.update(tr.track_id for tr in tracks)
                # контуры зон на этом кадре: ручные поправки и/или движение камеры
                polygons = positioner.update(
                    frame.image, t, zones, [det.bbox for det in detections]
                )
                c_motion = time.perf_counter()
                timer.add("zone_motion_ms", (c_motion - c) * 1000)
                c = c_motion

                prev = {
                    (tr.track_id, z.zone_id): fsm.state(cam, tr.track_id, z.zone_id)
                    for tr in tracks
                    for z in zones
                }
                observations = []
                all_boxes = [tr.bbox for tr in tracks]
                for tr in tracks:
                    occluded = s.zones.occlusion_handling and is_bottom_occluded(
                        tr.bbox, all_boxes, frame.height, s.zones.occlusion_tolerance_ratio
                    )
                    for z in zones:
                        res = self.checker.check(
                            tr.bbox,
                            to_pixel_polygon(polygons[z.zone_id], frame.width, frame.height),
                            tr.keypoints,
                        )
                        point = res.points[0] if res.points else tr.bottom_center
                        dwell = (
                            z.dwell_threshold_seconds
                            if z.dwell_threshold_seconds is not None
                            else s.zones.dwell_threshold_seconds
                        )
                        observations.append(
                            ZoneObservation(
                                tr.track_id,
                                z.zone_id,
                                None if occluded else res.inside,
                                point,
                                dwell,
                                z.name,
                                tr.bbox,
                            )
                        )
                diag = math.hypot(frame.width, frame.height)
                upd = fsm.update(cam, t, observations, diag)
                d = time.perf_counter()
                timer.add("zones_ms", (d - c) * 1000)

                for ra in upd.reassociations:
                    scheduler.inherit(ra.old_track_id, ra.new_track_id)
                    if (ra.old_track_id, ra.zone_id) in access_state:
                        access_state[(ra.new_track_id, ra.zone_id)] = access_state.pop(
                            (ra.old_track_id, ra.zone_id)
                        )
                    ev_logger.log_decision(
                        {"kind": "track_reassociation", "run_id": run_id, **asdict(ra)}
                    )

                entering, needs_verdict = set(), set()
                for tr in tracks:
                    for z in zones:
                        st = fsm.state(cam, tr.track_id, z.zone_id)
                        if st != ZoneState.OUTSIDE:
                            needs_verdict.add(tr.track_id)
                            if prev.get((tr.track_id, z.zone_id)) == ZoneState.OUTSIDE:
                                entering.add(tr.track_id)
                scheduler.process(frame, tracks, entering, needs_verdict)
                e = time.perf_counter()
                timer.add("recognition_ms", (e - d) * 1000)

                new_events = self._enrich_events(
                    upd.events, zone_by_id, scheduler, access_state, t, run_id, ev_logger
                )
                new_events += self._status_changes(
                    cam, t, zone_by_id, fsm, scheduler, access_state, run_id, ev_logger
                )

                overlays = self._overlays(cam, t, tracks, zones, fsm, scheduler, access_state)
                proc_fps = 1.0 / max(1e-6, time.perf_counter() - f0)
                fps_ema = proc_fps if fps_ema is None else 0.9 * fps_ema + 0.1 * proc_fps
                annotated = None
                if self.opt.save_video or (new_events and self.opt.save_frames):
                    annotated = self.visualizer.draw(
                        frame.image,
                        zones,
                        overlays,
                        fps_ema,
                        f"Камера {cam}  t={t:6.1f} с",
                        polygons=polygons,
                    )
                if self.opt.save_video and annotated is not None:
                    if writer is None:
                        writer = VideoWriter(
                            out_video,
                            self.opt.process_fps,
                            (frame.width, frame.height),
                            s.output.effective_codec,
                        )
                    writer.write(annotated)
                n_before = len(events)
                for ev in new_events:
                    rec = ev_logger.log_event(ev, ctx, annotated if self.opt.save_frames else None)
                    if rec:
                        events.append(rec)
                if live is not None:
                    live_image = None
                    if time.perf_counter() - last_live_frame >= live_frame_interval_s:
                        last_live_frame = time.perf_counter()
                        live_image = annotated
                        if live_image is None:
                            live_image = self.visualizer.draw(
                                frame.image,
                                zones,
                                overlays,
                                fps_ema,
                                f"Камера {cam}  t={t:6.1f} с",
                                polygons=polygons,
                            )
                    try:
                        live(
                            {
                                "t": t,
                                "progress": min(1.0, t / total) if total else 0.0,
                                "people": len(people),
                                "events": len(events),
                                "fps": fps_ema,
                                "inside": self._inside(overlays, zone_by_id),
                                "new_events": events[n_before:],
                                "frame": live_image,
                            }
                        )
                    except Exception as exc:  # noqa: BLE001 — наблюдение не должно ломать обработку
                        logger.warning("Ошибка показа обработки", extra={"error": str(exc)})
                f1 = time.perf_counter()
                timer.add("visualization_logging_ms", (f1 - e) * 1000)
                timer.add("total_ms", (f1 - f0) * 1000)
                timer.frames += 1

                if tracks_fh is not None:
                    row = self._track_row(frame, tracks)
                    if positioner.is_dynamic(zones):  # контуры меняются — пишем их для анализа
                        row["zones"] = {
                            str(zid): [[round(x, 4), round(y, 4)] for x, y in pts]
                            for zid, pts in polygons.items()
                        }
                    tracks_fh.write(json.dumps(row) + "\n")
                stale = tracker.registry.prune(t)
                if stale:
                    self._save_best_frames(scheduler, stale, run_dir)
                    scheduler.forget(stale)
                if progress and timer.frames % 5 == 0:
                    progress(
                        min(1.0, t / total) if total else 0.0,
                        {"t": t, "fps": fps_ema, "events": len(events), "people": len(people)},
                    )
        finally:
            vp.release()
            if tracks_fh is not None:
                tracks_fh.close()
            output_video = str(writer.close()) if writer is not None else None

        self._save_best_frames(scheduler, set(tracker.registry.tracks), run_dir)
        elapsed = time.perf_counter() - wall_start
        stats = {
            "run_id": run_id,
            "frames_processed": timer.frames,
            "no_signal_frames": no_signal_frames,
            "unique_tracks": len(people),
            "events": len(events),
            "zone_intrusion_events": sum(
                1 for ev in events if ev["event_type"] == EventType.ZONE_INTRUSION.value
            ),
            "zone_enter_events": sum(
                1 for ev in events if ev["event_type"] == EventType.ZONE_ENTER.value
            ),
            # нарушение — вход без подтверждённого допуска (засчитывается сразу при входе)
            "violations": summarize_entries(events)["violations"],
            # прежний показатель: подтверждённые (≥ порога зоны) входы без допуска
            "violations_confirmed": sum(
                1
                for ev in events
                if ev["event_type"] == EventType.ZONE_DWELL_CONFIRMED.value
                and ev["access_status"] in VIOLATION_STATUSES
            ),
            "mean_fps": round(timer.frames / elapsed, 2) if elapsed > 0 else 0.0,
            "stage_ms": timer.means(),
            "recognition": scheduler.stats.as_dict(),
            "threshold": None if self.recognizer is None else asdict(self.recognizer.threshold),
            "video": {
                "fps": vp.info.fps,
                "width": vp.info.width,
                "height": vp.info.height,
                "duration_s": round(vp.info.duration_s, 2),
            },
            "zone_motion": {"follow_motion": follow_motion, **positioner.stats.as_dict()},
            "options": asdict(self.opt),
            "environment": environment_info(),
            "models": {"detector": self.detector.model_name, "device": self.detector.device},
        }
        (run_dir / "summary.json").write_text(
            json.dumps({**stats, "events_list": events}, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        if self.db is not None:
            with self.db.session() as sess:
                run = sess.get(ProcessingRun, run_id)
                if run is not None:
                    run.finished_at = datetime.now(timezone.utc)
                    run.stats = json.loads(json.dumps(stats, default=str))
                    run.output_video = output_video
                    sess.commit()
        logger.info(
            "Обработка завершена",
            extra={
                "run_id": run_id,
                "frames": timer.frames,
                "events": len(events),
                "mean_fps": stats["mean_fps"],
            },
        )
        return RunResult(
            run_id,
            str(vp.source),
            output_video,
            events,
            stats,
            str(run_dir / "tracks.jsonl") if self.opt.save_tracks else None,
        )

    # ------------------------------------------------------------------
    def _enrich_events(
        self,
        raw: list[ZoneEvent],
        zones: dict[int, Zone],
        scheduler: RecognitionScheduler,
        access_state: dict[tuple[int, int], AccessStatus],
        t: float,
        run_id: str,
        ev_logger: EventLogger,
    ) -> list[ZoneEvent]:
        out: list[ZoneEvent] = []
        for ev in raw:
            zone = zones.get(ev.zone_id) or self.zone_manager.get(ev.zone_id)
            ident = scheduler.identity(ev.track_id)
            ev.recognition = ident
            key = (ev.track_id, ev.zone_id)
            if (
                ev.event_type in (EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED)
                and zone is not None
            ):
                decision = self.access.evaluate(ident, zone)
                ev.access_status = decision.status
                ev.extra["access_reason"] = decision.reason
                ev.extra["access_detail"] = decision.detail
                access_state[key] = decision.status
                out.append(ev)
                if ev.event_type == EventType.ZONE_DWELL_CONFIRMED:
                    ev_logger.log_decision(
                        {
                            "kind": "access_decision",
                            "run_id": run_id,
                            "track_id": ev.track_id,
                            "zone_id": ev.zone_id,
                            "video_position_s": round(t, 3),
                            "status": decision.status.value,
                            "reason": decision.reason,
                            "employee_id": ident.employee_id,
                        }
                    )
                    if decision.needs_review:
                        out.append(
                            self._derived(ev, EventType.ACCESS_REVIEW_REQUIRED, t, decision.status)
                        )
            elif ev.event_type == EventType.ZONE_INTRUSION and zone is not None:
                # предварительный статус: лицо/номер к этому кадру могли ещё не распознать
                decision = self.access.evaluate(ident, zone)
                ev.access_status = decision.status
                ev.extra["access_reason"] = decision.reason
                ev.extra["access_detail"] = decision.detail
                ev.extra["preliminary"] = True
                out.append(ev)
            elif ev.event_type == EventType.ZONE_EXIT:
                ev.access_status = access_state.pop(key, None)
                out.append(ev)
            else:
                out.append(ev)
        return out

    def _status_changes(
        self,
        cam: int,
        t: float,
        zones: dict[int, Zone],
        fsm: ZoneEventDetector,
        scheduler: RecognitionScheduler,
        access_state: dict[tuple[int, int], AccessStatus],
        run_id: str,
        ev_logger: EventLogger,
    ) -> list[ZoneEvent]:
        """Если личность уточнилась уже после подтверждения входа — отдельное событие."""
        out = []
        for (tid, zid), old in list(access_state.items()):
            zone = zones.get(zid)
            if zone is None or fsm.state(cam, tid, zid) not in (
                ZoneState.INSIDE,
                ZoneState.EXITING,
            ):
                continue
            ident = scheduler.identity(tid)
            decision = self.access.evaluate(ident, zone)
            if decision.status == old:
                continue
            access_state[(tid, zid)] = decision.status
            ev = ZoneEvent(
                EventType.ACCESS_STATUS_CHANGED,
                cam,
                zid,
                tid,
                t,
                t,
                zone.name,
                fsm.dwell_seconds(cam, tid, zid, t),
                access_status=decision.status,
                recognition=ident,
                extra={
                    "previous_status": old.value,
                    "access_reason": decision.reason,
                    "access_detail": decision.detail,
                },
            )
            out.append(ev)
            ev_logger.log_decision(
                {
                    "kind": "access_decision",
                    "run_id": run_id,
                    "track_id": tid,
                    "zone_id": zid,
                    "video_position_s": round(t, 3),
                    "status": decision.status.value,
                    "previous_status": old.value,
                    "reason": decision.reason,
                }
            )
            if decision.needs_review:
                out.append(self._derived(ev, EventType.ACCESS_REVIEW_REQUIRED, t, decision.status))
        return out

    @staticmethod
    def _derived(ev: ZoneEvent, kind: EventType, t: float, status: AccessStatus) -> ZoneEvent:
        return ZoneEvent(
            kind,
            ev.camera_id,
            ev.zone_id,
            ev.track_id,
            t,
            t,
            ev.zone_name,
            ev.dwell_seconds,
            reason="operator_review",
            access_status=status,
            recognition=ev.recognition,
            extra=dict(ev.extra),
        )

    def _overlays(
        self,
        cam: int,
        t: float,
        tracks: list[Track],
        zones: list[Zone],
        fsm: ZoneEventDetector,
        scheduler: RecognitionScheduler,
        access_state: dict[tuple[int, int], AccessStatus],
    ) -> list[TrackOverlay]:
        severity = {
            AccessStatus.DENIED: 4,
            AccessStatus.UNKNOWN: 3,
            AccessStatus.UNCERTAIN: 2,
            AccessStatus.ALLOWED: 1,
        }
        overlays = []
        for tr in tracks:
            ident = scheduler.identity(tr.track_id)
            tr.recognition = ident
            statuses, dwell = [], 0.0
            for z in zones:
                st = fsm.state(cam, tr.track_id, z.zone_id)
                tr.zone_states[z.zone_id] = st.value
                if st == ZoneState.OUTSIDE:
                    continue
                dwell = max(dwell, fsm.dwell_seconds(cam, tr.track_id, z.zone_id, t))
                if (tr.track_id, z.zone_id) in access_state:
                    statuses.append(access_state[(tr.track_id, z.zone_id)])
                else:  # до подтверждения — предварительный статус
                    statuses.append(self.access.evaluate(ident, z).status)
            tr.zones_inside = {
                z.zone_id for z in zones if tr.zone_states.get(z.zone_id) in ("INSIDE", "EXITING")
            }
            status = max(statuses, key=lambda x: severity[x]) if statuses else None
            who = ident.employee_name if ident.status == RecognitionStatus.RECOGNIZED else None
            label = f"ID {tr.track_id}"
            if who:
                label += (
                    f" | {who} {ident.confidence:.2f}"
                    if ident.confidence is not None
                    else f" | {who}"
                )
            if status is not None:
                label += f" | {status.label_ru}"
            overlays.append(TrackOverlay(tr, status, label, dwell))
        return overlays

    @staticmethod
    def _inside(overlays: list[TrackOverlay], zone_by_id: dict[int, Zone]) -> list[dict[str, Any]]:
        """Кто сейчас в опасной зоне — сразу с момента входа (ENTERING), не дожидаясь порога.

        ``confirmed`` — вход уже засчитан (INSIDE/EXITING)."""
        out = []
        for ov in overlays:
            states = getattr(ov.track, "zone_states", None) or {}
            for zid in sorted(states):
                if states[zid] not in ("ENTERING", "INSIDE", "EXITING"):
                    continue
                z = zone_by_id.get(zid)
                out.append(
                    {
                        "track_id": ov.track.track_id,
                        "zone_id": zid,
                        "zone": z.name if z else str(zid),
                        "status": ov.status.value if ov.status else None,
                        "label": ov.label,
                        "confirmed": states[zid] != "ENTERING",
                        "dwell": round(ov.dwell_s, 1),
                    }
                )
        return out

    @staticmethod
    def _track_row(frame: FrameData, tracks: list[Track]) -> dict[str, Any]:
        rows = []
        for tr in tracks:
            item: dict[str, Any] = {
                "id": tr.track_id,
                "bbox": [round(v, 1) for v in tr.bbox],
                "conf": round(tr.confidence, 3),
            }
            if tr.recognition is not None:
                item["rs"] = tr.recognition.status.value
                item["emp"] = tr.recognition.employee_id
            if tr.keypoints is not None:
                kp = np.asarray(tr.keypoints)
                item["ankles"] = [[round(float(v), 2) for v in kp[i][:3]] for i in (15, 16)]
            rows.append(item)
        return {
            "frame": frame.frame_index,
            "t": round(frame.timestamp_s, 3),
            "w": frame.width,
            "h": frame.height,
            "gap": round(frame.gap_before_s, 3),
            "tracks": rows,
        }

    def _save_best_frames(
        self, scheduler: RecognitionScheduler, track_ids: set[int], run_dir: Path
    ) -> None:
        if not self.opt.save_frames or scheduler.recognizer is None:
            return
        import cv2

        best_dir = run_dir / "best_faces"
        for tid in track_ids:
            bf = scheduler.best_frame(tid)
            if bf is None:
                continue
            best_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(best_dir / f"track_{tid}_q{bf.quality.score:.2f}.jpg"), bf.crop)
