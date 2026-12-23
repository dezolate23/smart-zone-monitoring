"""«Эксперименты» → вход в опасную зону: как система определяет вход, характеристики метода,
результаты проверки на размеченных записях и настройка параметров."""

from __future__ import annotations

import importlib.util
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.core.services import AppContext
from src.core.settings import ZoneSettings, reset_user_section, resolve_path, save_user_settings
from src.ui.views.common import METHODS_RU, info_table, page_link
from src.ui.views.exp_faces import RU_NUMBERS

TEXT = "#000000"

STEPS = [
    (
        "Поиск людей",
        "детектор RTMDet-tiny находит людей на каждом анализируемом кадре (по умолчанию 5 кадров "
        "в секунду) и даёт рамку каждого человека.",
    ),
    (
        "Сопровождение",
        "трекер ByteTrack или BoT-SORT связывает рамки между кадрами: у каждого человека свой "
        "номер трека, поэтому время в зоне считается для конкретного человека.",
    ),
    (
        "Опорная точка",
        "по выбранному методу берётся точка или область, которая означает «где стоит человек»: "
        "нижняя середина рамки, центр рамки, щиколотки или площадь рамки.",
    ),
    (
        "Точка в многоугольнике",
        "проверяется, лежит ли опорная точка внутри многоугольника зоны (библиотека Shapely). "
        "Точка на границе или ближе допуска к ней считается внутри.",
    ),
    (
        "Конечный автомат",
        "для каждой пары «человек — зона» хранится состояние: снаружи → входит → внутри → выходит. "
        "Время считается по меткам видео, а не по числу кадров.",
    ),
    (
        "События",
        "«Человек вошёл в зону» — сразу при входе; «Вход подтверждён» — когда человек пробыл в зоне "
        "дольше порога; «Выход из зоны» — когда он вне зоны дольше периода ожидания. Нарушение — "
        "вход человека без допуска (статус от распознавания лица).",
    ),
]

METHOD_ROWS = [
    [
        METHODS_RU["bottom_center"],
        "середина нижней стороны рамки ≈ точка, где ноги касаются пола",
        "зона нанесена на пол; камера сверху или под углом — основной метод",
        "ноги закрыты другим человеком или предметом — точка уходит вверх",
        "нет",
    ],
    [
        METHODS_RU["center"],
        "центр рамки (середина туловища)",
        "зона — объём (проём, площадка на уровне пояса)",
        "человек у края зоны на полу считается вне её; запаздывает на входе",
        "нет",
    ],
    [
        METHODS_RU["area_overlap"],
        "доля площади рамки внутри зоны не меньше порога",
        "большая зона, люди крупные; когда важна «доля тела в зоне»",
        "у высокой рамки ноги могут быть в зоне, а доля — меньше порога",
        "нет",
    ],
    [
        METHODS_RU["ankles"],
        "щиколотки (точки 15 и 16 модели позы); нет щиколоток — нижняя середина",
        "точная граница зоны на полу, люди видны целиком",
        "медленнее: нужна модель позы YOLO11n-pose (пакет ultralytics, AGPL-3.0)",
        "да",
    ],
]

# параметр → (название, единица, пояснение)
PARAMS: dict[str, tuple[str, str, str]] = {
    "method": ("Метод по умолчанию", "", "какая опорная точка используется при обработке видео"),
    "dwell_threshold_seconds": (
        "Порог времени в зоне",
        "с",
        "сколько человек должен пробыть в зоне, чтобы вход подтвердился; у зоны может быть "
        "свой порог (редактор зон), этот действует для зон без своего",
    ),
    "immediate_entry_event": (
        "Сигнал сразу при входе",
        "",
        "событие «Человек вошёл в зону» в первый же кадр, не дожидаясь порога",
    ),
    "exit_grace_period_seconds": (
        "Период ожидания выхода",
        "с",
        "сколько человек должен быть вне зоны, чтобы засчитался выход; гасит кратковременные "
        "«выпадения» из-за ошибок детекции",
    ),
    "boundary_tolerance_px": (
        "Допуск у границы",
        "px",
        "точка ближе этого расстояния к границе считается внутри зоны",
    ),
    "area_overlap_threshold": (
        "Порог доли площади",
        "доля",
        "для метода «Площадь пересечения»: какая доля рамки должна быть в зоне",
    ),
    "ankle_keypoint_confidence": (
        "Уверенность щиколоток",
        "доля",
        "для метода «Щиколотки»: менее уверенные точки не учитываются",
    ),
    "ankle_mode": (
        "Сколько щиколоток в зоне",
        "",
        "для метода «Щиколотки»: любая (any) или обе (all)",
    ),
    "lost_track_timeout_seconds": (
        "Ожидание потерянного трека",
        "с",
        "через сколько секунд невидимый человек считается потерянным",
    ),
    "reassociation_window_seconds": (
        "Окно переассоциации",
        "с",
        "в течение этого времени новый трек рядом с потерянным наследует его вход (без "
        "повторного события)",
    ),
    "reassociation_distance_ratio": (
        "Расстояние переассоциации",
        "доля диагонали",
        "как близко к последнему месту потерянного трека должен появиться новый",
    ),
    "occlusion_handling": (
        "Учитывать перекрытие",
        "",
        "если ноги закрыты человеком ближе к камере, состояние удерживается, а не сбрасывается",
    ),
    "occlusion_tolerance_ratio": (
        "Допуск перекрытия",
        "доля высоты кадра",
        "запас при проверке, закрыта ли нижняя кромка рамки",
    ),
    "occlusion_max_hold_seconds": (
        "Наибольшее удержание при перекрытии",
        "с",
        "сколько ждать человека, скрытого за другим, прежде чем засчитать выход",
    ),
    "max_zones_per_camera": ("Зон на камеру, не больше", "шт.", "ограничение редактора зон"),
}
MOTION_PARAMS: dict[str, tuple[str, str, str]] = {
    "model": ("Модель движения", "", "affine — сдвиг, поворот, масштаб; homography — перспектива"),
    "work_width": ("Ширина кадра для поиска точек", "px", "меньше — быстрее, но грубее"),
    "max_features": ("Особых точек на кадр", "шт.", "больше — надёжнее, но медленнее"),
    "matcher": ("Сопоставление точек", "", "flann — быстро; bf — полный перебор, точнее"),
    "ratio_test": ("Тест Лоу", "доля", "строгость отбора пар точек (меньше — строже)"),
    "ransac_threshold_px": ("Порог RANSAC", "px", "допустимая ошибка точки при оценке движения"),
    "min_inliers": (
        "Минимум совпавших точек",
        "шт.",
        "меньше — оценка ненадёжна, зона не двигается",
    ),
    "max_scale_change": ("Изменение масштаба, не больше", "доля", "защита от ложных скачков"),
}


def _value(v) -> str:
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, float):
        return f"{v:g}".replace(".", ",")
    return METHODS_RU.get(str(v), str(v))


def render(ctx: AppContext) -> None:
    st.subheader("Как система определяет вход в опасную зону")
    info_table(["Шаг", "Что происходит"], [[f"{i}. {t}", d] for i, (t, d) in enumerate(STEPS, 1)])
    st.markdown(
        "**Особые случаи.** Перекрытие: если ноги человека закрыты другим человеком ближе к "
        "камере, положение считается неизвестным, и состояние не сбрасывается. Потеря трека: если "
        "трекер присвоил человеку новый номер, новый трек рядом с местом потери наследует вход — "
        "повторного события нет. Разрыв видеосигнала: часы автомата «ставятся на паузу». Камера "
        "движется: зоны переносятся вслед за изображением по особым точкам кадра."
    )
    st.subheader("Методы определения положения человека")
    info_table(
        ["Метод", "Опорная точка", "Когда подходит", "Ограничения", "Модель позы"], METHOD_ROWS
    )
    if importlib.util.find_spec("ultralytics") is None:
        st.markdown(
            "Метод «Щиколотки» на этом компьютере недоступен: не установлен пакет ultralytics "
            "(модель позы)."
        )
    _render_quality(ctx)
    _render_settings(ctx)


def _render_quality(ctx: AppContext) -> None:
    st.subheader("Характеристики качества метода")
    info_table(
        ["Показатель", "Что показывает", "Лучше"],
        [
            [
                "Precision (точность)",
                "доля событий входа системы, которые были на самом деле",
                "больше",
            ],
            ["Recall (полнота)", "доля настоящих входов, которые система заметила", "больше"],
            ["F1", "среднее гармоническое точности и полноты — одно число для сравнения", "больше"],
            [
                "Ложные события",
                "события без настоящего входа: у границы, кратковременные, повторные",
                "меньше",
            ],
            ["Задержка, с", "сколько секунд от настоящего входа до события системы", "меньше"],
        ],
    )
    path = resolve_path(ctx.settings.benchmark.output_dir) / "compare_zones.json"
    if not path.exists():
        st.markdown(
            "Проверки методов на размеченных записях ещё не было: эксперимент 1 на вкладке "
            "«Все эксперименты»."
        )
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return
    rows = [r for r in data.get("summary", []) if isinstance(r, dict)]
    main_thr = data.get("main_threshold_s")
    rows_main = [r for r in rows if main_thr is None or r.get("threshold_s") == main_thr]
    st.markdown(
        f"**Последняя проверка методов** ({str(data.get('created_at', ''))[:10]}, порог "
        f"{_value(main_thr)} с):"
    )
    if data.get("data_kind") == "demo":
        st.warning(
            "Проверка выполнена на синтетических демо-записях: цифры подтверждают только работу "
            "механизма оценки, а не качество методов на ваших камерах."
        )
    info_table(
        ["Метод", "Precision", "Recall", "F1", "Ложные события", "из них у границы", "Задержка, с"],
        [
            [
                r.get("method_ru", r.get("method")),
                _value(r.get("precision")),
                _value(r.get("recall")),
                _value(r.get("f1")),
                r.get("false_events"),
                r.get("fp_boundary"),
                _value(r.get("latency_s")),
            ]
            for r in rows_main
        ],
        numeric={1, 2, 3, 4, 5, 6},
    )
    if rows:
        d = pd.DataFrame(rows)
        chart = (
            alt.Chart(d, title="F1 методов при разных порогах времени в зоне")
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold_s:Q", title="порог времени в зоне, с"),
                y=alt.Y("f1:Q", title="F1", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("method_ru:N", legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["method_ru", "threshold_s", "precision", "recall", "f1", "latency_s"],
            )
            .properties(height=300)
            .configure(locale={"number": RU_NUMBERS})
            .configure_axis(labelColor=TEXT, titleColor=TEXT, labelFontSize=13, titleFontSize=13)
            .configure_legend(labelColor=TEXT, labelFontSize=13, labelLimit=400)
            .configure_title(color=TEXT, fontSize=15, anchor="start")
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, width="stretch", theme=None)


def _render_settings(ctx: AppContext) -> None:
    z = ctx.settings.zones
    st.subheader("Параметры метода")
    info_table(
        ["Параметр", "Значение", "Что делает"],
        [[f"{t}, {u}" if u else t, _value(getattr(z, k)), d] for k, (t, u, d) in PARAMS.items()],
        numeric={1},
    )
    with st.expander("Компенсация движения камеры — параметры"):
        info_table(
            ["Параметр", "Значение", "Что делает"],
            [
                [f"{t}, {u}" if u else t, _value(getattr(z.motion, k)), d]
                for k, (t, u, d) in MOTION_PARAMS.items()
            ],
            numeric={1},
        )

    st.markdown("#### Изменить параметры")
    st.markdown(
        "Новые значения действуют со следующей обработки видео, перезапуск не нужен. Свой порог "
        "времени у конкретной зоны задаётся в редакторе зон."
    )
    page_link("zones", "Открыть «Редактор опасных зон»", ":material/pentagon:")
    methods = list(METHODS_RU)
    # номер формы меняется после сброса: иначе поля показали бы прежние введённые значения
    form_ver = st.session_state.get("zone_params_form_ver", 0)
    with st.form(f"zone_params_form_{form_ver}"):
        st.markdown("**Метод и время**")
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox(
            PARAMS["method"][0],
            methods,
            index=methods.index(z.method),
            format_func=METHODS_RU.get,
            help=PARAMS["method"][2],
        )
        dwell = c2.number_input(
            "Порог времени в зоне, с",
            0.0,
            60.0,
            float(z.dwell_threshold_seconds),
            0.5,
            help=PARAMS["dwell_threshold_seconds"][2],
        )
        grace = c3.number_input(
            "Период ожидания выхода, с",
            0.0,
            10.0,
            float(z.exit_grace_period_seconds),
            0.1,
            help=PARAMS["exit_grace_period_seconds"][2],
        )
        immediate = st.toggle(
            PARAMS["immediate_entry_event"][0],
            value=z.immediate_entry_event,
            help=PARAMS["immediate_entry_event"][2],
        )
        st.markdown("**Геометрия**")
        g1, g2, g3, g4 = st.columns(4)
        tol = g1.number_input(
            "Допуск у границы, px",
            0.0,
            100.0,
            float(z.boundary_tolerance_px),
            1.0,
            help=PARAMS["boundary_tolerance_px"][2],
        )
        overlap = g2.number_input(
            "Порог доли площади",
            0.05,
            1.0,
            float(z.area_overlap_threshold),
            0.05,
            help=PARAMS["area_overlap_threshold"][2],
        )
        ankle_conf = g3.number_input(
            "Уверенность щиколоток",
            0.0,
            1.0,
            float(z.ankle_keypoint_confidence),
            0.05,
            help=PARAMS["ankle_keypoint_confidence"][2],
        )
        ankle_mode = g4.selectbox(
            "Сколько щиколоток в зоне",
            ["any", "all"],
            index=["any", "all"].index(z.ankle_mode),
            format_func={"any": "любая (any)", "all": "обе (all)"}.get,
            help=PARAMS["ankle_mode"][2],
        )
        st.markdown("**Потеря трека и перекрытия**")
        t1, t2, t3 = st.columns(3)
        lost = t1.number_input(
            "Ожидание потерянного трека, с",
            0.1,
            30.0,
            float(z.lost_track_timeout_seconds),
            0.1,
            help=PARAMS["lost_track_timeout_seconds"][2],
        )
        window = t2.number_input(
            "Окно переассоциации, с",
            0.0,
            60.0,
            float(z.reassociation_window_seconds),
            0.5,
            help=PARAMS["reassociation_window_seconds"][2],
        )
        dist = t3.number_input(
            "Расстояние переассоциации, доля диагонали",
            0.0,
            1.0,
            float(z.reassociation_distance_ratio),
            0.01,
            help=PARAMS["reassociation_distance_ratio"][2],
        )
        occl = st.toggle(
            PARAMS["occlusion_handling"][0],
            value=z.occlusion_handling,
            help=PARAMS["occlusion_handling"][2],
        )
        o2, o3 = st.columns(2)
        occl_tol = o2.number_input(
            "Допуск перекрытия, доля высоты кадра",
            0.0,
            0.5,
            float(z.occlusion_tolerance_ratio),
            0.01,
            help=PARAMS["occlusion_tolerance_ratio"][2],
        )
        occl_hold = o3.number_input(
            "Наибольшее удержание при перекрытии, с",
            0.0,
            300.0,
            float(z.occlusion_max_hold_seconds),
            1.0,
            help=PARAMS["occlusion_max_hold_seconds"][2],
        )
        max_zones = st.number_input(
            "Зон на камеру, не больше",
            1,
            20,
            int(z.max_zones_per_camera),
            1,
            help=PARAMS["max_zones_per_camera"][2],
        )
        with st.expander("Компенсация движения камеры"):
            m = z.motion
            m1, m2, m3, m4 = st.columns(4)
            mm = m1.selectbox(
                "Модель движения",
                ["affine", "homography"],
                index=["affine", "homography"].index(m.model),
                help=MOTION_PARAMS["model"][2],
            )
            mw = m2.number_input(
                "Ширина кадра для поиска точек, px",
                160,
                1920,
                int(m.work_width),
                80,
                help=MOTION_PARAMS["work_width"][2],
            )
            mf = m3.number_input(
                "Особых точек на кадр",
                100,
                10000,
                int(m.max_features),
                100,
                help=MOTION_PARAMS["max_features"][2],
            )
            mt = m4.selectbox(
                "Сопоставление точек",
                ["flann", "bf"],
                index=["flann", "bf"].index(m.matcher),
                help=MOTION_PARAMS["matcher"][2],
            )
            m5, m6, m7, m8 = st.columns(4)
            mr = m5.number_input(
                "Тест Лоу",
                0.05,
                0.99,
                float(m.ratio_test),
                0.05,
                help=MOTION_PARAMS["ratio_test"][2],
            )
            mrt = m6.number_input(
                "Порог RANSAC, px",
                0.5,
                50.0,
                float(m.ransac_threshold_px),
                0.5,
                help=MOTION_PARAMS["ransac_threshold_px"][2],
            )
            mi = m7.number_input(
                "Минимум совпавших точек",
                6,
                1000,
                int(m.min_inliers),
                1,
                help=MOTION_PARAMS["min_inliers"][2],
            )
            ms = m8.number_input(
                "Изменение масштаба, не больше",
                0.05,
                0.95,
                float(m.max_scale_change),
                0.05,
                help=MOTION_PARAMS["max_scale_change"][2],
            )
        saved = st.form_submit_button("Сохранить параметры", type="primary", icon=":material/save:")
    if saved:
        values = {
            "method": method,
            "dwell_threshold_seconds": float(dwell),
            "immediate_entry_event": bool(immediate),
            "exit_grace_period_seconds": float(grace),
            "boundary_tolerance_px": float(tol),
            "area_overlap_threshold": float(overlap),
            "ankle_keypoint_confidence": float(ankle_conf),
            "ankle_mode": ankle_mode,
            "lost_track_timeout_seconds": float(lost),
            "reassociation_window_seconds": float(window),
            "reassociation_distance_ratio": float(dist),
            "occlusion_handling": bool(occl),
            "occlusion_tolerance_ratio": float(occl_tol),
            "occlusion_max_hold_seconds": float(occl_hold),
            "max_zones_per_camera": int(max_zones),
            "motion": {
                "model": mm,
                "work_width": int(mw),
                "max_features": int(mf),
                "matcher": mt,
                "ratio_test": float(mr),
                "ransac_threshold_px": float(mrt),
                "min_inliers": int(mi),
                "max_scale_change": float(ms),
            },
        }
        changed = changed_params(z, values)
        if not changed:
            st.info("Значения не изменились.")
        else:
            try:
                ctx.apply_settings(save_user_settings({"zones": changed}))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Параметры не сохранены: {exc}")
            else:
                # перерисовка — чтобы таблица текущих значений выше формы показала новые
                st.session_state["zone_params_msg"] = (
                    "Сохранено: "
                    + ", ".join(_label(k) for k in _flat_keys(changed))
                    + ". Действует со следующей обработки видео."
                )
                st.rerun()
    msg = st.session_state.pop("zone_params_msg", None)
    if msg:
        st.success(msg)
    if st.button("Вернуть параметры зон из config.yaml", icon=":material/restart_alt:"):
        ctx.apply_settings(reset_user_section("zones"))
        st.session_state["zone_params_form_ver"] = form_ver + 1
        st.rerun()


def changed_params(current: ZoneSettings, values: dict) -> dict:
    """Только изменённые значения (вложенный раздел motion — тоже только изменённые поля)."""
    out: dict = {}
    for k, v in values.items():
        if k == "motion":
            sub = {mk: mv for mk, mv in v.items() if getattr(current.motion, mk) != mv}
            if sub:
                out["motion"] = sub
        elif getattr(current, k) != v:
            out[k] = v
    return out


def _flat_keys(d: dict) -> list[str]:
    return [k for k in d if k != "motion"] + [f"motion.{mk}" for mk in d.get("motion", {})]


def _label(key: str) -> str:
    if key.startswith("motion."):
        return MOTION_PARAMS[key.split(".", 1)[1]][0].lower()
    return PARAMS[key][0].lower()
