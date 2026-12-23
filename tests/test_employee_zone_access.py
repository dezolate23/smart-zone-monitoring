"""Окно сотрудника: «Куда сотрудника пустят сейчас» — те же правила, что при обработке видео."""

from __future__ import annotations

from datetime import date

from src.access.permits import PermitIndex
from src.core.types import AccessStatus
from src.ui.views.employees import zone_access
from src.zones.zone_manager import Zone

SQUARE = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]
TODAY = date(2026, 12, 5)


def _zones():
    return [
        Zone(
            zone_id=1, name="Демо-зона A", camera_id=1, polygon=SQUARE, allowed_employee_ids=[1]
        ),
        Zone(zone_id=3, name="Высота", camera_id=2, polygon=SQUARE, required_permit_ids=[4]),
        Zone(zone_id=7, name="Отключена", camera_id=2, polygon=SQUARE, active=False),
    ]


def test_zone_access_by_allow_list_and_permits():
    idx = PermitIndex(
        periods={12: {4: [("2026-01-01", "2027-01-01")]}}, type_names={4: "Работы на высоте"}
    )
    res = {z.zone_id: d for z, d in zone_access(_zones(), idx, 12, TODAY)}
    assert set(res) == {1, 3}  # отключённая зона не показывается
    assert res[1].status == AccessStatus.DENIED  # нет в списке допуска
    assert res[1].detail == "Нет в списке допуска зоны"
    assert res[3].status == AccessStatus.ALLOWED  # допуск «Работы на высоте» действует

    res = {
        z.zone_id: d
        for z, d in zone_access(_zones(), PermitIndex(type_names={4: "Работы на высоте"}), 1, TODAY)
    }
    assert res[1].status == AccessStatus.ALLOWED
    assert res[3].status == AccessStatus.DENIED
    assert "Работы на высоте" in res[3].detail


def test_zone_access_expired_permit():
    idx = PermitIndex(periods={12: {4: [("2025-01-01", "2026-01-01")]}}, type_names={4: "Высота"})
    ((_, d),) = [(z, d) for z, d in zone_access(_zones(), idx, 12, TODAY) if z.zone_id == 3]
    assert d.status == AccessStatus.DENIED
    assert "истёк" in d.detail
