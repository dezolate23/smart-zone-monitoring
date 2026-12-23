"""Проверка допуска: личность трека × требования конкретной зоны."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.access.permits import PermitIndex
from src.core.types import AccessStatus, RecognitionResult, RecognitionStatus
from src.zones.zone_manager import Zone


@dataclass
class AccessDecision:
    status: AccessStatus
    reason: str
    needs_review: bool
    detail: str = ""  # пояснение для журнала (по-русски)

    @property
    def label_ru(self) -> str:
        return self.status.label_ru


class AccessControlManager:
    """
    * распознан, требования зоны выполнены → ALLOWED  («Допущен»)
    * распознан, требования не выполнены   → DENIED   («Нет допуска»)
    * лицо качественное, в базе нет        → UNKNOWN  («Неизвестный»)
    * лица нет / плохое / мало уверенности → UNCERTAIN («Неопределённо»)

    Требования зоны:
    * заданы виды допусков — у сотрудника все они должны действовать на дату проверки; если
      при этом задан список допуска, сотрудник должен быть ещё и в нём;
    * видов допусков нет — допускаются только сотрудники из списка допуска (как до версии 0.5.0).

    Неопределённый человек никогда не считается допущенным.
    """

    def __init__(self, permits: PermitIndex | None = None, today: date | None = None):
        self.permits = permits or PermitIndex()
        self.today = today  # None — текущая дата на момент проверки

    def evaluate(self, identity: RecognitionResult | None, zone: Zone) -> AccessDecision:
        if identity is None or identity.status in (
            RecognitionStatus.PENDING,
            RecognitionStatus.UNCERTAIN,
        ):
            reason = identity.reason if identity else "no_identity"
            return AccessDecision(AccessStatus.UNCERTAIN, reason or "uncertain", True)
        if identity.status == RecognitionStatus.UNKNOWN:
            return AccessDecision(AccessStatus.UNKNOWN, identity.reason or "not_in_gallery", True)
        if identity.employee_id is None:
            return AccessDecision(AccessStatus.UNCERTAIN, "recognized_without_id", True)
        eid = identity.employee_id
        if zone.required_permit_ids:
            day = self.today or date.today()
            missing, invalid = self.permits.check(eid, zone.required_permit_ids, day)
            if missing or invalid:
                parts = []
                if missing:
                    parts.append("нет допуска: " + ", ".join(map(self.permits.name, missing)))
                if invalid:
                    parts.append(
                        "допуск истёк или ещё не действует: "
                        + ", ".join(map(self.permits.name, invalid))
                    )
                detail = "; ".join(parts)
                reason = "permit_missing" if missing else "permit_expired"
                return AccessDecision(
                    AccessStatus.DENIED, reason, True, detail[:1].upper() + detail[1:]
                )
            if zone.allowed_employee_ids and eid not in zone.allowed_employee_ids:
                return AccessDecision(
                    AccessStatus.DENIED,
                    "not_in_allow_list",
                    True,
                    "Допуски действуют, но сотрудника нет в списке допуска зоны",
                )
            return AccessDecision(
                AccessStatus.ALLOWED, "permits_valid", False, "Все нужные допуски действуют"
            )
        if eid in zone.allowed_employee_ids:
            return AccessDecision(
                AccessStatus.ALLOWED, "in_allow_list", False, "Есть в списке допуска зоны"
            )
        return AccessDecision(
            AccessStatus.DENIED, "not_in_allow_list", True, "Нет в списке допуска зоны"
        )
