"""Скан подписанного согласия: сохранение, чтение, шифрование, удаление вместе с сотрудником."""

from __future__ import annotations

import pytest

from src.storage.database import Database, EmployeeRepository


@pytest.fixture
def repo(tmp_settings, monkeypatch):
    monkeypatch.delenv(tmp_settings.storage.encryption_key_env, raising=False)
    return EmployeeRepository(Database.from_settings(tmp_settings), tmp_settings)


def test_scan_saved_listed_read_and_deleted(repo):
    emp = repo.create("Иванов", consent_reference="№1 от 01.12.2026", consent_date="2026-12-01")
    name = repo.add_consent_scan(emp.id, "Согласие Иванов.pdf", b"%PDF-1.4 test")
    scans = repo.consent_scans(emp.id)
    assert [s["name"] for s in scans] == [name]
    assert scans[0]["kind"] == ".pdf" and not scans[0]["encrypted"]
    assert repo.read_consent_scan(emp.id, name) == b"%PDF-1.4 test"
    repo.delete_consent_scan(emp.id, name)
    assert repo.consent_scans(emp.id) == []


def test_scan_rejects_wrong_type_empty_and_unknown_employee(repo):
    emp = repo.create("Петров")
    with pytest.raises(ValueError):
        repo.add_consent_scan(emp.id, "договор.docx", b"x")
    with pytest.raises(ValueError):
        repo.add_consent_scan(emp.id, "скан.jpg", b"")
    with pytest.raises(KeyError):
        repo.add_consent_scan(999, "скан.jpg", b"x")


def test_scan_name_cannot_escape_employee_folder(repo):
    emp = repo.create("Сидоров")
    repo.add_consent_scan(emp.id, "скан.png", b"png")
    with pytest.raises(FileNotFoundError):
        repo.read_consent_scan(emp.id, "../../szm.db")


def test_scan_encrypted_when_key_set(tmp_settings, monkeypatch):
    from cryptography.fernet import Fernet

    monkeypatch.setenv(tmp_settings.storage.encryption_key_env, Fernet.generate_key().decode())
    repo = EmployeeRepository(Database.from_settings(tmp_settings), tmp_settings)
    emp = repo.create("Кузнецов")
    name = repo.add_consent_scan(emp.id, "скан.jpg", b"jpeg-bytes")
    assert name.endswith(".jpg.enc")
    assert (repo.consent_dir(emp.id) / name).read_bytes() != b"jpeg-bytes"
    assert repo.read_consent_scan(emp.id, name) == b"jpeg-bytes"
    assert repo.consent_scans(emp.id)[0]["kind"] == ".jpg"


def test_scans_removed_with_employee(repo):
    emp = repo.create("Волков")
    repo.add_consent_scan(emp.id, "скан.pdf", b"pdf")
    assert repo.consent_dir(emp.id).exists()
    repo.delete(emp.id)
    assert not repo.consent_dir(emp.id).exists()
