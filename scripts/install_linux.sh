#!/usr/bin/env bash
# Установка Smart Zone Monitoring на Linux без Docker (новая машина или после переноса).
# Запуск из корня проекта:  bash scripts/install_linux.sh [--gpu] [--skip-models] [--no-pose]
#   --no-pose — без пакета ultralytics (AGPL-3.0): метод зоны «щиколотки» недоступен, остальное работает
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=0
SKIP_MODELS=0
EXTRAS="dev,pose,intel"   # intel — OpenVINO для модели лиц Intel 0095
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --no-pose) EXTRAS="dev,intel" ;;
    *) echo "Неизвестный параметр: $arg" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
  || { echo "Нужен Python 3.10+ (переменная PYTHON или python3 в PATH)" >&2; exit 1; }

# системные библиотеки OpenCV (Debian/Ubuntu); на других дистрибутивах поставьте аналоги
if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" = "0" ]; then
  apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core
fi

[ -x .venv/bin/python ] || "$PY" -m venv .venv
VENV=.venv/bin/python
"$VENV" -m pip install --upgrade pip
if [ "$GPU" = "1" ]; then
  "$VENV" -m pip install torch torchvision
else
  "$VENV" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
"$VENV" -m pip install -e ".[$EXTRAS]"
[ "$SKIP_MODELS" = "1" ] || "$VENV" scripts/download_models.py

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  chmod 600 .env
  echo "Создан .env из .env.example. При переносе впишите SZM_FERNET_KEY (и SZM_ADMIN_PASSWORD, если он был задан в .env)."
fi

if [ -f TRANSFER_MANIFEST.json ]; then
  echo "==> Проверка установки после переноса"
  "$VENV" -m src.main admin verify-transfer || true
fi

echo
echo "Готово. Интерфейс: .venv/bin/python -m src.main ui    API: .venv/bin/python -m src.main api"
