# Установка Smart Zone Monitoring на Windows без Docker (новая машина или после переноса).
# Запуск из корня проекта:
#   powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
# Параметры:
#   -Python <путь к python.exe>   явно указать интерпретатор 3.10+
#   -Gpu                          ставить PyTorch с CUDA вместо CPU-сборки
#   -SkipModels                   не скачивать веса (например, они уже перенесены архивом)
#   -NoPose                       не ставить пакет ultralytics (AGPL-3.0): метод зоны «щиколотки»
#                                 будет недоступен, всё остальное работает (для коммерческой поставки)
param(
    [string]$Python = "",
    [switch]$Gpu,
    [switch]$SkipModels,
    [switch]$NoPose
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Title, [scriptblock]$Block) {
    Write-Host "==> $Title" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "Шаг завершился с ошибкой: $Title" }
}

function Find-Python {
    if ($Python) { return $Python }
    $probe = "import sys; print(sys.executable)"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $exe = & py -3 -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $exe = & python -c $probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    }
    throw "Python 3.10+ не найден. Установите его с python.org (галочка «Add python.exe to PATH»)."
}

$py = Find-Python
& $py -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) { throw "Нужен Python 3.10 или новее, найден: $py" }
Write-Host "Python: $py"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Step "Создание виртуального окружения .venv" { & $py -m venv .venv }
}
$venv = (Resolve-Path ".venv\Scripts\python.exe").Path

Invoke-Step "Обновление pip" { & $venv -m pip install --upgrade pip }
if ($Gpu) {
    Invoke-Step "PyTorch (CUDA)" { & $venv -m pip install torch torchvision }
} else {
    Invoke-Step "PyTorch (CPU)" {
        & $venv -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    }
}
$extras = if ($NoPose) { ".[dev,intel]" } else { ".[dev,pose,intel]" }  # intel — OpenVINO для модели лиц Intel 0095
Invoke-Step "Зависимости проекта" { & $venv -m pip install -e $extras }

# Windows 11 Smart App Control блокирует бинарные модули без репутации (замечено у pandas 3.x
# и pyarrow 26). Если они не загружаются — ставим проверенные версии.
& $venv -c "import pandas, pyarrow" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "pandas/pyarrow не загружаются (вероятно, Smart App Control) — ставлю проверенные версии" -ForegroundColor Yellow
    Invoke-Step "pandas 2.3.3 / pyarrow 22.0.0" { & $venv -m pip install "pandas==2.3.3" "pyarrow==22.0.0" }
}

if (-not $SkipModels) {
    Invoke-Step "Веса моделей (уже имеющиеся файлы не скачиваются)" { & $venv scripts\download_models.py }
}

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Создан .env из .env.example. При переносе впишите SZM_FERNET_KEY (и SZM_ADMIN_PASSWORD, если он был задан в .env)." -ForegroundColor Yellow
}

if (Test-Path "TRANSFER_MANIFEST.json") {
    Write-Host "==> Проверка установки после переноса" -ForegroundColor Cyan
    & $venv -m src.main admin verify-transfer
}

Write-Host "==> Ярлыки на рабочем столе" -ForegroundColor Cyan
& $venv -m src.main shortcut

Write-Host ""
Write-Host "Готово. Запуск: ярлык «Контроль опасных зон» на рабочем столе" -ForegroundColor Green
Write-Host "или «Запустить систему.bat» в папке системы (браузер откроется сам)." -ForegroundColor Green
Write-Host "API:  .venv\Scripts\python -m src.main api"
