# CPU-образ прототипа (для GPU замените базовый образ на pytorch/pytorch:*-cuda* и уберите --index-url cpu)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SZM_ROOT=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 fonts-dejavu-core curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch CPU ставится отдельно, чтобы не тянуть CUDA-колёса (~2 ГБ)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
# без ultralytics (AGPL-3.0) — ARG POSE=0; метод «щиколотки» тогда недоступен
ARG POSE=1
RUN if [ "$POSE" = "1" ]; then pip install -e ".[dev,pose,intel]"; else pip install -e ".[dev,intel]"; fi

COPY config ./config
COPY benchmarks ./benchmarks
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p data/videos data/annotations data/faces outputs models

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/ui/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
