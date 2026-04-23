FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    MODEL_CACHE_DIR=/models/hf \
    HOST=0.0.0.0 \
    PORT=8000 \
    PRELOAD_MODEL=false \
    ENABLE_CPU_OFFLOAD=false \
    ENABLE_VAE_TILING=true \
    EMPTY_CACHE_AFTER_REQUEST=false \
    TORCH_DTYPE=bfloat16

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip setuptools wheel && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 && \
    pip install -r requirements.txt

COPY app ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
