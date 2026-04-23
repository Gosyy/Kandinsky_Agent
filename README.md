# Kandinsky 5 HTTP Service (CUDA 12.8)

Готовый сервис для локального развёртывания `kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers` с HTTP API.

## Что делает

- поднимает FastAPI сервис
- принимает `POST /generate` с JSON
- возвращает сразу готовую картинку (`image/png` или `image/jpeg`)
- поддерживает `POST /generate/json` для ответа в base64
- использует PyTorch с CUDA 12.8 (`cu128`)

## 1. Требования хоста

- NVIDIA драйвер должен быть рабочим (`nvidia-smi`)
- для Docker нужен NVIDIA Container Toolkit
- для локального запуска без Docker нужен Python 3.10+

## 2. Локальный запуск без Docker

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 3. Запуск через Docker

### Сборка

```bash
docker build -t kandinsky-http:cu128 .
```

### Запуск

```bash
docker run --rm -it \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/models:/models \
  -v $(pwd)/data:/data \
  -e MODEL_ID=kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers \
  -e PRELOAD_MODEL=false \
  -e ENABLE_CPU_OFFLOAD=false \
  -e TORCH_DTYPE=bfloat16 \
  kandinsky-http:cu128
```

## 4. Запуск через Docker Compose

```bash
docker compose up -d --build
```

## 5. Проверка

```bash
curl http://127.0.0.1:8000/health
```

```bash
curl -X POST http://127.0.0.1:8000/warmup
```

## 6. Генерация изображения

### Вариант 1: вернуть сразу PNG

```bash
curl -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -o out.png \
  -d '{
    "prompt": "Фотореалистичный рыжий кот в красной шапке, cinematic lighting",
    "negative_prompt": "blur, low quality, deformed",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 50,
    "guidance_scale": 3.5,
    "seed": 42,
    "format": "png"
  }'
```

### Вариант 2: вернуть JSON с base64

```bash
curl -X POST "http://127.0.0.1:8000/generate/json" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Футуристический город ночью, неон, дождь",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 40,
    "guidance_scale": 3.5
  }'
```

## 7. Поддерживаемые размеры

Kandinsky 5 Image Lite ожидает один из следующих размеров:

- 1024x1024
- 640x1408
- 1408x640
- 768x1280
- 1280x768
- 896x1152
- 1152x896

Если передать другой размер, сервис вернёт `400 unsupported_size`.

## 8. Полезные переменные окружения

- `PRELOAD_MODEL=true` — загрузить модель сразу при старте
- `ENABLE_CPU_OFFLOAD=true` — уменьшить расход VRAM ценой скорости
- `TORCH_DTYPE=bfloat16` — dtype по умолчанию
- `TORCH_DTYPE=float16` — если нужен `fp16`
- `HF_TOKEN=...` — если потребуется токен Hugging Face

## 9. Swagger UI

После старта:

- `http://IP:8000/docs`
- `http://IP:8000/redoc`
