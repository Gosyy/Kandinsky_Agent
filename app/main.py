import base64
import io
import os
import threading
from typing import Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from diffusers import Kandinsky5T2IPipeline


APP_TITLE = "Kandinsky 5 HTTP Service"
APP_VERSION = "1.0.0"
MODEL_ID = os.getenv("MODEL_ID", "kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
PRELOAD_MODEL = os.getenv("PRELOAD_MODEL", "false").lower() == "true"
ENABLE_CPU_OFFLOAD = os.getenv("ENABLE_CPU_OFFLOAD", "false").lower() == "true"
ENABLE_VAE_TILING = os.getenv("ENABLE_VAE_TILING", "true").lower() == "true"
EMPTY_CACHE_AFTER_REQUEST = os.getenv("EMPTY_CACHE_AFTER_REQUEST", "false").lower() == "true"
DTYPE_NAME = os.getenv("TORCH_DTYPE", "bfloat16").lower()
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/models/hf")

SUPPORTED_SIZES = [
    (1024, 1024),
    (640, 1408),
    (1408, 640),
    (768, 1280),
    (1280, 768),
    (896, 1152),
    (1152, 896),
]

infer_lock = threading.Lock()
pipe = None
pipe_device = None
pipe_dtype = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Positive prompt")
    negative_prompt: str = Field(default="", description="Negative prompt")
    width: int = Field(default=1024)
    height: int = Field(default=1024)
    num_inference_steps: int = Field(default=50, ge=1, le=150)
    guidance_scale: float = Field(default=3.5, ge=0.0, le=20.0)
    seed: Optional[int] = Field(default=None, ge=0)
    format: Literal["png", "jpeg"] = Field(default="png")
    quality: int = Field(default=95, ge=1, le=100)


app = FastAPI(title=APP_TITLE, version=APP_VERSION)


def resolve_dtype() -> torch.dtype:
    if DTYPE_NAME in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if DTYPE_NAME in {"fp16", "float16", "half"}:
        return torch.float16
    if DTYPE_NAME in {"fp32", "float32"}:
        return torch.float32
    raise RuntimeError(f"Unsupported TORCH_DTYPE={DTYPE_NAME}")


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def validate_size(width: int, height: int) -> None:
    if (width, height) not in SUPPORTED_SIZES:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unsupported_size",
                "message": "Width and height must match one of the supported Kandinsky 5 Image Lite resolutions.",
                "supported_sizes": [{"width": w, "height": h} for w, h in SUPPORTED_SIZES],
            },
        )


def maybe_enable_vae_tiling(pipeline: Kandinsky5T2IPipeline) -> None:
    if not ENABLE_VAE_TILING:
        return
    try:
        pipeline.enable_vae_tiling()
    except Exception:
        pass


def load_pipeline() -> Kandinsky5T2IPipeline:
    global pipe, pipe_device, pipe_dtype
    if pipe is not None:
        return pipe

    device = resolve_device()
    dtype = resolve_dtype()

    kwargs = {
        "torch_dtype": dtype,
        "cache_dir": MODEL_CACHE_DIR,
        "low_cpu_mem_usage": True,
    }
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN

    local_pipe = Kandinsky5T2IPipeline.from_pretrained(MODEL_ID, **kwargs)
    maybe_enable_vae_tiling(local_pipe)

    if ENABLE_CPU_OFFLOAD and device == "cuda":
        local_pipe.enable_model_cpu_offload()
        pipe_device = "cuda+cpu_offload"
    else:
        local_pipe = local_pipe.to(device)
        pipe_device = device

    pipe = local_pipe
    pipe_dtype = str(dtype).replace("torch.", "")
    return pipe


@app.on_event("startup")
def on_startup() -> None:
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    if PRELOAD_MODEL:
        load_pipeline()


@app.get("/")
def root():
    return {
        "service": APP_TITLE,
        "version": APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "supported_sizes": [{"width": w, "height": h} for w, h in SUPPORTED_SIZES],
    }


@app.get("/health")
def health():
    gpu_name = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "cuda"

    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "model_loaded": pipe is not None,
        "device": pipe_device or resolve_device(),
        "dtype": pipe_dtype or DTYPE_NAME,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "supported_sizes": [{"width": w, "height": h} for w, h in SUPPORTED_SIZES],
    }


@app.post("/warmup")
def warmup():
    with infer_lock:
        load_pipeline()
    return {"status": "loaded", "model_id": MODEL_ID, "device": pipe_device, "dtype": pipe_dtype}


@app.get("/supported-sizes")
def supported_sizes():
    return {"sizes": [{"width": w, "height": h} for w, h in SUPPORTED_SIZES]}


@app.post("/generate")
def generate(req: GenerateRequest):
    validate_size(req.width, req.height)

    seed = req.seed if req.seed is not None else torch.seed() % (2**31 - 1)
    with infer_lock:
        pipeline = load_pipeline()
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        try:
            result = pipeline(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                width=req.width,
                height=req.height,
                num_inference_steps=req.num_inference_steps,
                guidance_scale=req.guidance_scale,
                generator=generator,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail={"error": "generation_failed", "message": str(exc)}) from exc
        finally:
            if EMPTY_CACHE_AFTER_REQUEST and torch.cuda.is_available():
                torch.cuda.empty_cache()

    image = result.image[0] if hasattr(result, "image") else result.images[0]
    buf = io.BytesIO()
    if req.format == "jpeg":
        image = image.convert("RGB")
        image.save(buf, format="JPEG", quality=req.quality)
        media_type = "image/jpeg"
        ext = "jpg"
    else:
        image.save(buf, format="PNG")
        media_type = "image/png"
        ext = "png"

    headers = {
        "X-Seed": str(seed),
        "Content-Disposition": f'inline; filename="kandinsky_{seed}.{ext}"',
    }
    return Response(content=buf.getvalue(), media_type=media_type, headers=headers)


@app.post("/generate/json")
def generate_json(req: GenerateRequest):
    validate_size(req.width, req.height)

    seed = req.seed if req.seed is not None else torch.seed() % (2**31 - 1)
    with infer_lock:
        pipeline = load_pipeline()
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        try:
            result = pipeline(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                width=req.width,
                height=req.height,
                num_inference_steps=req.num_inference_steps,
                guidance_scale=req.guidance_scale,
                generator=generator,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail={"error": "generation_failed", "message": str(exc)}) from exc
        finally:
            if EMPTY_CACHE_AFTER_REQUEST and torch.cuda.is_available():
                torch.cuda.empty_cache()

    image = result.image[0] if hasattr(result, "image") else result.images[0]
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    b64 = base64.b64encode(png_bytes).decode("utf-8")

    return JSONResponse(
        {
            "seed": seed,
            "format": "png",
            "mime_type": "image/png",
            "width": req.width,
            "height": req.height,
            "image_base64": b64,
        }
    )
