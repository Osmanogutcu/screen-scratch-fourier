"""FastAPI web sunucusu ve mobil PWA arka ucu (saf NumPy hatti)."""
import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src import npimg
from src.evaluator import analyze_damage, compute_academic_metrics, compute_tolerance_metrics
from src.pipeline import PRESETS, run_pipeline
from src.synthetic import generate_screen_sample
from src.visualize import apply_colormap, error_overlay

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Ekran Cizik Analizi", version="1.0.0")


@app.middleware("http")
async def _no_stale_cache(request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def _to_png_data_url(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _resize_max_side(gray: np.ndarray, max_side: int) -> np.ndarray:
    h, w = gray.shape
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return gray
    scale = max_side / float(longest)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    return np.clip(np.round(npimg.resize_bilinear(gray, nh, nw)), 0, 255).astype(np.uint8)


def _pack_response(out: dict, gt: np.ndarray | None = None) -> dict:
    damage = analyze_damage(out["mask"], out["skeleton"])
    images = {
        "gray": _to_png_data_url(out["gray"]),
        "magnitude": _to_png_data_url(npimg.normalize_minmax(out["magnitude"])),
        "notch_mask": _to_png_data_url(np.clip(out["notch_mask"] * 255.0, 0, 255).astype(np.uint8)),
        "notched": _to_png_data_url(out["notched"]),
        "homomorphic": _to_png_data_url(out["homomorphic"]),
        "enhanced": _to_png_data_url(apply_colormap(out["enhanced"], "inferno")),
        "mask": _to_png_data_url(out["mask"]),
        "overlay": _to_png_data_url(error_overlay(out["gray"], out["mask"], gt)),
    }
    payload = {
        "size": [int(out["gray"].shape[0]), int(out["gray"].shape[1])],
        "damage": damage,
        "trace": out["trace"],
        "images": images,
    }
    if gt is not None:
        metrics = {}
        metrics.update(compute_academic_metrics(out["mask"], gt))
        metrics.update(compute_tolerance_metrics(out["mask"], gt, tol=2.0))
        payload["metrics"] = metrics
        payload["images"]["ground_truth"] = _to_png_data_url(gt)
    return payload


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/presets")
def presets():
    return {
        "presets": list(PRESETS.keys()),
        "default": "hybrid",
        "config": PRESETS["hybrid"].to_dict(),
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    preset: str = Form("hybrid"),
    max_side: int = Form(1024),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dosya boyutu 15 MB sinirini asiyor.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Goruntu dosyasi okunamadi. Gecerli bir PNG/JPEG yukleyin.")

    gray = npimg.rgb_to_gray(np.asarray(pil_img))
    gray = _resize_max_side(gray, max_side)
    out = run_pipeline(gray, PRESETS[preset])
    return _pack_response(out, gt=None)


@app.post("/api/demo")
def demo(
    seed: int = Form(42),
    grid_angle: float = Form(0.0),
    preset: str = Form("hybrid"),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")
    raw_img, gt_mask, meta = generate_screen_sample(seed=seed, grid_angle=grid_angle)
    out = run_pipeline(raw_img, PRESETS[preset])
    resp = _pack_response(out, gt=gt_mask)
    resp["meta"] = meta
    return resp


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
