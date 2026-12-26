"""FastAPI web sunucusu ve mobil PWA arka ucu (saf NumPy hatti)."""
import base64
from dataclasses import replace
import io
import json
from pathlib import Path
import socket

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src import npimg
from src.evaluator import (analyze_damage, classify_quality,
                           compute_academic_metrics, compute_tolerance_metrics)
from src.pipeline import PRESETS, PipelineConfig, make_real_config, run_pipeline
from src.real_dataset import add_optical_subpixel_grid
from src.synthetic import generate_screen_sample
from src.visualize import annotate_fft_peaks, apply_colormap, error_overlay

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_BATCH_FILES = 20
ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
REAL_DATA_DIR = ROOT_DIR / "data" / "real_phone_screen"

app = FastAPI(title="Ekran Cizik Analizi", version="2.2.0")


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


def _to_thumb_data_url(arr: np.ndarray, size: int = 160) -> str:
    img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _resize_max_side(gray: np.ndarray, max_side: int) -> np.ndarray:
    h, w = gray.shape
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return gray
    scale = max_side / float(longest)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    return np.clip(np.round(npimg.resize_bilinear(gray, nh, nw)), 0, 255).astype(np.uint8)


def _apply_overrides(
    base_cfg: PipelineConfig,
    notch_d0: float | None,
    high_k: float | None,
    min_length: float | None,
    peak_k_sigma: float | None,
) -> PipelineConfig:
    kw = {}
    if notch_d0 is not None:
        if not (1.0 <= notch_d0 <= 15.0):
            raise HTTPException(status_code=400, detail="notch_d0 1.0 ile 15.0 arasinda olmalidir.")
        kw["notch_d0"] = float(notch_d0)
    if high_k is not None:
        if not (0.5 <= high_k <= 3.0):
            raise HTTPException(status_code=400, detail="high_k 0.5 ile 3.0 arasinda olmalidir.")
        kw["high_k"] = float(high_k)
    if min_length is not None:
        if not (5.0 <= min_length <= 100.0):
            raise HTTPException(status_code=400, detail="min_length 5 ile 100 arasinda olmalidir.")
        kw["min_length"] = float(min_length)
    if peak_k_sigma is not None:
        if not (2.0 <= peak_k_sigma <= 8.0):
            raise HTTPException(status_code=400, detail="peak_k_sigma 2.0 ile 8.0 arasinda olmalidir.")
        kw["peak_k_sigma"] = float(peak_k_sigma)
    return replace(base_cfg, **kw) if kw else base_cfg


def _boost_dark_field(gray: np.ndarray) -> np.ndarray:
    """Karanlik alan (dark-field) kamerada [4..25] araligindaki goruntuyu ekran gosterimi icin acar."""
    lo, hi = np.percentile(gray, [5.0, 99.7])
    if hi <= lo:
        return gray
    return np.clip((gray.astype(np.float64) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _pack_response(out: dict, gt: np.ndarray | None = None, boost_display: bool = False) -> dict:
    damage = analyze_damage(out["mask"], out["skeleton"])
    quality = classify_quality(damage)
    mag_u8 = npimg.normalize_minmax(out["magnitude"])
    disp_gray = _boost_dark_field(out["gray"]) if boost_display else out["gray"]
    disp_notched = _boost_dark_field(out["notched"]) if boost_display else out["notched"]
    images = {
        "gray": _to_png_data_url(disp_gray),
        "magnitude": _to_png_data_url(mag_u8),
        "magnitude_peaks": _to_png_data_url(annotate_fft_peaks(mag_u8, out["peaks"])),
        "notch_mask": _to_png_data_url(np.clip(out["notch_mask"] * 255.0, 0, 255).astype(np.uint8)),
        "notched": _to_png_data_url(disp_notched),
        "homomorphic": _to_png_data_url(out["homomorphic"]),
        "enhanced": _to_png_data_url(apply_colormap(out["enhanced"], "inferno")),
        "mask": _to_png_data_url(out["mask"]),
        "overlay": _to_png_data_url(error_overlay(disp_gray, out["mask"], gt)),
    }
    payload = {
        "size": [int(out["gray"].shape[0]), int(out["gray"].shape[1])],
        "damage": damage,
        "quality": quality,
        "trace": out["trace"],
        "images": images,
    }
    if gt is not None:
        metrics = {}
        metrics.update(compute_academic_metrics(out["mask"], gt))
        metrics.update(compute_tolerance_metrics(out["mask"], gt, tol=2.0))
        tol5 = compute_tolerance_metrics(out["mask"], gt, tol=5.0)
        metrics["Tol_F1_5px"] = tol5["Tol_F1"]
        metrics["Tol_Precision_5px"] = tol5["Tol_Precision"]
        metrics["Tol_Recall_5px"] = tol5["Tol_Recall"]
        payload["metrics"] = metrics
        payload["images"]["ground_truth"] = _to_png_data_url(gt)
    return payload


def _local_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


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


@app.get("/api/network")
def network_info():
    ip = _local_lan_ip()
    return {"ip": ip, "port": 8000, "url": f"http://{ip}:8000"}


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    preset: str = Form("hybrid"),
    polarity: str = Form("auto"),
    max_side: int = Form(1024),
    notch_d0: float | None = Form(None),
    high_k: float | None = Form(None),
    min_length: float | None = Form(None),
    peak_k_sigma: float | None = Form(None),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")
    if polarity not in ("auto", "dark", "bright"):
        raise HTTPException(status_code=400, detail=f"Gecersiz polarity: {polarity}")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dosya boyutu 15 MB sinirini asiyor.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Goruntu dosyasi okunamadi. Gecerli bir PNG/JPEG yukleyin.")

    base_cfg = make_real_config(preset) if polarity == "bright" else replace(PRESETS[preset], polarity=polarity)
    cfg = _apply_overrides(base_cfg, notch_d0, high_k, min_length, peak_k_sigma)
    gray = npimg.rgb_to_gray(np.asarray(pil_img))
    gray = _resize_max_side(gray, max_side)
    out = run_pipeline(gray, cfg)
    boost = out["trace"].get("polarity_used") == "bright" and float(np.percentile(gray, 99.5)) < 90.0
    return _pack_response(out, gt=None, boost_display=boost)


@app.post("/api/batch")
async def batch_analyze(
    files: list[UploadFile] = File(...),
    preset: str = Form("hybrid"),
    polarity: str = Form("auto"),
    max_side: int = Form(768),
    notch_d0: float | None = Form(None),
    high_k: float | None = Form(None),
    min_length: float | None = Form(None),
    peak_k_sigma: float | None = Form(None),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")
    if polarity not in ("auto", "dark", "bright"):
        raise HTTPException(status_code=400, detail=f"Gecersiz polarity: {polarity}")
    if not files:
        raise HTTPException(status_code=400, detail="En az bir goruntu dosyasi yukleyin.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Tek seferde en fazla {MAX_BATCH_FILES} dosya analiz edilebilir.")

    base_cfg = make_real_config(preset) if polarity == "bright" else replace(PRESETS[preset], polarity=polarity)
    cfg = _apply_overrides(base_cfg, notch_d0, high_k, min_length, peak_k_sigma)
    results = []
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "ERROR": 0}

    for f in files:
        name = f.filename or "goruntu"
        raw_bytes = await f.read()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            counts["ERROR"] += 1
            results.append({"filename": name, "error": "Dosya 15 MB sinirini asiyor."})
            continue
        try:
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            counts["ERROR"] += 1
            results.append({"filename": name, "error": "Goruntu okunamadi."})
            continue

        gray = _resize_max_side(npimg.rgb_to_gray(np.asarray(pil_img)), max_side)
        out = run_pipeline(gray, cfg)
        damage = analyze_damage(out["mask"], out["skeleton"])
        quality = classify_quality(damage)
        counts[quality["status"]] += 1
        overlay = error_overlay(out["gray"], out["mask"], None)
        results.append({
            "filename": name,
            "size": [int(out["gray"].shape[0]), int(out["gray"].shape[1])],
            "damage": damage,
            "quality": quality,
            "time_ms": int(round(out["timings"]["total"] * 1000)),
            "n_peaks": out["trace"]["n_peaks"],
            "thumb": _to_thumb_data_url(overlay),
        })

    return {"preset": preset, "total": len(files), "summary": counts, "items": results}


@app.post("/api/demo")
def demo(
    seed: int = Form(42),
    grid_angle: float = Form(0.0),
    preset: str = Form("hybrid"),
    noise_sigma: float | None = Form(None),
    notch_d0: float | None = Form(None),
    high_k: float | None = Form(None),
    min_length: float | None = Form(None),
    peak_k_sigma: float | None = Form(None),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")
    cfg = _apply_overrides(PRESETS[preset], notch_d0, high_k, min_length, peak_k_sigma)
    raw_img, gt_mask, meta = generate_screen_sample(seed=seed, grid_angle=grid_angle, noise_sigma=noise_sigma)
    out = run_pipeline(raw_img, cfg)
    resp = _pack_response(out, gt=gt_mask)
    resp["meta"] = meta
    return resp


def _load_real_manifest() -> dict | None:
    mpath = REAL_DATA_DIR / "manifest.json"
    if not mpath.exists():
        return None
    return json.loads(mpath.read_text(encoding="utf-8"))


@app.get("/api/real_samples")
def real_samples():
    manifest = _load_real_manifest()
    if manifest is None:
        return {"available": False, "dataset_name": "Phone_Screen / MSD", "items": []}
    items = [
        {
            "id": it["id"],
            "split": it["split"],
            "defect_class": it["defect_class"],
            "gt_pixels": it["gt_pixels"],
        }
        for it in manifest["items"]
        if it["split"] in ("test", "clean_test")
    ]
    return {
        "available": True,
        "dataset_name": manifest["dataset_name"],
        "citation": manifest["primary_citation"],
        "items": items,
    }


@app.post("/api/real_demo")
def real_demo(
    sample_id: str = Form("real_11_11842"),
    preset: str = Form("hybrid"),
    grid_angle: float | None = Form(None),
    notch_d0: float | None = Form(None),
    high_k: float | None = Form(None),
    min_length: float | None = Form(None),
    peak_k_sigma: float | None = Form(None),
):
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Gecersiz preset: {preset}")
    manifest = _load_real_manifest()
    if manifest is None:
        raise HTTPException(
            status_code=404,
            detail="Gercek veri seti kod paketine dahil degildir. Indirmek icin: python scripts/download_real_dataset.py",
        )
    by_id = {it["id"]: it for it in manifest["items"]}
    if sample_id not in by_id:
        raise HTTPException(status_code=404, detail=f"Bilinmeyen gercek numune: {sample_id}")

    item = by_id[sample_id]
    raw_img = np.asarray(Image.open(REAL_DATA_DIR / item["image"]).convert("L"))
    gt_mask = (np.asarray(Image.open(REAL_DATA_DIR / item["mask"])) > 0).astype(np.uint8) * 255
    if grid_angle is not None:
        raw_img = add_optical_subpixel_grid(raw_img, grid_angle=float(grid_angle))

    cfg = _apply_overrides(make_real_config(preset), notch_d0, high_k, min_length, peak_k_sigma)
    out = run_pipeline(raw_img, cfg)
    resp = _pack_response(out, gt=gt_mask, boost_display=(grid_angle is None))
    resp["meta"] = {
        "dataset": "Phone_Screen / MSD",
        "sample_id": item["id"],
        "split": item["split"],
        "defect_class": item["defect_class"],
        "grid_angle": grid_angle,
    }
    return resp


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
