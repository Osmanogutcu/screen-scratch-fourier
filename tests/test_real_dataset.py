"""Gercek telefon ekrani veri seti (Phone_Screen / MSD) butunluk, saf NumPy hatti ve API testleri."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from app.server import app
from src.evaluator import analyze_damage, classify_quality, compute_tolerance_metrics
from src.pipeline import PipelineConfig, make_real_config, run_pipeline
from src.real_dataset import add_optical_subpixel_grid

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "data" / "real_phone_screen"
client = TestClient(app)


def test_real_dataset_manifest_and_split_hygiene():
    manifest_path = REAL_DIR / "manifest.json"
    assert manifest_path.exists(), "data/real_phone_screen/manifest.json eksik"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = m["items"]
    val_items = [x for x in items if x["split"] == "val"]
    test_items = [x for x in items if x["split"] == "test"]
    clean_items = [x for x in items if x["split"] == "clean_test"]

    assert len(val_items) == 10
    assert len(test_items) == 20
    assert len(clean_items) == 10

    # clean_test bloklari hicbir val kaynak goruntusunden turetilmemis olmalidir (sifir veri sizintisi)
    val_sources = {x["source_id"] for x in val_items}
    clean_sources = {x["source_id"] for x in clean_items}
    assert val_sources.isdisjoint(clean_sources)

    # Tum dosyalar mevcut ve SHA-256 ozetleri dogru olmalidir
    for it in items:
        img_p = REAL_DIR / it["image"]
        msk_p = REAL_DIR / it["mask"]
        assert img_p.exists() and msk_p.exists()
        assert hashlib.sha256(img_p.read_bytes()).hexdigest() == it["sha256_image"]


def test_real_scratch_auto_polarity_and_clean_pass():
    im = np.asarray(Image.open(REAL_DIR / "images" / "real_11_11842.jpg").convert("L"))
    gt = (np.asarray(Image.open(REAL_DIR / "masks" / "real_11_11842.png")) > 0).astype(np.uint8) * 255

    out = run_pipeline(im, PipelineConfig(polarity="auto"))
    assert out["trace"]["polarity_used"] == "bright"
    tol5 = compute_tolerance_metrics(out["mask"], gt, tol=5.0)["Tol_F1"]
    assert tol5 > 0.65

    clean = np.asarray(Image.open(REAL_DIR / "images" / "clean_01_11842_tr.png").convert("L"))
    out_clean = run_pipeline(clean, make_real_config("hybrid"))
    status = classify_quality(analyze_damage(out_clean["mask"], out_clean["skeleton"]))["status"]
    assert status == "PASS"


def test_fourier_notch_recovers_gridded_real_phone_screen():
    im = np.asarray(Image.open(REAL_DIR / "images" / "real_18_12468.jpg").convert("L"))
    gt = (np.asarray(Image.open(REAL_DIR / "masks" / "real_18_12468.png")) > 0).astype(np.uint8) * 255
    gridded = add_optical_subpixel_grid(im, grid_angle=45.0)

    cfg_on = make_real_config("hybrid")
    cfg_off = replace(cfg_on, peak_k_sigma=999.0, peak_threshold_ratio=2.0)

    f1_on = compute_tolerance_metrics(run_pipeline(gridded, cfg_on)["mask"], gt, tol=5.0)["Tol_F1"]
    f1_off = compute_tolerance_metrics(run_pipeline(gridded, cfg_off)["mask"], gt, tol=5.0)["Tol_F1"]
    assert f1_on > 0.85 and f1_on > f1_off + 0.25


def test_real_api_endpoints():
    r_list = client.get("/api/real_samples")
    assert r_list.status_code == 200
    body = r_list.json()
    assert len(body["items"]) == 30

    r_demo = client.post("/api/real_demo", data={"sample_id": "real_11_11842", "preset": "hybrid", "grid_angle": 45})
    assert r_demo.status_code == 200
    d = r_demo.json()
    assert d["meta"]["dataset"] == "Phone_Screen / MSD"
    assert "Tol_F1_5px" in d["metrics"]
    assert "ground_truth" in d["images"]
