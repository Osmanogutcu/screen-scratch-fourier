"""Ciziksiz (temiz) ekran goruntulerinde yanlis alarm (false positive) bagisikligi testleri."""
import numpy as np

from src.evaluator import analyze_damage, classify_quality, compute_tolerance_metrics
from src.pipeline import PRESETS, run_pipeline
from src.synthetic import generate_screen_sample


def test_scratch_free_screens_pass_across_angles_and_noise():
    """Izgara acisi (0, 12, 45) ve yuksek gurultu (sigma=10) altinda ciziksiz ekranlar PASS almalidir."""
    cases = [
        generate_screen_sample(size=256, seed=2000, grid_angle=0.0, n_scratches=0, n_faint=0)[0],
        generate_screen_sample(size=256, seed=2001, grid_angle=12.0, n_scratches=0, n_faint=0)[0],
        generate_screen_sample(size=256, seed=2002, grid_angle=45.0, n_scratches=0, n_faint=0)[0],
        generate_screen_sample(size=256, seed=2003, grid_angle=45.0, n_scratches=0, n_faint=0, noise_sigma=10.0)[0],
        np.full((256, 256), 175, dtype=np.uint8),
    ]
    for img in cases:
        out = run_pipeline(img, PRESETS["hybrid"])
        dmg = analyze_damage(out["mask"], out["skeleton"])
        qual = classify_quality(dmg)
        assert qual["status"] == "PASS", f"Temiz ekran FAIL/WARN verdi: {dmg}, trace={out['trace']}"


def test_scratched_screen_still_detected_accurately():
    """Kontrast-SNR suzgeci gercek cizikleri (45 derece acili izgara dahil) korumalidir."""
    img, gt, _ = generate_screen_sample(size=256, seed=2010, grid_angle=45.0)
    out = run_pipeline(img, PRESETS["hybrid"])
    tol = compute_tolerance_metrics(out["mask"], gt, tol=2.0)
    assert tol["Tol_F1"] > 0.85
