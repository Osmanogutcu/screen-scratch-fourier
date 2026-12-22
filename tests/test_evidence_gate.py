"""Cizik-kaniti kapisi testleri: ciziksiz goruntu PASS, cizikli goruntu etkilenmez, Legacy degismez."""
from dataclasses import replace

from src.evaluator import analyze_damage, classify_quality, compute_tolerance_metrics
from src.pipeline import LEGACY_CONFIG, PRESETS, run_pipeline
from src.synthetic import generate_screen_sample


def _status(out):
    return classify_quality(analyze_damage(out["mask"], out["skeleton"]))["status"]


def test_scratch_free_images_pass():
    for seed, angle in ((1000, 0.0), (1003, 45.0)):
        img, gt, _ = generate_screen_sample(seed=seed, grid_angle=angle, n_scratches=0, n_faint=0)
        assert gt.sum() == 0
        out = run_pipeline(img, PRESETS["hybrid"])
        assert out["trace"]["evidence_gate_applied"] is True
        assert out["trace"]["evidence_contrast"] < PRESETS["hybrid"].min_evidence_contrast
        assert _status(out) == "PASS"


def test_gate_off_reproduces_false_alarm():
    """Kapi kapaliyken ayni goruntu FAIL verir (kapinin gercekten is gordugunu kanitlar)."""
    img, _, _ = generate_screen_sample(seed=1000, grid_angle=0.0, n_scratches=0, n_faint=0)
    out = run_pipeline(img, replace(PRESETS["hybrid"], min_evidence_contrast=0.0))
    assert _status(out) == "FAIL"


def test_scratched_image_is_not_gated():
    img, gt, _ = generate_screen_sample(seed=1000, grid_angle=0.0)
    on = run_pipeline(img, PRESETS["hybrid"])
    off = run_pipeline(img, replace(PRESETS["hybrid"], min_evidence_contrast=0.0))
    assert on["trace"]["evidence_contrast"] >= PRESETS["hybrid"].min_evidence_contrast
    assert (on["mask"] == off["mask"]).all()
    assert compute_tolerance_metrics(on["mask"], gt)["Tol_F1"] > 0.9


def test_legacy_baseline_unchanged_by_gate():
    assert LEGACY_CONFIG.min_evidence_contrast == 0.0
    img, _, _ = generate_screen_sample(seed=1000, grid_angle=0.0)
    assert run_pipeline(img, LEGACY_CONFIG)["trace"]["evidence_gate_applied"] is False
