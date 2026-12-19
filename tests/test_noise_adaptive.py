"""Gurultu kestirimi ve gurultuye uyarlamali yontem secimi testleri."""
import numpy as np

from src import npimg
from src.pipeline import PipelineConfig, run_pipeline
from src.synthetic import generate_screen_sample


def test_immerkaer_noise_estimate_is_accurate():
    rng = np.random.default_rng(0)
    flat = np.full((256, 256), 128.0)
    for sigma in (2.0, 5.0, 10.0):
        est = npimg.estimate_noise_sigma(flat + rng.normal(0, sigma, flat.shape))
        assert abs(est - sigma) < 0.35 * sigma / 2 + 0.2, f"sigma={sigma} est={est}"


def test_adaptive_switch_on_high_noise_only():
    clean, _, _ = generate_screen_sample(size=192, seed=3, noise_sigma=3.0)
    noisy, _, _ = generate_screen_sample(size=192, seed=3, noise_sigma=12.0)
    cfg = PipelineConfig()

    low = run_pipeline(clean, cfg)["trace"]
    high = run_pipeline(noisy, cfg)["trace"]
    assert low["enhancer_used"] == "hybrid" and low["noise_sigma_est"] < cfg.noise_switch_sigma
    assert high["enhancer_used"] == "gabor" and high["noise_sigma_est"] > cfg.noise_switch_sigma

    fixed = run_pipeline(noisy, PipelineConfig(noise_adaptive=False))["trace"]
    assert fixed["enhancer_used"] == "hybrid"
