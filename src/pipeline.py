"""Uctan uca cizik tespit hatti ve yapilandirmasi (saf NumPy)."""
from dataclasses import dataclass, asdict, replace
import time

import numpy as np

from src import npimg, npfft
from src.preprocessor import homomorphic_filter
from src.fourier_filter import (compute_fft, auto_detect_peaks, create_gaussian_notch_mask,
                                iterative_notch, periodic_smooth_decomposition)
from src.feature_enhancement import (DEFAULT_ANGLES, build_gabor_filter_bank, apply_gabor_bank,
                                     directional_tophat, directional_line_opening, multiscale_ridge,
                                     fuse_responses, local_response_normalize)
from src.segmenter import (segment_cracks, segment_hysteresis, refine_with_intensity,
                           filter_by_contrast_snr, extract_skeleton)


@dataclass
class PipelineConfig:
    # Fourier
    peak_method: str = "hybrid"
    peak_threshold_ratio: float = 0.70   # "global" ve "hybrid" yontemleri
    peak_k_sigma: float = 4.0            # "adaptive" ve "hybrid" yontemleri
    peak_min_distance: int = 20
    notch_d0: float = 4.0
    notch_iterations: int = 3
    notch_before_homomorphic: bool = True
    use_psd: bool = True
    psd_smooth_sigma: float = 8.0
    homomorphic_pad: int = 32
    # Iyilestirme: "legacy" | "gabor" | "ridge" | "hybrid"
    enhancer: str = "hybrid"
    gabor_angles: tuple = DEFAULT_ANGLES
    gabor_scales: tuple = ((1.5, 5.0), (2.5, 8.0))
    gabor_zero_mean: bool = True
    line_length: int = 15
    ridge_sigmas: tuple = (1.0, 1.5, 2.0, 3.0)
    ridge_method: str = "sato"
    response_norm_sigma: float = 32.0    # 0 = kapali
    response_norm_c: float = 0.5
    # Gurultuye uyarlamali yontem secimi (Immerkaer kestirimi): sigma_est > esik ise Sato devre disi
    noise_adaptive: bool = True
    noise_switch_sigma: float = 7.5
    noise_prefilter_sigma: float = 1.0   # yalniz gurultulu modda uygulanir (0 = kapali)
    # Segmentasyon: "sauvola" | "hysteresis"
    segmenter: str = "hysteresis"
    low_k: float = 0.65
    high_k: float = 1.4
    min_length: float = 15.0
    min_elongation: float = 3.0
    refine: bool = True
    refine_block: int = 15
    refine_delta: float = 4.0
    min_contrast: float = 9.5            # fiziksel kararma tabani (0 = kapali)
    snr_k: float = 1.9                   # bilesen kararma / gurultu sigma esigi (0 = kapali)

    def to_dict(self) -> dict:
        return asdict(self)


# Projenin ilk surumu (karsilastirma icin)
LEGACY_CONFIG = PipelineConfig(
    peak_method="global", notch_d0=8.0, notch_iterations=1, notch_before_homomorphic=False,
    use_psd=False, homomorphic_pad=0, enhancer="legacy", gabor_angles=(0, 45, 90, 135),
    gabor_scales=((3.0, 10.0),), gabor_zero_mean=False, line_length=9,
    response_norm_sigma=0.0, segmenter="sauvola", refine=False, min_contrast=0.0, snr_k=0.0,
)

PRESETS = {
    "legacy": LEGACY_CONFIG,
    "gabor": PipelineConfig(enhancer="gabor"),
    "ridge": PipelineConfig(enhancer="ridge"),
    "hybrid": PipelineConfig(enhancer="hybrid"),
}


def enhance(spatial_restored: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    # Cizikler koyu; Gabor (psi=0) ve morfoloji parlak yapilara yanit verdigi icin ters cevrilir
    inverted = (255 - spatial_restored).astype(np.uint8)

    if cfg.enhancer == "legacy":
        bank = build_gabor_filter_bank(cfg.gabor_angles, cfg.gabor_scales, ksize=21, zero_mean=False)
        return directional_tophat(apply_gabor_bank(inverted, bank, clip_negative=False), length=cfg.line_length)

    responses = []
    if cfg.enhancer in ("gabor", "hybrid"):
        bank = build_gabor_filter_bank(cfg.gabor_angles, cfg.gabor_scales, zero_mean=cfg.gabor_zero_mean)
        gabor = apply_gabor_bank(inverted, bank)
        responses.append(directional_line_opening(gabor, cfg.gabor_angles, cfg.line_length))
    if cfg.enhancer in ("ridge", "hybrid"):
        responses.append(multiscale_ridge(spatial_restored, cfg.ridge_sigmas, cfg.ridge_method, black_ridges=True))
    if not responses:
        raise ValueError(f"Bilinmeyen enhancer: {cfg.enhancer}")

    resp = responses[0] if len(responses) == 1 else fuse_responses(*responses)
    if cfg.response_norm_sigma > 0:
        resp = local_response_normalize(resp, cfg.response_norm_sigma, cfg.response_norm_c)
    return resp


def segment(enhanced: np.ndarray, spatial_restored: np.ndarray, cfg: PipelineConfig,
            trace: dict | None = None, reference_gray: np.ndarray | None = None,
            noise_sigma: float = 0.0) -> np.ndarray:
    if cfg.segmenter == "sauvola":
        mask = segment_cracks(enhanced, window_size=25, k=0.15, trace=trace)
    elif cfg.segmenter == "hysteresis":
        mask = segment_hysteresis(enhanced, cfg.low_k, cfg.high_k, cfg.min_length, cfg.min_elongation, trace=trace)
    else:
        raise ValueError(f"Bilinmeyen segmenter: {cfg.segmenter}")
    if cfg.refine:
        mask = refine_with_intensity(mask, spatial_restored, cfg.refine_block, cfg.refine_delta)
    if (cfg.min_contrast > 0 or cfg.snr_k > 0) and reference_gray is not None:
        mask = filter_by_contrast_snr(mask, reference_gray, noise_sigma, cfg.refine_block,
                                      cfg.min_contrast, cfg.snr_k, trace=trace)
    return mask


def _fourier_clean(x_float: np.ndarray, cfg: PipelineConfig):
    if cfg.use_psd:
        p, s = periodic_smooth_decomposition(x_float)
        if cfg.psd_smooth_sigma > 0:
            s = npimg.gaussian_blur(s, cfg.psd_smooth_sigma, mode="symmetric")
    else:
        p, s = x_float, 0.0

    fshift, magnitude = compute_fft(p)
    peak_kwargs = dict(threshold_ratio=cfg.peak_threshold_ratio, min_distance=cfg.peak_min_distance,
                       method=cfg.peak_method, k_sigma=cfg.peak_k_sigma)
    if cfg.notch_iterations > 1:
        peaks, notch = iterative_notch(fshift, magnitude, cfg.notch_iterations, cfg.notch_d0, **peak_kwargs)
    else:
        peaks = auto_detect_peaks(magnitude, **peak_kwargs)
        notch = create_gaussian_notch_mask(p.shape, peaks, d0=cfg.notch_d0)
    cleaned = np.real(npfft.ifft2(npfft.ifftshift(fshift * notch))) + s
    return cleaned, magnitude, peaks, notch


def run_pipeline(raw_img: np.ndarray, cfg: PipelineConfig | None = None) -> dict:
    """Tum hatti calistirir; ara ciktilari, hesap izini ve adim surelerini dondurur."""
    cfg = cfg or PipelineConfig()
    timings = {}
    t0 = time.perf_counter()

    if raw_img.ndim == 3:
        raw_img = npimg.rgb_to_gray(raw_img)

    if cfg.notch_before_homomorphic:
        t = time.perf_counter()
        cleaned, magnitude, peaks, notch = _fourier_clean(raw_img.astype(np.float64), cfg)
        notched = np.clip(cleaned, 0, 255).astype(np.uint8)
        timings["fourier"] = time.perf_counter() - t

        t = time.perf_counter()
        homo = homomorphic_filter(notched, pad=cfg.homomorphic_pad)
        restored = homo
        timings["homomorphic"] = time.perf_counter() - t
    else:
        t = time.perf_counter()
        homo = homomorphic_filter(raw_img, pad=cfg.homomorphic_pad)
        timings["homomorphic"] = time.perf_counter() - t

        t = time.perf_counter()
        cleaned, magnitude, peaks, notch = _fourier_clean(homo.astype(np.float64), cfg)
        restored = npimg.normalize_minmax(cleaned)
        notched = restored
        timings["fourier"] = time.perf_counter() - t

    sigma_est = npimg.estimate_noise_sigma(notched)
    enh_cfg, enh_input = cfg, restored
    if cfg.noise_adaptive and cfg.enhancer in ("hybrid", "ridge") and sigma_est > cfg.noise_switch_sigma:
        # Yuksek gurultuda 2. turev tabanli Sato gurultuyu buyutur -> yalniz Gabor kullan
        enh_cfg = replace(cfg, enhancer="gabor")
        if cfg.noise_prefilter_sigma > 0:
            enh_input = np.clip(npimg.gaussian_blur(restored, cfg.noise_prefilter_sigma), 0, 255).astype(np.uint8)

    t = time.perf_counter()
    enhanced = enhance(enh_input, enh_cfg)
    timings["enhance"] = time.perf_counter() - t

    seg_trace: dict = {}
    t = time.perf_counter()
    mask = segment(enhanced, restored, cfg, trace=seg_trace, reference_gray=notched, noise_sigma=sigma_est)
    skeleton = extract_skeleton(mask)
    timings["segment"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0

    trace = {
        "peaks": [[int(r), int(c)] for r, c in peaks],
        "n_peaks": len(peaks),
        "notch_d0": float(cfg.notch_d0),
        "otsu": seg_trace.get("otsu"),
        "low_thr": seg_trace.get("low_thr"),
        "high_thr": seg_trace.get("high_thr"),
        "n_components_before": seg_trace.get("n_components_before"),
        "n_components_after_shape_filter": seg_trace.get("n_components_after_shape_filter"),
        "n_components_after_snr": seg_trace.get("n_components_after_snr"),
        "contrast_snr_thr": seg_trace.get("contrast_snr_thr"),
        "refine_delta": float(cfg.refine_delta) if cfg.refine else None,
        "noise_sigma_est": round(float(sigma_est), 2),
        "enhancer_used": enh_cfg.enhancer,
        "timings": {k: round(float(v), 4) for k, v in timings.items()},
    }

    return {
        "gray": raw_img, "notched": notched, "homomorphic": homo, "magnitude": magnitude,
        "peaks": peaks, "notch_mask": notch, "restored": restored, "enhanced": enhanced,
        "mask": mask, "skeleton": skeleton, "timings": timings, "trace": trace,
    }


__all__ = ["PipelineConfig", "LEGACY_CONFIG", "PRESETS", "run_pipeline", "enhance", "segment", "replace"]
