"""Gercekci sentetik ekran cizigi numunesi ureteci (saf NumPy).

Uretilen numunede su bozucu etkiler bulunur:
  * Piksel izgarasi (istege bagli acili) -> FFT'de periyodik tepeler
  * Moire deseni (dusuk genlikli sinuzoidal girisim)
  * Duzensiz aydinlatma, parlama (glare) ve vinyet
  * Kamera bulaniklik (PSF) ve sensor gurultusu
Cizikler kubik Bezier egrileri olarak, degisken kalinlik ve kontrastla cizilir.
"""
import numpy as np
from src import npimg


def _bezier_curve(rng: np.random.Generator, size: int, margin: int = 30,
                  curvature: float = 0.25, n: int = 200) -> np.ndarray:
    p0 = rng.uniform(margin, size - margin, 2)
    length = rng.uniform(0.2, 0.65) * size
    ang = rng.uniform(0, np.pi * 2)
    p3 = np.clip(p0 + length * np.array([np.cos(ang), np.sin(ang)]), margin, size - margin)

    d = p3 - p0
    normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-8)
    p1 = p0 + d / 3 + normal * rng.normal(0, curvature * length)
    p2 = p0 + 2 * d / 3 + normal * rng.normal(0, curvature * length)

    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3


def _draw_scratch(depth: np.ndarray, gt: np.ndarray, pts: np.ndarray,
                  rng: np.random.Generator, faint: bool) -> None:
    layer = np.zeros_like(depth)
    n = len(pts)
    t = np.linspace(0, 1, n)

    base_thick = int(rng.choice([1, 1, 2, 2, 3]))
    thick = np.clip(np.round(base_thick + 0.8 * np.sin(rng.uniform(0, 2 * np.pi) + 2 * np.pi * rng.uniform(0.5, 2) * t)), 1, 4).astype(int)

    c_lo, c_hi = (25, 45) if faint else (50, 100)
    contrast = rng.uniform(c_lo, c_hi) * (0.7 + 0.3 * np.sin(rng.uniform(0, 2 * np.pi) + 2 * np.pi * rng.uniform(0.5, 3) * t))

    ipts = np.round(pts).astype(int)
    for i in range(n - 1):
        p, q = (int(ipts[i, 0]), int(ipts[i, 1])), (int(ipts[i + 1, 0]), int(ipts[i + 1, 1]))
        npimg.draw_line(layer, p, q, int(contrast[i]), int(thick[i]), antialias=True)
        npimg.draw_line(gt, p, q, 255, int(thick[i]), antialias=False)

    np.maximum(depth, layer, out=depth)


def _grid_lines(coord: np.ndarray, step: float, width: float = 0.6) -> np.ndarray:
    m = np.mod(coord, step)
    dist = np.minimum(m, step - m)
    return np.exp(-0.5 * (dist / width) ** 2)


def generate_screen_sample(size: int = 512, grid_step: float = 16.0, grid_angle: float = 0.0,
                           grid_depth: float = 45.0, n_scratches: int = 5, n_faint: int = 2,
                           moire: bool = True, glare: bool = True, noise_sigma: float | None = None,
                           blur_sigma: float = 0.6, seed: int | None = None):
    """Sentetik ekran goruntusu ve Ground Truth maskesi uretir.

    Returns:
        image (uint8), gt_mask (uint8, 0/255), meta (dict)
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    # Duzensiz aydinlatma
    ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
    base = 140 + 60 * np.sin(x / 80.0 + ph1) + 40 * np.cos(y / 100.0 + ph2)

    # Parlama (glare)
    if glare:
        cx, cy = rng.uniform(0.2, 0.8, 2) * size
        s = rng.uniform(0.12, 0.25) * size
        base += rng.uniform(40, 80) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))

    # Vinyet
    r2 = ((x - size / 2) ** 2 + (y - size / 2) ** 2) / (size / 2) ** 2
    base *= 1.0 - 0.15 * r2

    # Piksel izgarasi (acili olabilir)
    th = np.deg2rad(grid_angle)
    u = x * np.cos(th) + y * np.sin(th)
    v = -x * np.sin(th) + y * np.cos(th)
    grid = np.maximum(_grid_lines(u, grid_step), _grid_lines(v, grid_step))
    base -= grid_depth * grid

    # Moire
    moire_freq = None
    if moire:
        f = rng.uniform(1 / 40, 1 / 20)
        a = rng.uniform(0, np.pi)
        moire_freq = (float(f * np.cos(a)), float(f * np.sin(a)))
        base += rng.uniform(6, 12) * np.sin(2 * np.pi * (x * moire_freq[0] + y * moire_freq[1]))

    # Cizikler
    depth = np.zeros((size, size), dtype=np.uint8)
    gt_mask = np.zeros((size, size), dtype=np.uint8)
    for i in range(n_scratches + n_faint):
        pts = _bezier_curve(rng, size)
        _draw_scratch(depth, gt_mask, pts, rng, faint=i >= n_scratches)

    sample = base - depth.astype(np.float32)

    if blur_sigma > 0:
        sample = npimg.gaussian_blur(sample, blur_sigma, mode="symmetric").astype(np.float32)

    if noise_sigma is None:
        noise_sigma = float(rng.uniform(2, 6))
    sample += rng.normal(0, noise_sigma, (size, size)).astype(np.float32)

    image = np.clip(sample, 0, 255).astype(np.uint8)
    meta = {
        "seed": seed, "grid_step": grid_step, "grid_angle": grid_angle,
        "n_scratches": n_scratches, "n_faint": n_faint,
        "noise_sigma": round(noise_sigma, 2), "moire_freq": moire_freq,
    }
    return image, gt_mask, meta


def generate_legacy_sample(size: int = 512, grid_step: int = 16, seed: int | None = None):
    """Projenin ilk surumundeki basit test numunesi (geriye uyumluluk / karsilastirma icin)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    base = (140 + 60 * np.sin(x / 80.0) + 40 * np.cos(y / 100.0)).astype(np.float32)
    base[::grid_step, :] -= 45
    base[:, ::grid_step] -= 45

    gt_mask = np.zeros((size, size), dtype=np.uint8)
    npimg.draw_line(gt_mask, (80, 120), (360, 240), 255, 2)
    npimg.draw_line(gt_mask, (210, 400), (430, 370), 255, 2)
    npimg.draw_line(gt_mask, (150, 250), (190, 380), 255, 1)

    sample = np.where(gt_mask > 0, base - 90, base)
    noisy = np.clip(sample + rng.normal(0, 3, (size, size)), 0, 255).astype(np.uint8)
    return noisy, gt_mask
