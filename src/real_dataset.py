"""Gercek karanlik alan (dark-field) telefon ekrani goruntuleri uzerine optik piksel izgarasi
ve moire girisimi bindirme yardimcisi (saf NumPy - dis kutuphane icermez)."""
import numpy as np

from src.synthetic import _grid_lines


def add_optical_subpixel_grid(
    gray: np.ndarray,
    grid_angle: float = 0.0,
    grid_step: float = 16.0,
    pedestal: float = 20.0,
) -> np.ndarray:
    """Gercek telefon ekrani cekimine aktif panel alt-piksel emisyon agi + moire ekler.

    Karanlik alan cekimlerinde ham arka plan [4..9] gri seviyede oldugundan, ters FFT salinimlarinin
    sifirda kirpilip yapay harmonik uretmemesi icin goruntu fiziksel kamera tabanina (`pedestal`)
    tasinir ve goruntunun kendi dinamik araligiyla olcekli 2B piksel izgarasi + moire eklenir.
    """
    im = np.asarray(gray, dtype=np.float64)
    h, w = im.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    theta = np.deg2rad(float(grid_angle))
    u = xx * np.cos(theta) + yy * np.sin(theta)
    v = -xx * np.sin(theta) + yy * np.cos(theta)

    dyn = float(np.percentile(im, 99.5) - np.median(im))
    amp = max(8.0, 0.90 * dyn)

    lattice = 0.55 * (_grid_lines(u, grid_step, width=1.8) + _grid_lines(v, grid_step, width=1.8))
    moire = 0.35 * amp * 0.5 * (1.0 + np.sin(2.0 * np.pi * (u * 0.85 + v * 0.25) / 28.0))

    out = pedestal + im + amp * lattice + moire
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
