"""Gorsellestirme yardimcilari (main.py ve web sunucusu arasinda paylasilir)."""
import numpy as np
from matplotlib import colormaps


def error_overlay(gray: np.ndarray, pred: np.ndarray, gt: np.ndarray | None = None) -> np.ndarray:
    """RGB overlay. GT varsa: yesil=TP, kirmizi=FP, mavi=FN; yoksa tespitler kirmizi."""
    g8 = gray.astype(np.uint8)
    rgb = np.stack([g8, g8, g8], axis=-1)
    p = pred > 0
    if gt is None:
        rgb[p] = (255, 0, 0)
        return rgb
    g = gt > 0
    rgb[p & g] = (0, 220, 0)
    rgb[p & ~g] = (255, 0, 0)
    rgb[~p & g] = (0, 120, 255)
    return rgb


def apply_colormap(gray_u8: np.ndarray, name: str = "inferno") -> np.ndarray:
    """uint8 gri haritayi matplotlib renk haritasiyla RGB uint8'e cevirir."""
    lut = (colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0).round().astype(np.uint8)
    return lut[np.asarray(gray_u8, dtype=np.uint8)]
