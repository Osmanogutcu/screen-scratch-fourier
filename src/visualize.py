"""Gorsellestirme yardimcilari (main.py ve web sunucusu arasinda paylasilir, saf NumPy)."""
import numpy as np

# "inferno" renk haritasinin 9 sabit noktasi (RGB); aradeger NumPy ile dogrusal alinir.
# matplotlib.colormaps["inferno"] ile ortalama mutlak fark ~2.3/255 (gorsel olarak ayni).
_INFERNO_ANCHORS = np.array([(0, 0, 4), (31, 12, 72), (85, 15, 109), (136, 34, 106), (186, 54, 85),
                             (227, 89, 51), (249, 142, 9), (249, 201, 50), (252, 255, 164)], dtype=np.float64)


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
    """uint8 gri haritayi renk haritasiyla RGB uint8'e cevirir (yalniz NumPy; desteklenen ad: "inferno")."""
    if name != "inferno":
        raise ValueError(f"Desteklenmeyen renk haritasi: {name}")
    xs = np.linspace(0.0, 1.0, len(_INFERNO_ANCHORS))
    t = np.linspace(0.0, 1.0, 256)
    lut = np.stack([np.interp(t, xs, _INFERNO_ANCHORS[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)
    return lut[np.asarray(gray_u8, dtype=np.uint8)]


def annotate_fft_peaks(mag_u8: np.ndarray, peaks: list, radius: int = 7) -> np.ndarray:
    """FFT genlik spektrumu uzerinde tespit edilen periyodik tepeleri ve simetriklerini halkalarla isaretler."""
    g = np.asarray(mag_u8, dtype=np.uint8)
    H, W = g.shape
    rgb = np.stack([g, g, g], axis=-1)
    if not peaks:
        return rgb

    targets = set()
    for pr, pc in peaks:
        targets.add((int(pr), int(pc)))
        targets.add(((H - int(pr)) % H, (W - int(pc)) % W))

    r_in = max(radius - 1.4, 1.0)
    r_out = radius + 0.6
    for pr, pc in targets:
        r0, r1 = max(0, pr - radius - 1), min(H, pr + radius + 2)
        c0, c1 = max(0, pc - radius - 1), min(W, pc + radius + 2)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        d = np.hypot(yy - pr, xx - pc)
        ring = (d >= r_in) & (d <= r_out)
        rgb[r0:r1, c0:c1][ring] = (56, 189, 248)  # parlak camgobegi halka
        rgb[pr, pc] = (248, 113, 113)            # merkez nokta kirmizi
    return rgb
