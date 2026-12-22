"""Gorsellestirme yardimcilari (main.py ve web sunucusu arasinda paylasilir, %100 saf NumPy)."""
import numpy as np

# 17 kontrol noktasindan dogrusal ara degerlemeli saf NumPy renk haritalari (Matplotlib bagimliligi yok)
_COLORMAP_STOPS = {
    "inferno": np.array([
        [0, 0, 4], [11, 7, 36], [33, 12, 74], [61, 9, 101], [87, 16, 110],
        [113, 25, 110], [138, 34, 106], [163, 44, 97], [188, 55, 84], [208, 69, 69],
        [227, 89, 51], [241, 113, 31], [249, 140, 10], [252, 170, 15], [249, 201, 50],
        [242, 232, 101], [252, 255, 164],
    ], dtype=np.float64),
    "viridis": np.array([
        [68, 1, 84], [72, 24, 106], [71, 45, 123], [66, 64, 134], [59, 82, 139],
        [51, 99, 141], [44, 114, 142], [38, 130, 142], [33, 145, 140], [31, 159, 136],
        [39, 173, 129], [61, 188, 116], [92, 200, 99], [129, 211, 77], [170, 220, 50],
        [213, 226, 26], [253, 231, 37],
    ], dtype=np.float64),
    "magma": np.array([
        [0, 0, 4], [10, 8, 34], [29, 17, 71], [54, 16, 107], [81, 18, 124],
        [106, 28, 129], [131, 38, 129], [156, 46, 127], [183, 55, 121], [207, 64, 112],
        [229, 80, 100], [244, 105, 92], [251, 135, 97], [254, 165, 113], [254, 194, 135],
        [253, 224, 161], [252, 253, 191],
    ], dtype=np.float64),
}
_LUT_CACHE: dict[str, np.ndarray] = {}


def _get_lut(name: str) -> np.ndarray:
    if name not in _LUT_CACHE:
        if name == "gray":
            x = np.arange(256, dtype=np.uint8)
            _LUT_CACHE[name] = np.stack([x, x, x], axis=-1)
        elif name in _COLORMAP_STOPS:
            stops = _COLORMAP_STOPS[name]
            xp = np.linspace(0.0, 255.0, len(stops))
            x = np.arange(256, dtype=np.float64)
            _LUT_CACHE[name] = np.stack([np.interp(x, xp, stops[:, c]) for c in range(3)], axis=-1).round().astype(np.uint8)
        else:
            raise ValueError(f"Desteklenmeyen renk haritasi: {name!r}")
    return _LUT_CACHE[name]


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
    """uint8 gri haritayi saf NumPy LUT tablosuyla RGB uint8'e cevirir."""
    return _get_lut(name)[np.asarray(gray_u8, dtype=np.uint8)]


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
