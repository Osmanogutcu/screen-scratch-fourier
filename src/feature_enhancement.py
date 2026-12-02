import numpy as np
from src import npimg

DEFAULT_ANGLES = tuple(range(0, 180, 15))


def to_uint8(arr: np.ndarray, pct: float = 99.9) -> np.ndarray:
    """Negatifleri kirpip ust yuzdelige gore 0-255'e olcekler (tekil asiri degerlere dayanikli)."""
    arr = np.clip(arr.astype(np.float32), 0, None)
    hi = np.percentile(arr, pct)
    if hi <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(arr / hi * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- Gabor
def build_gabor_filter_bank(angles=DEFAULT_ANGLES, scales=((1.5, 5.0), (2.5, 8.0)),
                            gamma: float = 0.5, ksize: int | None = None, zero_mean: bool = True):
    """Cok olcekli / cok yonlu Gabor bankasi.

    scales: (sigma, lambda) ciftleri. zero_mean=True ile cekirdegin DC bileseni
    kaldirilir; boylece duz parlak bolgeler (glare) yanit uretmez.
    """
    filters = []
    for sigma, lambd in scales:
        k = ksize or (int(6 * sigma) | 1)
        for theta in angles:
            kernel = npimg.gabor_kernel(k, sigma, np.deg2rad(theta), lambd, gamma, 0.0).astype(np.float32)
            if zero_mean:
                kernel -= kernel.mean()
                kernel /= np.abs(kernel).sum() + 1e-8
            filters.append(kernel)
    return filters


def apply_gabor_bank(image: np.ndarray, filters: list, clip_negative: bool = True) -> np.ndarray:
    responses = npimg.fft_correlate_many(image, filters, mode="reflect")
    max_response = np.maximum.reduce(responses).astype(np.float32)
    if clip_negative:
        return to_uint8(max_response)
    return npimg.normalize_minmax(max_response)


# --------------------------------------------------------------------------- Morfoloji
def directional_tophat(image: np.ndarray, angles=(0, 45, 90, 135), length: int = 11) -> np.ndarray:
    """(Eski yontem) Yonlu white top-hat'lerin maksimumu."""
    max_tophat = np.zeros_like(image, dtype=np.uint8)
    for theta in angles:
        tophat = npimg.white_tophat(image, npimg.line_se(length, theta))
        np.maximum(max_tophat, tophat, out=max_tophat)
    return max_tophat


def directional_line_opening(image: np.ndarray, angles=DEFAULT_ANGLES, length: int = 15) -> np.ndarray:
    """Yonlu dogrusal acmalarin (opening) maksimumu.

    En az bir yonde `length` pikselden uzun olan dogrusal yapilar korunur;
    kisa/izole gurultu lekeleri ve izgara kalintisi noktalar bastirilir.
    """
    out = np.zeros_like(image)
    for theta in angles:
        np.maximum(out, npimg.opening(image, npimg.line_se(length, theta)), out=out)
    return out


# --------------------------------------------------------------------------- Hessian tabanli
def multiscale_ridge(image: np.ndarray, sigmas=(1.0, 1.5, 2.0, 3.0), method: str = "sato",
                     black_ridges: bool = True) -> np.ndarray:
    """Hessian ozdegerlerine dayali cok olcekli cizgi (ridge) filtresi (Sato).

    Ince (1 px) ve kalin cizikleri ayni anda yakalamak icin birden cok sigma kullanilir.
    """
    if method != "sato":
        raise ValueError(f"Desteklenmeyen ridge yontemi: {method!r} (yalnizca 'sato' desteklenir)")
    img = image.astype(np.float64) / 255.0
    resp = npimg.sato(img, sigmas=sigmas, black_ridges=black_ridges)
    return to_uint8(resp)


def fuse_responses(*responses: np.ndarray) -> np.ndarray:
    """Normalize yanitlarin geometrik ortalamasi: yalnizca tum dedektorlerin
    hemfikir oldugu pikseller guclu kalir (yanlis pozitifleri azaltir)."""
    acc = np.ones(responses[0].shape, dtype=np.float32)
    for r in responses:
        acc *= r.astype(np.float32) / 255.0
    return to_uint8(acc ** (1.0 / len(responses)))


def local_response_normalize(resp: np.ndarray, sigma: float = 32.0, c: float = 0.5) -> np.ndarray:
    """Yaniti yerel arka plan seviyesine boler (CFAR benzeri); izgara kalintisi olan bolgelerde esik kendiliginden yukselir."""
    e = resp.astype(np.float64)
    floor = npimg.gaussian_blur(e, sigma, mode="symmetric")
    return to_uint8(e / (floor + c * e.mean() + 1e-6))
