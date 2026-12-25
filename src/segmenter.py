import numpy as np
from src import npimg


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    labels, n = npimg.connected_components(mask > 0, connectivity=8)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool)
    areas = npimg.component_areas(labels, n)
    keep = areas >= min_area
    keep[0] = False
    return keep[labels]


def filter_elongated(mask: np.ndarray, min_length: float = 20.0, min_elongation: float = 3.0,
                     trace: dict | None = None) -> np.ndarray:
    """Cizik olmayan (kisa veya yuvarlak) bilesenleri eler (tamamen vektorize).

    Uzunluk icin elipsin buyuk ekseni ile iskelet uzunlugundan buyuk olani kullanilir,
    boylece egri cizikler de dogru olculur.
    """
    cleaned = remove_small_components(mask > 0, min_area=8)
    labels, n = npimg.connected_components(cleaned, connectivity=8)
    if trace is not None:
        trace["n_components_before"] = int(n)
    if n == 0:
        if trace is not None:
            trace["n_components_after_shape_filter"] = 0
        return np.zeros(mask.shape, dtype=bool)

    areas = npimg.component_areas(labels, n).astype(np.float64)
    major, minor = npimg.region_axes(labels, n)
    minor_safe = np.maximum(minor, 1.0)
    elong_ok = (major / minor_safe) >= min_elongation

    # Maskenin iskeletini bir kez hesapla ve bilesen basina iskelet uzunlugunu say
    skel = npimg.skeletonize(cleaned)
    skel_len = np.bincount(labels[skel], minlength=n + 1).astype(np.float64)

    width = areas / np.maximum(skel_len, 1.0)
    length = np.where(elong_ok, major, np.maximum(major, skel_len))
    skel_elong_ok = (length / np.maximum(width, 1.0)) >= min_elongation

    keep = (elong_ok | skel_elong_ok) & (length >= min_length)
    keep[0] = False
    if trace is not None:
        trace["n_components_after_shape_filter"] = int(keep[1:].sum())
    return keep[labels]


def segment_cracks(enhanced_image: np.ndarray, window_size: int = 25, k: float = 0.15, min_area: int = 30,
                   trace: dict | None = None) -> np.ndarray:
    """(Eski yontem) Sauvola + global Otsu kapisi + alan filtresi."""
    thresh = npimg.sauvola_threshold(enhanced_image, window=window_size, k=k)
    local_binary = enhanced_image > thresh
    otsu_val = npimg.otsu_threshold(enhanced_image)
    if trace is not None:
        trace["otsu"] = round(float(otsu_val), 3)
        trace["low_thr"] = None
        trace["high_thr"] = round(float(otsu_val), 3)
    binary = np.logical_and(local_binary, enhanced_image > otsu_val).astype(np.uint8) * 255
    cleaned = npimg.opening(binary, npimg.rect_se(2, 2))
    out = remove_small_components(cleaned, min_area)
    if trace is not None:
        _, n_after = npimg.connected_components(out, connectivity=8)
        trace["n_components_before"] = int(n_after)
        trace["n_components_after_shape_filter"] = int(n_after)
    return out.astype(np.uint8) * 255


def segment_hysteresis(enhanced_image: np.ndarray, low_k: float = 0.5, high_k: float = 1.0,
                       min_length: float = 20.0, min_elongation: float = 3.0,
                       trace: dict | None = None,
                       bg_low_sigma: float = 0.0, bg_high_sigma: float = 0.0) -> np.ndarray:
    """Histerezis esikleme + sekil filtresi.

    Esikler, yanitin Otsu degerine gore olceklenir. Seyrek cizikli gercek kamera
    goruntulerinde Otsu'nun arka plan gurultusunu bolmesini onlemek icin istege bagli
    dayanikli medyan-MAD tabani (`med + k * 1.4826 * MAD`) uygulanir.
    """
    if enhanced_image.max() == 0:
        if trace is not None:
            trace.update(otsu=0.0, low_thr=0.0, high_thr=0.0,
                         n_components_before=0, n_components_after_shape_filter=0)
        return np.zeros_like(enhanced_image, dtype=np.uint8)
    otsu = npimg.otsu_threshold(enhanced_image)
    low_thr = float(low_k * otsu)
    high_thr = float(high_k * otsu)
    if bg_low_sigma > 0.0 or bg_high_sigma > 0.0:
        med = float(np.median(enhanced_image))
        mad_sigma = 1.4826 * float(np.median(np.abs(enhanced_image.astype(np.float64) - med)))
        if bg_low_sigma > 0.0:
            low_thr = min(max(low_thr, med + bg_low_sigma * mad_sigma), 220.0)
        if bg_high_sigma > 0.0:
            high_thr = min(max(high_thr, med + bg_high_sigma * mad_sigma), 248.0)
        if trace is not None:
            trace["bg_median"] = round(med, 3)
            trace["bg_mad_sigma"] = round(mad_sigma, 3)
    if trace is not None:
        trace["otsu"] = round(float(otsu), 3)
        trace["low_thr"] = round(float(low_thr), 3)
        trace["high_thr"] = round(float(high_thr), 3)
    mask = npimg.hysteresis_threshold(enhanced_image, low_thr, high_thr)
    mask = filter_elongated(mask, min_length=min_length, min_elongation=min_elongation, trace=trace)
    return mask.astype(np.uint8) * 255


def refine_with_intensity(mask: np.ndarray, gray: np.ndarray, block: int = 15, delta: float = 2.0,
                          dilate_px: int = 1, polarity: str = "dark") -> np.ndarray:
    """Filtre yanitlari cizikten genis olur; maskeyi gercekten koyu (veya parlak) piksellere daraltir."""
    if not mask.any():
        return mask
    background = npimg.median_filter(gray, block | 1)
    if polarity == "bright":
        fg = gray.astype(np.int16) > (background.astype(np.int16) + delta)
    else:
        fg = gray.astype(np.int16) < (background.astype(np.int16) - delta)
    if dilate_px > 0:
        se = npimg.ellipse_se(2 * dilate_px + 1, 2 * dilate_px + 1)
        region = npimg.dilate(mask > 0, se)
    else:
        region = mask > 0
    refined = np.logical_and(region, fg)
    refined = remove_small_components(refined, min_area=10)
    return refined.astype(np.uint8) * 255


def max_component_contrast(mask: np.ndarray, gray: np.ndarray, block: int = 15, smooth_sigma: float = 1.0,
                           polarity: str = "dark") -> float:
    """Maskedeki bilesenlerin en yuksek ortalama "gercek" kontrastini dondurur (gri seviye).

    Koyu ciziklerde `medyan - yumusatilmis`, karanlik alan (dark-field) parlak ciziklerde
    ise `yumusatilmis - medyan` farki olculur.
    """
    lab, n = npimg.connected_components(mask > 0, connectivity=8)
    if n == 0:
        return 0.0
    g = np.asarray(gray, dtype=np.float64)
    bg = npimg.median_filter(np.asarray(gray, dtype=np.uint8), block | 1).astype(np.float64)
    sm = npimg.gaussian_blur(g, smooth_sigma)
    diff = (sm - bg) if polarity == "bright" else (bg - sm)
    flat = lab.ravel()
    sums = np.bincount(flat, weights=diff.ravel(), minlength=n + 1)
    counts = np.bincount(flat, minlength=n + 1)
    means = sums[1:] / np.maximum(counts[1:], 1)
    return float(means.max())


def extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    skeleton = npimg.skeletonize(binary_mask > 0)
    return skeleton.astype(np.uint8) * 255
