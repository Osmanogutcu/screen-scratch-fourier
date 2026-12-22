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
                       trace: dict | None = None) -> np.ndarray:
    """Histerezis esikleme + sekil filtresi.

    Esikler, yanitin Otsu degerine gore olceklenir. Guclu (high) piksellere bagli
    zayif (low) pikseller de korunur; boylece soluk/ince cizik parcalari kopmaz.
    """
    if enhanced_image.max() == 0:
        if trace is not None:
            trace.update(otsu=0.0, low_thr=0.0, high_thr=0.0,
                         n_components_before=0, n_components_after_shape_filter=0)
        return np.zeros_like(enhanced_image, dtype=np.uint8)
    otsu = npimg.otsu_threshold(enhanced_image)
    low_thr = low_k * otsu
    high_thr = high_k * otsu
    if trace is not None:
        trace["otsu"] = round(float(otsu), 3)
        trace["low_thr"] = round(float(low_thr), 3)
        trace["high_thr"] = round(float(high_thr), 3)
    mask = npimg.hysteresis_threshold(enhanced_image, low_thr, high_thr)
    mask = filter_elongated(mask, min_length=min_length, min_elongation=min_elongation, trace=trace)
    return mask.astype(np.uint8) * 255


def refine_with_intensity(mask: np.ndarray, gray: np.ndarray, block: int = 15, delta: float = 2.0,
                          dilate_px: int = 1) -> np.ndarray:
    """Filtre yanitlari cizikten genis olur; maskeyi gercekten koyu olan piksellere daraltir.
    Yerel medyandan `delta` kadar koyu pikseller (biraz genisletilmis maske icinde) tutulur."""
    if not mask.any():
        return mask
    background = npimg.median_filter(gray, block | 1)
    dark = gray.astype(np.int16) < (background.astype(np.int16) - delta)
    if dilate_px > 0:
        se = npimg.ellipse_se(2 * dilate_px + 1, 2 * dilate_px + 1)
        region = npimg.dilate(mask > 0, se)
    else:
        region = mask > 0
    refined = np.logical_and(region, dark)
    refined = remove_small_components(refined, min_area=10)
    return refined.astype(np.uint8) * 255


def filter_by_contrast_snr(mask: np.ndarray, reference_gray: np.ndarray, noise_sigma: float,
                           block: int = 15, min_contrast: float = 9.5, snr_k: float = 1.9,
                           trace: dict | None = None) -> np.ndarray:
    """Fiziksel kontrast-gurultu orani (SNR) suzgeci (ciziksiz ekran yanlis alarm kapisi).

    Homomorfik ve Otsu adimlari goreli olcekleme yaptigindan, ciziksiz ekranlarda arka plan
    gurultusu [0, 255] araligina gerilip sahte bilesenler uretebilir. Her aday bilesenin
    Notch sonrasi fiziksel gri ton goruntusundeki yerel medyan kararmasi olculur; ortalama
    kararmasi `max(min_contrast, snr_k * noise_sigma)` altinda kalan bilesenler elenir.
    """
    thr = float(max(min_contrast, snr_k * noise_sigma))
    if thr <= 0.0:
        return mask
    if not mask.any():
        if trace is not None:
            trace["contrast_snr_thr"] = round(thr, 2)
            trace["n_components_after_snr"] = 0
        return mask
    dip = npimg.median_filter(reference_gray, block | 1).astype(np.float32) - reference_gray.astype(np.float32)
    labels, n = npimg.connected_components(mask > 0, connectivity=8)
    if n == 0:
        if trace is not None:
            trace["contrast_snr_thr"] = round(thr, 2)
            trace["n_components_after_snr"] = 0
        return mask
    areas = np.bincount(labels.ravel(), minlength=n + 1).astype(np.float64)
    means = np.bincount(labels.ravel(), weights=dip.ravel(), minlength=n + 1) / np.maximum(areas, 1.0)
    keep = means >= thr
    keep[0] = False
    if trace is not None:
        trace["contrast_snr_thr"] = round(thr, 2)
        trace["n_components_after_snr"] = int(keep[1:].sum())
    return (keep[labels]).astype(np.uint8) * 255


def extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    skeleton = npimg.skeletonize(binary_mask > 0)
    return skeleton.astype(np.uint8) * 255
