import numpy as np
import cv2
from skimage.filters import threshold_sauvola, threshold_otsu, apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def filter_elongated(mask: np.ndarray, min_length: float = 20.0, min_elongation: float = 3.0) -> np.ndarray:
    """Cizik olmayan (kisa veya yuvarlak) bilesenleri eler.

    Uzunluk icin elipsin buyuk ekseni ile iskelet uzunlugundan buyuk olani kullanilir,
    boylece egri cizikler de dogru olculur.
    """
    lab = label(remove_small_components(mask > 0, min_area=8), connectivity=2)
    keep = np.zeros(lab.max() + 1, dtype=bool)
    for r in regionprops(lab):
        major = r.axis_major_length
        minor = max(r.axis_minor_length, 1.0)
        length = major
        if major / minor < min_elongation:
            # Egri cizikler icin elips yaniltici olabilir -> iskelet uzunluguna bak
            skel_len = skeletonize(r.image).sum()
            width = r.area / max(skel_len, 1)
            length = max(major, skel_len)
            if length / max(width, 1.0) < min_elongation:
                continue
        if length >= min_length:
            keep[r.label] = True
    return keep[lab]


def segment_cracks(enhanced_image: np.ndarray, window_size: int = 25, k: float = 0.15, min_area: int = 30) -> np.ndarray:
    """(Eski yontem) Sauvola + global Otsu kapisi + alan filtresi."""
    thresh = threshold_sauvola(enhanced_image, window_size=window_size, k=k)
    local_binary = enhanced_image > thresh
    otsu_val, _ = cv2.threshold(enhanced_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = np.logical_and(local_binary, enhanced_image > otsu_val).astype(np.uint8) * 255

    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, clean_kernel)
    return remove_small_components(cleaned, min_area).astype(np.uint8) * 255


def segment_hysteresis(enhanced_image: np.ndarray, low_k: float = 0.5, high_k: float = 1.0,
                       min_length: float = 20.0, min_elongation: float = 3.0) -> np.ndarray:
    """Histerezis esikleme + sekil filtresi.

    Esikler, yanitin Otsu degerine gore olceklenir. Guclu (high) piksellere bagli
    zayif (low) pikseller de korunur; boylece soluk/ince cizik parcalari kopmaz.
    """
    if enhanced_image.max() == 0:
        return np.zeros_like(enhanced_image, dtype=np.uint8)
    otsu = threshold_otsu(enhanced_image)
    mask = apply_hysteresis_threshold(enhanced_image, low_k * otsu, high_k * otsu)
    mask = filter_elongated(mask, min_length=min_length, min_elongation=min_elongation)
    return mask.astype(np.uint8) * 255


def refine_with_intensity(mask: np.ndarray, gray: np.ndarray, block: int = 15, delta: float = 2.0,
                          dilate_px: int = 1) -> np.ndarray:
    """Filtre yanitlari cizikten genis olur; maskeyi gercekten koyu olan piksellere daraltir.
    Yerel medyandan `delta` kadar koyu pikseller (biraz genisletilmis maske icinde) tutulur."""
    if not mask.any():
        return mask
    background = cv2.medianBlur(gray, block | 1)
    dark = gray.astype(np.int16) < (background.astype(np.int16) - delta)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        region = cv2.dilate(mask, k) > 0
    else:
        region = mask > 0
    return np.logical_and(region, dark).astype(np.uint8) * 255


def extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    skeleton = skeletonize(binary_mask > 0)
    return skeleton.astype(np.uint8) * 255
