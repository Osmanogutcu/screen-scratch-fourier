import numpy as np
import cv2
from scipy.ndimage import maximum_filter


def compute_fft(image_gray: np.ndarray):
    f = np.fft.fft2(image_gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    return fshift, magnitude_spectrum


def periodic_smooth_decomposition(u: np.ndarray):
    """Moisan (2011) periyodik + duzgun ayristirmasi: kenar sureksizliginden dogan spektral sizintiyi p'den ayirir."""
    u = u.astype(np.float64)
    H, W = u.shape
    v = np.zeros_like(u)
    d = u[-1, :] - u[0, :]
    v[0, :] += d
    v[-1, :] -= d
    d = u[:, -1] - u[:, 0]
    v[:, 0] += d
    v[:, -1] -= d
    q = np.arange(H)[:, None]
    r = np.arange(W)[None, :]
    den = 2 * np.cos(2 * np.pi * q / H) + 2 * np.cos(2 * np.pi * r / W) - 4
    den[0, 0] = 1.0
    S = np.fft.fft2(v) / den
    S[0, 0] = 0
    s = np.real(np.fft.ifft2(S))
    return u - s, s


def auto_detect_peaks(magnitude: np.ndarray, threshold_ratio: float = 0.70, min_distance: int = 20,
                      method: str = "adaptive", k_sigma: float = 6.0, exclude_radius: int = 15,
                      background_size: int = 9):
    """Periyodik desenlere (piksel izgarasi, moire) ait spektral tepeleri bulur.

    method="global"  : (eski) global genlik araliginin `threshold_ratio` kadarinin uzerindeki yerel maksimumlar.
    method="adaptive": spektrum, morfolojik acma ile kestirilen yerel arka plandan cikarilir (top-hat);
                       kalintinin ortalamasindan k_sigma*std kadar yuksek noktali tepeler secilir.
                       Boylece zayif capraz izgara harmonikleri de yakalanir, cizik izleri (cizgisel
                       spektral seritler) ise nokta olmadiklari icin elenir.
    method="hybrid"  : adaptif kriter ile merkezden uzak (2*exclude_radius otesi) global kriterin birlesimi;
                       adaptif kalintidan kacan cok genis/guclu temel izgara tepelerini de yakalar.
    """
    rows, cols = magnitude.shape
    cr, cc = rows // 2, cols // 2
    rr, cc_grid = np.ogrid[0:rows, 0:cols]
    dist_to_center = np.hypot(rr - cr, cc_grid - cc)
    local_max = maximum_filter(magnitude, size=min_distance) == magnitude

    if method == "global":
        thresh = np.min(magnitude) + threshold_ratio * (np.max(magnitude) - np.min(magnitude))
        detected = local_max & (magnitude > thresh)
    elif method in ("adaptive", "hybrid"):
        mag = magnitude.astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (background_size, background_size))
        residual = mag - cv2.morphologyEx(mag, cv2.MORPH_OPEN, kernel)
        mu, sd = float(residual.mean()), float(residual.std())
        cond = residual > mu + k_sigma * sd
        if method == "hybrid":
            global_thresh = np.min(mag) + threshold_ratio * (np.max(mag) - np.min(mag))
            cond = cond | ((mag > global_thresh) & (dist_to_center > 2 * exclude_radius))
        detected = local_max & cond
    else:
        raise ValueError(f"Bilinmeyen yontem: {method}")

    peaks = []
    for r, c in np.argwhere(detected & (dist_to_center > exclude_radius)):
        peaks.append((int(r), int(c)))
    return peaks


def create_gaussian_notch_mask(shape: tuple, peaks: list, d0: float = 8.0) -> np.ndarray:
    """Her tepe ve simetrigi icin Gaussian notch (bant durduran) filtre.
    Hesap yalnizca tepe cevresindeki 4*d0 yaricapli pencerede yapilir (hizli)."""
    rows, cols = shape
    mask = np.ones((rows, cols), dtype=np.float32)
    rad = int(np.ceil(4 * d0))

    targets = set()
    for pr, pc in peaks:
        targets.add((pr, pc))
        targets.add(((rows - pr) % rows, (cols - pc) % cols))

    for pr, pc in targets:
        r0, r1 = max(0, pr - rad), min(rows, pr + rad + 1)
        c0, c1 = max(0, pc - rad), min(cols, pc + rad + 1)
        vv, uu = np.mgrid[r0:r1, c0:c1]
        d2 = (vv - pr) ** 2 + (uu - pc) ** 2
        mask[r0:r1, c0:c1] *= (1.0 - np.exp(-0.5 * d2 / d0 ** 2)).astype(np.float32)
    return mask


def apply_ifft(fshift_filtered: np.ndarray) -> np.ndarray:
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.real(np.fft.ifft2(f_ishift))
    return cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def iterative_notch(fshift: np.ndarray, magnitude: np.ndarray, iterations: int = 3, d0: float = 3.0,
                    **peak_kwargs):
    """Yinelemeli notch filtreleme.

    Frekansi FFT izgarasina tam oturmayan periyodik desenler (orn. moire) enerjisini komsu
    hucrelere sizdirir; tek gecislik dar notch yalnizca merkezi siler. Her turda filtrelenmis
    spektrum yeniden taranir ve kalan tepeler de bastirilir. Zaten bastirilmis bolgeler,
    sahte komsu tepeler uretmemesi icin yerel arka plan degeriyle doldurulur.
    """
    bg_size = peak_kwargs.get("background_size", 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bg_size, bg_size))
    background = cv2.morphologyEx(magnitude.astype(np.float32), cv2.MORPH_OPEN, kernel)

    notch = np.ones(magnitude.shape, dtype=np.float32)
    all_peaks, mag = [], magnitude
    for _ in range(max(1, iterations)):
        peaks = auto_detect_peaks(mag, **peak_kwargs)
        if not peaks:
            break
        all_peaks += peaks
        notch *= create_gaussian_notch_mask(magnitude.shape, peaks, d0=d0)
        mag = 20 * np.log(np.abs(fshift * notch) + 1e-8)
        suppressed = notch < 0.5
        mag[suppressed] = background[suppressed]
    return all_peaks, notch
