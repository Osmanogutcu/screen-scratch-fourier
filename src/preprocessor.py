import numpy as np
import cv2


def homomorphic_filter(image: np.ndarray, gamma_l: float = 0.5, gamma_h: float = 1.5, c: float = 1.0,
                       d0: float = 30.0, pad: int = 32) -> np.ndarray:
    """Homomorfik filtre: log alaninda dusuk frekansli aydinlatmayi bastirir, yansimayi (detayi) yukseltir.

    `pad` piksellik yansitmali dolgu, FFT'nin periyodik sinir varsayimindan dogan
    kenar artefaktlarini (goruntu kenarlarinda parlak/koyu seritler) onler.
    """
    img_float = np.float64(image) + 1.0
    if pad > 0:
        img_float = cv2.copyMakeBorder(img_float, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    img_log = np.log(img_float)

    rows, cols = img_log.shape
    u = np.fft.fftfreq(rows) * rows
    v = np.fft.fftfreq(cols) * cols
    v_grid, u_grid = np.meshgrid(v, u)
    d_sq = u_grid ** 2 + v_grid ** 2

    h = (gamma_h - gamma_l) * (1 - np.exp(-c * (d_sq / (d0 ** 2 + 1e-8)))) + gamma_l

    img_back = np.real(np.fft.ifft2(np.fft.fft2(img_log) * h))
    img_exp = np.exp(img_back) - 1.0
    if pad > 0:
        img_exp = img_exp[pad:-pad, pad:-pad]

    return cv2.normalize(img_exp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
