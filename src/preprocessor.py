import numpy as np
from src import npimg, npfft


def homomorphic_filter(image: np.ndarray, gamma_l: float = 0.5, gamma_h: float = 1.5, c: float = 1.0,
                       d0: float = 30.0, pad: int = 32) -> np.ndarray:
    """Homomorfik filtre: log alaninda dusuk frekansli aydinlatmayi bastirir, yansimayi (detayi) yukseltir.

    `pad` piksellik yansitmali dolgu (ve Cooley-Tukey radix-2 hizi icin 2'nin kuvvetine tamamlama),
    FFT'nin periyodik sinir varsayimindan dogan kenar artefaktlarini onler.
    """
    img_float = np.float64(image) + 1.0
    h0, w0 = img_float.shape
    py_top = py_bot = px_left = px_right = 0
    if pad > 0:
        H = npfft.next_pow2(h0 + 2 * pad)
        W = npfft.next_pow2(w0 + 2 * pad)
        py_top = (H - h0) // 2
        py_bot = H - h0 - py_top
        px_left = (W - w0) // 2
        px_right = W - w0 - px_left
        img_float = npimg.pad(img_float, ((py_top, py_bot), (px_left, px_right)), mode="reflect")
    img_log = np.log(img_float)

    rows, cols = img_log.shape
    u = npfft.fftfreq(rows) * rows
    v = npfft.fftfreq(cols) * cols
    v_grid, u_grid = np.meshgrid(v, u)
    d_sq = u_grid ** 2 + v_grid ** 2

    # d0, orijinal goruntu olcegine gore olceklenir (dolgu boyutu frekans adimini kucultur)
    d0_r = d0 * (rows / float(h0))
    d0_c = d0 * (cols / float(w0))
    norm_d_sq = (u_grid / (d0_r + 1e-8)) ** 2 + (v_grid / (d0_c + 1e-8)) ** 2
    h = (gamma_h - gamma_l) * (1 - np.exp(-c * norm_d_sq)) + gamma_l

    img_back = np.real(npfft.ifft2(npfft.fft2(img_log) * h))
    img_exp = np.exp(img_back) - 1.0
    if pad > 0:
        img_exp = img_exp[py_top:py_top + h0, px_left:px_left + w0]

    return npimg.normalize_minmax(img_exp)
