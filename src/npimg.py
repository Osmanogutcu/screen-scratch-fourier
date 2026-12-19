"""Saf NumPy goruntu isleme temelleri (seffaf hesaplama katmani).

Bu modul projedeki TUM goruntu isleme hesaplamalarini yalnizca NumPy ile, adim adim
okunabilir sekilde uygular. Hicbir "kara kutu" kutuphane (OpenCV, scikit-image, SciPy)
kullanilmaz. Her fonksiyonun docstring'inde kullanilan matematiksel formul ve hangi
referans kutuphane fonksiyonunun karsiligi oldugu yazilidir; esdegerlik
`tests/test_npimg_reference.py` icinde referans kutuphanelerle karsilastirilarak kanitlanir.

Sinir (border) modlari (`np.pad` modlari):
    "reflect"   : d c b | a b c d | c b a   (OpenCV BORDER_REFLECT_101)
    "symmetric" : c b a | a b c d | d c b   (OpenCV BORDER_REFLECT, SciPy "reflect")
    "edge"      : a a a | a b c d | d d d   (OpenCV BORDER_REPLICATE)
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from src import npfft


# =============================================================================== Temel
def pad(img: np.ndarray, p, mode: str = "reflect") -> np.ndarray:
    """Goruntuyu kenarlardan doldurur. p: int veya ((ust, alt), (sol, sag))."""
    if isinstance(p, int):
        p = ((p, p), (p, p))
    return np.pad(img, p, mode=mode)


def normalize_minmax(a: np.ndarray) -> np.ndarray:
    """Dogrusal olcekleme: y = (a - min) / (max - min) * 255  -> uint8.
    (cv2.normalize(..., NORM_MINMAX) karsiligi; sabit goruntude sonuc 0.)"""
    a = np.asarray(a, dtype=np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        return np.zeros(a.shape, dtype=np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 parlaklik: Y = 0.299 R + 0.587 G + 0.114 B  (RGB sirali giris)."""
    img = np.asarray(img)
    if img.ndim == 2:
        return img.astype(np.uint8) if img.dtype != np.uint8 else img
    rgb = img[..., :3].astype(np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


# =============================================================================== Konvolusyon
def gaussian_kernel1d(sigma: float, truncate: float = 4.0, order: int = 0) -> np.ndarray:
    """Orneklenmis 1B Gauss cekirdegi ve turevleri (korelasyon icin agirliklar).

        r = int(truncate * sigma + 0.5),  x = -r..r
        phi(x) = exp(-x^2 / (2 sigma^2)) / sum(...)
        order=1 : d/dx  -> ( x / sigma^2) * phi(x)   (korelasyonda pozitif egim = pozitif yanit)
        order=2 : d2/dx2 -> (x^2 / sigma^4 - 1 / sigma^2) * phi(x)
    """
    r = int(truncate * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    phi = np.exp(-0.5 * (x / sigma) ** 2)
    phi /= phi.sum()
    if order == 0:
        return phi
    if order == 1:
        return (x / sigma ** 2) * phi
    if order == 2:
        return (x ** 2 / sigma ** 4 - 1.0 / sigma ** 2) * phi
    raise ValueError("order 0, 1 veya 2 olmali")


def correlate1d(a: np.ndarray, weights: np.ndarray, axis: int, mode: str = "symmetric") -> np.ndarray:
    """1B korelasyon, acik toplam olarak:  out[j] = sum_i w[i] * a[j + i - r]."""
    a = np.asarray(a, dtype=np.float64)
    r = len(weights) // 2
    padw = [(0, 0)] * a.ndim
    padw[axis] = (r, len(weights) - 1 - r)
    ap = np.pad(a, padw, mode=mode)
    n = a.shape[axis]
    out = np.zeros(a.shape, dtype=np.float64)
    for i, w in enumerate(weights):
        if w == 0.0:
            continue
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + n)
        out += w * ap[tuple(sl)]
    return out


def convolve_separable(img: np.ndarray, k_row: np.ndarray, k_col: np.ndarray, mode: str = "symmetric") -> np.ndarray:
    """Ayrilabilir 2B filtre: once satir yonunde (eksen 1) k_row, sonra sutun yonunde (eksen 0) k_col."""
    return correlate1d(correlate1d(img, k_row, axis=1, mode=mode), k_col, axis=0, mode=mode)


def gaussian_blur(img: np.ndarray, sigma: float, mode: str = "symmetric", truncate: float = 4.0) -> np.ndarray:
    """Gauss bulaniklastirma: G_sigma * I (ayrilabilir; buyuk sigma > 10 icin acik npfft tabanli hizli yol). float64 dondurur."""
    if sigma <= 0:
        return np.asarray(img, dtype=np.float64).copy()
    if sigma > 10.0:
        a = np.asarray(img, dtype=np.float64)
        h0, w0 = a.shape
        p = int(min(max(a.shape), np.ceil(3.0 * sigma)))
        H = npfft.next_pow2(h0 + 2 * p)
        W = npfft.next_pow2(w0 + 2 * p)
        py_top = (H - h0) // 2
        px_left = (W - w0) // 2
        ap = np.pad(a, ((py_top, H - h0 - py_top), (px_left, W - w0 - px_left)), mode=mode)
        fy = npfft.fftfreq(H)[:, None]
        fx = npfft.fftfreq(W)[None, :]
        G = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))
        out = np.real(npfft.ifft2(npfft.fft2(ap) * G))
        return out[py_top:py_top + h0, px_left:px_left + w0]
    k = gaussian_kernel1d(sigma, truncate)
    return convolve_separable(img, k, k, mode)


def fft_correlate_many(img: np.ndarray, kernels: list, mode: str = "reflect") -> list:
    """Bir goruntuyu birden cok 2B cekirdekle korelasyona sokar (cv2.filter2D karsiligi).

    Kucuk cekirdekler (<= 25) icin dogrudan 2B korelasyon tanimi:
        (I * K)(y, x) = sum_{u,v} I(y + u - r, x + v - r) * K(u, v)
    ayni boyuttaki cekirdekler gruplanarak blok matris carpimi ile hesaplanir.
    Daha buyuk cekirdekler icin acik npfft ile frekans alani konvolusyonu kullanilir.
    """
    img = np.asarray(img, dtype=np.float64)
    h, w = img.shape
    outs: list = [None] * len(kernels)

    # Ayni boyuttaki kucuk cekirdekleri grupla (Gabor bankasi icin cok hizli ve birebir tanim)
    groups: dict = {}
    large_idx = []
    for idx, k in enumerate(kernels):
        kh, kw = k.shape
        if max(kh, kw) <= 25:
            groups.setdefault((kh, kw), []).append(idx)
        else:
            large_idx.append(idx)

    block_rows = 64
    for (kh, kw), idxs in groups.items():
        ry, rx = kh // 2, kw // 2
        ap = np.pad(img, ((ry, kh - 1 - ry), (rx, kw - 1 - rx)), mode=mode).astype(np.float32)
        K_mat = np.stack([np.asarray(kernels[i], dtype=np.float32).ravel() for i in idxs], axis=1)
        res = [np.empty((h, w), dtype=np.float64) for _ in idxs]
        for y0 in range(0, h, block_rows):
            y1 = min(h, y0 + block_rows)
            win = sliding_window_view(ap[y0:y1 + kh - 1], (kh, kw)).reshape((y1 - y0) * w, kh * kw)
            prod = win @ K_mat
            for j in range(len(idxs)):
                res[j][y0:y1] = prod[:, j].reshape(y1 - y0, w)
        for j, i in enumerate(idxs):
            outs[i] = res[j]

    if large_idx:
        K = max(max(kernels[i].shape) for i in large_idx)
        K = K if K % 2 == 1 else K + 1
        r = K // 2
        ap = np.pad(img, ((r, r), (r, r)), mode=mode)
        H = npfft.next_pow2(ap.shape[0] + K - 1)
        W = npfft.next_pow2(ap.shape[1] + K - 1)
        ap_pad = np.zeros((H, W), dtype=np.float64)
        ap_pad[:ap.shape[0], :ap.shape[1]] = ap
        F_img = npfft.fft2(ap_pad)
        for i in large_idx:
            k = kernels[i]
            kh, kw = k.shape
            k_pad = np.zeros((H, W), dtype=np.float64)
            oy, ox = r - kh // 2, r - kw // 2
            big = np.zeros((K, K), dtype=np.float64)
            big[oy:oy + kh, ox:ox + kw] = k
            k_pad[:K, :K] = big[::-1, ::-1]
            full = np.real(npfft.ifft2(F_img * npfft.fft2(k_pad)))
            outs[i] = full[K - 1:K - 1 + h, K - 1:K - 1 + w]

    return outs


def fft_correlate(img: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Tek cekirdekli FFT korelasyonu (bkz. fft_correlate_many)."""
    return fft_correlate_many(img, [kernel], mode)[0]


def gabor_kernel(ksize: int, sigma: float, theta: float, lambd: float, gamma: float, psi: float = 0.0) -> np.ndarray:
    """Gabor cekirdegi (cv2.getGaborKernel ile birebir ayni formul ve indeksleme):

        x' =  x cos(theta) + y sin(theta)
        y' = -x sin(theta) + y cos(theta)
        g(x, y) = exp(-(x'^2 + gamma^2 y'^2) / (2 sigma^2)) * cos(2 pi x' / lambda + psi)
        kernel[ymax - y, xmax - x] = g(x, y)
    """
    half = ksize // 2
    c, s = np.cos(theta), np.sin(theta)
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    xr = x * c + y * s
    yr = -x * s + y * c
    g = np.exp(-0.5 * (xr ** 2 + (gamma ** 2) * yr ** 2) / sigma ** 2) * np.cos(2 * np.pi / lambd * xr + psi)
    return g[::-1, ::-1].copy()


# =============================================================================== Morfoloji
def rect_se(h: int, w: int) -> np.ndarray:
    """Dikdortgen yapi elemani."""
    return np.ones((h, w), dtype=bool)


def ellipse_se(h: int, w: int) -> np.ndarray:
    """Elips yapi elemani (cv2.getStructuringElement(MORPH_ELLIPSE) algoritmasi)."""
    r, c = h // 2, w // 2
    inv_r2 = 1.0 / (r * r) if r else 0.0
    se = np.zeros((h, w), dtype=bool)
    for i in range(h):
        dy = i - r
        if abs(dy) <= r:
            dx = int(np.round(c * np.sqrt((r * r - dy * dy) * inv_r2)))
            se[i, max(c - dx, 0):min(c + dx + 1, w)] = True
    return se


def disk_se(radius: float) -> np.ndarray:
    """Disk yapi elemani: x^2 + y^2 <= r^2."""
    R = int(np.floor(radius))
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    return (x * x + y * y) <= radius * radius + 1e-9


def line_se(length: int, theta_deg: float) -> np.ndarray:
    """Merkezden gecen, theta acili dogru parcasi seklinde yapi elemani."""
    se = np.zeros((length, length), dtype=bool)
    c = length // 2
    rad = np.deg2rad(theta_deg)
    for i in range(-c, c + 1):
        x = int(np.round(c + i * np.cos(rad)))
        y = int(np.round(c - i * np.sin(rad)))
        if 0 <= x < length and 0 <= y < length:
            se[y, x] = True
    return se


def _extreme_value(dtype, high: bool):
    if dtype == np.bool_:
        return True if high else False
    if np.issubdtype(dtype, np.floating):
        return np.inf if high else -np.inf
    info = np.iinfo(dtype)
    return info.max if high else info.min


def _morph(img: np.ndarray, se: np.ndarray, op: str) -> np.ndarray:
    """Duz (flat) gri ton morfoloji:
        erozyon : out(y, x) = min_{(i, j) in SE} I(y + i - cy, x + j - cx)
        genlesme: out(y, x) = max_{(i, j) in SE} I(y + i - cy, x + j - cx)
    Goruntu disi pikseller etkisizdir (erozyonda +inf, genlesmede -inf ile dolgu; OpenCV varsayilani).
    """
    img = np.asarray(img)
    se = np.asarray(se, dtype=bool)
    h, w = se.shape
    cy, cx = h // 2, w // 2
    high = op == "erode"
    fill = _extreme_value(img.dtype, high)
    ap = np.pad(img, ((cy, h - 1 - cy), (cx, w - 1 - cx)), mode="constant", constant_values=fill)
    H, W = img.shape
    out = np.full(img.shape, fill, dtype=img.dtype)
    reducer = np.minimum if high else np.maximum
    for i, j in np.argwhere(se):
        reducer(out, ap[i:i + H, j:j + W], out=out)
    return out


def erode(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    se = np.asarray(se, dtype=bool)
    if se.all() and se.shape[0] > 1 and se.shape[1] > 1:  # dikdortgen: ayrilabilir hizli yol
        return _morph(_morph(img, se[:1, :], "erode"), se[:, :1], "erode")
    return _morph(img, se, "erode")


def dilate(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    se = np.asarray(se, dtype=bool)
    if se.all() and se.shape[0] > 1 and se.shape[1] > 1:
        return _morph(_morph(img, se[:1, :], "dilate"), se[:, :1], "dilate")
    return _morph(img, se, "dilate")


def opening(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Acma = genlesme(erozyon(I)): SE'ye sigmayan parlak yapilari siler."""
    return dilate(erode(img, se), se)


def closing(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Kapama = erozyon(genlesme(I))."""
    return erode(dilate(img, se), se)


def white_tophat(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Beyaz top-hat = I - acma(I): SE'den kucuk parlak ayrintilar.
    Isaretsiz tamsayida negatif farklar 0'a kirpilir (OpenCV doygun cikarma davranisi)."""
    img = np.asarray(img)
    diff = img.astype(np.float64) - opening(img, se).astype(np.float64)
    if np.issubdtype(img.dtype, np.unsignedinteger):
        diff = np.clip(diff, 0, np.iinfo(img.dtype).max)
    return diff.astype(img.dtype)


def max_filter(img: np.ndarray, size: int, mode: str = "symmetric") -> np.ndarray:
    """Kayan pencere maksimumu (scipy.ndimage.maximum_filter karsiligi, ayrilabilir).
    Pencere: [i - size//2, i - size//2 + size - 1]."""
    a = np.asarray(img)
    lo, hi = size // 2, size - 1 - size // 2
    for axis in (0, 1):
        padw = [(0, 0), (0, 0)]
        padw[axis] = (lo, hi)
        ap = np.pad(a, padw, mode=mode)
        n = a.shape[axis]
        out = None
        for k in range(size):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(k, k + n)
            out = ap[tuple(sl)].copy() if out is None else np.maximum(out, ap[tuple(sl)])
        a = out
    return a


def median_filter(img: np.ndarray, k: int, block_rows: int = 64) -> np.ndarray:
    """k x k medyan filtresi (cv2.medianBlur karsiligi, kenar tekrarli dolgu).
    Her piksel icin pencere degerleri siralanmadan np.partition ile ortanca bulunur."""
    img = np.asarray(img)
    r = k // 2
    ap = np.pad(img, r, mode="edge")
    H, W = img.shape
    kk = k * k
    out = np.empty_like(img)
    for y0 in range(0, H, block_rows):
        y1 = min(H, y0 + block_rows)
        win = sliding_window_view(ap[y0:y1 + 2 * r], (k, k)).reshape(y1 - y0, W, kk)
        out[y0:y1] = np.partition(win, kk // 2, axis=-1)[..., kk // 2]
    return out


# =============================================================================== Bilesenler
def connected_components(mask: np.ndarray, connectivity: int = 8):
    """Bagli bilesen etiketleme (vektorize union-find).

    1) On plan pikselleri satir sirasina gore numaralanir.
    2) Komsu on plan cifti (kenarlar) NumPy kaydirmalariyla bulunur.
    3) Her turda kenarin iki ucunun koku bulunur; buyuk kok kucuge baglanir
       (np.minimum.at), ardindan isaretci atlama (parent = parent[parent]) ile yollar sikistirilir.
    4) Kenarlarin tum uclari ayni koke ulasinca durulur. Kok = bilesendeki en kucuk indeks,
       bu yuzden etiketler satir sirasinda ilk gorulme sirasina gore 1..n verilir.
    Donus: (labels int32, n)
    """
    m = np.asarray(mask, dtype=bool)
    H, W = m.shape
    flat = m.ravel()
    fg = np.flatnonzero(flat)
    labels = np.zeros(H * W, dtype=np.int32)
    if fg.size == 0:
        return labels.reshape(H, W), 0
    idx = np.full(H * W, -1, dtype=np.int64)
    idx[fg] = np.arange(fg.size)
    idx = idx.reshape(H, W)

    offsets = [(0, 1), (1, 0)] if connectivity == 4 else [(0, 1), (1, 0), (1, 1), (1, -1)]
    ea, eb = [], []
    for dy, dx in offsets:
        ys_a, ys_b = slice(0, H - dy), slice(dy, H)
        if dx >= 0:
            xs_a, xs_b = slice(0, W - dx), slice(dx, W)
        else:
            xs_a, xs_b = slice(-dx, W), slice(0, W + dx)
        A, B = idx[ys_a, xs_a], idx[ys_b, xs_b]
        sel = (A >= 0) & (B >= 0)
        ea.append(A[sel])
        eb.append(B[sel])
    ea, eb = np.concatenate(ea), np.concatenate(eb)

    parent = np.arange(fg.size, dtype=np.int64)
    while True:
        while True:  # yol sikistirma
            p2 = parent[parent]
            if np.array_equal(p2, parent):
                break
            parent = p2
        ra, rb = parent[ea], parent[eb]
        diff = ra != rb
        if not diff.any():
            break
        lo = np.minimum(ra, rb)[diff]
        hi = np.maximum(ra, rb)[diff]
        np.minimum.at(parent, hi, lo)

    _, inv = np.unique(parent, return_inverse=True)
    labels[fg] = inv.astype(np.int32) + 1
    return labels.reshape(H, W), int(inv.max()) + 1


def component_areas(labels: np.ndarray, n: int) -> np.ndarray:
    """Her etiketin piksel sayisi (indeks 0 = arka plan)."""
    return np.bincount(labels.ravel(), minlength=n + 1)


def region_axes(labels: np.ndarray, n: int):
    """Her bilesenin elips eksen uzunluklari (skimage regionprops axis_major/minor_length karsiligi).

    Piksel koordinatlarinin kovaryans matrisi C = [[var_r, cov], [cov, var_c]]:
        lambda_1,2 = (var_r + var_c)/2 +- sqrt(((var_r - var_c)/2)^2 + cov^2)
        major = 4 sqrt(lambda_1),  minor = 4 sqrt(lambda_2)
    Donus: (major, minor) dizileri, uzunluk n+1 (indeks 0 kullanilmaz).
    """
    rr, cc = np.nonzero(labels)
    lab = labels[rr, cc]
    cnt = np.bincount(lab, minlength=n + 1).astype(np.float64)
    safe = np.maximum(cnt, 1)
    mr = np.bincount(lab, rr.astype(np.float64), minlength=n + 1) / safe
    mc = np.bincount(lab, cc.astype(np.float64), minlength=n + 1) / safe
    dr, dc = rr - mr[lab], cc - mc[lab]
    var_r = np.bincount(lab, dr * dr, minlength=n + 1) / safe
    var_c = np.bincount(lab, dc * dc, minlength=n + 1) / safe
    cov = np.bincount(lab, dr * dc, minlength=n + 1) / safe
    mean = (var_r + var_c) / 2
    root = np.sqrt(((var_r - var_c) / 2) ** 2 + cov ** 2)
    l1, l2 = mean + root, np.maximum(mean - root, 0)
    return 4 * np.sqrt(l1), 4 * np.sqrt(l2)


def skeletonize(mask: np.ndarray, max_iter: int = 1000) -> np.ndarray:
    """Zhang-Suen inceltme (vektorize). Komsular P2..P9 (kuzeyden saat yonunde):
        B = on plan komsu sayisi, A = P2->P3->...->P9->P2 dizisinde 0->1 gecis sayisi
        Silme kosulu: 2 <= B <= 6, A == 1 ve
          alt adim 1: P2*P4*P6 == 0, P4*P6*P8 == 0
          alt adim 2: P2*P4*P8 == 0, P2*P6*P8 == 0
    Degisim olmayana kadar tekrarlanir."""
    img = np.pad(np.asarray(mask, dtype=bool), 1).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P2, P3, P4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            P5, P6, P7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            P8, P9 = img[1:-1, :-2], img[:-2, :-2]
            P1 = img[1:-1, 1:-1]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            cond = (P1 == 1) & (B >= 2) & (B <= 6) & (A == 1)
            if step == 0:
                cond &= (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                cond &= (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            if cond.any():
                P1[cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


# =============================================================================== Esikleme
def otsu_threshold(img: np.ndarray) -> float:
    """Otsu esigi: sinif agirliklari w1, w2 ve ortalamalari m1, m2 icin
    sinif-arasi varyans  s_B^2(t) = w1(t) w2(t) (m1(t) - m2(t))^2  en buyuk olan t.
    On plan = img > t. (skimage.filters.threshold_otsu karsiligi)"""
    vals = np.asarray(img).ravel()
    if np.issubdtype(vals.dtype, np.integer):
        lo, hi = int(vals.min()), int(vals.max())
        if lo == hi:
            return float(lo)
        counts = np.bincount(vals.astype(np.int64) - lo, minlength=hi - lo + 1).astype(np.float64)
        centers = np.arange(lo, hi + 1, dtype=np.float64)
    else:
        counts, edges = np.histogram(vals, bins=256)
        counts = counts.astype(np.float64)
        centers = (edges[:-1] + edges[1:]) / 2
    w1 = np.cumsum(counts)
    w2 = np.cumsum(counts[::-1])[::-1]
    m1 = np.cumsum(counts * centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((counts * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var12 = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centers[np.argmax(var12)])


def hysteresis_threshold(img: np.ndarray, low: float, high: float) -> np.ndarray:
    """Histerezis esikleme: (img > low) maskesinin 4-bagli bilesenlerinden, en az bir
    pikseli (img > high) olanlar tutulur (skimage.filters.apply_hysteresis_threshold karsiligi)."""
    img = np.asarray(img)
    mask_low = img > low
    mask_high = img > high
    labels, n = connected_components(mask_low, connectivity=4)
    if n == 0:
        return np.zeros(img.shape, dtype=bool)
    keep = np.bincount(labels[mask_high], minlength=n + 1) > 0
    keep[0] = False
    return keep[labels]


def box_mean_std(img: np.ndarray, window: int):
    """Integral goruntu ile w x w pencere ortalamasi ve standart sapmasi.
        S = kumulatif toplam;  kutu toplami = S[y2,x2] - S[y1,x2] - S[y2,x1] + S[y1,x1]
        std = sqrt(max(E[I^2] - E[I]^2, 0))"""
    a = np.asarray(img, dtype=np.float64)
    w = window
    padw = ((w // 2 + 1, w // 2), (w // 2 + 1, w // 2))
    ap = np.pad(a, padw, mode="reflect")
    H, W = a.shape

    def box(x):
        S = np.cumsum(np.cumsum(x, axis=0), axis=1)
        return S[w:w + H, w:w + W] - S[0:H, w:w + W] - S[w:w + H, 0:W] + S[0:H, 0:W]

    n = float(w * w)
    m = box(ap) / n
    m2 = box(ap * ap) / n
    return m, np.sqrt(np.clip(m2 - m * m, 0, None))


def sauvola_threshold(img: np.ndarray, window: int = 15, k: float = 0.2, r: float | None = None) -> np.ndarray:
    """Sauvola yerel esigi:  T = m (1 + k (s / R - 1)),  m, s: yerel ortalama ve std.
    R = None ise uint8 icin 127.5 (skimage.filters.threshold_sauvola karsiligi)."""
    if r is None:
        if np.issubdtype(np.asarray(img).dtype, np.integer):
            info = np.iinfo(np.asarray(img).dtype)
            r = 0.5 * (float(info.max) - float(info.min))
        else:
            r = 1.0
    m, s = box_mean_std(img, window)
    return m * (1 + k * ((s / r) - 1))


# =============================================================================== Hessian
def hessian_eigenvalues(img: np.ndarray, sigma: float, mode: str = "symmetric"):
    """Gauss olcekli Hessian matrisinin ozdegerleri (buyukten kucuge).

    Her ikinci turev, sigma/sqrt(2) olcekli iki ardisik birinci turev Gauss filtresiyle
    hesaplanir (skimage.feature.hessian_matrix(use_gaussian_derivatives=True) yontemi):
        H = [[Hrr, Hrc], [Hrc, Hcc]]
        lambda_1,2 = (Hrr + Hcc)/2 +- sqrt(((Hrr - Hcc)/2)^2 + Hrc^2)
    """
    s = sigma / np.sqrt(2.0)
    truncate = 8.0 if sigma > 1 else 100.0
    g0 = gaussian_kernel1d(s, truncate, order=0)
    g1 = gaussian_kernel1d(s, truncate, order=1)
    a = np.asarray(img, dtype=np.float64)
    d_r = convolve_separable(a, g0, g1, mode)   # satir (eksen 0) yonunde turev
    d_c = convolve_separable(a, g1, g0, mode)   # sutun (eksen 1) yonunde turev
    h_rr = convolve_separable(d_r, g0, g1, mode)
    h_rc = convolve_separable(d_r, g1, g0, mode)
    h_cc = convolve_separable(d_c, g1, g0, mode)
    mean = (h_rr + h_cc) / 2
    root = np.sqrt(((h_rr - h_cc) / 2) ** 2 + h_rc ** 2)
    return mean + root, mean - root


def sato(img: np.ndarray, sigmas=(1.0, 1.5, 2.0, 3.0), black_ridges: bool = True) -> np.ndarray:
    """Sato tubeness (2B):  R = max_sigma  sigma^2 * max(lambda_1, 0)
    Koyu cizgi boyunca kesitte ikinci turev pozitif oldugundan lambda_1 > 0 olur.
    black_ridges=False ise parlak cizgiler icin goruntu negatiflenir (skimage.filters.sato karsiligi)."""
    a = np.asarray(img, dtype=np.float64)
    if not black_ridges:
        a = -a
    out = np.zeros(a.shape, dtype=np.float64)
    for sg in sigmas:
        l1, _ = hessian_eigenvalues(a, sg)
        np.maximum(out, sg ** 2 * np.maximum(l1, 0), out=out)
    return out


# =============================================================================== Geometri
def estimate_noise_sigma(img: np.ndarray) -> float:
    """Immerkaer (1996) hizli gurultu standart sapmasi kestirimi.

    Goruntu yapisini (kenar, cizik) bastiran Laplace-farki maskesi N ile evrisim yapilir:
        N = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
        sigma = sqrt(pi / 2) * (1 / (6 (W-2)(H-2))) * sum |I * N|
    Beyaz Gauss gurultusu icin yansiz kestirim verir; N'in enerjisi 36 oldugundan 6 ile bolunur.
    """
    a = np.asarray(img, dtype=np.float64)
    H, W = a.shape
    N = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    acc = np.zeros((H - 2, W - 2), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            acc += N[i, j] * a[i:i + H - 2, j:j + W - 2]
    return float(np.sqrt(np.pi / 2.0) * np.abs(acc).sum() / (6.0 * (W - 2) * (H - 2)))


# =============================================================================== Geometri
def resize_bilinear(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Yeniden boyutlandirma. Kucultmede once tam sayi carpanli blok ortalamasi (ortusme onleme),
    sonra piksel merkezli bilinear enterpolasyon:  I(y, x) = sum agirlik * dort komsu."""
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    fy, fx = max(1, h // new_h), max(1, w // new_w)
    if fy > 1 or fx > 1:
        a = a[: (h // fy) * fy, : (w // fx) * fx]
        a = a.reshape(h // fy, fy, w // fx, fx).mean(axis=(1, 3))
        h, w = a.shape
    ys = np.clip((np.arange(new_h) + 0.5) * h / new_h - 0.5, 0, h - 1)
    xs = np.clip((np.arange(new_w) + 0.5) * w / new_w - 0.5, 0, w - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def draw_line(img: np.ndarray, p, q, value: float, thickness: int = 1, antialias: bool = False) -> None:
    """Kalin dogru parcasi (kapsul) cizer; yerinde degistirir. p, q = (x, y).

    Pikselin parcaya uzakligi d:  t = clip(((X-p).(q-p)) / |q-p|^2, 0, 1),  d = |X - (p + t (q-p))|
        sert   : d <= max(thickness/2, 0.5)  ise  img = value
        yumusak: kapsama = clip(thickness/2 + 0.5 - d, 0, 1),  img = max(img, kapsama * value)
    """
    H, W = img.shape
    rad = max(thickness / 2.0, 0.5)
    px, py = float(p[0]), float(p[1])
    qx, qy = float(q[0]), float(q[1])
    m = int(np.ceil(rad + 1))
    x0, x1 = max(0, int(min(px, qx)) - m), min(W, int(max(px, qx)) + m + 1)
    y0, y1 = max(0, int(min(py, qy)) - m), min(H, int(max(py, qy)) + m + 1)
    if x0 >= x1 or y0 >= y1:
        return
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx, dy = qx - px, qy - py
    L2 = dx * dx + dy * dy
    t = np.zeros_like(X) if L2 == 0 else np.clip(((X - px) * dx + (Y - py) * dy) / L2, 0, 1)
    d = np.hypot(X - (px + t * dx), Y - (py + t * dy))
    region = img[y0:y1, x0:x1]
    if antialias:
        cov = np.clip(thickness / 2.0 + 0.5 - d, 0, 1)
        np.maximum(region, (cov * value).astype(img.dtype), out=region)
    else:
        region[d <= rad] = value
