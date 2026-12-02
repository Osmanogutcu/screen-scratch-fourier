"""Saf NumPy temellerinin (src/npimg.py) referans kutuphanelerle (OpenCV, SciPy, scikit-image)
sayisal esdegerligini dogrulayan testler.

Bu testler sayesinde "kara kutu" kutuphaneler uretim kodundan cikarilirken ayni sonuclarin
korundugu kanitlanir.
"""
import numpy as np
import cv2
from scipy.ndimage import maximum_filter
from skimage.filters import sato as sk_sato, threshold_otsu, apply_hysteresis_threshold, threshold_sauvola
from skimage.measure import label as sk_label, regionprops
from skimage.morphology import skeletonize as sk_skeletonize

from src import npimg


def _rand_u8(seed=0, shape=(128, 128)):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=shape, dtype=np.uint8)


def test_gaussian_blur():
    img = _rand_u8(1)
    for sigma in (1.0, 2.5, 8.0):
        got = npimg.gaussian_blur(img, sigma, mode="symmetric")
        ref = cv2.GaussianBlur(img.astype(np.float64), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        assert np.max(np.abs(got - ref)) < 0.5, f"sigma={sigma}"


def test_gabor_kernel():
    for deg in (0, 15, 45, 100):
        theta = np.deg2rad(deg)
        got = npimg.gabor_kernel(21, 2.5, theta, 8.0, 0.5, 0.0)
        ref = cv2.getGaborKernel((21, 21), 2.5, theta, 8.0, 0.5, 0.0, ktype=cv2.CV_64F)
        assert np.allclose(got, ref, atol=1e-5), f"deg={deg}"


def test_fft_correlate():
    img = _rand_u8(2).astype(np.float32)
    # Gabor cekirdegi
    k_gabor = npimg.gabor_kernel(15, 2.0, np.deg2rad(30), 6.0, 0.5).astype(np.float32)
    # Asimetrik rastgele cekirdek
    rng = np.random.default_rng(3)
    k_asym = rng.normal(size=(9, 11)).astype(np.float32)
    for k in (k_gabor, k_asym):
        got = npimg.fft_correlate(img, k, mode="reflect")
        ref = cv2.filter2D(img, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
        rng_val = float(np.ptp(ref)) + 1e-6
        assert np.max(np.abs(got - ref)) < 1e-3 * rng_val


def test_ellipse_se():
    for sz in (3, 5, 7):
        got = npimg.ellipse_se(sz, sz).astype(np.uint8)
        ref = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sz, sz))
        assert np.array_equal(got, ref), f"sz={sz}"


def test_morphology_u8_and_float():
    img = _rand_u8(4)
    ses = [
        npimg.rect_se(9, 9),
        npimg.ellipse_se(3, 3),
        npimg.line_se(15, 0),
        npimg.line_se(15, 45),
        npimg.line_se(15, 120),
    ]
    for se in ses:
        k = se.astype(np.uint8)
        assert np.array_equal(npimg.erode(img, se), cv2.erode(img, k))
        assert np.array_equal(npimg.dilate(img, se), cv2.dilate(img, k))
        assert np.array_equal(npimg.opening(img, se), cv2.morphologyEx(img, cv2.MORPH_OPEN, k))
        assert np.array_equal(npimg.white_tophat(img, se), cv2.morphologyEx(img, cv2.MORPH_TOPHAT, k))

    # Float32 opening (FFT genlik spektrumu icin)
    fimg = _rand_u8(5).astype(np.float32) * 1.3 - 50.0
    se = npimg.rect_se(9, 9)
    assert np.allclose(npimg.opening(fimg, se), cv2.morphologyEx(fimg, cv2.MORPH_OPEN, se.astype(np.uint8)))


def test_max_filter():
    img = _rand_u8(6).astype(np.float32)
    for size in (9, 20):
        got = npimg.max_filter(img, size, mode="symmetric")
        ref = maximum_filter(img, size=size, mode="reflect")
        assert np.array_equal(got, ref), f"size={size}"


def test_median_filter():
    img = _rand_u8(7)
    got = npimg.median_filter(img, 15)
    ref = cv2.medianBlur(img, 15)
    assert np.array_equal(got, ref)


def test_connected_components():
    rng = np.random.default_rng(8)
    mask = (rng.random((96, 96)) > 0.65).astype(np.uint8)
    for conn in (4, 8):
        got_lab, got_n = npimg.connected_components(mask > 0, connectivity=conn)
        ref_n, ref_lab = cv2.connectedComponents(mask, connectivity=conn)
        assert got_n == ref_n - 1
        # Bire-bir bolumleme kontrolu
        mapping = {}
        for g, r in zip(got_lab.ravel(), ref_lab.ravel()):
            if g in mapping:
                assert mapping[g] == r
            else:
                mapping[g] = r
        assert len(set(mapping.values())) == len(mapping)


def test_region_axes():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:50] = True
    mask[40:80, 60:65] = True
    mask[75:90, 15:30] = True
    lab = sk_label(mask, connectivity=2)
    n = int(lab.max())
    maj, minr = npimg.region_axes(lab, n)
    for p in regionprops(lab):
        assert np.isclose(maj[p.label], p.axis_major_length, rtol=1e-6, atol=1e-6)
        assert np.isclose(minr[p.label], p.axis_minor_length, rtol=1e-6, atol=1e-6)


def test_otsu_and_hysteresis():
    img = _rand_u8(9)
    # Bimodal yap
    img[:64] = np.clip(img[:64] * 0.3, 0, 255).astype(np.uint8)
    img[64:] = np.clip(180 + img[64:] * 0.25, 0, 255).astype(np.uint8)
    assert abs(npimg.otsu_threshold(img) - threshold_otsu(img)) <= 1.0

    got_h = npimg.hysteresis_threshold(img, 80, 190)
    ref_h = apply_hysteresis_threshold(img, 80, 190)
    assert np.array_equal(got_h, ref_h)


def test_sauvola():
    img = _rand_u8(10)
    got = npimg.sauvola_threshold(img, window=25, k=0.15)
    ref = threshold_sauvola(img, window_size=25, k=0.15)
    assert np.max(np.abs(got - ref)) < 1.0


def test_sato():
    # Koyu cizgili sentetik goruntu
    depth = np.zeros((128, 128), dtype=np.float64)
    npimg.draw_line(depth, (15, 20), (110, 60), 140.0, thickness=2, antialias=True)
    npimg.draw_line(depth, (30, 100), (100, 90), 120.0, thickness=3, antialias=True)
    img = npimg.gaussian_blur(200.0 - depth, 0.8) / 255.0

    got = npimg.sato(img, sigmas=(1.0, 1.5, 2.0, 3.0), black_ridges=True)
    ref = sk_sato(img, sigmas=(1.0, 1.5, 2.0, 3.0), black_ridges=True)
    r = np.corrcoef(got.ravel(), ref.ravel())[0, 1]
    assert r > 0.99, f"Pearson r={r}"
    g_norm = got / (got.max() + 1e-12)
    r_norm = ref / (ref.max() + 1e-12)
    assert np.max(np.abs(g_norm - r_norm)) < 0.05


def test_skeletonize():
    mask = np.zeros((100, 100), dtype=np.uint8)
    npimg.draw_line(mask, (10, 15), (90, 45), 255, thickness=4, antialias=False)
    npimg.draw_line(mask, (20, 80), (85, 70), 255, thickness=3, antialias=False)
    got = npimg.skeletonize(mask > 0)
    ref = sk_skeletonize(mask > 0)
    assert abs(int(got.sum()) - int(ref.sum())) / max(int(ref.sum()), 1) <= 0.10
    dist_to_ref = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
    frac_close = np.mean(dist_to_ref[got] <= 1.0)
    assert frac_close >= 0.95, f"frac_close={frac_close}"
