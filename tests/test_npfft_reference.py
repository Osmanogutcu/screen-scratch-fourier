"""Acik Cooley-Tukey / Bluestein FFT (src/npfft.py) ile np.fft esdegerlik testleri."""
import numpy as np
from src import npfft


def test_fft_1d_pow2_and_arbitrary():
    rng = np.random.default_rng(0)
    for n in (1, 2, 8, 64, 37, 60, 127):
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        got = npfft.fft(x)
        ref = np.fft.fft(x)
        assert np.allclose(got, ref, rtol=1e-11, atol=1e-11), f"n={n}"
        back = npfft.ifft(got)
        assert np.allclose(back, x, rtol=1e-11, atol=1e-11), f"ifft n={n}"


def test_fft2_and_ifft2():
    rng = np.random.default_rng(1)
    for shape in ((64, 64), (32, 128), (45, 70), (128, 93)):
        x = rng.normal(size=shape)
        got = npfft.fft2(x)
        ref = np.fft.fft2(x)
        assert np.allclose(got, ref, rtol=1e-11, atol=1e-11), f"shape={shape}"
        back = np.real(npfft.ifft2(got))
        assert np.allclose(back, x, rtol=1e-11, atol=1e-11), f"ifft2 shape={shape}"


def test_shifts_and_fftfreq():
    rng = np.random.default_rng(2)
    for shape in ((8, 8), (5, 6), (7, 9)):
        x = rng.normal(size=shape)
        assert np.array_equal(npfft.fftshift(x), np.fft.fftshift(x))
        assert np.array_equal(npfft.ifftshift(x), np.fft.ifftshift(x))
    for n in (1, 7, 8, 64, 512):
        assert np.allclose(npfft.fftfreq(n), np.fft.fftfreq(n))
