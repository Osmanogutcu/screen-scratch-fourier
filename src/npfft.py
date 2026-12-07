"""Saf NumPy Hizli Fourier Donusumu (FFT) - kara kutu np.fft yerine acik algoritma.

Ayrik Fourier Donusumu (DFT):
    X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i * n*k / N)

1) N 2'nin kuvveti ise: yinelemeli Cooley-Tukey radix-2 (zamanda seyreltme, DIT)
   - Girdi bit-ters sirasina dizilir.
   - log2(N) asamada "kelebek" islemi:  u = a[j],  t = w^j * a[j+m]
         a[j]     = u + t
         a[j + m] = u - t,      w = exp(-2*pi*i / (2m))
   Karmasiklik O(N log N); tum satirlar ayni anda (vektorize) islenir.

2) N keyfi ise: Bluestein (chirp-z) algoritmasi
   n*k = (n^2 + k^2 - (k-n)^2) / 2  ozdesligiyle DFT bir konvolusyona donusur:
       c[n] = exp(-i*pi*n^2 / N)
       X[k] = c[k] * sum_n (x[n] c[n]) * conj(c[k-n])
   Bu konvolusyon 2'nin kuvveti uzunlukta radix-2 FFT ile hesaplanir.

Ters donusum:  x = conj(FFT(conj(X))) / N
2B donusum  :  once satirlar, sonra sutunlar boyunca 1B FFT (ayrilabilirlik).
"""
import numpy as np

_BITREV_CACHE: dict = {}
_TWIDDLE_CACHE: dict = {}


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_pow2(n: int) -> int:
    """n'den buyuk veya esit en kucuk 2'nin kuvveti."""
    p = 1
    while p < n:
        p <<= 1
    return p


def _bit_reverse_indices(n: int) -> np.ndarray:
    """0..n-1 indekslerinin log2(n) bitlik ters cevrilmis hali (orn. n=8: 1=001 -> 100=4)."""
    if n not in _BITREV_CACHE:
        bits = n.bit_length() - 1
        idx = np.arange(n)
        rev = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            rev |= ((idx >> b) & 1) << (bits - 1 - b)
        _BITREV_CACHE[n] = rev
    return _BITREV_CACHE[n]


def _twiddles(m: int) -> np.ndarray:
    """Kelebek katsayilari w^j = exp(-2*pi*i*j / (2m)), j = 0..m-1."""
    if m not in _TWIDDLE_CACHE:
        _TWIDDLE_CACHE[m] = np.exp(-2j * np.pi * np.arange(m) / (2 * m))
    return _TWIDDLE_CACHE[m]


def _fft_pow2_lastaxis(x: np.ndarray) -> np.ndarray:
    """Son eksen boyunca radix-2 Cooley-Tukey FFT (N = 2^p)."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    a = x[..., _bit_reverse_indices(n)].astype(np.complex128, copy=False)
    m = 1
    while m < n:
        a = a.reshape(*lead, n // (2 * m), 2, m)
        u = a[..., 0, :]
        t = a[..., 1, :] * _twiddles(m)
        a = np.concatenate([u + t, u - t], axis=-1)
        m *= 2
    return a.reshape(*lead, n)


def _fft_bluestein_lastaxis(x: np.ndarray) -> np.ndarray:
    """Son eksen boyunca keyfi uzunlukta DFT (Bluestein chirp-z)."""
    n = x.shape[-1]
    k = np.arange(n)
    chirp = np.exp(-1j * np.pi * ((k * k) % (2 * n)) / n)  # mod 2N: buyuk n'de sayisal dogruluk
    M = next_pow2(2 * n - 1)
    a = np.zeros(x.shape[:-1] + (M,), dtype=np.complex128)
    a[..., :n] = x * chirp
    b = np.zeros(M, dtype=np.complex128)
    b[:n] = np.conj(chirp)
    b[M - n + 1:] = np.conj(chirp[1:][::-1])
    conv = _ifft_pow2_lastaxis(_fft_pow2_lastaxis(a) * _fft_pow2_lastaxis(b))
    return chirp * conv[..., :n]


def _ifft_pow2_lastaxis(X: np.ndarray) -> np.ndarray:
    n = X.shape[-1]
    return np.conj(_fft_pow2_lastaxis(np.conj(X))) / n


def fft(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """1B FFT (np.fft.fft karsiligi)."""
    x = np.moveaxis(np.asarray(x, dtype=np.complex128), axis, -1)
    n = x.shape[-1]
    out = _fft_pow2_lastaxis(x) if _is_pow2(n) else _fft_bluestein_lastaxis(x)
    return np.moveaxis(out, -1, axis)


def ifft(X: np.ndarray, axis: int = -1) -> np.ndarray:
    """1B ters FFT:  x = conj(FFT(conj(X))) / N  (np.fft.ifft karsiligi)."""
    X = np.asarray(X, dtype=np.complex128)
    n = X.shape[axis]
    return np.conj(fft(np.conj(X), axis=axis)) / n


def fft2(x: np.ndarray) -> np.ndarray:
    """2B FFT = satirlar boyunca FFT, ardindan sutunlar boyunca FFT (np.fft.fft2 karsiligi)."""
    return fft(fft(x, axis=1), axis=0)


def ifft2(X: np.ndarray) -> np.ndarray:
    """2B ters FFT (np.fft.ifft2 karsiligi)."""
    return ifft(ifft(X, axis=1), axis=0)


def fftshift(x: np.ndarray) -> np.ndarray:
    """Sifir frekansi (DC) merkeze tasir: her eksende N//2 dairesel kaydirma."""
    for ax in range(x.ndim):
        x = np.roll(x, x.shape[ax] // 2, axis=ax)
    return x


def ifftshift(x: np.ndarray) -> np.ndarray:
    """fftshift'in tersi: her eksende -(N//2) dairesel kaydirma."""
    for ax in range(x.ndim):
        x = np.roll(x, -(x.shape[ax] // 2), axis=ax)
    return x


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    """Ornek frekanslari: [0, 1, ..., ceil(n/2)-1, -floor(n/2), ..., -1] / (n d)."""
    k = np.arange(n)
    k = np.where(k < (n + 1) // 2, k, k - n)
    return k / (n * d)
