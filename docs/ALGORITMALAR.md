# Saf NumPy Algoritmaları (`src/npfft.py` ve `src/npimg.py`)

Bu belge, projedeki tüm Fourier ve görüntü işleme hesaplamalarının matematiksel formüllerini ve hangi hat adımında kullanıldığını özetler. Her fonksiyonun referans kütüphanelere (`np.fft`, OpenCV, SciPy, scikit-image) karşı sayısal eşdeğerliği `tests/test_npfft_reference.py` ve `tests/test_npimg_reference.py` ile doğrulanır.

## Açık Fourier Dönüşümü (`src/npfft.py`)

| Fonksiyon | Matematiksel Formül / Yöntem | Kullanıldığı Yer |
|---|---|---|
| `fft` / `ifft` | $X[k] = \sum_{n=0}^{N-1} x[n] e^{-2\pi i n k / N}$. $N=2^p$ için bit-ters sıralamalı yinelemeli Cooley–Tukey radix-2 kelebek işlemi; keyfi $N$ için Bluestein (chirp-z) konvolüsyonu. Ters dönüşüm: $x = \overline{\text{FFT}(\overline{X})}/N$. | `fft2`, `ifft2` |
| `fft2` / `ifft2` | Ayrılabilirlik: önce satırlar, sonra sütunlar boyunca 1B FFT/IFFT | `fourier_filter`, `preprocessor`, `pipeline`, `npimg` |
| `fftshift` / `ifftshift` | Her eksende $\pm\lfloor N/2\rfloor$ dairesel kaydırma (`np.roll`) | `fourier_filter`, `pipeline` |
| `fftfreq(n)` | $[0, 1, \dots, \lceil n/2\rceil-1, -\lfloor n/2\rfloor, \dots, -1]/n$ | `preprocessor`, `npimg` |

## Görüntü İşleme Temelleri (`src/npimg.py`)

| Fonksiyon | Matematiksel Formül / Yöntem | Kullanıldığı Yer |
|---|---|---|
| `normalize_minmax(a)` | $y = \frac{a - \min(a)}{\max(a) - \min(a)} \cdot 255$ | `preprocessor`, `fourier_filter`, `feature_enhancement`, `pipeline` |
| `rgb_to_gray(img)` | $Y = 0.299R + 0.587G + 0.114B$ (ITU-R BT.601) | `pipeline`, `main`, `app/server` |
| `gaussian_kernel1d(sigma, order)` | $\phi(x) \propto e^{-x^2/(2\sigma^2)}$, $g' = \frac{x}{\sigma^2}\phi$, $g'' = (\frac{x^2}{\sigma^4}-\frac{1}{\sigma^2})\phi$ | `gaussian_blur`, `hessian_eigenvalues` |
| `gaussian_blur(img, sigma)` | Ayrılabilir 1B korelasyon ($\sigma \le 10$); büyük $\sigma$ için FFT alanında $e^{-2\pi^2\sigma^2(f_x^2+f_y^2)}$ çarpımı | `pipeline` (PSD yumuşatma), `feature_enhancement` (yerel normalizasyon), `synthetic` |
| `gabor_kernel(...)` | $g(x,y) = \exp\!\left(-\frac{x'^2 + \gamma^2 y'^2}{2\sigma^2}\right)\cos\!\left(\frac{2\pi x'}{\lambda}+\psi\right)$ | `feature_enhancement` (12 yönlü, çok ölçekli banka) |
| `fft_correlate_many(img, kernels)` | Korelasyon teoremi: $\mathcal{F}^{-1}\{\mathcal{F}(I_{\text{pad}})\cdot\mathcal{F}(K_{\text{flip}})\}$ (görüntü FFT'si tek seferde) | `feature_enhancement` (`apply_gabor_bank`) |
| `erode` / `dilate` / `opening` / `white_tophat` | Düz gri ton morfoloji: $\min/\max_{(i,j)\in SE} I(y+i-c_y, x+j-c_x)$; dikdörtgen SE için ayrılabilir hızlı yol | `fourier_filter` (spektral arka plan), `feature_enhancement` (yönlü doğrusal açma), `segmenter`, `evaluator` |
| `max_filter(img, size)` | Ayrılabilir kayan pencere maksimumu (`symmetric` sınır) | `fourier_filter` (yerel spektral tepe arama) |
| `median_filter(img, k)` | `sliding_window_view` + `np.partition(..., k²//2)` (64 satırlık bloklarla bellek dostu) | `segmenter` (`refine_with_intensity`) |
| `connected_components(mask)` | Vektörize union-find (`np.minimum.at` + işaretçi atlama `parent = parent[parent]`) | `segmenter`, `evaluator`, `hysteresis_threshold` |
| `region_axes(labels, n)` | Piksel kovaryans matrisi $C$ özdeğerleri $\lambda_{1,2}$; büyük/küçük eksen $4\sqrt{\lambda_{1,2}}$ | `segmenter` (`filter_elongated`) |
| `skeletonize(mask)` | Vektörize Zhang–Suen 2 alt-adımlı inceltme | `segmenter` (`filter_elongated`, `extract_skeleton`) |
| `otsu_threshold(img)` | Sınıflar arası varyans $\sigma_B^2(t) = w_1(t)w_2(t)(\mu_1(t)-\mu_2(t))^2$ maksimizasyonu | `segmenter` (`segment_hysteresis`, `segment_cracks`) |
| `hysteresis_threshold(img, low, high)` | `img > low` 4-bağlı bileşenlerinden `img > high` içerenlerin korunması | `segmenter` (`segment_hysteresis`) |
| `sauvola_threshold(img, w, k)` | İntegral görüntü ile yerel $m, s$; $T = m(1 + k(s/R - 1))$ | `segmenter` (`segment_cracks`, legacy) |
| `sato(img, sigmas)` | Gauss türevli Hessian matrisi özdeğeri $\lambda_1$; $\max_\sigma \sigma^2 \max(\lambda_1, 0)$ | `feature_enhancement` (`multiscale_ridge`) |
| `estimate_noise_sigma(img)` | Immerkaer Laplace-fark maskesi $N=[[1,-2,1],[-2,4,-2],[1,-2,1]]$; $\hat{\sigma}_n = \frac{\sqrt{\pi/2}}{6(W-2)(H-2)}\sum|I*N|$ | `pipeline` (gürültüye uyarlamalı yöntem seçimi + kontrast-SNR süzgeci) |
| `resize_bilinear(img, h, w)` | Küçültmede blok ortalama + piksel merkezli bilinear enterpolasyon | `app/server` (büyük kamera yüklemeleri) |
| `draw_line(img, p, q, ...)` | Doğru parçasına kapsül uzaklığı $d$; sert veya yumuşak (anti-aliased) çizim | `synthetic`, `scripts/make_icons.py` |
