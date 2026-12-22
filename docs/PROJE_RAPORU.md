# Screen Scratch Fourier — Teknik Proje Raporu

**Proje Adı:** Screen Scratch Fourier — Fourier Alanında Periyodik Izgara Bastırma ve Çok Ölçekli Ekran Çiziği Tespit Sistemi  
**Geliştirici:** Osman Öğütçü  
**Depo:** https://github.com/Osmanogutcu/screen-scratch-fourier  
**Lisans:** MIT  

---

## 1. Özet

Bu proje, ekran yüzeylerinden (telefon, tablet, monitör) alınan görüntülerdeki çizik ve çatlakları derin öğrenme kullanmadan, tamamen **klasik sinyal ve görüntü işleme** yöntemleriyle tespit eden uçtan uca bir muayene sistemidir. Sistemin ayırt edici iki yönü vardır:

1. **Frekans Alanı Ayrıştırması:** Ekran piksellerinin oluşturduğu düzenli ızgara ve moiré girişimi, 2B Hızlı Fourier Dönüşümü (FFT) alanında ayrık spektral tepeler olarak otomatik tespit edilip yinelemeli Gaussian Notch filtresiyle bastırılır; düzensiz çizik sinyalleri korunur.
2. **Şeffaf Hesaplama (Saf NumPy Çekirdeği):** Hesaplama çekirdeğinde (`src/`) yalnızca NumPy ve standart kütüphane kullanılır; üretim kodunda (`src/`, `app/`, `main.py`) OpenCV, SciPy, scikit-image ve hazır `np.fft` kullanılmaz (Pillow yalnızca dosya okuma/yazma, Matplotlib yalnızca rapor çizimi içindir). Cooley–Tukey radix-2 / Bluestein FFT (`src/npfft.py`) dahil tüm algoritmalar (`src/npimg.py`) açık formüllerle yazılmış ve **30 otomatik birim/eşdeğerlik testi** ile doğrulanmıştır.

Sistem ayrıca FastAPI arka ucu, canlı kamera/kırpma destekli mobil PWA arayüzü, otomatik `PASS/WARN/FAIL` kalite kararı, toplu analiz (CSV) ve Docker dağıtım desteği sunar.

---

## 2. Problem Tanımı

Yakın çekim ekran görüntülerinde çizik tespiti dört temel fiziksel etki nedeniyle zordur:

- **Piksel ızgarası:** Ekran alt-piksel sınırları, çiziklerle aynı genişlik (1–2 px) ve koyuluk profiline sahiptir.
- **Moiré desenleri:** Kamera sensör ızgarası ile ekran ızgarası arasındaki frekans farkı görüntü boyunca dalgalı şeritler oluşturur.
- **Düzensiz aydınlatma:** Lokal parlama (*glare*) ve vinyet nedeniyle sabit eşikleme başarısız olur.
- **Düşük kontrastlı ince çizikler:** 1 px genişliğinde, eğri ve soluk çizikler standart kenar/eşik yöntemlerinde kopar veya kaybolur.

---

## 3. Yöntem ve Matematiksel Temeller

İşlem hattı 5 ana aşamadan oluşur:

### 3.1. Moisan Periyodik + Düzgün Ayrıştırması (PSD)
Döndürülmüş ızgaralarda (12°, 30°, 45°) görüntünün karşı kenarları süreksizdir; bu durum FFT'de şiddetli kenar sızıntısına (haç biçimli artefakt) yol açar. Moisan (2011) ayrıştırmasıyla görüntü $u = p + s$ biçiminde periyodik ($p$) ve düzgün ($s$) bileşenlerine ayrılır. Notch yalnızca $p$'ye uygulanır; $s$ ise Gauss alçak geçiren filtreden geçirilip ($G_\sigma * s$) geri eklenir.

### 3.2. Açık 2B FFT ve Yinelemeli Hibrit Gaussian Notch
- **FFT (`src/npfft.py`):** $N = 2^p$ boyutlarında bit-ters sıralamalı yinelemeli Cooley–Tukey radix-2 kelebek işlemi ($O(N \log N)$), keyfi boyutlarda Bluestein (chirp-z) konvolüsyonu kullanılır. 2B dönüşüm ayrılabilirlik özelliğiyle satır → sütun olarak hesaplanır.
- **Hibrit Tepe Tespiti:** Log-genlik spektrumundan $9 \times 9$ morfolojik açma (top-hat) ile yerel arka plan çıkarılır; $\mu + k\sigma$ üzerindeki yerel maksimumlar ile merkezden uzak ($> 2r_{\text{exc}}$) global eşik birleştirilir.
- **Yinelemeli Notch:** Moiré gibi FFT ızgarasına tam oturmayan sızıntılı tepeleri temizlemek için 3 tur boyunca filtrelenmiş spektrum yeniden taranır; her tepe ve eşlenik simetriği Gaussian bant-durduran filtre ile bastırılır:
  $$H(u,v) = \prod_i \left(1 - e^{-\frac{d_{1,i}^2}{2 d_0^2}}\right)\left(1 - e^{-\frac{d_{2,i}^2}{2 d_0^2}}\right)$$

### 3.3. Homomorfik Aydınlatma Düzeltmesi
Izgara temizlendikten sonra log alanında ($\ln(I+1)$) yüksek geçiren Gauss transfer fonksiyonuyla düşük frekanslı parlama bastırılır, çizik kontrastı dengelenir. Notch'un homomorfikten önce uygulanması, logaritmanın doğrusal olmamasından kaynaklanan karışım harmoniklerini önler.

### 3.4. Çok Ölçekli Çizgi Güçlendirme (Gabor + Sato + CFAR)
- **Gabor Bankası:** 12 yön ($0^\circ, 15^\circ, \dots, 165^\circ$) ve 2 ölçekte ($\sigma \in \{1.5, 2.5\}$) sıfır ortalamalı çekirdekler uygulanır; ardından 15 px yönlü doğrusal açma ile kısa gürültü lekeleri bastırılır.
- **Sato Hessian Filtresi:** 4 ölçekte ($\sigma \in \{1.0, 1.5, 2.0, 3.0\}$) Gauss türevli Hessian özdeğeri $\lambda_1$ hesaplanır: $R = \max_\sigma \sigma^2 \max(\lambda_1, 0)$.
- **Füzyon ve Yerel Normalizasyon:** İki yanıt geometrik ortalamayla birleştirilir ($\sqrt{R_{\text{gabor}} \cdot R_{\text{sato}}}$) ve CFAR benzeri yerel arka plan normalizasyonu ($F / (G_{32}*F + 0.5\bar{F})$) uygulanır.

### 3.5. Histerezis Segmentasyon, Şekil Filtresi ve Kalite Kararı
- Otsu eşiğine göre ölçeklenmiş histerezis ($T_{\text{low}} = 0.65 \cdot T_{\text{Otsu}}$, $T_{\text{high}} = 1.4 \cdot T_{\text{Otsu}}$) ile soluk çizik uçları kopmadan bağlanır.
- Vektörize union-find bağlı bileşen analizi, kovaryans elips eksenleri ve Zhang–Suen iskelet uzunluğuyla kısa/yuvarlak lekeler elenir.
- $15 \times 15$ yerel medyan filtresiyle maske gerçek koyu piksellere daraltılır ve $< 10\text{ px}$ kalıntılar silinir.
- **Fiziksel Kontrast-SNR Süzgeci:** Göreli ölçeklemenin çiziksiz ekranlarda yanlış alarm üretmesini önlemek için çentik sonrası fiziksel görüntüdeki ortalama yerel medyan kararması $\bar{\Delta}(C_k) \ge \max(9.5,\; 1.9\,\hat{\sigma}_n)$ koşulunu sağlamayan aday bileşenler elenir.
- **Gürültüye Uyarlamalı Yöntem Seçimi:** Immerkaer Laplace-fark maskesiyle $\hat{\sigma}_n > 7.5$ kestirildiğinde ikinci türev tabanlı Sato otomatik devre dışı bırakılıp yalnız Gabor + $\sigma=1.0$ ön-yumuşatma uygulanır.
- Son olarak `classify_quality` hasar yüzdesi ve çizik sayısına göre **`PASS` / `WARN` / `FAIL`** muayene kararını üretir.

---

## 4. Yazılım Mimarisi ve Doğrulama

| Katman | Dosyalar | Görev |
|---|---|---|
| Açık Matematik Çekirdeği | `src/npfft.py`, `src/npimg.py` | Cooley–Tukey/Bluestein FFT ve tüm görüntü işleme operatörleri |
| Tespit Hattı | `src/preprocessor.py`, `fourier_filter.py`, `feature_enhancement.py`, `segmenter.py`, `pipeline.py` | Uçtan uca yapılandırılabilir hat ve sayısal hesap izi (`trace`) |
| Değerlendirme & Veri | `src/evaluator.py`, `src/synthetic.py`, `src/visualize.py` | Piksel/tolerans metrikleri, kalite kararı, sentetik veri üreteci |
| Web & Mobil PWA | `app/server.py`, `app/static/*`, `baslat.bat`, `Dockerfile` | FastAPI API (`/analyze`, `/batch`, `/demo`, `/network`), kamera+ROI, PDF rapor |
| Otomatik Testler | `tests/test_npfft_reference.py`, `test_npimg_reference.py`, `test_no_blackbox.py`, `test_noise_adaptive.py`, `test_scratch_free.py`, `test_api.py` | 30/30 eşdeğerlik, saf NumPy çekirdek, çiziksiz ekran ve API testi |

---

## 5. Deneysel Sonuçlar

Aşırı uyumu (*overfitting*) önlemek için parametre araması (`tune.py`) yalnızca doğrulama tohumlarında (`0..7`), tüm raporlanan başarı skorları ise ayarda hiç kullanılmamış test tohumlarında (`1000+`) ölçülmüştür (Donanım: 12th Gen Intel Core i7-12700H, 16 GB RAM, Python 3.12.10, NumPy 2.5.4).

**Düz Izgara (0°, 20 test numunesi):**

| Yöntem | Kesin IoU | Kesin F1 | Tol-F1 (≤ 2 px) | Ortalama Süre |
|---|---|---|---|---|
| Legacy (ilk sürüm) | 0.262 ± 0.056 | 0.412 ± 0.074 | 0.593 ± 0.106 | 0.72 s |
| Gabor (hızlı) | 0.657 ± 0.058 | 0.792 ± 0.042 | 0.966 ± 0.024 | 4.11 s |
| **Hybrid (Gabor + Sato)** | **0.658 ± 0.057** | **0.792 ± 0.041** | **0.969 ± 0.024** | 5.59 s |

**Çok Açılı Dayanıklılık (10 test numunesi / açı) ve Çiziksiz Ekran Özgüllüğü:**

| Izgara Açısı | `legacy` Tol-F1 | `hybrid` Kesin IoU | `hybrid` Tol-F1 |
|---|---|---|---|
| 0° | 0.589 ± 0.125 | 0.637 | **0.962 ± 0.021** |
| 12° | 0.603 ± 0.165 | 0.613 | **0.939 ± 0.045** |
| 30° | 0.603 ± 0.110 | 0.628 | **0.950 ± 0.030** |
| 45° | 0.596 ± 0.096 | 0.620 | **0.946 ± 0.031** |

- **Çiziksiz (temiz) ekran testi (4 açı × 4 tohum = 16 numune):** Kontrast-SNR süzgeci kapalıyken `0/16 PASS` (ortalama `%24.0` yanlış alarm alanı), önerilen kontrast-SNR süzgeciyle **`16/16 PASS` (`%0.0` yanlış alarm)**.

### 5.1. Ablasyon Deneyi (`experiments.py`)

Her bir mimari bileşenin eğilim katkısını ölçmek için 4 test tohumunda (`1000..1003`) 0° ve 45° ızgaralarda bileşenler sırayla kapatılmıştır:

![Ablasyon Deneyi](../assets/ablation_chart.png)

| Konfigürasyon | 0° Tol-F1 | 45° Tol-F1 | 0° Kesin IoU |
|---|---|---|---|
| **Tam Hat (Hybrid)** | **0.973** | **0.943** | **0.637** |
| − Moisan P+D Yok | 0.975 | 0.948 | 0.636 |
| − Yinelemeli Çentik Yok | 0.973 | 0.966 | 0.637 |
| − Eski Sıra (Homo→Notch) | 0.972 | 0.968 | 0.636 |
| − Yerel CFAR Normalizasyon Yok | 0.955 | 0.918 *(−0.024)* | 0.626 |
| − Sato Yok (Yalnız Gabor) | 0.975 | 0.943 | 0.640 |
| − Gabor Yok (Yalnız Sato) | 0.918 *(−0.054)* | 0.907 *(−0.035)* | 0.585 *(−0.052)* |
| − Yoğunluk İnceltme Yok | 0.951 *(−0.021)* | 0.924 *(−0.018)* | 0.593 *(−0.044)* |
| İlk Sürüm (Legacy) | 0.581 | 0.533 | 0.261 |

### 5.2. Gürültü Dayanıklılık Analizi

Sensör gürültüsü $\sigma_n \in \{0, 3, 6, 8, 10, 12, 15, 20\}$ aralığında artırıldığında:

![Gürültü Dayanıklılık Eğrisi](../assets/noise_robustness.png)

- Normal gürültüde ($\sigma_n \le 6$) hem `hybrid` (`0.938–0.965`) hem `gabor` (`0.938–0.965`), ilk sürümü (`0.582–0.642`) belirgin şekilde geçer.
- Yüksek gürültüde ($\sigma_n = 10$) sabit hibrit içindeki Sato filtresi ikinci türev nedeniyle `0.082`'ye çökerken, Immerkaer tabanlı **gürültüye uyarlamalı hibrit** Sato'yu otomatik devre dışı bırakarak skoru **`0.690`** seviyesine taşır (kullanıcının elle preset değiştirmesine gerek yoktur). $\sigma_n = 20$ sistemin çalışma sınırıdır.

### 5.3. Saf NumPy Adım Süreleri

![Süre Dağılımı](../assets/timing_breakdown.png)

20 numunelik ana testte hibrit hattın ortalaması **5.59 s**; 4 numunelik adım bazlı zamanlama profilinde (toplam **7.38 s** / 512×512): FFT + Çentik `670 ms (%9.1)`, Homomorfik `933 ms (%12.6)`, Gabor + Sato `3722 ms (%50.4)`, Segmentasyon + Kontrast-SNR `2057 ms (%27.9)`.

---

## 6. Sınırlamalar ve Gelecek Çalışmalar

- Mevcut kantitatif skorlar gerçekçi sentetik veri seti üzerindedir; gerçek kamera/lens kombinasyonları için saha veri setiyle kalibrasyon yapılmalıdır.
- Izgara çizgilerine tam paralel uzanan uzun düz çizikler notch filtresinde kısmen zayıflayabilir.
- Gelecek sürümlerde gerçek etiketli ekran veri seti, bulut HTTPS yayını (tam çevrimdışı mobil PWA) ve çizik derinliği tahmini hedeflenmektedir.

---

## 7. Sunum İçin Soru–Cevap Hazırlığı

1. **"Neden derin öğrenme (YOLO / U-Net) yerine klasik görüntü işleme kullandınız?"**  
   Etiketli ekran çiziği veri seti toplamak pahalıdır; ayrıca fiziksel olarak periyodik ızgara ile periyodik olmayan çiziği ayırmak için Fourier dönüşümü doğrudan matematiksel bir çözüm sunar, eğitim gerektirmez ve her adımı yorumlanabilir.
2. **"Neden OpenCV veya `np.fft` kullanmadınız?"**  
   Hazır fonksiyonlar kara kutu gibi davranır. Hesaplama çekirdeğindeki (`src/`) tüm algoritmaları yalnızca NumPy ile açık yazarak matematiği görünür kıldık; üstelik `tests/` içinde OpenCV/SciPy/scikit-image/`np.fft` ile belirtilen sayısal toleranslar dahilinde eşdeğerliğini **30 otomatik testle** kanıtladık.
3. **"Piksel IoU ~0.66 iken Tol-F1 neden ~0.97?"**  
   Çizikler 1–3 piksel genişliğindedir; tahmin çizgisi gerçek etiketten sadece 1 piksel kaydığında piksel IoU yarıya düşer. Çatlak/çizik literatüründe (ör. Shi vd. / CrackForest) bu yüzden ≤ 2 px mesafe toleranslı Tol-F1 standart metriktir.
4. **"Açılı ızgarada ve çiziksiz ekranlarda yanlış alarm sorununu nasıl çözdünüz?"**  
   Döndürülmüş ızgara kenar sızıntısı için Moisan P+D, hibrit tepe tespiti ve yerel CFAR kullandık; ayrıca göreli Otsu eşiklemesinin temiz ekranlarda gürültüyü büyütmesini önlemek için çentik sonrası fiziksel görüntü üzerinde kontrast-SNR kapısı ekleyerek **16/16 temiz ekranda %100 `PASS`** ve `12°` açılı ızgarada **`0.939` Tol-F1** elde ettik.
5. **"Gerçek telefonda nasıl çalışıyor?"**  
   FastAPI sunucusu bir PWA arayüzü sunar. Telefonda arka kamera vizörüyle ekran fotoğrafı çekilip kırpma (ROI) aracıyla yalnızca ekran yüzeyi seçilir, sunucu saf NumPy ile analiz edip `PASS/WARN/FAIL` kararını ve tüm ara adımları döndürür.
6. **"Parametrelerde aşırı uyum (overfitting) olmadığını nereden biliyorsunuz?"**  
   `tune.py` yalnızca 0..7 tohumlarında çalışır; `benchmark.py` ve `experiments.py` ise tamamen ayrı 1000+ test tohumlarında ölçüm yapar.
7. **"Bu kadar adım gerçekten gerekli mi, birini çıkarsak ne olur?"**  
   Ablasyon ve özgüllük deneylerimiz kritik adımları sayısal olarak kanıtlıyor: Kontrast-SNR kapısı kapatıldığında çiziksiz ekranlarda `16/16 PASS` yerine `0/16 PASS` (%24 yanlış alan) oluşuyor; Gabor kapatıldığında 0° skoru `0.973`'ten `0.918`'e, Yerel CFAR kapatıldığında 45° skoru `0.943`'ten `0.918`'e, yoğunluk inceltme kapatıldığında kesin IoU `0.637`'den `0.593`'e düşüyor.
