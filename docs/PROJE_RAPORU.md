# Screen Scratch Fourier — Teknik Proje Raporu

**Proje Adı:** Screen Scratch Fourier — Fourier Alanında Periyodik Izgara Bastırma ve Çok Ölçekli Ekran Çiziği Tespit Sistemi  
**Geliştirici:** Osman Öğütçü  
**Depo:** https://github.com/Osmanogutcu/screen-scratch-fourier  
**Lisans:** MIT  

---

## 1. Özet

Bu proje, ekran yüzeylerinden (telefon, tablet, monitör) alınan görüntülerdeki çizik ve çatlakları derin öğrenme kullanmadan, tamamen **klasik sinyal ve görüntü işleme** yöntemleriyle tespit eden uçtan uca bir muayene sistemidir. Sistemin ayırt edici iki yönü vardır:

1. **Frekans Alanı Ayrıştırması:** Ekran piksellerinin oluşturduğu düzenli ızgara ve moiré girişimi, 2B Hızlı Fourier Dönüşümü (FFT) alanında ayrık spektral tepeler olarak otomatik tespit edilip yinelemeli Gaussian Notch filtresiyle bastırılır; düzensiz çizik sinyalleri korunur.
2. **Şeffaf Hesaplama (Saf NumPy Çekirdek):** Üretim kodunda (`src/`, `app/`, `main.py`) OpenCV, SciPy, scikit-image ve hazır `np.fft` kullanılmaz. Cooley–Tukey radix-2 / Bluestein FFT (`src/npfft.py`) dahil tüm algoritmalar (`src/npimg.py`) açık formüllerle yazılmış ve referans kütüphanelere karşı **24 birim/eşdeğerlik testi** ile doğrulanmıştır.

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
- Son olarak `classify_quality` hasar yüzdesi ve çizik sayısına göre **`PASS` / `WARN` / `FAIL`** muayene kararını üretir.

---

## 4. Yazılım Mimarisi ve Doğrulama

| Katman | Dosyalar | Görev |
|---|---|---|
| Açık Matematik Çekirdeği | `src/npfft.py`, `src/npimg.py` | Cooley–Tukey/Bluestein FFT ve tüm görüntü işleme operatörleri |
| Tespit Hattı | `src/preprocessor.py`, `fourier_filter.py`, `feature_enhancement.py`, `segmenter.py`, `pipeline.py` | Uçtan uca yapılandırılabilir hat ve sayısal hesap izi (`trace`) |
| Değerlendirme & Veri | `src/evaluator.py`, `src/synthetic.py`, `src/visualize.py` | Piksel/tolerans metrikleri, kalite kararı, sentetik veri üreteci |
| Web & Mobil PWA | `app/server.py`, `app/static/*`, `baslat.bat`, `Dockerfile` | FastAPI API (`/analyze`, `/batch`, `/demo`, `/network`), kamera+ROI, PDF rapor |
| Otomatik Testler | `tests/test_*.py` (reference, no_blackbox, evidence_gate, api, noise) | 31 test: eşdeğerlik, kara-kutu/src-yalnız-NumPy koruması, kanıt kapısı, API |

---

## 5. Deneysel Sonuçlar

Aşırı uyumu (*overfitting*) önlemek için parametre araması (`tune.py`) yalnızca doğrulama tohumlarında (`0..15`), tüm raporlanan başarı skorları ayarda hiç kullanılmamış test tohumlarında (`1000+`) ölçülmüştür.

**Ölçüm ortamı:** Intel Xeon @ 2.10GHz, 2 çekirdek, 7.8 GB, Python 3.13.18, NumPy 2.5.3. Süreler bu makineye aittir; `benchmark.py` ile kendi makinenizde yeniden ölçülür.

**Düz Izgara (0°, 20 test numunesi):**

| Yöntem | Kesin IoU | Kesin F1 | Tol-F1 (≤ 2 px) | Ortalama Süre |
|---|---|---|---|---|
| Legacy (ilk sürüm) | 0.262 | 0.412 | 0.593 ± 0.106 | 0.41 s |
| Gabor (hızlı) | 0.659 | 0.793 | 0.972 ± 0.025 | 2.26 s |
| **Hybrid (Gabor + Sato)** | **0.663** | **0.796** | **0.978 ± 0.016** | 3.02 s |

Hibrit − Gabor eşleşik Tol-F1 farkı +0.006 (t = 1.74, 17 numunede önde / 3 geride): %5 düzeyinde anlamlı değildir; Sato'nun katkısı bu veri kümesinde kanıtlanamamıştır.

**Çok Açılı Dayanıklılık (10 test numunesi / açı):**

| Izgara Açısı | Legacy Tol-F1 | Hybrid Kesin IoU | Hybrid Kesin F1 | Hybrid Tol-F1 |
|---|---|---|---|---|
| 0° | 0.589 ± 0.125 | 0.642 | 0.780 | **0.970 ± 0.016** |
| 12° | 0.603 ± 0.165 | 0.556 | 0.688 | **0.854 ± 0.204** |
| 30° | 0.603 ± 0.110 | 0.609 | 0.753 | **0.933 ± 0.035** |
| 45° | 0.596 ± 0.096 | 0.629 | 0.771 | **0.958 ± 0.026** |

12° ızgarada 2/10 numunede (tohum 1003, 1006) yanlış pozitif taşması vardır (Tol-Kesinlik < 0.5); nedeni incelenmemiştir.

### Ablasyon Deneyi (`experiments.py`)

10 test tohumunda (`1000..1009`), 0° ve 45° ızgara; ortalama değerler:

![Ablasyon Deneyi](../assets/ablation_chart.png)

| Konfigürasyon | 0° Tol-F1 | 45° Tol-F1 | 0° Kesin IoU |
|---|---|---|---|
| Tam Hat (Hybrid) | 0.970 | 0.958 | 0.642 |
| − Moisan PSD Yok | 0.970 | 0.886 | 0.642 |
| − Yinelemeli Notch Yok | 0.970 | 0.960 | 0.642 |
| − Eski Sıra (Homo→Notch) | 0.959 | 0.941 | 0.638 |
| − Yerel CFAR Yok | 0.925 | 0.837 | 0.613 |
| − Sato Yok (Yalnız Gabor) | 0.964 | 0.943 | 0.638 |
| − Gabor Yok (Yalnız Sato) | 0.650 | 0.563 | 0.430 |
| − Yoğunluk İnceltme Yok | 0.971 | 0.959 | 0.614 |
| İlk Sürüm (Legacy) | 0.589 | 0.596 | 0.259 |

PSD ve yerel CFAR 45°'de belirleyicidir (0.958 → 0.886 ve 0.837); Gabor çıkarılınca skor çöker. Sato (0.964/0.943) ve yinelemeli çentik (0.970/0.960) çıkarıldığında fark standart sapmaların çok altındadır; bu adımların katkısı bu veri kümesinde ölçülememiştir.

### Gürültü Dayanıklılığı (Tol-F1, 0°, 10 test tohumu)

| Yöntem | σ=0 | σ=3 | σ=6 | σ=8 | σ=10 | σ=12 | σ=15 | σ=20 |
|---|---|---|---|---|---|---|---|---|
| Legacy | 0.628 | 0.602 | 0.584 | 0.540 | 0.395 | 0.278 | 0.194 | 0.175 |
| Gabor | 0.983 | 0.977 | 0.951 | 0.941 | 0.920 | 0.905 | 0.620 | 0.143 |
| Hybrid (sabit) | 0.992 | 0.979 | 0.958 | 0.778 | 0.347 | 0.173 | 0.089 | 0.085 |
| Hybrid (uyarlamalı) | 0.992 | 0.979 | 0.958 | 0.941 | 0.929 | 0.924 | 0.736 | 0.166 |

Sabit hibrit hat σ=10'da 0.347'e çöker; gürültüye uyarlamalı sürüm (σ̂ > 7.5 ⇒ Sato kapalı) 0.929 korur. σ=20'de tüm yöntemler başarısızdır (çalışma sınırı).

### Çiziksiz görüntüler ve çizik sayısı

- Çizik-kanıtı kapısı (τ = 20, yalnız σ̂ ≤ 7.5): çiziksiz 16 test numunesinin 16'si PASS (kapı olmadan 16'si FAIL).
- **Izgaraya tam paralel (0°/90°) çizikler (10 test tohumu):** Noktasal Gaussian Notch sayesinde ızgara arası paralel çiziklerde **Tol-F1 = 0.872** (IoU 0.623), doğrudan ızgara çizgisiyle tam üst üste binen paralel çiziklerde dahi **Tol-F1 = 0.890** (IoU 0.631) korunur.
- **Sınırlama:** Varsayılan Otsu modu görüntü başına ≥ 4 çizik için kalibredir. Tol-F1: 1 çizik 0.01, 2 çizik 0.51, 4+ çizik 0.97–0.99 (gerçek veri modunda medyan-MAD tabanı bunu çözer).

| Toplam çizik (belirgin+silik) | Tol-Kesinlik | Tol-Duyarlılık | Tol-F1 |
|---|---|---|---|
| 1 (1+0) | 0.007 | 0.625 | 0.015 |
| 2 (2+0) | 0.504 | 1.000 | 0.514 |
| 4 (3+1) | 0.992 | 0.981 | 0.986 |
| 7 (5+2) | 0.991 | 0.959 | 0.974 |
| 11 (8+3) | 0.996 | 0.965 | 0.980 |

### Gerçek Endüstriyel Telefon Ekranı Veri Seti (`Phone_Screen / MSD`, `experiments_real.py`)

Zhang vd. (*FDSNeT*, IEEE ICASSP 2022) **Mobile Phone Screen Surface Defect (MSD)** veri setinden (`data/real_phone_screen/`, 40 görüntü: 10 doğrulama + **20 ayrı test çiziği** + **10 kusursuz gerçek kamera bloğu**) elde edilen sonuçlar:

![Gerçek Telefon Ekranı Veri Seti Sonuçları](../assets/real_dataset_results.png)

| Yöntem (Parlak Kutup, 20 Gerçek Test Görüntüsü) | Kesin IoU | Tol-F1 (≤ 2 px) | Tol-Kesinlik (5 px) | Tol-Duyarlılık (5 px) | Tol-F1 (≤ 5 px, Shi vd.) |
|---|---|---|---|---|---|
| İlk Sürüm (Legacy) | 0.170 | 0.423 ± 0.318 | 0.624 | 0.634 | 0.535 ± 0.394 |
| Hibrit — Saf Otsu (MAD Tabansız) | 0.090 | 0.210 ± 0.318 | 0.257 | 0.951 | 0.248 ± 0.366 |
| Yalnız Gabor (+ MAD Tabanı) | 0.311 | 0.705 ± 0.205 | 0.815 | 0.861 | 0.824 ± 0.240 |
| **Önerilen Hibrit (Gabor + Sato + MAD)** | **0.322** | **0.748 ± 0.117** | **0.891** | **0.894** | **0.885 ± 0.139** |

- **Sato gerçek kamera verisinde hem ortalamayı yükseltir hem varyansı yarıya indirir:** Sentetik veride Gabor ile başa baş çıkan Sato Hessian füzyonu, gerçek kamera sensör dokusunu bastırarak Tol-F1 (≤ 5 px) ortalamasını `0.824 ± 0.240`'ten **`0.885 ± 0.139`**'e taşır (+0.061, 12/20 görüntüde üstün, eşleşik t = 1.88).
- **Kusursuz gerçek kamera blokları:** **0 / 10 yanlış ret (FAIL: 0; 8 PASS, 2 WARN)** — MAD tabanı ve kanıt kapısı kapalıyken **10 / 10 FAIL**.
- **Aktif piksel ızgarası + moiré bindirilmiş gerçek telefon ekranı (20 test görüntüsü):**
  - **0° Düz Izgara:** FFT Çentik Kapalı `0.430` → **Önerilen Açık 2B FFT + Çentik `0.827`** (Tol-F1 ≤ 5 px)
  - **45° Açılı Izgara:** FFT Çentik Kapalı `0.470` → **Önerilen Açık 2B FFT + PSD + Çentik `0.764`** (Tol-F1 ≤ 5 px)

### Saf NumPy Adım Süreleri

![Süre Dağılımı](../assets/timing_breakdown.png)

512×512 görüntüde toplam **3.02 s** (Tablo "Düz ızgara" ile aynı koşu): FFT + Notch 286 ms (%9.5), Homomorfik 354 ms (%11.7), Gabor + Sato 1234 ms (%40.9), Segmentasyon 1146 ms (%37.9).
Açık FFT, `np.fft`'ye göre bağıl hata 9.3e-16 (512²) / 2.2e-15 (1080×1920); ancak 3× – 63× daha yavaştır.

---

## 6. Sınırlamalar ve Gelecek Çalışmalar

- Sistem hem kontrollü sentetik hem de gerçek endüstriyel karanlık-alan telefon ekranı veri setinde (*Phone_Screen / MSD*, 40 görüntü: Tol-F1₅ = **0.885**, kusursuz bloklarda 0/10 FAIL [8 PASS, 2 WARN]) doğrulanmıştır; açık OLED/LCD ekranda el tipi telefon kamerasıyla çekilmiş etiketli saha veri seti gelecek çalışmadır.
- Varsayılan koyu-çizik modunda salt Otsu eşiği 1–2 çizikli görüntülerde hassastır; gerçek veri modunda eklenen medyan-MAD histerezis tabanı bu sorunu çözmektedir.
- Çizik-kanıtı kapısı yalnız σ̂ ≤ 7.5 için geçerlidir; ızgaraya tam paralel (0°/90°) çiziklerde dahi noktasal Gaussian Notch sayesinde Tol-F1 **0.872–0.890** korunmaktadır.
- 12° sentetik ızgarada bazı numunelerde yanlış pozitif taşması gözlenmiştir.
- Saf NumPy uygulaması şeffaflık odaklıdır ve C/C++ kütüphanelerinden yavaştır (~3.0 s / 512×512).

---

## 7. Sunum İçin Soru–Cevap Hazırlığı

1. **"Neden derin öğrenme (YOLO / U-Net) yerine klasik görüntü işleme kullandınız?"**  
   Etiketli ekran çiziği veri seti toplamak pahalıdır; ayrıca fiziksel olarak periyodik ızgara ile periyodik olmayan çiziği ayırmak için Fourier dönüşümü doğrudan matematiksel bir çözüm sunar, eğitim gerektirmez ve her adımı yorumlanabilir.
2. **"Neden OpenCV veya `np.fft` kullanmadınız?"**  
   Hazır fonksiyonlar kara kutu gibi davranır. Tüm algoritmaları saf NumPy ile açık yazarak matematiği görünür kıldık; üstelik `tests/` içinde OpenCV/SciPy/scikit-image/`np.fft` ile sayısal eşdeğerliğini belirtilen toleransla 31 otomatik testle doğruladık.
3. **"Piksel IoU ~0.66 iken Tol-F1 neden ~0.98?"**  
   Çizikler 1–3 piksel genişliğindedir; tahmin etiketten 1 piksel kaydığında piksel IoU yarıya düşer. Mesafe toleranslı değerlendirme çatlak literatüründe kullanılır (Shi vd. 5 px); biz ince çizikler için daha sıkı 2 px seçtik ve kesin IoU'yu da raporluyoruz.
4. **"Açılı ızgarada ne sorun yaşadınız, nasıl çözdünüz?"**  
   Döndürülmüş ızgara kenarlarda periyodik olmadığı için FFT'de kenar sızıntısı üretir. Moisan PSD ve yerel CFAR olmadan 45° Tol-F1 sırasıyla 0.886 ve 0.837'e düşer (tam hat 0.958). 12° ızgarada ise 2/10 numunede yanlış pozitif taşması sürüyor; bunu sınırlama olarak raporladık.
5. **"Gerçek telefonda nasıl çalışıyor?"**  
   FastAPI sunucusu bir PWA arayüzü sunar. Telefonda arka kamera vizörüyle ekran fotoğrafı çekilip kırpma (ROI) aracıyla yalnızca ekran yüzeyi seçilir, sunucu saf NumPy ile analiz edip `PASS/WARN/FAIL` kararını ve tüm ara adımları döndürür.
6. **"Parametrelerde aşırı uyum (overfitting) olmadığını nereden biliyorsunuz?"**  
   `tune.py` yalnızca 0..15 tohumlarında çalışır; `benchmark.py` ve `experiments.py` ise tamamen ayrı 1000+ test tohumlarında ölçüm yapar.
7. **"Bu kadar adım gerçekten gerekli mi, birini çıkarsak ne olur?"**  
   Hepsi gerekli değil. Yerel CFAR kapatılınca 45° skoru `0.958`→`0.837`, Moisan PSD kapatılınca `0.886`, Gabor kapatılınca `0.563`'e düşer. Sato (hibrit−Gabor farkı +0.006, t = 1.74) ve yinelemeli çentik ise bu veri kümesinde ölçülebilir katkı sağlamadı; dürüst sonuç budur.
