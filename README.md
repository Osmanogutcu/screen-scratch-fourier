# Screen Scratch Fourier

Ekran yüzeyindeki çizik/çatlakları, piksel ızgarası ve moiré gibi periyodik desenlerin
**Fourier alanında** bastırılmasına dayanan, **tamamen saf NumPy** ile yazılmış şeffaf görüntü işleme hattı ve **web / mobil PWA** uygulaması.

![Örnek Analiz Paneli](assets/analiz_paneli.jpg)

## Şeffaf Hesaplama (Kara Kutu Yok)

Hesaplama çekirdeğinde (`src/` yalnızca NumPy içe aktarır; `app/`, `main.py` arayüz katmanıdır) OpenCV, scikit-image, SciPy ve hatta hazır `np.fft` bile kullanılmaz.
- **2B Hızlı Fourier Dönüşümü (FFT):** [src/npfft.py](src/npfft.py) içinde 2'nin kuvvetleri için **Cooley–Tukey radix-2**, keyfi boyutlar için **Bluestein (chirp-z)** algoritması olarak açıkça yazılmıştır.
- **Görüntü işleme temelleri:** Gauss bulanıklaştırma, Gabor çekirdeği, blok 2B korelasyon, morfolojik işlemler, medyan filtresi, vektörize union-find bağlı bileşen etiketleme, Zhang–Suen iskelet çıkarma, Otsu / Sauvola / histerezis eşikleme ve Sato Hessian filtresinin tamamı **[src/npimg.py](src/npimg.py)** içinde açık formüllerle yazılmıştır.

- Ayrıntılı matematiksel formüller: **[docs/ALGORITMALAR.md](docs/ALGORITMALAR.md)**
- Referans eşdeğerlik testleri: `tests/test_npfft_reference.py` (`np.fft` ile) ve `tests/test_npimg_reference.py` (OpenCV / SciPy / scikit-image ile)
- Yasaklı import / `np.fft` koruması: `tests/test_no_blackbox.py`
- Her çalışmada ara değerler (FFT tepeleri, Otsu/histerezis eşikleri, şekil filtresi bileşen sayıları, adım süreleri) **`trace`** olarak raporlanır.

## Hat (pipeline)

```mermaid
flowchart LR
    A[Ham görüntü] --> B[Periyodik + düzgün ayrıştırma<br/>Moisan PSD]
    B --> C[2D-FFT]
    C --> D[Hibrit tepe tespiti<br/>+ yinelemeli Gaussian notch]
    D --> E[IFFT + yumuşatılmış düzgün bileşen]
    E --> F[Homomorfik filtre<br/>aydınlatma düzeltme]
    F --> G[Çok ölçekli Gabor<br/>+ yönlü doğrusal açma]
    F --> H[Hessian / Sato<br/>çok ölçekli ridge]
    G --> I[Geometrik ortalama füzyonu<br/>+ yerel yanıt normalizasyonu]
    H --> I
    I --> J[Histerezis eşikleme<br/>+ şekil filtresi + yoğunluk inceltme]
    J --> K[Maske, iskelet, metrikler, iz]
```

| Modül | İçerik |
|---|---|
| `src/npfft.py` | Açık Cooley–Tukey radix-2 & Bluestein 1B/2B FFT, `fftshift`, `fftfreq` (`np.fft` yok) |
| `src/npimg.py` | Saf NumPy görüntü işleme çekirdeği (tüm temel algoritmalar) |
| `src/preprocessor.py` | Homomorfik filtre (yansıtmalı dolgu ile kenar artefaktı yok) |
| `src/fourier_filter.py` | Moisan PSD, 2D-FFT, hibrit/adaptif spektral tepe tespiti, yinelemeli Gaussian notch |
| `src/feature_enhancement.py` | Sıfır ortalamalı çok ölçekli Gabor bankası, yönlü doğrusal açma, Sato ridge, füzyon, yerel normalizasyon |
| `src/segmenter.py` | Histerezis eşikleme, vektörize uzunluk/uzama filtresi, yerel medyan inceltme, Zhang–Suen iskelet |
| `src/evaluator.py` | Piksel IoU/F1, disk-genleşme tabanlı mesafe toleranslı P/R/F1, hasar analizi |
| `src/synthetic.py` | Sentetik veri üreteci (eğri çizikler, açılı ızgara, moiré, parlama, vinyet, PSF, gürültü) |
| `src/real_dataset.py` | Gerçek telefon ekranı görüntüleri üzerine optik piksel ızgarası + moiré bindirme (saf NumPy) |
| `data/real_phone_screen/` | Gerçek endüstriyel telefon ekranı veri seti (*Phone_Screen / MSD*, 40 görüntü + piksel GT maskeleri) |
| `src/visualize.py` | Paylaşılan TP/FP/FN bindirme ve renk haritası yardımcıları |
| `src/pipeline.py` | `PipelineConfig`, kutup uyarlaması (`dark`/`bright`/`auto`), hesap izi (`trace`) ve hazır ayarlar |
| `app/server.py` | FastAPI sunucusu (`/api/health`, `/api/presets`, `/api/analyze`, `/api/demo`, `/api/real_samples`, `/api/real_demo`) |
| `app/static/` | Duyarlı web arayüzü ve mobil kamera destekli PWA (`manifest.webmanifest`, `sw.js`) |

## Veri Seti ve Kaynak Bağlantısı (URL)

Projede internet üzerinden açık erişimli **gerçek endüstriyel telefon ekranı çizik veri seti (*Phone_Screen / MSD*)** ve algoritmik ablasyon deneyleri için çalışma zamanında kodla üretilen **sentetik ekran üreteci (`src/synthetic.py`)** kullanılmıştır:

1. **Gerçek Endüstriyel Telefon Ekranı Çizik Veri Seti (*Phone_Screen / MSD*):**
   - **Veri Seti Bağlantısı (Doğrudan URL):** https://github.com/KLIVIS/SAM-IVD/tree/main/Datasets/phone_screen512x512_ade
   - **Orijinal Makale ve Kaynak Repo:** J. Zhang, R. Ding, M. Ban ve T. Guo, *"FDSNeT: An Accurate Real-Time Surface Defect Segmentation Network,"* **IEEE ICASSP**, s. 3803–3807, 2022 (*Mobile Phone Screen Surface Defect Dataset — MSD*, https://github.com/amanj20/MSD-Dataset / SAM-IVD endüstriyel yüzey kusuru derlemesi).
   - **Veri Setinin Yapısı ve İçeriği:** Fabrika kalite kontrol hattında karanlık-alan (*dark-field*) endüstriyel kamerayla çekilmiş `512 × 512` piksel çözünürlüklü gerçek cep telefonu ekran camı fotoğrafları (`images/*.jpg`) ve uzmanlarca piksel düzeyinde etiketlenmiş ikili Ground Truth kusur maskelerinden (`annotations/*.png`) oluşmaktadır. Veri setinde 3 kusur sınıfı (1: yağ/kabarcık, **2: çizik / scratch**, 3: leke) yer alır. Bu çalışmada yalnızca **Sınıf 2 (Scratch / Çizik)** etiketli, dış telefon kasası yansımasından ve kopyalardan arındırılmış **40 gerçek kamera görüntüsü** kullanılmıştır:
     - **`val` (10 adet `512×512` görüntü):** Yalnızca parlak-kutup (`polarity="bright"`) ve medyan-MAD histerezis eşik tabanı kalibrasyonunda kullanılmıştır.
     - **`test` (20 adet `512×512` görüntü):** Kalibrasyonda hiç kullanılmamış bağımsız gerçek çizik test kümesi; hem **ham kamera görüntüsü** olarak hem de üzerine `0°` ve `45°` **aktif piksel ızgarası + moiré** bindirilerek (`src/real_dataset.py`) değerlendirilmiştir.
     - **`clean_test` (10 adet `256×256` görüntü):** Yalnızca `test` görüntülerinin çizikten en az 24 px uzak kusursuz bölgelerinden yanlış alarm (`PASS / WARN / FAIL`) testi için çıkarılmıştır.
   - **Otomatik İndirme:** YMH463 ders teslim kuralları gereği veri seti internetten alındığı için ZIP paketine dahil edilmemiştir. İstenirse yukarıdaki URL'den aynı 40 görüntülük doğrulama/test ayrımını otomatik indirmek için şu komut çalıştırılabilir:
     ```powershell
     .\.venv\Scripts\python.exe scripts/download_real_dataset.py
     ```
2. **Kontrollü Sentetik Veri Üreteci (`src/synthetic.py` — Kod Tabanlı):**
   - Harici bir dosya/klasör olmayıp doğrudan `src/synthetic.py` içindeki saf NumPy matematiksel fonksiyonlarıyla çalışma zamanında üretilir (`512×512`, `0°/12°/30°/45°` piksel ızgarası, moiré, parlama, vinyet, PSF ve `σ = 0..20` sensör gürültüsü + kübik Bézier çizikleri). Doğrulama tohumları `0..15`, test tohumları `1000+` olarak ayrılmıştır.

## Kurulum

**Gereksinim:** Python **≥ 3.10**

```powershell
python -m venv .venv
# Yalnızca çalışma zamanı (saf NumPy + FastAPI)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Geliştirme ve referans eşdeğerlik testleri için
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q   # 35 test
```

## Kullanım

### Komut satırı (CLI)

```powershell
# Sentetik numune üzerinde analiz (panel + report.json + pred_mask.png -> data/processed)
.\.venv\Scripts\python.exe main.py --seed 42 --preset hybrid

# Kendi görüntünüz (opsiyonel GT ile)
.\.venv\Scripts\python.exe main.py --image foto.png --gt maske.png

# Yöntem karşılaştırması (test tohumları 1000+)
.\.venv\Scripts\python.exe benchmark.py --seeds 20 --presets legacy gabor hybrid

# Çok açılı ızgara testi
.\.venv\Scripts\python.exe benchmark.py --seeds 10 --presets legacy hybrid --angles 0 12 30 45 --csv data/processed/benchmark_angles.csv

# Parametre ayarı (doğrulama tohumları 0..N-1)
.\.venv\Scripts\python.exe tune.py --seeds 8

# Akademik ablasyon, gürültü dayanıklılığı ve süre grafikleri
.\.venv\Scripts\python.exe experiments.py --seeds 10

# Çiziksiz görüntü, çizik sayısı, FFT süre/hata deneyleri
.\.venv\Scripts\python.exe experiments_extra.py

# Gerçek telefon ekranı veri seti (Phone_Screen / MSD) deneyleri (ham + temiz + 0°/45° ızgaralı)
.\.venv\Scripts\python.exe experiments_real.py

# Teslim dosyalarının yeniden üretimi (PDF için: pip install playwright && playwright install chromium)
.\.venv\Scripts\python.exe -m scripts.build_report_pdf
.\.venv\Scripts\python.exe -m scripts.build_pptx
.\.venv\Scripts\python.exe -m scripts.sync_docs
```

### Web Arayüzü ve Mobil PWA

Windows'ta tek tıkla başlatmak için proje kökündeki **[baslat.bat](baslat.bat)** dosyasına çift tıklayabilir veya terminalden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 0.0.0.0 --port 8000
```

- **Bilgisayarda:** `http://127.0.0.1:8000`
- **Telefonda (aynı Wi-Fi ağında):** `http://<bilgisayar-IP>:8000` (veya üst bardaki **📱 Mobil QR** butonuyla okutun) — canlı kamera vizörü ve ekran kırpma (ROI) aracıyla doğrudan fotoğraf çekip analiz edebilirsiniz.
- **Öne çıkan arayüz özellikleri:** Giriş sayfası canlı Önce/Sonra vitrini, tek tıkla hazır senaryolar, FFT spektrumu üzerinde işaretli tepe haritası, canlı parametre kaydırıcıları (`notch_d0`, `high_k`, `min_length`, `peak_k_sigma`), her adım için *"Kod & Formül"* inceleyici, otomatik **PASS / WARN / FAIL** kalite kararı, **toplu analiz (batch + CSV dışa aktarma)**, kalıcı analiz geçmişi ve yazdırılabilir PDF raporu.
- **PWA ("Ana Ekrana Ekle"):** `localhost` üzerinde doğrudan çalışır; mobil tarayıcılarda kurulum (Add to Home Screen) için HTTPS gerekir (ör. Docker ile Render / Hugging Face Spaces / Railway yayını).

### Docker ile Yayın (HTTPS / Bulut)

```powershell
docker build -t screen-scratch-fourier .
docker run -p 8000:8000 screen-scratch-fourier
```

`Dockerfile` yalnızca `requirements.txt` (saf NumPy + FastAPI) kurar; [render.yaml](render.yaml) Blueprint dosyası ile Render üzerinde (veya Railway / Fly.io'da) ücretsiz HTTPS olarak doğrudan dağıtılabilir.

## Sunum ve Teknik Rapor

- **İnteraktif Sunum (15 slayt, tarayıcıda açılır / PDF kaydedilir):** [docs/sunum.html](docs/sunum.html)
- **Teknik Proje Raporu (formüller, tablolar ve jüri soru–cevapları):** [docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)
- **Saf NumPy Algoritma Referansı:** [docs/ALGORITMALAR.md](docs/ALGORITMALAR.md)

## Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.

## Sonuçlar (saf NumPy, ayarda kullanılmamış test tohumları 1000+)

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

![Ablasyon Deneyi](assets/ablation_chart.png)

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

![Gerçek Telefon Ekranı Veri Seti Sonuçları](assets/real_dataset_results.png)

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

![Süre Dağılımı](assets/timing_breakdown.png)

512×512 görüntüde toplam **3.02 s** (Tablo "Düz ızgara" ile aynı koşu): FFT + Notch 286 ms (%9.5), Homomorfik 354 ms (%11.7), Gabor + Sato 1234 ms (%40.9), Segmentasyon 1146 ms (%37.9).
Açık FFT, `np.fft`'ye göre bağıl hata 9.3e-16 (512²) / 2.2e-15 (1080×1920); ancak 3× – 63× daha yavaştır.

## Notlar

- Sentetik parametreler yalnızca doğrulama tohumlarında (`0..15`), gerçek veri kalibrasyonu ise yalnızca `split="val"` (10 görüntü) üzerinde yapılmış; tüm skorlar hiç dokunulmamış `1000+` tohumları ve `split="test"` / `split="clean_test"` (30 gerçek kamera görüntüsü) üzerinde raporlanmıştır.
- Varsayılan koyu-çizik modunda salt Otsu eşiği ≥ 4 çizik için kalibredir; gerçek veri (`polarity="bright"` / `"auto"`) modundaki medyan-MAD histerezis tabanı 1–2 çizikli gerçek fabrika görüntülerinde de kararlı çalışır.
- Kanıt kapısı yalnız σ̂ ≤ 7.5 için etkindir; ızgaraya tam paralel (0°/90°) çiziklerde dahi noktasal Gaussian Notch sayesinde `0.872–0.891` Tol-F1 korunur.
