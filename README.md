# Screen Scratch Fourier

Ekran yüzeyindeki çizik/çatlakları, piksel ızgarası ve moiré gibi periyodik desenlerin
**Fourier alanında** bastırılmasına dayanan, **tamamen saf NumPy** ile yazılmış şeffaf görüntü işleme hattı ve **web / mobil PWA** uygulaması.

![Örnek Analiz Paneli](assets/analiz_paneli.jpg)

## Şeffaf Hesaplama (Kara Kutu Yok)

Üretim kodunda (`src/`, `app/`, `main.py`) OpenCV, scikit-image, SciPy ve hatta hazır `np.fft` bile kullanılmaz.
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
| `src/visualize.py` | Paylaşılan TP/FP/FN bindirme ve renk haritası yardımcıları |
| `src/pipeline.py` | `PipelineConfig`, hesap izi (`trace`) ve hazır ayarlar: `legacy`, `gabor`, `ridge`, `hybrid` |
| `app/server.py` | FastAPI sunucusu (`/api/health`, `/api/presets`, `/api/analyze`, `/api/demo`) |
| `app/static/` | Duyarlı web arayüzü ve mobil kamera destekli PWA (`manifest.webmanifest`, `sw.js`) |

## Kurulum

**Gereksinim:** Python **≥ 3.10**

```powershell
python -m venv .venv
# Yalnızca çalışma zamanı (saf NumPy + FastAPI)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Geliştirme ve referans eşdeğerlik testleri için
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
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
.\.venv\Scripts\python.exe benchmark.py --seeds 6 --presets legacy hybrid --angles 0 12 30 45 --csv data/processed/benchmark_angles.csv

# Parametre ayarı (doğrulama tohumları 0..N-1)
.\.venv\Scripts\python.exe tune.py --seeds 8

# Akademik ablasyon, gürültü dayanıklılığı ve süre grafikleri
.\.venv\Scripts\python.exe experiments.py --seeds 4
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

### Düz ızgara (0°, 20 test numunesi)

| Yöntem | IoU | F1 | Tol-F1 (≤2 px) | Süre |
|---|---|---|---|---|
| legacy (ilk sürüm) | 0.262 | 0.412 | 0.593 ± 0.106 | 0.18 s |
| gabor | 0.634 | 0.774 | 0.972 ± 0.024 | 1.47 s |
| **hybrid** | **0.641** | **0.780** | **0.981 ± 0.018** | 2.47 s |

### Çok açılı ızgara (6 test numunesi / açı)

| Açı | `legacy` Tol-F1 | `hybrid` IoU | `hybrid` F1 | `hybrid` Tol-F1 |
|---|---|---|---|---|
| 0° | 0.612 ± 0.069 | 0.616 | 0.761 | **0.975 ± 0.017** |
| 12° | 0.632 ± 0.120 | 0.528 | 0.663 | **0.846 ± 0.237** |
| 30° | 0.629 ± 0.102 | 0.580 | 0.728 | **0.935 ± 0.056** |
| 45° | 0.587 ± 0.109 | 0.610 | 0.756 | **0.971 ± 0.016** |

> Tol-F1: tahmin/GT pikselleri birbirine ≤ 2 px uzaktaysa doğru sayılır (çatlak tespiti
> literatüründe standart). Piksel IoU, 1–3 px genişliğindeki çiziklerde etiket kaymalarına
> çok duyarlı olduğundan ikisi birlikte raporlanır.

## Notlar

- Parametreler yalnızca doğrulama tohumlarında (`0..N-1`) ayarlanır, test tohumlarında (`1000+`) raporlanır.
- Sonuçlar sentetik veriye aittir; gerçek ekran fotoğraflarında yeniden ayar gerekebilir.
