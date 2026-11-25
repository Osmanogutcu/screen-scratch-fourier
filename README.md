# Screen Scratch Fourier

Ekran yüzeyindeki çizik/çatlakları, piksel ızgarası ve moiré gibi periyodik desenlerin
**Fourier alanında** bastırılmasına dayanan klasik görüntü işleme hattıyla tespit eder.

![Örnek Analiz Paneli](assets/analiz_paneli.jpg)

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
    J --> K[Maske, iskelet, metrikler]
```

| Modül | İçerik |
|---|---|
| `src/preprocessor.py` | Homomorfik filtre (yansıtmalı dolgu ile kenar artefaktı yok) |
| `src/fourier_filter.py` | Moisan periyodik + düzgün ayrıştırması (PSD), FFT, hibrit/adaptif spektral tepe tespiti, Gaussian notch, yinelemeli notch |
| `src/feature_enhancement.py` | Sıfır ortalamalı çok ölçekli Gabor bankası, yönlü doğrusal açma, Sato/Frangi, füzyon, yerel yanıt normalizasyonu (CFAR benzeri) |
| `src/segmenter.py` | Histerezis eşikleme, uzunluk/uzama filtresi, yoğunluk tabanlı inceltme, iskelet |
| `src/evaluator.py` | Piksel IoU/F1, mesafe toleranslı P/R/F1, hasar analizi |
| `src/synthetic.py` | Gerçekçi sentetik veri: eğri çizikler, değişken kalınlık/kontrast, açılı ızgara, moiré, parlama, vinyet, PSF, gürültü |
| `src/pipeline.py` | `PipelineConfig` ve hazır ayarlar: `legacy`, `gabor`, `ridge`, `hybrid` |

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Kullanım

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
```

## Sonuçlar (ayarda kullanılmamış sentetik test tohumları 1000+)

### Düz ızgara (0°, 20 test numunesi)

| Yöntem | IoU | F1 | Tol-F1 (2 px) | Süre |
|---|---|---|---|---|
| legacy (ilk sürüm) | 0.292 | 0.447 | 0.622 ± 0.106 | 0.14 s |
| gabor | **0.607** | **0.755** | **0.977 ± 0.022** | 0.36 s |
| **hybrid** | 0.606 | 0.754 | **0.977 ± 0.024** | 1.19 s |

### Çok açılı ızgara (6 test numunesi / açı)

| Açı | `legacy` Tol-F1 | `hybrid` IoU | `hybrid` F1 | `hybrid` Tol-F1 |
|---|---|---|---|---|
| 0° | 0.638 ± 0.073 | 0.587 | 0.739 | **0.966 ± 0.028** |
| 12° | 0.613 ± 0.145 | 0.563 | 0.717 | **0.940 ± 0.035** |
| 30° | 0.644 ± 0.119 | 0.593 | 0.744 | **0.969 ± 0.012** |
| 45° | 0.637 ± 0.093 | 0.586 | 0.738 | **0.969 ± 0.029** |

> Tol-F1: tahmin/GT pikselleri birbirine ≤ 2 px uzaktaysa doğru sayılır (çatlak tespiti
> literatüründe standart). Piksel IoU, 1–3 px genişliğindeki çiziklerde etiket kaymalarına
> çok duyarlı olduğundan ikisi birlikte raporlanır.

## Notlar

- Parametreler yalnızca doğrulama tohumlarında (`0..N-1`) ayarlanır, test tohumlarında (`1000+`) raporlanır.
- Sonuçlar sentetik veriye aittir; gerçek ekran fotoğraflarında yeniden ayar gerekebilir.
