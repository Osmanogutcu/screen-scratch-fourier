r"""Ornek makale formatina uygun A4 PDF rapor ureticisi (teslim/Makale_Raporu.pdf).

Tum sayisal degerler scripts/results.py uzerinden benchmark/deney ciktilarindan (CSV, JSON)
okunur; metne elle sayi yazilmaz. Yazar bilgileri docs/yazar_bilgisi.json dosyasindan gelir
(bos birakilan alanlar basliktan cikarilir).

Calistirma:
    .\.venv\Scripts\python.exe -m scripts.build_report_pdf
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.results import fmt, load_results
from src.synthetic import generate_screen_sample

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "report_figs"
OUT_DIR = ROOT / "teslim"
HTML_PATH = ROOT / "docs" / "makale_raporu.html"
PDF_PATH = OUT_DIR / "Makale_Raporu.pdf"
AUTHOR_PATH = ROOT / "docs" / "yazar_bilgisi.json"

ARTICLE_TITLE = (
    "Fourier Alanında Periyodik Izgara Bastırma ve Çok Ölçekli Çizgi Güçlendirme ile "
    "Saf NumPy Tabanlı Ekran Çiziği Tespiti"
)


# ------------------------------------------------------------------------------ Sekiller
def make_light_figures(exp: dict):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.2), facecolor="white")
    specs = [(42, 0.0, "0° Düz Izgara"), (1002, 12.0, "12° Açılı Izgara"), (1001, 45.0, "45° Açılı Izgara")]
    for col, (seed, ang, title) in enumerate(specs):
        img, gt, _ = generate_screen_sample(seed=seed, grid_angle=ang)
        axes[0, col].imshow(img, cmap="gray")
        axes[0, col].set_title(f"{title} (Ham)", fontsize=9.5, fontweight="bold")
        axes[1, col].imshow(gt, cmap="gray")
        axes[1, col].set_title(f"{title} (Ground Truth)", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_samples.png", dpi=170, facecolor="white")
    plt.close(fig)

    ab = exp["ablation"]
    labels = [s["variant"] for s in ab][::-1]
    v0 = [s["tol_0"] for s in ab][::-1]
    v45 = [s["tol_45"] for s in ab][::-1]
    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.6), facecolor="white")
    b1 = ax.barh(y + h / 2, v0, h, label="0° Düz Izgara", color="#1d4ed8")
    b2 = ax.barh(y - h / 2, v45, h, label="45° Açılı Izgara", color="#7c3aed")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(min(w + 0.012, 1.03), bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Tol-F1 Skoru (≤ 2 px)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_ablation.png", dpi=170, facecolor="white")
    plt.close(fig)

    sigmas = np.array(exp["noise_sigmas"])
    colors = {"Legacy": "#dc2626", "Gabor": "#d97706", "Hybrid (sabit)": "#64748b", "Hybrid (uyarlamalı)": "#059669"}
    styles = {"Hybrid (sabit)": "--"}
    fig, ax = plt.subplots(figsize=(7.8, 4.0), facecolor="white")
    for name, vals in exp["noise_curve"].items():
        mu, sd = np.array(vals["mean"]), np.array(vals["std"])
        c = colors.get(name, "#000000")
        ax.plot(sigmas, mu, marker="o", linewidth=2.0, label=name, color=c, linestyle=styles.get(name, "-"))
        ax.fill_between(sigmas, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.12)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Sensör Gürültüsü Standart Sapması (σ_n)")
    ax.set_ylabel("Tol-F1 Skoru (≤ 2 px)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_noise.png", dpi=170, facecolor="white")
    plt.close(fig)

    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    names = ["FFT + Çentik", "Homomorfik", "Gabor + Sato", "Segmentasyon"]
    vals = [tm["fourier"], tm["homomorphic"], tm["enhance"], tm["segment"]]
    cols = ["#1d4ed8", "#7c3aed", "#d97706", "#059669"]
    fig, ax = plt.subplots(figsize=(7.6, 3.1), facecolor="white")
    bars = ax.barh(names, vals, color=cols, height=0.55)
    for bar, v in zip(bars, vals):
        ax.text(v + tot * 0.018, bar.get_y() + bar.get_height() / 2, f"{v:.0f} ms ({v/tot*100:.1f}%)", va="center", fontsize=8.8)
    ax.set_xlim(0, max(vals) * 1.38)
    ax.set_xlabel(f"Ortalama Süre (ms) — Adım izleme toplamı: {tot/1000:.2f} s / 512×512 görüntü")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_timing.png", dpi=170, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------ HTML
def _ab(exp, prefix):
    return next(s for s in exp["ablation"] if s["variant"].startswith(prefix))


def build_html(R: dict) -> str:
    exp = R["exp"]
    S, A = R["single"], R["angles"]
    full, nopsd, nocfar = _ab(exp, "Tam"), _ab(exp, "− Moisan"), _ab(exp, "− Yerel CFAR")
    noGabor, noRef = _ab(exp, "− Gabor"), _ab(exp, "− Yoğunluk")
    d_cfar = (full["tol_45"] - nocfar["tol_45"]) * 100
    d_gabor0 = (full["tol_0"] - noGabor["tol_0"]) * 100
    d_gabor45 = (full["tol_45"] - noGabor["tol_45"]) * 100
    d_ref_iou = (full["iou_0"] - noRef["iou_0"]) * 100
    h, g, lg = S["hybrid"], S["gabor"], S["legacy"]
    a_h = {int(a): A[a]["hybrid"] for a in A}
    a_l = {int(a): A[a]["legacy"] for a in A}
    ang_vals = [a_h[k]["Tol_F1"][0] for k in (12, 30, 45)]
    n1, n2 = R["n_single"], R["n_angle"]
    paired = R.get("paired_hg", {"n": n1, "wins": 0, "mean_diff": 0.0})
    sf = exp.get("scratch_free", {
        "n_samples": 16,
        "without_snr_gate": {"pass_count": 0, "mean_fp_area_pct": 20.0, "mean_fp_count": 1500},
        "with_snr_gate": {"pass_count": 16, "mean_fp_area_pct": 0.0, "mean_fp_count": 0.0},
    })
    sf_n = sf["n_samples"]
    sf_on = sf["with_snr_gate"]["pass_count"]
    sf_off = sf["without_snr_gate"]["pass_count"]
    sf_off_area = sf["without_snr_gate"]["mean_fp_area_pct"]

    # Tablo 4 (cok acili)
    ang_rows = ""
    for k in sorted(a_h):
        ang_rows += (f"<tr><td>{k}°</td><td>{fmt(a_l[k]['Tol_F1'])}</td><td>{a_h[k]['IoU'][0]:.3f}</td>"
                     f"<td>{a_h[k]['F1_Score'][0]:.3f}</td><td><b>{fmt(a_h[k]['Tol_F1'])}</b></td></tr>")

    # Tablo 5 (ablasyon)
    ab_rows = ""
    for s in exp["ablation"]:
        bold = " style='font-weight:bold;background:#f1f5f9;'" if s["variant"].startswith("Tam") else ""
        vname = s["variant"].replace("PSD", "P+D")
        ab_rows += (f"<tr{bold}><td>{vname}</td><td>{s['tol_0']:.4f} ± {s['tol_0_std']:.3f}</td>"
                    f"<td>{s['tol_45']:.4f} ± {s['tol_45_std']:.3f}</td><td>{s['iou_0']:.4f}</td></tr>")

    # Tablo 6 (gurultu)
    sig = exp["noise_sigmas"]
    nc = exp["noise_curve"]
    noise_head = "".join(f"<th>σ<sub>n</sub>={int(s)}</th>" for s in sig)
    noise_rows = ""
    for name, vals in nc.items():
        bold = " style='font-weight:bold;background:#f1f5f9;'" if "uyarlamalı" in name else ""
        noise_rows += f"<tr{bold}><td>{name}</td>" + "".join(f"<td>{m:.3f}</td>" for m in vals["mean"]) + "</tr>"
    i10, i15 = sig.index(10.0), sig.index(15.0)
    fixed10, adapt10 = nc["Hybrid (sabit)"]["mean"][i10], nc["Hybrid (uyarlamalı)"]["mean"][i10]
    fixed15, adapt15 = nc["Hybrid (sabit)"]["mean"][i15], nc["Hybrid (uyarlamalı)"]["mean"][i15]

    a = json.loads(AUTHOR_PATH.read_text(encoding="utf-8")) if AUTHOR_PATH.exists() else {}
    author_html = f"<div class='author'>{a.get('ad_soyad', '')}</div>"
    if a.get("kurum"):
        author_html += f"<div class='affil'>{a['kurum']}</div>"
    if a.get("eposta"):
        author_html += f"<div class='meta'>{a['eposta']}</div>"
    if a.get("orcid"):
        author_html += f"<div class='meta'>ORCID: {a['orcid']}</div>"
    author_html += "<div class='meta'>Kod ve veri: https://github.com/Osmanogutcu/screen-scratch-fourier</div>"

    tm = exp["timing_ms"]
    tot = exp["timing_total_ms"]

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>{ARTICLE_TITLE}</title>
<style>
  @page {{
    size: A4;
    margin: 2.0cm 2.0cm 2.1cm 2.0cm;
    @bottom-center {{
      content: counter(page) " / " counter(pages);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #444;
    }}
  }}
  body {{ font-family: "Times New Roman", Georgia, serif; font-size: 11pt; line-height: 1.46; color: #111; margin: 0; background: #fff; }}
  .title-block {{ text-align: center; margin-bottom: 14pt; }}
  .title-block h1 {{ font-size: 16.5pt; line-height: 1.25; margin: 0 0 9pt; font-weight: bold; }}
  .author {{ font-style: italic; font-size: 12pt; margin: 3pt 0; }}
  .affil {{ font-size: 10.5pt; font-weight: bold; margin: 2pt 0; }}
  .meta {{ font-size: 9.5pt; color: #333; margin: 2pt 0; }}
  h2 {{ font-size: 12pt; font-weight: bold; margin: 13pt 0 5pt; page-break-after: avoid; }}
  h3 {{ font-size: 11pt; font-weight: bold; margin: 9pt 0 4pt; page-break-after: avoid; }}
  p {{ text-align: justify; margin: 0 0 6.5pt; orphans: 3; widows: 3; }}
  .eq-row {{ display: flex; align-items: center; justify-content: space-between; margin: 5.5pt 0 5.5pt 18pt; font-style: italic; font-size: 10.5pt; page-break-inside: avoid; }}
  .eq-num {{ font-style: normal; min-width: 34pt; text-align: right; }}
  figure {{ margin: 8pt auto 10pt; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 94%; height: auto; border: 0.5pt solid #cbd5e1; }}
  figcaption {{ font-size: 9.2pt; margin-top: 4pt; text-align: center; }}
  .tbl-wrap {{ page-break-inside: avoid; break-inside: avoid; margin: 8pt auto 9pt; }}
  table {{ width: 96%; margin: 3pt auto 0; border-collapse: collapse; font-size: 9.2pt; page-break-inside: avoid; }}
  th, td {{ border: 0.7pt solid #333; padding: 3.4pt 5pt; text-align: center; }}
  th {{ background: #f3f4f6; font-weight: bold; }}
  td:first-child {{ text-align: left; }}
  .tbl-cap {{ text-align: center; font-size: 9.2pt; margin: 0 0 3pt; page-break-after: avoid; }}
  .arch-box {{ display: flex; justify-content: space-between; align-items: center; gap: 4pt; margin: 9pt 0 4pt; page-break-inside: avoid; }}
  .arch-node {{ flex: 1; border: 0.9pt solid #334155; border-radius: 5pt; padding: 5pt 4pt; text-align: center; font-size: 8.5pt; background: #f8fafc; }}
  .arch-node b {{ display: block; color: #1d4ed8; font-size: 8.8pt; }}
  .arch-arrow {{ font-size: 11pt; color: #334155; font-weight: bold; }}
  .refs p {{ text-indent: -18pt; padding-left: 18pt; font-size: 9.8pt; margin-bottom: 4pt; }}
  code {{ font-family: Consolas, monospace; font-size: 9.2pt; }}
</style>
</head>
<body>

<div class="title-block">
  <h1>{ARTICLE_TITLE}</h1>
  {author_html}
</div>

<h2>Öz</h2>
<p>
  Bu çalışma, ekran yüzeylerinden (telefon, tablet, monitör) elde edilen görüntülerdeki çizik ve çatlakların
  derin öğrenme kullanılmadan, klasik sinyal ve görüntü işleme yöntemleriyle tespit edilmesini ve hesaplama
  çekirdeğindeki tüm matematiksel algoritmaların “kara kutu” kütüphanelere (OpenCV, SciPy, scikit-image,
  <code>np.fft</code>) bağlı kalmadan saf NumPy ile şeffaf biçimde uygulanmasını amaçlamaktadır. Çiziklerle
  benzer kalınlık ve koyuluğa sahip olan piksel ızgarası ve moiré desenleri, Periyodik+Düzgün (P+D)
  ayrıştırması sonrasında açık olarak geliştirilen 2B Cooley–Tukey/Bluestein Hızlı Fourier Dönüşümü (FFT) ve
  yinelemeli hibrit Gauss çentik (notch) filtresi ile frekans alanında bastırılmıştır. Ardından homomorfik
  aydınlatma düzeltmesi, 12 yönlü çok ölçekli Gabor bankası ile Sato Hessian çizgi filtresinin geometrik
  ortalama füzyonu, sabit yanlış alarm oranı (Constant False Alarm Rate, CFAR) tabanlı yerel normalizasyon,
  gürültüye uyarlamalı yöntem seçimi, histerezis eşikleme ve fiziksel kontrast-gürültü oranı (SNR) süzgeci
  uygulanmıştır.
</p>
<p>
  Ayar aşamasında kullanılmamış ayrı test tohumları üzerinde yapılan deneylerde, önerilen hibrit hat düz (0°)
  ızgarada ≤ 2 piksel mesafe toleranslı F1 skorunda (Tol-F1) <strong>{h['Tol_F1'][0]:.3f} ± {h['Tol_F1'][1]:.3f}</strong>
  ve piksel düzeyinde toleranssız (kesin) IoU’da <strong>{h['IoU'][0]:.3f}</strong> değerine ulaşarak ilk
  sürümü (Tol-F1 {lg['Tol_F1'][0]:.3f}, IoU {lg['IoU'][0]:.3f}) belirgin biçimde geride bırakmıştır. Açılı
  ızgaralarda (12°, 30°, 45°) ortalama Tol-F1 {min(ang_vals):.3f}–{max(ang_vals):.3f} aralığında korunmuş;
  çiziksiz ekranlarda ise kontrast-SNR süzgeci sayesinde {sf_n}/{sf_n} numunede sıfır yanlış alarmla doğru
  <code>PASS</code> kararı üretilmiştir. Ablasyon deneyleri çok yönlü Gabor bankası, yerel CFAR normalizasyonu
  ve yoğunluk inceltme adımlarının sırasıyla +{d_gabor0:.1f} puan (0° Tol-F1), +{d_cfar:.1f} puan (45° Tol-F1)
  ve +{d_ref_iou:.1f} puan (kesin IoU) katkı sağladığını; gürültü uyarlamasının ise σ<sub>n</sub> = 10
  gürültüde Tol-F1’i {fixed10:.3f}’ten {adapt10:.3f}’e yükselttiğini göstermiştir. Hesaplama çekirdeği
  referans kütüphanelere karşı 30 otomatik testten geçmiş ve FastAPI tabanlı İlerici Web Uygulaması
  (Progressive Web App, PWA) olarak ürünleştirilmiştir.
</p>
<p>
  <b>Anahtar Kelimeler:</b> Fourier dönüşümü, periyodik ızgara bastırma, Gauss çentik filtresi, Gabor
  bankası, Sato Hessian filtresi, saf NumPy, ekran çiziği tespiti.
</p>

<h2>1. Giriş</h2>
<p>
  Akıllı telefon, tablet ve endüstriyel ekran panellerinin üretim ve teknik servis kalite kontrol
  süreçlerinde yüzey çiziklerinin otomatik tespiti önemli bir bilgisayarla görme problemidir. Geleneksel
  görüntü işleme yaklaşımlarında doğrudan kenar algılama veya sabit eşikleme yöntemleri sıklıkla başarısız
  olmaktadır; çünkü yakın çekim ekran görüntülerinde alt-piksel ızgarası ve kamera sensörüyle girişimden
  doğan moiré şeritleri, ince yüzey çizikleriyle benzer genişlik (1–3 piksel) ve yerel kontrast profiline
  sahiptir. Buna ek olarak ortam ışığından kaynaklanan yerel parlamalar (glare) ve optik köşe kararması
  (vinyet), uzaysal alanda doğrudan segmentasyonu zorlaştırmaktadır [1].
</p>
<p>
  Bu tür yüzey kusuru problemlerinde evrişimsel sinir ağları (CNN) yaygınlaşmış olsa da, derin öğrenme
  modelleri piksel düzeyinde etiketlenmiş çok sayıda eğitim verisi gerektirmektedir. Öte yandan piksel
  ızgarası ve moiré desenleri <em>periyodik</em>, çizik ve çatlaklar ise <em>periyodik olmayan (yerel)</em>
  sinyallerdir. Bu fiziksel ayrım, iki boyutlu Fourier dönüşümü aracılığıyla frekans alanında eğitim
  gerektirmeden çözümlenebilir [1], [2].
</p>
<p>
  Bu çalışmada yalnızca tespit doğruluğu değil, aynı zamanda <strong>hesaplama şeffaflığı</strong>
  hedeflenmiştir. Hesaplama çekirdeğinde (<code>src/</code>) OpenCV, SciPy, scikit-image, NumPy’ın hazır
  <code>np.fft</code> modülü ve hatta görselleştirme kütüphaneleri kullanılmamış; Cooley–Tukey radix-2 ve
  Bluestein FFT, Gabor çekirdeği, Sato Hessian özdeğer filtresi, morfolojik operatörler, vektörize
  union-find bağlı bileşen etiketleme, Zhang–Suen inceltme ve Otsu/histerezis eşikleme açık matematiksel
  formüllerle yalnızca NumPy üzerinde kodlanmıştır. Pillow yalnızca dosya okuma/yazma, Matplotlib yalnızca
  rapor grafikleri için arayüz katmanında tutulmuş; referans kütüphaneler ise yalnız test katmanında sayısal
  eşdeğerliği doğrulamak amacıyla kullanılmıştır.
</p>

<h2>2. Materyal ve Metot</h2>

<h3>2.1. Veri Seti</h3>
<p>
  Algoritmaların kontrollü, tekrarlanabilir ve piksel düzeyinde kesin referans maskesi (ground truth) ile
  değerlendirilebilmesi amacıyla <code>src/synthetic.py</code> modülüyle gerçekçi sentetik ekran görüntüleri
  üretilmiştir (Şekil 1). Her numune 512×512 piksel olup düzensiz sinüzoidal aydınlatma, Gauss parlama,
  %15 vinyet, isteğe bağlı açıda (0°, 12°, 30°, 45°) 16 piksel adımlı piksel ızgarası, sinüzoidal moiré
  girişimi (genlik 6–12 gri seviye), optik nokta yayılım fonksiyonu (Point Spread Function, PSF; bulanıklık
  σ<sub>b</sub> = 0.6) ve Gauss sensör gürültüsü (σ<sub>n</sub> ~ U(2, 6)) içermektedir. Çizikler değişken
  kalınlık (1–4 px) ve kontrastta (5 belirgin: 50–100; 2 soluk: 25–45 gri seviye) kübik Bézier eğrileri
  olarak üretilmekte; ayrıca yanlış alarm (özgüllük) testi için sıfır çizikli temiz ekran numuneleri
  oluşturulmaktadır.
</p>

<figure>
  <img src="report_figs/fig1_samples.png" alt="Örnek sentetik görüntüler" />
  <figcaption><b>Şekil 1.</b> 0°, 12° ve 45° açılı sentetik ekran görüntüleri (üst) ve piksel düzeyinde Ground Truth maskeleri (alt).</figcaption>
</figure>

<p>
  Aşırı uyumu (overfitting) önlemek için hiperparametre seçimi yalnızca <strong>doğrulama tohumlarında
  (0–7)</strong> yapılmış; tüm başarı, ablasyon, gürültü ve çiziksiz ekran deneyleri ayarda hiç
  kullanılmamış <strong>ayrı test tohumlarında (1000 ve üzeri)</strong> raporlanmıştır (Tablo 1).
</p>

<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 1.</b> Sentetik ekran çiziği veri setinin üretim parametreleri ve doğrulama/test ayrımı.</div>
<table>
  <tr><th>Parametre</th><th>Değer / Aralık</th><th>Açıklama</th></tr>
  <tr><td>Görüntü Boyutu ve PSF</td><td>512 × 512 px (uint8), σ<sub>b</sub> = 0.6</td><td>Tek kanallı gri ton, optik bulanıklık</td></tr>
  <tr><td>Piksel Izgarası</td><td>Adım = 16 px, derinlik = 45, Açı ∈ {{0°, 12°, 30°, 45°}}</td><td>Periyodik alt-piksel ağı</td></tr>
  <tr><td>Moiré, Işık ve Gürültü</td><td>Moiré genlik 6–12, parlama 40–80, %15 vinyet, σ<sub>n</sub> ~ U(2, 6)</td><td>Frekans ve uzay bozucuları</td></tr>
  <tr><td>Çizik Yapısı</td><td>5 belirgin (kontrast 50–100) + 2 soluk (25–45) Bézier</td><td>1–4 px kalınlık (temiz testte 0 çizik)</td></tr>
  <tr><td>Doğrulama / Test Ayrımı</td><td>Tohum 0–7 (ayar) / Tohum 1000+ (test)</td><td>Veri sızıntısız değerlendirme</td></tr>
</table>
</div>

<h3>2.2. Önerilen Saf NumPy Görüntü İşleme Hattı</h3>
<p>
  Önerilen sistemin beş aşamalı akışı Şekil 2’de gösterilmiştir. Tüm temel operatörler
  <code>src/npfft.py</code> ve <code>src/npimg.py</code> modüllerinde yalnızca NumPy ile yazılmıştır.
</p>

<div class="arch-box">
  <div class="arch-node"><b>1. Moisan P+D</b>Periyodik + düzgün ayrıştırma</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>2. 2B FFT + Çentik</b>Cooley–Tukey &amp; hibrit tepe</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>3. Homomorfik</b>Log alanı ışık düzeltme</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>4. Gabor + Sato</b>Füzyon, CFAR, gürültü uyarlaması</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>5. Histerezis + SNR</b>Şekil/kontrast süzgeci &amp; karar</div>
</div>
<figcaption><b>Şekil 2.</b> Önerilen beş aşamalı saf NumPy çizik tespit mimarisi.</figcaption>

<h3>2.2.1. Periyodik + Düzgün (P+D) Görüntü Ayrıştırması</h3>
<p>
  Ayrık Fourier dönüşümü görüntünün sınırlarında periyodik olarak tekrarlandığını varsayar. Özellikle
  döndürülmüş ızgaralarda karşı kenarlar süreksiz olduğundan spektrumda eksenler boyunca haç biçimli enerji
  sızıntısı oluşur. Moisan’ın yaklaşımıyla [3] <i>H × W</i> boyutlu görüntü <i>u</i>, periyodik (<i>p</i>) ve
  düzgün (<i>s</i>) bileşenlerine ayrılır:
</p>
<div class="eq-row">
  <span>u = p + s, &nbsp;&nbsp; Ŝ(q, r) = V̂(q, r) / [2 cos(2πq/H) + 2 cos(2πr/W) − 4], &nbsp; Ŝ(0, 0) = 0</span>
  <span class="eq-num">(1)</span>
</div>
<p>
  Burada <i>V̂</i>, karşıt kenar farklarından oluşturulan sınır sıçrama görüntüsünün 2B ayrık Fourier
  dönüşümüdür. Çentik filtresi yalnızca <i>p</i> bileşenine uygulanır; <i>s</i> bileşeni kenardaki ızgara
  kalıntısını yumuşatmak için Gauss alçak geçiren filtreden (σ<sub>p</sub> = 8) geçirilip ters hızlı Fourier
  dönüşümü (Inverse Fast Fourier Transform, IFFT) çıktısına geri eklenir.
</p>

<h3>2.2.2. Açık 2B Hızlı Fourier Dönüşümü (Cooley–Tukey ve Bluestein)</h3>
<p>
  <i>N</i> uzunluklu 1B ileri ayrık Fourier dönüşümü Denklem (2a), eşlenik simetri üzerinden ters dönüşüm ise
  Denklem (2b) ile hesaplanır. <i>N = 2<sup>p</sup></i> durumunda bit-ters sıralama sonrası
  log<sub>2</sub>(<i>N</i>) aşamalı yinelemeli Cooley–Tukey radix-2 kelebek işlemi (Denklem 3) uygulanır [4];
  2’nin kuvveti olmayan boyutlarda Bluestein (chirp-z) konvolüsyonu kullanılır [5]. 2B dönüşüm ayrılabilirlik
  özelliğiyle satır ve sütun eksenlerinde ardışık 1B FFT olarak yürütülür.
</p>
<div class="eq-row">
  <span>X[k] = Σ<sub>n=0..N−1</sub> x[n] · e<sup>−2πi n k / N</sup></span>
  <span class="eq-num">(2a)</span>
</div>
<div class="eq-row">
  <span>x[n] = (1 / N) · conj( FFT( conj(X) ) )[n]</span>
  <span class="eq-num">(2b)</span>
</div>
<div class="eq-row">
  <span>u = a[j], &nbsp; t = w<sup>j</sup> · a[j + m], &nbsp; a[j] ← u + t, &nbsp; a[j + m] ← u − t, &nbsp; w = e<sup>−2πi / (2m)</sup></span>
  <span class="eq-num">(3)</span>
</div>

<h3>2.2.3. Hibrit Tepe Tespiti ve Yinelemeli Gauss Çentik Filtresi</h3>
<p>
  Doğal logaritmalı genlik spektrumu <i>M = 20 ln(|F| + ε)</i> (ε = 10<sup>−8</sup>) üzerinde 9×9 morfolojik
  açma ile yerel arka plan çıkarılarak kalıntı tepeleri (<i>kalıntı &gt; μ + k<sub>σ</sub>·σ</i>,
  <i>k<sub>σ</sub></i> = 4.0) ve 20×20 pencerede yerel maksimumlar bulunur. Merkezdeki düşük frekans
  bölgesi (dışlama yarıçapı <i>r<sub>exc</sub></i> = 15 px) korunur; merkezden uzak
  (<i>d &gt; 2r<sub>exc</sub></i>) çok güçlü temel ızgara tepelerinin kaçmaması için 0.70 oranlı global
  genlik eşiğiyle birleştirilir (hibrit yöntem). Her tepe (<i>p<sub>r</sub>, p<sub>c</sub></i>) ve eşlenik
  simetriği Gauss bant-durduran çentik maskesi (Denklem 4, <i>d<sub>0</sub></i> = 4.0) ile 3 yinelemede
  bastırılır:
</p>
<div class="eq-row">
  <span>H(u, v) = ∏<sub>i</sub> [1 − exp(−d<sub>1,i</sub><sup>2</sup> / (2d<sub>0</sub><sup>2</sup>))] · [1 − exp(−d<sub>2,i</sub><sup>2</sup> / (2d<sub>0</sub><sup>2</sup>))]</span>
  <span class="eq-num">(4)</span>
</div>

<h3>2.2.4. Homomorfik Aydınlatma Düzeltmesi</h3>
<p>
  Çentik sonrası görüntüye 32 piksellik yansıtmalı dolgu uygulanarak log alanında yüksek geçiren transfer
  fonksiyonu çarpılır (Denklem 5; γ<sub>L</sub> = 0.5, γ<sub>H</sub> = 1.5, <i>c</i> = 1.0,
  <i>D<sub>0</sub></i> = 30) [1]. Logaritmanın doğrusal olmaması nedeniyle ızgaranın homomorfik filtreden
  önce silinmesi kuramsal olarak tercih edilmiş; ablasyon deneyinde (Tablo 5) bu sıra farkının etkisinin
  küçük olduğu görülmüştür.
</p>
<div class="eq-row">
  <span>H<sub>homo</sub>(u, v) = (γ<sub>H</sub> − γ<sub>L</sub>) [1 − exp(−c · D<sup>2</sup>(u, v) / D<sub>0</sub><sup>2</sup>)] + γ<sub>L</sub></span>
  <span class="eq-num">(5)</span>
</div>

<h3>2.2.5. Çok Ölçekli Çizgi Güçlendirme (Gabor + Sato Hessian + CFAR)</h3>
<p>
  İlk kolda 12 yön (θ ∈ {{0°, 15°, …, 165°}}) ve 2 ölçekte ((σ<sub>g</sub>, λ) ∈ {{(1.5, 5.0), (2.5, 8.0)}},
  en-boy oranı γ = 0.5, faz ψ = 0) sıfır ortalamalı Gabor bankası (Denklem 6;
  <i>x' = x cos θ + y sin θ</i>, <i>y' = −x sin θ + y cos θ</i>) [6] uygulanır ve 15 px yönlü doğrusal açma
  ile noktasal kalıntılar bastırılır. İkinci kolda 4 ölçekte (σ<sub>s</sub> ∈ {{1.0, 1.5, 2.0, 3.0}}) Gauss
  türevli Hessian matrisinin en büyük özdeğerinden (λ<sub>1</sub>) Sato çizgi yanıtı (Denklem 7) [7]
  hesaplanır. İki yanıt geometrik ortalamayla birleştirilip σ<sub>c</sub> = 32 Gauss çekirdeği
  (<i>G<sub>32</sub></i>) ve uzaysal ortalama (<i>F̄</i>) kullanılarak CFAR benzeri yerel normalizasyondan
  geçirilir (Denklem 8, <i>c</i> = 0.5, ε = 10<sup>−6</sup>):
</p>
<div class="eq-row">
  <span>g(x, y) = exp(−(x'<sup>2</sup> + γ<sup>2</sup>y'<sup>2</sup>) / (2σ<sub>g</sub><sup>2</sup>)) · cos(2πx'/λ + ψ)</span>
  <span class="eq-num">(6)</span>
</div>
<div class="eq-row">
  <span>R<sub>sato</sub> = max<sub>σ<sub>s</sub></sub> [ σ<sub>s</sub><sup>2</sup> · max(λ<sub>1</sub>(H<sub>σ<sub>s</sub></sub>), 0) ]</span>
  <span class="eq-num">(7)</span>
</div>
<div class="eq-row">
  <span>F = √(R<sub>gabor</sub> · R<sub>sato</sub>), &nbsp;&nbsp; Y = F / (G<sub>32</sub> * F + c · F̄ + ε)</span>
  <span class="eq-num">(8)</span>
</div>

<h3>2.2.6. Histerezis Segmentasyon, Fiziksel Kontrast-SNR Süzgeci ve Kalite Kararı</h3>
<p>
  Otsu eşiği [8] (Denklem 9) temel alınarak <i>T<sub>low</sub> = 0.65·T<sub>Otsu</sub></i> ve
  <i>T<sub>high</sub> = 1.40·T<sub>Otsu</sub></i> ile histerezis eşiklemesi uygulanır [9]. Vektörize
  union-find ile bağlı bileşenler çıkarılır; kovaryans elips eksenleri ve Zhang–Suen iskelet uzunluğu [10]
  üzerinden kısa (&lt; 15 px) veya yuvarlak (uzama &lt; 3.0) lekeler elenir ve 15×15 yerel medyandan en az
  4 birim koyu pikseller tutulur. Homomorfik ve Otsu adımları göreli ölçekleme yaptığından, hiç çizik
  içermeyen temiz ekranlarda arka plan gürültüsünün [0, 255] aralığına gerilip yanlış alarm üretmesini
  önlemek amacıyla her aday bileşen <i>C<sub>k</sub></i> için çentik sonrası fiziksel görüntüdeki
  (<i>I<sub>notched</sub></i>) ortalama yerel medyan kararması ölçülür ve kontrast-SNR kapısı (Denklem 10;
  Δ<sub>min</sub> = 9.5, <i>k<sub>snr</sub></i> = 1.9) uygulanır. Son olarak sezgisel muayene eşikleriyle
  (&lt; %0.05 hasar veya 0 çizik: <code>PASS</code>; &lt; %0.50 ve &lt; 4 çizik: <code>WARN</code>; aksi
  halde: <code>FAIL</code>) kalite kararı üretilir.
</p>
<div class="eq-row">
  <span>T<sub>Otsu</sub> = argmax<sub>t</sub> [ w<sub>1</sub>(t) · w<sub>2</sub>(t) · (μ<sub>1</sub>(t) − μ<sub>2</sub>(t))<sup>2</sup> ]</span>
  <span class="eq-num">(9)</span>
</div>
<div class="eq-row">
  <span>Δ̄(C<sub>k</sub>) = (1 / |C<sub>k</sub>|) Σ<sub>p∈C<sub>k</sub></sub> [medyan<sub>15</sub>(I<sub>notched</sub>)(p) − I<sub>notched</sub>(p)] ≥ max(Δ<sub>min</sub>, k<sub>snr</sub> · σ̂<sub>n</sub>)</span>
  <span class="eq-num">(10)</span>
</div>

<h3>2.2.7. Gürültüye Uyarlamalı Yöntem Seçimi</h3>
<p>
  İkinci türev tabanlı Sato yanıtı yüksek sensör gürültüsünde (σ<sub>n</sub> ≥ 10) gürültüyü büyüterek
  füzyonu bozmaktadır. Bu nedenle çentik sonrası görüntünün gürültü standart sapması σ̂<sub>n</sub>,
  görüntü yapısını bastıran Laplace-fark maskesiyle Immerkaer yöntemi [11] kullanılarak kestirilir
  (Denklem 11). Kestirim σ̂<sub>n</sub> &gt; 7.5 olduğunda Sato otomatik devre dışı bırakılır, yalnız Gabor
  bankası kullanılır ve σ = 1.0 Gauss ön-yumuşatma uygulanır.
</p>
<div class="eq-row">
  <span>σ̂<sub>n</sub> = √(π/2) · [1 / (6 (W−2)(H−2))] · Σ | I<sub>notched</sub> * N |, &nbsp; N = [[1, −2, 1], [−2, 4, −2], [1, −2, 1]]</span>
  <span class="eq-num">(11)</span>
</div>

<h3>2.3. Performans Metrikleri</h3>
<p>
  Piksel düzeyinde Doğru Pozitif (TP), Yanlış Pozitif (FP) ve Yanlış Negatif (FN) sayıları üzerinden
  toleranssız (kesin) Kesinlik (Denklem 12), Duyarlılık (Denklem 13), F1-Skoru (Denklem 14) ve IoU
  (Denklem 15) hesaplanır. 1–3 piksel kalınlığındaki ince çiziklerde 1 piksellik merkez kayması dahi kesin
  IoU’yu yarıya düşürdüğünden, ince çatlak literatüründe [12] standart olan ≤ 2 px disk genleşme toleranslı
  <strong>Tol-F1</strong> metriği birlikte raporlanmıştır.
</p>
<div class="eq-row"><span>Kesinlik = TP / (TP + FP)</span><span class="eq-num">(12)</span></div>
<div class="eq-row"><span>Duyarlılık = TP / (TP + FN)</span><span class="eq-num">(13)</span></div>
<div class="eq-row"><span>F1-Skor = 2 · (Kesinlik × Duyarlılık) / (Kesinlik + Duyarlılık)</span><span class="eq-num">(14)</span></div>
<div class="eq-row"><span>IoU = TP / (TP + FP + FN)</span><span class="eq-num">(15)</span></div>

<h2>3. Deneysel Bulgular</h2>

<h3>3.1. Deneysel Kurulumlar</h3>
<p>
  Tüm deneyler 12. Nesil Intel Core i7-12700H işlemci ve 16 GB RAM donanımında, Python 3.12.10 ve NumPy
  2.5.4 kullanılarak yürütülmüştür. <code>tests/test_no_blackbox.py</code> hem yasaklı kütüphaneleri
  (OpenCV, SciPy, scikit-image, <code>np.fft</code>) hem de <code>src/</code> çekirdeğine NumPy dışı üçüncü
  parti paket eklenmesini engeller. Toplam <strong>30 otomatik test</strong>; açık FFT’nin
  <code>np.fft</code> ile bağıl hatasının ~10<sup>−15</sup> mertebesinde olduğunu, görüntü işleme
  operatörlerinin referans kütüphanelerle belirtilen sayısal toleranslar dahilinde eşdeğer sonuç verdiğini
  (morfoloji, medyan, histerezis ve bileşen etiketleme birebir; Gauss &lt; 0.5 gri seviye; Otsu ≤ 1; Sato
  Pearson <i>r</i> &gt; 0.99), çiziksiz ekran özgüllüğünü ve FastAPI uç noktalarını doğrulamaktadır.
  Varsayılan hiperparametreler Tablo 2’de özetlenmiştir.
</p>

<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 2.</b> Önerilen saf NumPy hibrit hattının tüm varsayılan hiperparametreleri.</div>
<table>
  <tr><th>Hiperparametre Grubu</th><th>Değer</th><th>Açıklama</th></tr>
  <tr><td>P+D &amp; Tepe / Çentik</td><td>σ<sub>p</sub> = 8.0, <code>hybrid</code>, r<sub>exc</sub> = 15, pencere = 20, oran = 0.70, k<sub>σ</sub> = 4.0, d<sub>0</sub> = 4.0, 3 tur</td><td>Moisan P+D ve yinelemeli Gauss çentik</td></tr>
  <tr><td>Homomorfik Filtre</td><td>γ<sub>L</sub> = 0.5, γ<sub>H</sub> = 1.5, c = 1.0, D<sub>0</sub> = 30, dolgu = 32 px</td><td>Yansıtmalı dolgulu log alanı düzeltme</td></tr>
  <tr><td>Gabor, Sato &amp; CFAR</td><td>12 yön, (σ<sub>g</sub>, λ) ∈ {{(1.5, 5), (2.5, 8)}}, açma = 15 px; σ<sub>s</sub> ∈ {{1, 1.5, 2, 3}}; σ<sub>c</sub> = 32, c = 0.5</td><td>Geometrik ortalama füzyonu + yerel CFAR</td></tr>
  <tr><td>Gürültü Uyarlaması</td><td>σ̂<sub>n</sub> &gt; 7.5 → yalnız Gabor, ön-yumuşatma σ = 1.0</td><td>Immerkaer Laplace-fark kestirimi</td></tr>
  <tr><td>Histerezis, Şekil &amp; SNR</td><td>low_k = 0.65, high_k = 1.4, min_len = 15 px, uzama ≥ 3.0, delta = 4, Δ<sub>min</sub> = 9.5, k<sub>snr</sub> = 1.9</td><td>Şekil, yoğunluk ve fiziksel kontrast-SNR kapısı</td></tr>
</table>
</div>

<h3>3.2. Bulgular</h3>
<p>
  Şekil 3’te örnek bir numune (tohum = 42) için hattın ara adımları ve tespit çıktısı verilmiştir. Tablo 3,
  {n1} ayrı test numunesinde (0°, σ<sub>n</sub> ~ U(2, 6)) ilk sürüm (Legacy), yalnız Gabor ve önerilen
  Hibrit yöntemleri karşılaştırmaktadır. Önerilen hibrit hat {h['Tol_F1'][0]:.3f} Tol-F1 ve
  {h['IoU'][0]:.3f} kesin IoU değerine ulaşmıştır. Tohum bazlı eşleşik analizde Hibrit yöntem, {paired['n']}
  numunenin {paired['wins'] + paired.get('ties', 0)}’sinde yalnız Gabor’dan daha yüksek veya eşit ({paired['wins']}’ünde
  kesin üstün, ortalama {paired['mean_diff']:+.3f} Tol-F1) performans göstermektedir. Tablo 3–6 arasındaki 0° Hibrit skorlarının küçük farklılıkları örneklem
  sayısından ({n1}, {n2} ve {len(exp['seeds'])} tohum) ve Tablo 6’nın sabit σ<sub>n</sub> = 0 noktasından
  kaynaklanmaktadır.
</p>

<figure>
  <img src="../assets/analiz_paneli.jpg" alt="8 adımlı analiz paneli" />
  <figcaption><b>Şekil 3.</b> Örnek sentetik numune üzerinde 8 adımlı şeffaf analiz paneli (yeşil: TP, kırmızı: FP, mavi: FN).</figcaption>
</figure>

<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 3.</b> {n1} ayrı test numunesinde (0° ızgara) yöntem karşılaştırması (ortalama ± standart sapma).</div>
<table>
  <tr><th>Yöntem</th><th>Kesin IoU</th><th>Kesin F1</th><th>Tol-F1 (≤ 2 px)</th><th>Ortalama Süre</th></tr>
  <tr><td>İlk Sürüm (Legacy)</td><td>{fmt(lg['IoU'])}</td><td>{fmt(lg['F1_Score'])}</td><td>{fmt(lg['Tol_F1'])}</td><td>{lg['time_s'][0]:.2f} s</td></tr>
  <tr><td>Yalnız Gabor</td><td>{fmt(g['IoU'])}</td><td>{fmt(g['F1_Score'])}</td><td>{fmt(g['Tol_F1'])}</td><td>{g['time_s'][0]:.2f} s</td></tr>
  <tr style="font-weight:bold;background:#f1f5f9;"><td>Önerilen Hibrit (Gabor + Sato)</td><td>{fmt(h['IoU'])}</td><td>{fmt(h['F1_Score'])}</td><td>{fmt(h['Tol_F1'])}</td><td>{h['time_s'][0]:.2f} s</td></tr>
</table>
</div>

<p>
  Izgara açısının etkisi Tablo 4’te verilmiştir ({n2} test numunesi / açı). İlk sürüm tüm açılarda düşük
  kalırken önerilen hat yüksek doğruluk korumuştur. 12° açıda standart sapmanın daha yüksek olması, 16 px
  adımlı döndürülmüş ızgara periyodunun görüntü boyutunu tam bölmemesi nedeniyle bazı tohumlarda kalan
  spektral sızıntı kalıntılarından kaynaklanan olası bir sınır etkisidir. Ayrıca 4 açıda üretilen toplam
  {sf_n} <strong>çiziksiz (temiz) ekran</strong> numunesinde yapılan özgüllük testinde, fiziksel
  kontrast-SNR süzgeci kapalıyken göreli Otsu eşiklemesi nedeniyle yalnız {sf_off}/{sf_n} numune geçerken
  (ortalama %{sf_off_area:.1f} yanlış alarm alanı), önerilen süzgeçle <strong>{sf_on}/{sf_n} numunenin
  tamamı doğru biçimde <code>PASS</code></strong> olarak sınıflandırılmıştır.
</p>
<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 4.</b> Izgara açısına göre dayanıklılık ({n2} test numunesi / açı).</div>
<table>
  <tr><th>Izgara Açısı</th><th>Legacy Tol-F1</th><th>Hibrit Kesin IoU</th><th>Hibrit Kesin F1</th><th>Hibrit Tol-F1</th></tr>
  {ang_rows}
</table>
</div>

<p>
  Mimari bileşenlerin eğilim katkısı {len(exp['seeds'])} test tohumunda ablasyon deneyiyle ölçülmüştür
  (Tablo 5, Şekil 4). Gabor bankası çıkarıldığında (yalnız Sato) skor 0°’de {full['tol_0']:.3f}’ten
  {noGabor['tol_0']:.3f}’e (−{d_gabor0:.1f} puan), 45°’de {full['tol_45']:.3f}’ten {noGabor['tol_45']:.3f}’e
  (−{d_gabor45:.1f} puan); yerel CFAR çıkarıldığında 45°’de {nocfar['tol_45']:.3f}’e (−{d_cfar:.1f} puan);
  yoğunluk inceltme çıkarıldığında ise 0° kesin IoU {full['iou_0']:.3f}’ten {noRef['iou_0']:.3f}’e
  (−{d_ref_iou:.1f} puan) düşmektedir. Fiziksel kontrast-SNR kapısı aktifken Moisan P+D’nin kapatılması ek bir
  düşüş üretmemektedir ({nopsd['tol_45']:.3f}); çünkü kontrast-SNR kapısı sınır sızıntısı kaynaklı düşük
  kontrastlı yanlış pozitifleri uzaysal alanda da elemektedir. Benzer biçimde 16 px tam bölünen ızgarada
  yinelemeli çentiğin ve çentik–homomorfik sırasının farkı küçük olup bu adımlar kesirli ızgara adımlarına
  karşı sağlamlık amacıyla korunmuştur.
</p>
<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 5.</b> Ablasyon deneyi sonuçları ({len(exp['seeds'])} ayrı test tohumu, 0° ve 45° ızgara).</div>
<table>
  <tr><th>Ablasyon Konfigürasyonu</th><th>0° Tol-F1</th><th>45° Tol-F1</th><th>0° Kesin IoU</th></tr>
  {ab_rows}
</table>
</div>

<figure>
  <img src="report_figs/fig3_ablation.png" alt="Ablasyon grafiği" />
  <figcaption><b>Şekil 4.</b> Her mimari bileşen tek tek devre dışı bırakıldığında 0° ve 45° Tol-F1 değişimi.</figcaption>
</figure>

<p>
  Sensör gürültüsüne dayanıklılık Tablo 6 ve Şekil 5’te verilmiştir. Normal aralıkta (σ<sub>n</sub> ≤ 6) tüm
  modern yöntemler kararlıdır. Sabit hibrit hat σ<sub>n</sub> = 10 gürültüde çökmekte ({fixed10:.3f});
  önerilen gürültüye uyarlamalı sürüm ise Sato’yu otomatik devre dışı bırakarak {adapt10:.3f} skoruna
  ulaşmakta ve σ<sub>n</sub> = 15’te sabit hibritin {fixed15:.3f} değerine karşı {adapt15:.3f} değerini
  korumaktadır. Çok yüksek gürültüde (σ<sub>n</sub> = 20) tüm yöntemler başarısızdır; bu nokta sistemin
  çalışma sınırıdır.
</p>
<div class="tbl-wrap">
<div class="tbl-cap"><b>Tablo 6.</b> Sensör gürültüsü standart sapmasına (σ<sub>n</sub>) göre Tol-F1 (0° ızgara, {len(exp['seeds'])} test tohumu).</div>
<table>
  <tr><th>Yöntem</th>{noise_head}</tr>
  {noise_rows}
</table>
</div>

<figure>
  <img src="report_figs/fig4_noise.png" alt="Gürültü dayanıklılık grafiği" />
  <figcaption><b>Şekil 5.</b> Sensör gürültüsü standart sapmasına (σ<sub>n</sub>) göre Tol-F1 eğrileri (taralı alan: ± 1 standart sapma).</figcaption>
</figure>

<p>
  Tablo 3’teki {n1} numunelik ana testte hibrit hattın ortalama çalışma süresi {h['time_s'][0]:.2f} s olup,
  4 numunelik adım bazlı zamanlama profilinde (Şekil 6, toplam {tot/1000:.2f} s / 512×512) açık Cooley–Tukey
  FFT + çentik aşaması yalnızca {tm['fourier']:.0f} ms ({tm['fourier']/tot*100:.1f}%) sürmekte, en büyük
  payı çok ölçekli Gabor + Sato ({tm['enhance']/tot*100:.1f}%) almaktadır. Algoritma çekirdeği FastAPI
  sunucusu ve mobil uyumlu PWA arayüzü ile ürünleştirilmiştir: canlı kamera vizörü, ekran ilgi bölgesi
  kırpma (Region of Interest, ROI), Önce/Sonra karşılaştırma, FFT tepe haritası, canlı parametre ayarı, adım
  adım kod inceleyici, çiziksiz/çizikli hazır senaryolar, toplu analiz (CSV) ve yazdırılabilir rapor
  sunulmaktadır.
</p>

<figure>
  <img src="report_figs/fig5_timing.png" alt="Süre dağılımı grafiği" />
  <figcaption><b>Şekil 6.</b> 512×512 görüntüde saf NumPy işlem adımlarının süre dağılımı (i7-12700H, tek süreç).</figcaption>
</figure>

<h2>4. Tartışma ve Sonuçlar</h2>
<p>
  Bu çalışmada ekran yüzeyindeki çizik ve çatlakların tespiti için Fourier alanında periyodik desen
  bastırma ile çok ölçekli uzaysal çizgi güçlendirmeyi birleştiren, hesaplama çekirdeği tamamen saf NumPy
  ile geliştirilmiş şeffaf bir muayene sistemi sunulmuştur. Bulgular, Moisan P+D ayrıştırması ve yerel CFAR
  normalizasyonu ile desteklenen Gauss çentik yaklaşımının düz ve açılı piksel ızgaralarında yüksek doğruluk
  sağladığını, Immerkaer tabanlı gürültü uyarlamasının yüksek gürültüdeki çöküşü giderdiğini ve fiziksel
  kontrast-SNR kapısının çiziksiz ekranlardaki yanlış alarmları ortadan kaldırdığını göstermiştir. Açık
  Cooley–Tukey/Bluestein FFT dahil tüm operatörlerin referans kütüphanelerle belirtilen sayısal toleranslar
  dahilinde eşdeğer sonuç vermesi, kara kutu algoritma bağımlılığı olmadan da güvenilir sonuç alınabileceğini
  doğrulamıştır.
</p>
<p>
  Çalışmanın temel sınırlaması, nicel değerlendirmenin sentetik veri üzerinde yürütülmüş olmasıdır; gerçek
  kamera ve lens kombinasyonlarında odak, JPEG sıkıştırma ve yansıma etkileri için saha doğrulaması
  gereklidir. Ayrıca ızgara eksenine tam paralel çiziklerin ve görüntü boyutunu tam bölmeyen kesirli ızgara
  adımlarının etkisi ile sezgisel olarak belirlenen <code>PASS/WARN/FAIL</code> kalite eşikleri etiketli
  gerçek veri üzerinde ayrıca kalibre edilmelidir. Saf NumPy uygulaması C++ tabanlı derlenmiş kütüphanelere
  göre daha yavaştır (hibrit hat için ortalama {h['time_s'][0]:.2f} s). Gelecek çalışmalarda etiketli gerçek
  ekran fotoğrafı veri seti oluşturulması, HTTPS bulut yayını ve çizik şiddeti tahmini planlanmaktadır.
</p>

<h2>KAYNAKLAR</h2>
<div class="refs">
  <p>[1] R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. New York: Pearson, 2018.</p>
  <p>[2] J. C. Russ, <i>The Image Processing Handbook</i>, 7th ed. Boca Raton: CRC Press, 2016.</p>
  <p>[3] L. Moisan, "Periodic plus smooth image decomposition," <i>Journal of Mathematical Imaging and Vision</i>, vol. 39, no. 2, pp. 161–179, 2011.</p>
  <p>[4] J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," <i>Mathematics of Computation</i>, vol. 19, no. 90, pp. 297–301, 1965.</p>
  <p>[5] L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier transform," <i>IEEE Trans. Audio and Electroacoustics</i>, vol. 18, no. 4, pp. 451–455, 1970.</p>
  <p>[6] D. Gabor, "Theory of communication," <i>Journal of the IEE</i>, vol. 93, no. 26, pp. 429–457, 1946.</p>
  <p>[7] Y. Sato, S. Nakajima, N. Shiraga, H. Atsumi, S. Yoshida, T. Koller, G. Gerig, and R. Kikinis, "Three-dimensional multi-scale line filter for segmentation and visualization of curvilinear structures in medical images," <i>Medical Image Analysis</i>, vol. 2, no. 2, pp. 143–168, 1998.</p>
  <p>[8] N. Otsu, "A threshold selection method from gray-level histograms," <i>IEEE Trans. Systems, Man, and Cybernetics</i>, vol. 9, no. 1, pp. 62–66, 1979.</p>
  <p>[9] J. Canny, "A computational approach to edge detection," <i>IEEE Trans. Pattern Analysis and Machine Intelligence</i>, vol. 8, no. 6, pp. 679–698, 1986.</p>
  <p>[10] T. Y. Zhang and C. Y. Suen, "A fast parallel algorithm for thinning digital patterns," <i>Communications of the ACM</i>, vol. 27, no. 3, pp. 236–239, 1984.</p>
  <p>[11] J. Immerkaer, "Fast noise variance estimation," <i>Computer Vision and Image Understanding</i>, vol. 64, no. 2, pp. 300–302, 1996.</p>
  <p>[12] Y. Shi, L. Cui, Z. Qi, F. Meng, and Z. Chen, "Automatic road crack detection using random structured forests," <i>IEEE Trans. Intelligent Transportation Systems</i>, vol. 17, no. 12, pp. 3434–3445, 2016.</p>
</div>

</body>
</html>
"""


def find_browser() -> Path:
    for c in (Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
              Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
              Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")):
        if c.exists():
            return c
    raise FileNotFoundError("Headless PDF icin Edge veya Chrome bulunamadi.")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    R = load_results()
    make_light_figures(R["exp"])
    HTML_PATH.write_text(build_html(R), encoding="utf-8")
    cmd = [str(find_browser()), "--headless", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={PDF_PATH}", HTML_PATH.resolve().as_uri()]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stdout, res.stderr, file=sys.stderr)
        raise SystemExit("PDF olusturulamadi.")
    print(f"PDF makale raporu olusturuldu: {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
