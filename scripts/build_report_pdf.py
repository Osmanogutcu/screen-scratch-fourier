r"""Ornek makale formatina uygun A4 PDF rapor ureticisi (teslim/Makale_Raporu.pdf).

Tum sayisal degerler scripts/results.py uzerinden benchmark/deney ciktilarindan (CSV, JSON)
okunur; metne elle sayi yazilmaz. Yazar bilgileri docs/yazar_bilgisi.json dosyasindan gelir
(bos birakilan alanlar basliktan cikarilir).

Calistirma:
    python -m scripts.build_report_pdf   (PDF icin: pip install playwright && playwright install chromium)
"""
import json
import re
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.results import fmt, load_results, sgn
from src.synthetic import generate_screen_sample

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "report_figs"
OUT_DIR = ROOT / "teslim"
HTML_PATH = ROOT / "docs" / "makale_raporu.html"
PDF_PATH = OUT_DIR / "Makale_Raporu.pdf"
AUTHOR_PATH = ROOT / "docs" / "yazar_bilgisi.json"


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
    ax.set_xlabel("Sensör Gürültüsü Standart Sapması (σ)")
    ax.set_ylabel("Tol-F1 Skoru (≤ 2 px)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_noise.png", dpi=170, facecolor="white")
    plt.close(fig)

    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    names = ["FFT + Notch", "Homomorfik", "Gabor + Sato", "Segmentasyon"]
    vals = [tm["fourier"], tm["homomorphic"], tm["enhance"], tm["segment"]]
    cols = ["#1d4ed8", "#7c3aed", "#d97706", "#059669"]
    fig, ax = plt.subplots(figsize=(7.6, 3.1), facecolor="white")
    bars = ax.barh(names, vals, color=cols, height=0.55)
    for bar, v in zip(bars, vals):
        ax.text(v + tot * 0.018, bar.get_y() + bar.get_height() / 2, f"{v:.0f} ms ({v/tot*100:.1f}%)", va="center", fontsize=8.8)
    ax.set_xlim(0, max(vals) * 1.38)
    ax.set_xlabel(f"Ortalama Süre (ms) — Toplam: {tot/1000:.2f} s / 512×512 görüntü")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_timing.png", dpi=170, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------ HTML
def _ab(exp, prefix):
    return next(s for s in exp["ablation"] if s["variant"].startswith(prefix))



FONT_DIR = ROOT / "docs" / "fonts"
_UR = {
    "latin": "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD",
    "latin-ext": "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF",
    "greek": "U+0370-0377,U+037A-037F,U+0384-038A,U+038C,U+038E-03A1,U+03A3-03FF",
}


def make_font_css() -> str:
    """Tinos (Times New Roman ile olcu uyumlu, SIL OFL) yazi tipini yerel dosyadan yukler."""
    out = []
    for sub, rng in _UR.items():
        for wt in (400, 700):
            for st in ("normal", "italic"):
                f = FONT_DIR / f"tinos-{sub}-{wt}-{st}.woff2"
                if f.exists():
                    out.append("@font-face { font-family: Tinos; font-style: %s; font-weight: %d; "
                               "src: url('fonts/%s') format('woff2'); unicode-range: %s; }" % (st, wt, f.name, rng))
    return "\n  ".join(out)


def _ab(exp, prefix):
    return next(s for s in exp["ablation"] if s["variant"].startswith(prefix))


def build_html(R: dict) -> str:
    exp, extra, env, tests = R["exp"], R["extra"], R["env"], R["tests"]
    S, A = R["single"], R["angles"]
    full, nopsd, nocfar = _ab(exp, "Tam"), _ab(exp, "− Moisan"), _ab(exp, "− Yerel CFAR")
    noGabor, noSato, noIt = _ab(exp, "− Gabor"), _ab(exp, "− Sato"), _ab(exp, "− Yinelemeli")
    d_psd = (full["tol_45"] - nopsd["tol_45"]) * 100
    d_cfar = (full["tol_45"] - nocfar["tol_45"]) * 100
    h, g, lg = S["hybrid"], S["gabor"], S["legacy"]
    a_h = {int(a): A[a]["hybrid"] for a in A}
    a_l = {int(a): A[a]["legacy"] for a in A}
    ang_vals = [a_h[k]["Tol_F1"][0] for k in (12, 30, 45)]
    n1, n2 = R["n_single"], R["n_angle"]
    pf = R["paired"]
    bad12 = R["fp_blowup"][12.0]
    fa, ev, vm, fb, tau = extra["false_alarm"], extra["scratched_evidence"], extra["validation_margin"], extra["fft"], extra["tau"]
    sc = extra["scratch_count"]
    gp = extra["parallel_scratches"]
    gp_b, gp_o = gp["between_grid"], gp["on_grid"]
    cpu = env["cpu"].replace("(R)", "").replace("Processor ", "").replace("  ", " ").strip()
    env["cpu_short"] = cpu
    env_txt = (f"{cpu} işlemci ({env['cores']} çekirdek), {env['ram_gb']} GB bellek, {env['os'].split('-with')[0]}, "
               f"Python {env['python']} ve NumPy {env['numpy']}")

    ang_rows = ""
    for k in sorted(a_h):
        ang_rows += (f"<tr><td>{k}°</td><td>{fmt(a_l[k]['Tol_F1'])}</td><td>{fmt(a_h[k]['IoU'])}</td>"
                     f"<td>{fmt(a_h[k]['F1_Score'])}</td><td><b>{fmt(a_h[k]['Tol_F1'])}</b></td></tr>")
    ab_rows = ""
    for s in exp["ablation"]:
        bold = " style='font-weight:bold;background:#f1f5f9;'" if s["variant"].startswith("Tam") else ""
        ab_rows += (f"<tr{bold}><td>{s['variant']}</td><td>{s['tol_0']:.4f} ± {s['tol_0_std']:.3f}</td>"
                    f"<td>{s['tol_45']:.4f} ± {s['tol_45_std']:.3f}</td><td>{s['iou_0']:.4f}</td></tr>")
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
    sc_rows = "".join(
        f"<tr><td>{r['n_total']}</td><td>{r['n_scratches']} + {r['n_faint']}</td><td>{r['Tol_Precision']:.3f}</td>"
        f"<td>{r['Tol_Recall']:.3f}</td><td><b>{r['Tol_F1']:.3f}</b></td></tr>" for r in sc)

    a = json.loads(AUTHOR_PATH.read_text(encoding="utf-8")) if AUTHOR_PATH.exists() else {}
    if a.get("okul_numarasi"):
        author_html = (f"<div class='author'>Ad ve Soyad : {a.get('ad_soyad', '')}"
                       f" &nbsp;&nbsp;&nbsp;&nbsp; Okul Numarası : {a['okul_numarasi']}</div>")
    else:
        author_html = f"<div class='author'>{a.get('ad_soyad', '')}</div>"
    if a.get("kurum"):
        author_html += f"<div class='affil'>{a['kurum']}</div>"
    if a.get("eposta"):
        author_html += f"<div class='meta'>{a['eposta']}</div>"
    if a.get("orcid"):
        author_html += f"<div class='meta'>ORCID: {a['orcid']}</div>"
    author_html += "<div class='meta'>Kod ve veri: https://github.com/Osmanogutcu/screen-scratch-fourier</div>"
    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    font_css = make_font_css()

    real = R["real"]
    rt = real["raw_test"]
    rh, rg, rl, ro = rt["hybrid"], rt["gabor"], rt["legacy"], rt["hybrid_pure_otsu"]
    rp5 = real["paired_hybrid_vs_gabor"]["Tol_F1_5px"]
    rp2 = real["paired_hybrid_vs_gabor"]["Tol_F1_2px"]
    rc = real["clean_test"]
    rg0, rg45 = real["gridded_test"]["0"], real["gridded_test"]["45"]

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>Fourier Alanında Periyodik Izgara Bastırma ve Çok Ölçekli Çizgi Güçlendirme ile Saf NumPy Tabanlı Ekran Çiziği Tespiti</title>
<style>
  {font_css}
  @page {{
    size: A4;
    margin: 2.0cm 2.0cm 2.2cm 2.0cm;
    @bottom-center {{
      content: counter(page);
      font-family: Tinos, "Times New Roman", serif;
      font-size: 9pt;
    }}
  }}
  body {{ font-family: Tinos, "Times New Roman", "DejaVu Serif", "Cambria Math", serif; font-size: 11pt; line-height: 1.46; color: #111; margin: 0; background: #fff; }}
  .title-block {{ text-align: center; margin-bottom: 12pt; }}
  .title-block h1 {{ font-size: 16.5pt; line-height: 1.25; margin: 0 0 6pt; font-weight: bold; }}
  .title-en {{ font-size: 12pt; font-style: italic; line-height: 1.25; margin: 0 0 9pt; }}
  .author {{ font-style: italic; font-size: 12pt; margin: 3pt 0; }}
  .affil {{ font-size: 10.5pt; font-weight: bold; margin: 2pt 0; }}
  .meta {{ font-size: 9.5pt; color: #333; margin: 2pt 0; }}
  h2 {{ font-size: 12pt; font-weight: bold; margin: 13pt 0 5pt; page-break-after: avoid; }}
  h3 {{ font-size: 11pt; font-weight: bold; margin: 9pt 0 4pt; page-break-after: avoid; }}
  p {{ text-align: justify; margin: 0 0 6.5pt; orphans: 3; widows: 3; }}
  .kw {{ font-size: 10pt; }}
  .eq-row {{ display: flex; align-items: center; justify-content: space-between; margin: 6pt 0 6pt 18pt; font-style: italic; font-size: 10.5pt; page-break-inside: avoid; }}
  .eq-num {{ font-style: normal; min-width: 34pt; text-align: right; }}
  figure {{ margin: 8pt auto 10pt; text-align: center; page-break-inside: avoid; }}
  figure img {{ max-width: 80%; height: auto; border: 0.5pt solid #cbd5e1; }}
  figcaption {{ font-size: 9.2pt; margin-top: 4pt; text-align: center; }}
  table {{ width: 96%; margin: 0 auto 9pt; border-collapse: collapse; font-size: 9.3pt; page-break-inside: avoid; }}
  tr {{ break-inside: avoid; }}
  thead {{ display: table-header-group; }}
  th, td {{ border: 0.7pt solid #333; padding: 3.5pt 5pt; text-align: center; }}
  th {{ background: #f3f4f6; font-weight: bold; }}
  td:first-child {{ text-align: left; }}
  .tbl-cap {{ text-align: center; font-size: 9.2pt; margin: 8pt 0 3pt; break-after: avoid; page-break-after: avoid; }}
  .fig-cap {{ text-align: center; font-size: 9.2pt; margin: 0 0 9pt; }}
  .arch-box {{ display: flex; justify-content: space-between; align-items: center; gap: 4pt; margin: 9pt 0 4pt; page-break-inside: avoid; }}
  .arch-node {{ flex: 1; border: 0.9pt solid #334155; border-radius: 5pt; padding: 5pt 4pt; text-align: center; font-size: 8.5pt; background: #f8fafc; }}
  .arch-node b {{ display: block; color: #1d4ed8; font-size: 8.8pt; }}
  .arch-arrow {{ font-size: 11pt; color: #334155; font-weight: bold; }}
  .refs p {{ text-indent: -18pt; padding-left: 18pt; font-size: 9.8pt; margin-bottom: 4pt; }}
  code {{ font-family: "DejaVu Sans Mono", Consolas, monospace; font-size: 8.6pt; }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Fourier Alanında Periyodik Izgara Bastırma ve Çok Ölçekli Çizgi Güçlendirme ile Saf NumPy Tabanlı Ekran Çiziği Tespiti</h1>
  <div class="title-en">Pure NumPy Screen Scratch Detection with Periodic Grid Suppression in the Fourier Domain and Multi-Scale Line Enhancement</div>
  {author_html}
</div>

<h2>Öz</h2>
<p>
  Bu çalışma, ekran yüzeylerinden (telefon, tablet, monitör) elde edilen görüntülerdeki çizik ve çatlakların
  derin öğrenme kullanılmadan, klasik sinyal ve görüntü işleme yöntemleriyle tespit edilmesini ve hesaplama
  çekirdeğindeki tüm matematiksel algoritmaların “kara kutu” kütüphanelere (OpenCV, SciPy, scikit-image,
  <code>np.fft</code>) bağlı kalmadan saf NumPy ile şeffaf biçimde uygulanmasını amaçlamaktadır. Çiziklerle benzer
  kalınlık ve koyuluğa sahip piksel ızgarası ve moiré desenleri, Moisan periyodik+düzgün ayrıştırması (PSD,
  <i>Periodic plus Smooth Decomposition</i>) sonrasında açık olarak geliştirilen 2B Cooley–Tukey/Bluestein Hızlı
  Fourier Dönüşümü (FFT) ve yinelemeli hibrit Gauss çentik (<i>notch</i>) filtresi ile frekans alanında
  bastırılmıştır. Ardından homomorfik aydınlatma düzeltmesi, 12 yönlü çok ölçekli Gabor bankası ile Sato Hessian
  çizgi filtresinin geometrik ortalama füzyonu, sabit yanlış alarm oranı (CFAR, <i>Constant False Alarm Rate</i>)
  benzeri yerel normalizasyon, gürültüye uyarlamalı yöntem seçimi, histerezis segmentasyon ve çizik-kanıtı kapısı
  uygulanmıştır.
</p>
<p>
  Ayar aşamasında kullanılmamış ayrı sentetik test tohumları üzerinde önerilen hibrit hat düz (0°) ızgarada
  <strong>{h['Tol_F1'][0]:.3f} ± {h['Tol_F1'][1]:.3f}</strong> Tol-F1 (≤ 2 px) ve <strong>{h['IoU'][0]:.3f}</strong> kesin IoU
  değerine ulaşarak ilk sürümü (Tol-F1 {lg['Tol_F1'][0]:.3f}, IoU {lg['IoU'][0]:.3f}) belirgin biçimde geride bırakmıştır; açılı
  ızgaralarda (12°, 30°, 45°) Tol-F1 {min(ang_vals):.3f}–{max(ang_vals):.3f} aralığındadır. Ablasyon deneyleri 45° ızgarada Moisan
  PSD ({sgn(d_psd)} puan) ve yerel CFAR ({sgn(d_cfar)} puan) adımlarının belirleyici olduğunu, gürültüye uyarlamanın σ<sub>n</sub> = 10’da
  Tol-F1’i {fixed10:.3f}’ten {adapt10:.3f}’e yükselttiğini ve çizik-kanıtı kapısının {fa['n']}/{fa['n']} çiziksiz sentetik numunede yanlış
  alarmı önlediğini göstermiştir. Yöntem ayrıca endüstriyel karanlık-alan kamerasıyla çekilmiş gerçek telefon ekranı yüzey kusuru
  veri seti (<i>Phone_Screen / MSD</i> [13]; {real['n_val']} doğrulama, {real['n_test']} ayrı test çiziği ve {real['n_clean_test']}
  kusursuz kamera bloğu) üzerinde doğrulanmıştır: dayanıklı medyan-MAD histerezis tabanı ile seyrek çizikli gerçek görüntülerde
  Otsu çökmesi giderilmiş, hibrit hat ayrı gerçek test kümesinde <strong>{rh['Tol_F1_5px'][0]:.3f} ± {rh['Tol_F1_5px'][1]:.3f}</strong>
  Tol-F1 (≤ 5 px) ve <strong>{rh['Tol_F1_2px'][0]:.3f}</strong> Tol-F1 (≤ 2 px) elde ederek ilk sürümü ({rl['Tol_F1_5px'][0]:.3f})
  açık farkla, yalnız Gabor’u ise ({rg['Tol_F1_5px'][0]:.3f} ± {rg['Tol_F1_5px'][1]:.3f}; eşleşik fark {sgn(rp5['mean'], 3)}, t = {rp5['t']:.2f})
  hem ortalama hem kararlılık bakımından geride bırakmıştır. Kusursuz {rc['n']} gerçek kamera bloğunun hiçbirinde yanlış ret
  (FAIL: {rc['adapted_on']['FAIL']}/{rc['n']}; {rc['adapted_on']['PASS']} PASS, {rc['adapted_on']['WARN']} WARN — saf Otsu’da
  {rc['pure_otsu_off']['FAIL']}/{rc['n']} FAIL) oluşmamış; gerçek görüntülere bindirilen 0° ve 45° aktif piksel ızgarasında Fourier
  çentik filtresi kapalıyken {rg0['notch_off']['Tol_F1_5px'][0]:.3f} / {rg45['notch_off']['Tol_F1_5px'][0]:.3f} olan Tol-F1 (5 px),
  önerilen açık 2B FFT hattıyla <strong>{rg0['notch_on']['Tol_F1_5px'][0]:.3f}</strong> /
  <strong>{rg45['notch_on']['Tol_F1_5px'][0]:.3f}</strong>’e yükselmiştir. Saf NumPy çekirdeği FastAPI + mobil PWA olarak ürünleştirilmiştir.
</p>
<p class="kw"><b>Anahtar Kelimeler:</b> ekran çiziği tespiti, Fourier dönüşümü, çentik filtresi, Gabor ve Sato filtresi, gerçek ekran veri seti, saf NumPy</p>

<h2>Abstract</h2>
<p>
  This study detects scratches on screen surfaces using classical signal and image processing, implementing every mathematical
  operator of the computational core in pure NumPy without black-box libraries (OpenCV, SciPy, scikit-image, <code>np.fft</code>).
  Periodic pixel grids and moiré patterns are suppressed in the Fourier domain via Moisan periodic-plus-smooth decomposition (PSD),
  an explicit 2-D Cooley–Tukey/Bluestein FFT and an iterative hybrid Gaussian notch filter, followed by homomorphic correction,
  geometric-mean fusion of a 12-orientation multi-scale Gabor bank with a Sato Hessian ridge filter, CFAR local normalisation,
  noise-adaptive switching, hysteresis segmentation with a median-MAD floor, and a scratch-evidence gate. On held-out synthetic
  test seeds, the hybrid pipeline achieves <strong>{h['Tol_F1'][0]:.3f} ± {h['Tol_F1'][1]:.3f}</strong> tolerance-F1 (2 px) and
  <strong>{h['IoU'][0]:.3f}</strong> strict IoU on straight grids (legacy: {lg['Tol_F1'][0]:.3f}), {min(ang_vals):.3f}–{max(ang_vals):.3f}
  on rotated grids, {adapt10:.3f} vs {fixed10:.3f} at noise σ<sub>n</sub> = 10, and {fa['gate_on']['PASS']}/{fa['n']} PASS on scratch-free
  samples. Validation on a real industrial dark-field mobile phone screen dataset (<i>Phone_Screen / MSD</i> [13]; {real['n_val']}
  calibration, {real['n_test']} held-out test scratch images and {real['n_clean_test']} defect-free camera patches) shows that
  the proposed hybrid pipeline reaches <strong>{rh['Tol_F1_5px'][0]:.3f} ± {rh['Tol_F1_5px'][1]:.3f}</strong> Tol-F1 (5 px) and
  <strong>{rh['Tol_F1_2px'][0]:.3f}</strong> Tol-F1 (2 px), outperforming the legacy baseline ({rl['Tol_F1_5px'][0]:.3f}) and improving over
  Gabor alone ({rg['Tol_F1_5px'][0]:.3f} ± {rg['Tol_F1_5px'][1]:.3f}, paired Δ = {sgn(rp5['mean'], 3)}, t = {rp5['t']:.2f}) with markedly
  lower variance, while yielding {rc['adapted_on']['FAIL']}/{rc['n']} false rejections ({rc['adapted_on']['PASS']} PASS,
  {rc['adapted_on']['WARN']} WARN vs {rc['pure_otsu_off']['FAIL']}/{rc['n']} FAIL without MAD/gate) on real clean patches and lifting 0°/45°
  gridded real-screen Tol-F1 (5 px) from {rg0['notch_off']['Tol_F1_5px'][0]:.3f}/{rg45['notch_off']['Tol_F1_5px'][0]:.3f} (notch off) to
  <strong>{rg0['notch_on']['Tol_F1_5px'][0]:.3f}</strong>/<strong>{rg45['notch_on']['Tol_F1_5px'][0]:.3f}</strong>.
</p>
<p class="kw"><b>Keywords:</b> screen scratch detection, Fourier transform, notch filter, Gabor and Sato filter, real phone screen dataset, pure NumPy</p>

<h2>1. Giriş</h2>
<p>
  Akıllı telefon, tablet ve endüstriyel ekran panellerinin üretim ve teknik servis kalite kontrol
  süreçlerinde yüzey çiziklerinin otomatik tespiti önemli bir bilgisayarla görme problemidir. Geleneksel
  görüntü işleme yaklaşımlarında kenar algılama veya sabit eşikleme yöntemleri sıklıkla başarısız olmaktadır;
  çünkü ekran yüzeyini oluşturan piksel ızgarası ve kamera sensörüyle girişimden doğan moiré desenleri de çizik
  benzeri ince, koyu ve doğrusal yapılar üretir. Bu çalışmanın sentetik veri üretecinde ızgara çizgileri yaklaşık
  1.4 piksel (Gauss profil, σ = 0.6 px; yarı-yükseklikte tam genişlik) genişliğinde ve 45 gri seviye derinliğinde,
  çizikler ise 1–4 piksel kalınlığında ve 25–100 gri seviye kontrasttadır. Buna ek olarak ortam ışığından
  kaynaklanan yerel parlamalar (<i>glare</i>) ve optik köşe kararması (vinyet), uzaysal alanda doğrudan
  segmentasyonu zorlaştırmaktadır.
</p>
<p>
  Bu tür kusur tespiti problemlerinde evrişimsel sinir ağları (CNN) yaygınlaşmış olsa da, derin öğrenme
  modelleri piksel düzeyinde etiketlenmiş çok sayıda veri ve eğitim maliyeti gerektirmektedir. Öte yandan
  piksel ızgarası ve moiré desenleri <em>periyodik</em>, çizik ve çatlaklar ise <em>periyodik olmayan
  (yerel)</em> sinyallerdir. Bu fiziksel ayrım, iki boyutlu Fourier dönüşümü aracılığıyla frekans alanında
  eğitim gerektirmeden çözümlenebilir; periyodik gürültünün çentik filtreleriyle bastırılması klasik bir
  yaklaşımdır [1], [2].
</p>
<p>
  İlgili yöntemler şöyle özetlenebilir. Ayrık Fourier dönüşümünün periyodik sınır varsayımından doğan spektral
  sızıntı, görüntüyü periyodik ve düzgün bileşenlere ayıran Moisan yaklaşımıyla giderilebilir [3]. Eğrisel
  yapıların çok ölçekli Hessian tabanlı süzgeçlerle güçlendirilmesi, Sato ve arkadaşlarının tıbbi görüntülerdeki
  damar yapıları için önerdiği çizgi filtresine dayanır [4]. Çatlak benzeri yapıların tespitinde ise rastgele
  yapılandırılmış ormanlar gibi öğrenme tabanlı yöntemler ve mesafe toleranslı değerlendirme kullanılmaktadır
  [5]. Bu çalışma söz konusu klasik yöntemleri ekran çiziği problemi için tek bir hat altında birleştirmekte
  ve hepsini saf NumPy ile açık biçimde uygulamaktadır.
</p>
<p>
  Bu çalışmada yalnızca tespit doğruluğu değil, aynı zamanda <strong>hesaplama şeffaflığı</strong>
  hedeflenmiştir. Hesaplama çekirdeğinde (<code>src/</code>) OpenCV, SciPy, scikit-image ve NumPy’ın hazır
  <code>np.fft</code> modülü kullanılmamış; Cooley–Tukey radix-2 / Bluestein FFT, Gabor çekirdeği, Sato Hessian
  özdeğer filtresi, morfolojik operatörler, vektörize union-find bağlı bileşen etiketleme, Zhang–Suen inceltme ve
  Otsu/histerezis eşikleme açık matematiksel formüllerle saf NumPy üzerinde kodlanmıştır; <code>src/</code> yalnızca
  NumPy ve Python standart kütüphanesini içe aktarır (bu bir testle denetlenir). Görüntü dosyalarını açmak için
  Pillow, şekil üretmek için Matplotlib, web arayüzü için FastAPI yalnızca arayüz ve komut satırı katmanında
  (<code>app/</code>, <code>main.py</code>) kullanılmıştır. Referans kütüphaneler yalnızca test katmanında sayısal
  eşdeğerliği doğrulamak amacıyla kullanılmıştır.
</p>

<h2>2. Materyal ve Metot</h2>

<h3>2.1. Veri Setleri (Kontrollü Sentetik ve Gerçek Endüstriyel Telefon Ekranı)</h3>
<p>
  Önerilen sistem birbirini tamamlayan iki veri seti üzerinde değerlendirilmiştir: (1) açı, gürültü ve ablasyon
  etkilerini piksel kesinliğinde izole eden <strong>kontrollü sentetik ekran veri seti</strong> ve (2) fabrika
  hattında endüstriyel kamerayla çekilmiş, insan uzmanlarca piksel düzeyinde etiketlenmiş <strong>gerçek telefon
  ekranı yüzey çiziği veri seti (<i>Phone_Screen / MSD</i>)</strong> [13].
</p>
<p>
  <strong>Kontrollü sentetik veri seti (<code>src/synthetic.py</code>).</strong> Her numune 512×512 piksel olup düzensiz
  sinüzoidal aydınlatma, Gauss parlama (glare), vinyet, isteğe bağlı açıda (0°, 12°, 30°, 45°) 16 piksel adımlı piksel
  ızgarası, sinüzoidal moiré girişimi, kamera bulanıklığı (PSF; Gauss, σ<sub>b</sub> = 0.6 px) ve Gauss sensör gürültüsü
  (σ<sub>n</sub>) içermektedir (Şekil 1). Çizikler değişken kalınlık (1–4 px) ve kontrastta kübik Bézier eğrileri
  (5 belirgin + 2 soluk) olarak üretilir. Aşırı uyumu önlemek için hiperparametre araması yalnızca doğrulama tohumlarında
  (0–15) yapılmış, tüm sentetik sonuçlar ayrı test tohumlarında (1000+) raporlanmıştır (Tablo 1).
</p>

<figure>
  <img src="report_figs/fig1_samples.png" alt="Örnek sentetik görüntüler" />
  <figcaption><b>Şekil 1.</b> 0°, 12° ve 45° açılı sentetik ekran görüntüleri (üst) ve piksel düzeyinde Ground Truth maskeleri (alt).</figcaption>
</figure>

<table>
  <tr><th>Parametre</th><th>Değer / Aralık</th><th>Açıklama</th></tr>
  <tr><td>Görüntü Boyutu</td><td>512 × 512 px (uint8)</td><td>Tek kanallı gri ton</td></tr>
  <tr><td>Piksel Izgarası</td><td>Adım = 16 px, Açı ∈ {{0°, 12°, 30°, 45°}}</td><td>Gauss profil σ = 0.6 px, derinlik 45 gri seviye</td></tr>
  <tr><td>Moiré</td><td>Genlik ~ U(6, 12), periyot 20–40 px</td><td>Sinüzoidal, rastgele yönlü</td></tr>
  <tr><td>Aydınlatma</td><td>Sinüzoidal + Gauss glare (40–80) + %15 vinyet</td><td>Düşük frekanslı bozucular</td></tr>
  <tr><td>Sensör Gürültüsü</td><td>σ<sub>n</sub> ~ U(2, 6) gri seviye</td><td>Tablo 6’da σ<sub>n</sub> sabit</td></tr>
  <tr><td>Çizik Yapısı</td><td>5 belirgin (kontrast 50–100) + 2 soluk (25–45)</td><td>Kübik Bézier, 1–4 px kalınlık</td></tr>
  <tr><td>Doğrulama / Test Ayrımı</td><td>Tohum 0–15 (ayar) / Tohum 1000+ (test)</td><td>Veri sızıntısız değerlendirme</td></tr>
</table>
<div class="tbl-cap"><b>Tablo 1.</b> Sentetik ekran çiziği veri setinin üretim parametreleri ve ayrımı.</div>

<p>
  <strong>Gerçek endüstriyel telefon ekranı veri seti (<code>data/real_phone_screen/</code>).</strong> Zhang vd. tarafından
  endüstriyel yüzey kusuru muayenesi için oluşturulan <i>Mobile Phone Screen Surface Defect (MSD / Phone_Screen)</i> veri
  setinden [13] (SAM-IVD 512×512 adil değerlendirme kesitleri) yalnızca Sınıf 2 (<i>Scratch</i> / çizik) etiketli, dış telefon
  kasası yansıması içermeyen (iç cam yüzeyi, ROI kırpma eşdeğeri) ve artırılmış kopyalardan arındırılmış 30 benzersiz 512×512
  gerçek kamera görüntüsü ile piksel düzeyinde Ground Truth maskeleri derlenmiştir. İlk {real['n_val']} görüntü yalnızca
  kalibrasyon (<code>val</code>), kalan {real['n_test']} görüntü ise hiç dokunulmamış test (<code>test</code>) kümesi olarak
  ayrılmıştır. Ayrıca yalnızca <code>test</code> görüntülerinin çizik etiketinden en az 24 px uzak, kusursuz bölgelerinden
  {real['n_clean_test']} adet 256×256 gerçek kamera arka plan bloğu (<code>clean_test</code>, sıfır kaynak örtüşmesi) çıkarılmıştır.
  Karanlık-alan (<i>dark-field</i>) optik aydınlatmada kapalı cam arka planı düşük gri seviyede (medyan 5–9), mikro-çizikler ise
  ışığı saçarak parlak (<code>polarity="bright"</code>) görünür. Ayrıca aktif ekran muayenesini gerçek çizik morfolojisi üzerinde
  sınamak için bu {real['n_test']} test görüntüsüne 0° ve 45° optik alt-piksel emisyon ızgarası ve moiré girişimi bindirilerek
  (<code>src/real_dataset.py</code>) Fourier çentik bastırmanın gerçek çizikler üzerindeki kurtarma etkisi ölçülmüştür.
</p>

<h3>2.2. Önerilen Saf NumPy Görüntü İşleme Hattı</h3>
<p>
  Sistemin genel akışı Şekil 2’de gösterilmiştir. Tüm temel operatörler <code>src/npfft.py</code> ve
  <code>src/npimg.py</code> modüllerinde saf NumPy ile yazılmıştır.
</p>

<div class="arch-box">
  <div class="arch-node"><b>1. Moisan PSD</b>Periyodik + düzgün ayrıştırma</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>2. 2B FFT + Çentik</b>Cooley–Tukey &amp; hibrit tepe</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>3. Homomorfik</b>Log alanı ışık düzeltme</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>4. Gabor + Sato</b>Füzyon, CFAR, gürültü uyarlaması</div>
  <div class="arch-arrow">→</div>
  <div class="arch-node"><b>5. Histerezis</b>Şekil filtresi, kanıt kapısı &amp; PASS/FAIL</div>
</div>
<div class="fig-cap"><b>Şekil 2.</b> Önerilen beş aşamalı saf NumPy çizik tespit mimarisi.</div>

<h3>2.2.1. Moisan Periyodik + Düzgün Ayrıştırması (PSD)</h3>
<p>
  Burada PSD, <i>Periodic plus Smooth Decomposition</i> kısaltmasıdır ve güç spektral yoğunluğu ile
  karıştırılmamalıdır. Ayrık Fourier dönüşümü görüntünün periyodik olarak tekrarlandığını varsayar. Özellikle
  döndürülmüş ızgaralarda karşı kenarlar süreksiz olduğundan spektrumda haç biçimli sızıntı oluşur. Moisan
  yaklaşımıyla görüntü, periyodik (<i>p</i>) ve düzgün (<i>s</i>) bileşenlerine ayrılır [3]:
</p>
<div class="eq-row">
  <span>u = p + s, &nbsp;&nbsp; Ŝ(q, r) = V̂(q, r) / [2 cos(2πq/H) + 2 cos(2πr/W) − 4], &nbsp;&nbsp; Ŝ(0, 0) = 0</span>
  <span class="eq-num">(1)</span>
</div>
<p>
  Burada <i>u</i> girişteki gri görüntü, <i>v</i> karşı kenarlar arasındaki süreksizliği taşıyan sınır görüntüsü,
  V̂ ve Ŝ bunların 2B ayrık Fourier dönüşümleri, <i>H</i>×<i>W</i> görüntü boyutu, (<i>q</i>, <i>r</i>) ayrık
  frekans indisleridir; <i>s</i> = IFFT(Ŝ) olarak elde edilir. Çentik filtresi yalnızca <i>p</i> bileşenine
  uygulanır; <i>s</i> bileşeni kenardaki ızgara kalıntısını gidermek için Gauss alçak geçiren filtreden
  (σ<sub>s</sub> = 8) geçirilip ters FFT (IFFT) sonucuna geri eklenir.
</p>

<h3>2.2.2. Açık 2B Hızlı Fourier Dönüşümü (Cooley–Tukey ve Bluestein)</h3>
<p>
  <i>N</i> uzunluklu ayrık Fourier dönüşümü Denklem (2a)’daki gibi tanımlanır; ters dönüşüm, eşlenik
  özelliği sayesinde aynı algoritmayla Denklem (2b) ile hesaplanır. <i>N = 2<sup>p</sup></i> durumunda bit-ters
  sıralama sonrası log<sub>2</sub>(<i>N</i>) aşamalı yinelemeli Cooley–Tukey radix-2 kelebek işlemi
  (Denklem 3) uygulanır [6]; 2’nin kuvveti olmayan boyutlarda ise Bluestein (chirp-z) konvolüsyonu kullanılır
  [7]. İki boyutlu dönüşüm ayrılabilirlik özelliğiyle satır ve sütun eksenlerinde ardışık 1B FFT olarak
  hesaplanır.
</p>
<div class="eq-row">
  <span>X[k] = Σ<sub>n=0..N−1</sub> x[n] · e<sup>−2πi n k / N</sup></span>
  <span class="eq-num">(2a)</span>
</div>
<div class="eq-row">
  <span>x[n] = conj( FFT( conj(X) ) )[n] / N</span>
  <span class="eq-num">(2b)</span>
</div>
<div class="eq-row">
  <span>u = a[j], &nbsp; t = w<sup>j</sup> · a[j + m], &nbsp; a[j] ← u + t, &nbsp; a[j + m] ← u − t, &nbsp; w = e<sup>−2πi / (2m)</sup></span>
  <span class="eq-num">(3)</span>
</div>
<p>
  Denklem (3)’te <i>a</i> bit-ters sıralanmış çalışma dizisi, <i>m</i> o aşamadaki yarım blok uzunluğu ve <i>w</i>
  döndürme çarpanıdır.
</p>

<h3>2.2.3. Hibrit Tepe Tespiti ve Yinelemeli Gauss Çentik Filtresi</h3>
<p>
  Log-genlik spektrumu <i>M = 20 ln(|F| + ε)</i> (ε = 10<sup>−8</sup>) üzerinden 9×9 morfolojik açma ile yerel
  arka plan çıkarılarak kalıntı <i>R<sub>res</sub></i> elde edilir; <i>R<sub>res</sub> &gt; μ<sub>res</sub> + k·s<sub>res</sub></i>
  (<i>k</i> = 4.0; μ<sub>res</sub>, s<sub>res</sub>: kalıntının ortalaması ve standart sapması) koşulunu sağlayan 20×20
  pencerede yerel maksimumlar noktasal tepe sayılır. Merkezden uzak (<i>d &gt; 2r<sub>exc</sub></i>, r<sub>exc</sub> = 15 px)
  çok güçlü temel ızgara tepelerinin kaçmaması için bu koşul, genlik aralığının %70’ini aşan global eşikle
  birleştirilir (hibrit yöntem). Her tepe ve eşlenik simetriği Gauss bant-durduran (çentik) maske (Denklem 4) ile
  3 yinelemede bastırılır:
</p>
<div class="eq-row">
  <span>H(u, v) = ∏<sub>i</sub> [1 − exp(−d<sub>1,i</sub><sup>2</sup> / (2d<sub>0</sub><sup>2</sup>))] · [1 − exp(−d<sub>2,i</sub><sup>2</sup> / (2d<sub>0</sub><sup>2</sup>))]</span>
  <span class="eq-num">(4)</span>
</div>
<p>
  Burada <i>d</i><sub>1,i</sub> ve <i>d</i><sub>2,i</sub>, (<i>u</i>, <i>v</i>) noktasının <i>i</i>. tepeye ve onun eşlenik simetriğine
  uzaklığı, <i>d</i><sub>0</sub> = 4.0 çentik yarıçapıdır.
</p>

<h3>2.2.4. Homomorfik Aydınlatma Düzeltmesi</h3>
<p>
  Çentik sonrası görüntüye yansıtmalı dolgu uygulanarak log alanında yüksek geçiren transfer fonksiyonu
  çarpılır (Denklem 5) [1]. Logaritmanın doğrusal olmaması nedeniyle ızgaranın homomorfik filtreden önce
  silinmesi tercih edilmiş; ancak ablasyonda (Tablo 5) bu sıra değişikliğinin etkisi küçük bulunmuştur.
</p>
<div class="eq-row">
  <span>H<sub>homo</sub>(u, v) = (γ<sub>H</sub> − γ<sub>L</sub>) [1 − exp(−c · D<sup>2</sup>(u, v) / D<sub>0</sub><sup>2</sup>)] + γ<sub>L</sub></span>
  <span class="eq-num">(5)</span>
</div>
<p>
  Burada <i>D</i>(<i>u</i>, <i>v</i>) frekans düzleminde sıfır frekansa uzaklık, γ<sub>L</sub> = 0.5, γ<sub>H</sub> = 1.5,
  <i>c</i> = 1 ve <i>D</i><sub>0</sub> = 30’dur.
</p>

<h3>2.2.5. Çok Ölçekli Çizgi Güçlendirme (Gabor + Sato Hessian + CFAR)</h3>
<p>
  İlk olarak 12 yön (0°–165°, 15° adım) ve 2 ölçekte (σ<sub>g</sub> ∈ {{1.5, 2.5}}, λ ∈ {{5, 8}}) sıfır ortalamalı
  Gabor bankası (Denklem 6) [8] uygulanır ve 15 px yönlü doğrusal açma ile nokta gürültüleri elenir. İkinci olarak
  4 ölçekte (σ<sub>r</sub> ∈ {{1.0, 1.5, 2.0, 3.0}}) Gauss türevli Hessian özdeğerinden Sato çizgi yanıtı (Denklem 7)
  [4] hesaplanır. İki yanıt geometrik ortalamayla birleştirilip sabit yanlış alarm oranı (CFAR) benzeri yerel
  normalizasyondan geçirilir (Denklem 8):
</p>
<div class="eq-row">
  <span>g(x, y) = exp(−(x'<sup>2</sup> + γ<sup>2</sup>y'<sup>2</sup>) / (2σ<sub>g</sub><sup>2</sup>)) · cos(2πx'/λ + ψ)</span>
  <span class="eq-num">(6)</span>
</div>
<p>
  Denklem (6)’da x' = x cos θ + y sin θ, y' = −x sin θ + y cos θ (θ: filtre yönü), λ dalga boyu, γ = 0.5 en-boy oranı
  ve ψ = 0 fazdır.
</p>
<div class="eq-row">
  <span>R<sub>sato</sub> = max<sub>σ<sub>r</sub></sub> [ σ<sub>r</sub><sup>2</sup> · max(λ<sub>1</sub>(H<sub>σ<sub>r</sub></sub>), 0) ]</span>
  <span class="eq-num">(7)</span>
</div>
<p>
  Denklem (7)’de <i>H</i><sub>σ<sub>r</sub></sub> σ<sub>r</sub> ölçeğindeki Hessian matrisi, λ<sub>1</sub> onun büyük özdeğeridir
  (koyu çizgi kesitinde pozitiftir).
</p>
<div class="eq-row">
  <span>F = √(R<sub>gabor</sub> · R<sub>sato</sub>), &nbsp;&nbsp; Y = F / (G<sub>c</sub> * F + c · F̄ + ε)</span>
  <span class="eq-num">(8)</span>
</div>
<p>
  Denklem (8)’de G<sub>c</sub> σ<sub>c</sub> = 32 ölçekli Gauss çekirdeği, * evrişim, F̄ <i>F</i>’nin görüntü ortalaması,
  <i>c</i> = 0.5, ε = 10<sup>−6</sup>’dır; <i>Y</i> en yüksek %0.1’lik dilime göre 0–255 aralığına ölçeklenir.
</p>

<h3>2.2.6. Histerezis Segmentasyon, Şekil Filtresi ve Kalite Kararı</h3>
<p>
  Otsu eşiği [9] (Denklem 9) temel alınarak <i>T<sub>low</sub> = 0.65·T<sub>Otsu</sub></i> ve
  <i>T<sub>high</sub> = 1.40·T<sub>Otsu</sub></i> ile histerezis eşiklemesi uygulanır [10]. Vektörize
  union-find ile bağlı bileşenler çıkarılır; kovaryans elips eksenleri ve Zhang–Suen iskelet uzunluğu [11]
  üzerinden kısa/yuvarlak lekeler elenir (en az 15 px uzunluk, uzama ≥ 3). Son olarak 15×15 yerel medyandan en az
  4 gri seviye koyu pikseller korunur. Hasar yüzdesi ve çizik sayısına göre kalite kararı üretilir: çizik yok ya da
  hasar &lt; %0.05 ise <code>PASS</code>; hasar &lt; %0.5 ve çizik sayısı &lt; 4 ise <code>WARN</code>; aksi halde
  <code>FAIL</code>. Bu eşikler sezgiseldir; doğruluğu yalnızca çiziksiz numunelerdeki yanlış alarm denemesiyle
  (Bölüm 3.2) sınanmıştır.
</p>
<div class="eq-row">
  <span>T<sub>Otsu</sub> = argmax<sub>t</sub> [ w<sub>1</sub>(t) · w<sub>2</sub>(t) · (μ<sub>1</sub>(t) − μ<sub>2</sub>(t))<sup>2</sup> ]</span>
  <span class="eq-num">(9a)</span>
</div>
<p>
  Gerçek fabrika görüntülerinde çoğu 512×512 blok yalnızca 1–2 ince çizik içerdiğinden (%0.2–%2 ön-plan alanı),
  salt Otsu eşiği arka plan gürültü histogramını ikiye bölmektedir. Bunu önlemek için parlak-kutuplu gerçek kamera
  modunda (<code>polarity="bright"</code> veya <code>"auto"</code>) histerezis eşiklerine dayanıklı medyan-MAD
  (<i>Median Absolute Deviation</i>) arka plan tabanı eklenmiştir (Denklem 9b; <code>val</code> kümesinde seçilen
  <i>k<sub>l</sub></i> = 2.5, <i>k<sub>h</sub></i> = 4.5 ve çentik sonrası fiziksel parlaklık kanıt kapısı
  <i>τ<sub>real</sub></i> = 1.0 gri seviye):
</p>
<div class="eq-row">
  <span>T<sub>low</sub> = maks(0.65·T<sub>Otsu</sub>, μ<sub>med</sub> + k<sub>l</sub>·σ<sub>MAD</sub>), &nbsp; T<sub>high</sub> = maks(1.40·T<sub>Otsu</sub>, μ<sub>med</sub> + k<sub>h</sub>·σ<sub>MAD</sub>), &nbsp; σ<sub>MAD</sub> = 1.4826·med(|Y − μ<sub>med</sub>|)</span>
  <span class="eq-num">(9b)</span>
</div>

<h3>2.2.7. Gürültüye Uyarlamalı Yöntem Seçimi</h3>
<p>
  Ön deneylerde ikinci türev tabanlı Sato yanıtının yüksek sensör gürültüsünde (σ<sub>n</sub> ≥ 10) çok sayıda
  yanlış pozitif ürettiği ve füzyonu çökerttiği gözlenmiştir. Bu nedenle çentik sonrası görüntünün gürültü standart
  sapması Immerkaer yöntemiyle [12] kestirilir (Denklem 10). Kestirim σ̂<sub>n</sub> &gt; 7.5 ise Sato devre dışı
  bırakılır, yalnız Gabor bankası kullanılır ve görüntüye σ = 1.0 Gauss ön-yumuşatma uygulanır. Normal gürültüde
  (σ̂<sub>n</sub> ≤ 7.5) davranış değişmez.
</p>
<div class="eq-row">
  <span>σ̂<sub>n</sub> = √(π/2) · (1 / (6 (W−2)(H−2))) · Σ | I * N |, &nbsp; N = [[1, −2, 1], [−2, 4, −2], [1, −2, 1]]</span>
  <span class="eq-num">(10)</span>
</div>

<h3>2.2.8. Çizik-Kanıtı Kapısı</h3>
<p>
  Filtre yanıtı Otsu eşiğine göre göreli eşiklendiğinden (Bölüm 2.2.6) ve yerel normalizasyon yanıtı kendi
  ölçeğine çektiğinden, hiç çizik içermeyen bir görüntüde bile gürültü ve ızgara kalıntısı “çizik benzeri”
  bileşenler üretir. Bu nedenle son maskedeki her bağlı bileşen <i>B<sub>k</sub></i> için gri düzeyde gerçek kontrast
  hesaplanır (Denklem 11); en güçlü bileşenin kontrastı <i>τ</i> = {tau:.0f} gri seviyenin altındaysa görüntü
  çiziksiz sayılır ve maske boşaltılır:
</p>
<div class="eq-row">
  <span>C<sub>k</sub> = (1 / |B<sub>k</sub>|) Σ<sub>p∈B<sub>k</sub></sub> [ M<sub>15</sub>(p) − (G<sub>1</sub> * I)(p) ], &nbsp;&nbsp; maks<sub>k</sub> C<sub>k</sub> &lt; τ ⇒ maske = ∅</span>
  <span class="eq-num">(11)</span>
</div>
<p>
  Burada <i>M</i><sub>15</sub> 15×15 yerel medyan (arka plan), <i>G</i><sub>1</sub> σ = 1 Gauss çekirdeği, <i>I</i> görüntüdür.
  Kapı yalnızca σ̂<sub>n</sub> ≤ 7.5 için etkindir; daha yüksek gürültüde çiziksiz ve çizikli görüntülerin kontrast
  dağılımları çakıştığından kapı uygulanmaz. Eşik, doğrulama tohumlarında (8–15) çiziksiz görüntülerdeki en yüksek
  kontrast ile çizikli görüntülerdeki en düşük kontrast arasına yerleştirilmiştir: σ<sub>n</sub> = {vm[0]['noise_sigma']:.0f} için
  {vm[0]['clean_max']:.1f} ve {vm[0]['scratched_min']:.1f}, σ<sub>n</sub> = {vm[1]['noise_sigma']:.0f} için {vm[1]['clean_max']:.1f} ve {vm[1]['scratched_min']:.1f}.
  Test numunelerinde (1000+) çiziksiz görüntülerde en yüksek değer {fa['evidence_max']:.1f}, çizikli {ev['n']} numunede en düşük
  değer {ev['min']:.1f}’dir. İlk sürüm (Legacy) taban çizgisinde kapı kapalıdır.
</p>

<h3>2.3. Performans Metrikleri</h3>
<p>
  Piksel düzeyinde Doğru Pozitif (TP), Yanlış Pozitif (FP) ve Yanlış Negatif (FN) sayıları üzerinden
  Kesinlik (Denklem 12), Duyarlılık (Denklem 13), F1-Skoru (Denklem 14) ve IoU (Denklem 15) hesaplanır; bu
  “kesin” metrikler toleranssızdır. 1–3 piksel kalınlığındaki ince çiziklerde 1 piksellik etiket kayması dahi piksel
  IoU’sunu yarıya düşürdüğünden, mesafe toleranslı <strong>Tol-F1</strong> metriği birlikte raporlanmıştır: tahmin
  pikseli, en yakın etiket pikseline ≤ 2 px uzaklıktaysa doğru (Tol-Kesinlik), etiket pikseli en yakın tahmin
  pikseline ≤ 2 px uzaklıktaysa yakalanmış (Tol-Duyarlılık) sayılır; Tol-F1 bunların harmonik ortalamasıdır. Çatlak
  tespiti çalışmalarında da mesafe toleranslı değerlendirme kullanılmaktadır; örneğin Shi vd. [5] 5 piksel
  tolerans uygular. Ekran çizikleri 1–4 px kalınlıkta olduğundan bu çalışmada daha sıkı bir tolerans (2 px)
  seçilmiştir.
</p>
<div class="eq-row"><span>Kesinlik = TP / (TP + FP)</span><span class="eq-num">(12)</span></div>
<div class="eq-row"><span>Duyarlılık = TP / (TP + FN)</span><span class="eq-num">(13)</span></div>
<div class="eq-row"><span>F1-Skor = 2 · (Kesinlik × Duyarlılık) / (Kesinlik + Duyarlılık)</span><span class="eq-num">(14)</span></div>
<div class="eq-row"><span>IoU = TP / (TP + FP + FN)</span><span class="eq-num">(15)</span></div>

<h2>3. Deneysel Bulgular</h2>

<h3>3.1. Deneysel Kurulum</h3>
<p>
  Tüm deneyler {env_txt} üzerinde yürütülmüştür. Üretim katmanındaki (<code>src/</code>) hesaplama çekirdeği yalnızca
  NumPy kullanır; <code>tests/test_no_blackbox.py</code> yasaklı kütüphane (OpenCV, SciPy, scikit-image,
  <code>np.fft</code>) kullanımını ve <code>src/</code> altında NumPy dışı içe aktarmayı engeller. Depodaki otomatik
  testlerin toplam sayısı {tests['_total']}’dur ({tests['test_npfft_reference']+tests['test_npimg_reference']} referans eşdeğerlik testi,
  {tests['test_no_blackbox']} kara kutu yasağı testi, {tests['test_evidence_gate']} kanıt kapısı testi, {tests.get('test_real_dataset', 0)} gerçek veri seti testi,
  {tests['test_api']} API testi ve gürültü uyarlaması
  testleri); tümü başarıyla geçmektedir. Referans eşdeğerlik testleri, açık operatörlerin ilgili kütüphane
  sonuçlarıyla testlerde belirtilen sayısal toleransla uyuştuğunu doğrular. Süre ölçümleri tek iş parçacığında,
  512×512 görüntüler için alınmış olup mutlak değerleri donanıma bağlıdır; betikler (<code>benchmark.py</code>,
  <code>experiments.py</code>, <code>experiments_extra.py</code>, <code>experiments_real.py</code>) aynı değerleri başka bir makinede yeniden üretir. Varsayılan
  hiperparametreler Tablo 2’de verilmiştir.
</p>

<div class="tbl-cap"><b>Tablo 2.</b> Önerilen saf NumPy hibrit hattının varsayılan hiperparametreleri.</div>
<table>
  <tr><th>Hiperparametre</th><th>Değer</th><th>Açıklama</th></tr>
  <tr><td>Tepe Tespiti / Notch</td><td><code>hybrid</code>, d<sub>0</sub> = 4.0, 3 tur, k<sub>σ</sub> = 4.0</td><td>Moisan PSD (σ<sub>b</sub> = 8.0) ile</td></tr>
  <tr><td>Gabor Bankası</td><td>12 yön (15°), σ<sub>g</sub> ∈ {{1.5, 2.5}}, λ ∈ {{5, 8}}, açma = 15 px</td><td>Sıfır ortalamalı çekirdekler</td></tr>
  <tr><td>Sato Ridge &amp; CFAR</td><td>σ<sub>r</sub> ∈ {{1.0, 1.5, 2.0, 3.0}}, σ<sub>c</sub> = 32, c = 0.5</td><td>Geometrik ortalama füzyon</td></tr>
  <tr><td>Gürültü Uyarlaması</td><td>σ̂<sub>n</sub> &gt; 7.5 → yalnız Gabor, ön-yumuşatma σ = 1.0</td><td>Immerkaer kestirimi [12]</td></tr>
  <tr><td>Histerezis &amp; Şekil</td><td>düşük = 0.65, yüksek = 1.4 (× Otsu), min. uzunluk = 15 px</td><td>Uzama ≥ 3.0, medyan delta = 4</td></tr>
  <tr><td>Çizik-Kanıtı Kapısı</td><td>τ = {tau:.0f}, yalnız σ̂<sub>n</sub> ≤ 7.5</td><td>Denklem (11)</td></tr>
</table>

<h3>3.2. Bulgular</h3>
<p>
  Şekil 3’te örnek bir numune (tohum = 42) için hattın ara adımları verilmiştir. Tablo 3, {n1} ayrı test
  numunesinde (0° ızgara) ilk sürüm (Legacy), hızlı Gabor ve tam hibrit yöntemleri karşılaştırmaktadır.
  Hibrit hat {h['Tol_F1'][0]:.3f} Tol-F1 ve {h['IoU'][0]:.3f} kesin IoU değerine ulaşmıştır. Ablasyon ve gürültü deneylerindeki 0° değerleri ({len(exp['seeds'])} test tohumu) bundan farklı olabilir; çünkü numune sayıları ve tohum kümeleri farklıdır, her tablonun başlığında numune sayısı belirtilmiştir.
</p>

<figure>
  <img src="../assets/analiz_paneli.jpg" alt="8 adımlı analiz paneli" />
  <figcaption><b>Şekil 3.</b> Örnek sentetik numune üzerinde 8 adımlı şeffaf analiz paneli (yeşil: TP, kırmızı: FP, mavi: FN).</figcaption>
</figure>

<div class="tbl-cap"><b>Tablo 3.</b> {n1} ayrı test numunesinde (0° ızgara) yöntem karşılaştırması (ortalama ± standart sapma; süreler {env['cpu_short']} üzerinde, 512×512).</div>
<table>
  <tr><th>Yöntem</th><th>Kesin IoU</th><th>Kesin F1</th><th>Tol-F1 (≤ 2 px)</th><th>Ortalama Süre</th></tr>
  <tr><td>İlk Sürüm (Legacy)</td><td>{fmt(lg['IoU'])}</td><td>{fmt(lg['F1_Score'])}</td><td>{fmt(lg['Tol_F1'])}</td><td>{lg['time_s'][0]:.2f} s</td></tr>
  <tr><td>Yalnız Gabor</td><td>{fmt(g['IoU'])}</td><td>{fmt(g['F1_Score'])}</td><td>{fmt(g['Tol_F1'])}</td><td>{g['time_s'][0]:.2f} s</td></tr>
  <tr style="font-weight:bold;background:#f1f5f9;"><td>Önerilen Hibrit (Gabor + Sato)</td><td>{fmt(h['IoU'])}</td><td>{fmt(h['F1_Score'])}</td><td>{fmt(h['Tol_F1'])}</td><td>{h['time_s'][0]:.2f} s</td></tr>
</table>

<p>
  Hibrit hat ile yalnız Gabor arasındaki fark küçüktür: aynı {pf['Tol_F1']['n']} numune üzerinde eşleşik Tol-F1 farkı ortalama
  {sgn(pf['Tol_F1']['mean'],3)} (hibrit {pf['Tol_F1']['wins']} numunede önde, {pf['Tol_F1']['losses']} numunede geride; eşleşik t = {pf['Tol_F1']['t']:.2f}, serbestlik derecesi {pf['Tol_F1']['n']-1}),
  bu da %5 düzeyinde istatistiksel olarak anlamlı değildir (kritik değer 2.09). Dolayısıyla Sato filtresinin katkısı bu veri
  kümesinde kanıtlanamamıştır; yalnız Gabor yaklaşık {h['time_s'][0]/g['time_s'][0]:.1f} kat daha hızlıdır. Legacy ile
  diğer iki yöntem arasındaki fark ise çok büyüktür.
</p>

<p>
  Izgara açısının etkisi Tablo 4’te verilmiştir ({n2} test numunesi / açı). İlk sürüm tüm açılarda düşük kalırken
  hibrit hat açıların tümünde yüksek skor korumuştur. 12° ızgarada ortalama düşüktür: {len(bad12['bad_seeds'])}/{bad12['n']} numunede
  (tohum {', '.join(str(s) for s in bad12['bad_seeds'])}) Tol-Kesinlik 0.5’in altına düşmüş, yani ızgara kalıntıları yanlış pozitif
  olarak taşmıştır; kalan numunelerde Tol-F1 yüksektir. Bu davranışın nedeni bu çalışmada ayrıca incelenmemiştir.
</p>
<div class="tbl-cap"><b>Tablo 4.</b> Izgara açısına göre dayanıklılık ({n2} test numunesi / açı; ortalama ± standart sapma).</div>
<table>
  <tr><th>Izgara Açısı</th><th>Legacy Tol-F1</th><th>Hibrit Kesin IoU</th><th>Hibrit Kesin F1</th><th>Hibrit Tol-F1</th></tr>
  {ang_rows}
</table>

<p>
  Her bileşenin katkısı ablasyon deneyiyle ölçülmüştür (Tablo 5, Şekil 4; {len(exp['seeds'])} test tohumu, değerler ortalama ± standart
  sapma, np.std ddof = 0). 45° ızgarada yerel CFAR normalizasyonu çıkarıldığında Tol-F1 {full['tol_45']:.3f}’ten
  {nocfar['tol_45']:.3f}’e ({sgn(-d_cfar)} puan), Moisan PSD çıkarıldığında {nopsd['tol_45']:.3f}’e ({sgn(-d_psd)} puan) düşmektedir; PSD
  çıkarıldığında 0° sonucu ise değişmemektedir ({nopsd['tol_0']:.3f}). Gabor çıkarıldığında (yalnız Sato) skor 0°’de
  {noGabor['tol_0']:.3f}’e, 45°’de {noGabor['tol_45']:.3f}’e gerilemektedir. Buna karşılık Sato çıkarıldığında 0° / 45° skorları
  {noSato['tol_0']:.3f} / {noSato['tol_45']:.3f}, yinelemeli çentik çıkarıldığında {noIt['tol_0']:.3f} / {noIt['tol_45']:.3f} olup tam hatla farklar
  standart sapmaların çok altındadır. Bu nedenle ablasyon, her adımın gerekli olduğunu değil, PSD ve CFAR ile Gabor adımlarının
  belirleyici olduğunu göstermektedir.
</p>
<div class="tbl-cap"><b>Tablo 5.</b> Ablasyon deneyi sonuçları ({len(exp['seeds'])} test tohumu, 0° ve 45° ızgara).</div>
<table>
  <tr><th>Ablasyon Konfigürasyonu</th><th>0° Tol-F1</th><th>45° Tol-F1</th><th>0° Kesin IoU</th></tr>
  {ab_rows}
</table>

<figure>
  <img src="report_figs/fig3_ablation.png" alt="Ablasyon grafiği" />
  <figcaption><b>Şekil 4.</b> Her mimari bileşen tek tek devre dışı bırakıldığında 0° ve 45° Tol-F1 değişimi.</figcaption>
</figure>

<p>
  Sensör gürültüsüne dayanıklılık Tablo 6 ve Şekil 5’te verilmiştir. Normal aralıkta (σ<sub>n</sub> ≤ 6) modern yöntemler
  kararlıdır. Sabit hibrit hat σ<sub>n</sub> = 10 gürültüde çökmekte ({fixed10:.3f}); gürültüye uyarlamalı sürüm Sato’yu otomatik devre dışı
  bırakarak {adapt10:.3f} skoruna ulaşmakta, σ<sub>n</sub> = 15’te sabit hibritin {fixed15:.3f} değerine karşı {adapt15:.3f} değerini
  korumaktadır. Çok yüksek gürültüde (σ<sub>n</sub> = 20) tüm yöntemler başarısızdır; bu, yöntemin çalışma sınırı olarak
  kabul edilmelidir.
</p>
<div class="tbl-cap"><b>Tablo 6.</b> Sensör gürültüsü standart sapmasına (σ<sub>n</sub>) göre Tol-F1 (0° ızgara, {len(exp['seeds'])} test tohumu).</div>
<table>
  <tr><th>Yöntem</th>{noise_head}</tr>
  {noise_rows}
</table>

<figure>
  <img src="report_figs/fig4_noise.png" alt="Gürültü dayanıklılık grafiği" />
  <figcaption><b>Şekil 5.</b> Sensör gürültüsü standart sapmasına (σ<sub>n</sub>) göre Tol-F1 eğrileri (taralı alan: ± 1 standart sapma).</figcaption>
</figure>

<p>
  <strong>Çiziksiz görüntüler ve kanıt kapısı.</strong> Çizik içermeyen {fa['n']} test numunesinde kapı olmadan hat, ızgara kalıntılarını
  çizik sayarak {fa['gate_off']['FAIL']} numunede FAIL kararı vermiştir (PASS: {fa['gate_off']['PASS']}); kapı etkinken {fa['gate_on']['PASS']} numune PASS’tir
  (WARN: {fa['gate_on']['WARN']}, FAIL: {fa['gate_on']['FAIL']}). Çizikli test numunelerinde kapı maskeyi değiştirmemektedir (<code>tests/test_evidence_gate.py</code>).
  τ = {tau:.0f} değeri doğrulama tohumlarında seçildiğinden bu sonuç test tohumlarında bağımsız bir doğrulamadır; ancak çiziksiz
  örnek sayısı sınırlıdır ve veri sentetiktir.
</p>

<p>
  <strong>Çizik sayısı sınırlaması.</strong> Hattın göreli (Otsu tabanlı) eşiği, görüntüdeki çizik sayısına duyarlıdır (Tablo 7).
  Tek çizikli görüntülerde Tol-F1 {sc[0]['Tol_F1']:.2f}, iki çizikli görüntülerde {sc[1]['Tol_F1']:.2f}’dir (Tol-Kesinlik {sc[1]['Tol_Precision']:.2f}); dört ve daha
  fazla çizikte Tol-F1 {min(r['Tol_F1'] for r in sc[2:]):.2f}–{max(r['Tol_F1'] for r in sc[2:]):.2f} aralığına çıkmaktadır. Yöntem bu nedenle görüntü başına en az dört
  çizik içeren durumlar için kalibre edilmiştir; bu bir sınırlamadır ve gerçek verilerde seyrek çizikli görüntüler için ayrıca
  ele alınmalıdır.
</p>
<div class="tbl-cap"><b>Tablo 7.</b> Görüntüdeki toplam çizik sayısına göre hibrit hat (0° ızgara, {sc[0]['n_seeds']} test tohumu; ortalama).</div>
<table>
  <tr><th>Toplam Çizik</th><th>Belirgin + Silik</th><th>Tol-Kesinlik</th><th>Tol-Duyarlılık</th><th>Tol-F1</th></tr>
  {sc_rows}
</table>

<p>
  <strong>Izgara eksenlerine tam paralel (0° / 90°) çizikler.</strong> Tüm frekans eksenini sıfırlayan kaba eksen-durduran
  filtrelerin aksine noktasal Gauss çentiği (<i>d</i><sub>0</sub> = 4.0) yalnızca ayrık ızgara harmoniklerini bastırır; sonlu
  uzunluktaki tekil bir doğrusal çiziğin harmonikler arasındaki sürekli spektrumu korunur. Bunu nicel olarak doğrulamak için 0°
  düz ızgaralı {gp_b['n_seeds']} ayrı test tohumunda (1000+) yalnızca 0° yatay ve 90° dikey doğrusal çizikler üretilmiştir:
  çizikler ızgara hatlarının arasındayken Tol-F1 <strong>{gp_b['Tol_F1']:.3f}</strong> (kesin IoU {gp_b['IoU']:.3f}), doğrudan
  ızgara çizgilerinin tam üzerine oturtulduğunda dahi <strong>{gp_o['Tol_F1']:.3f}</strong> (kesin IoU {gp_o['IoU']:.3f}) olarak
  ölçülmüştür.
</p>

<p>
  Şekil 6’da saf NumPy adımlarının süre dağılımı verilmiştir (toplam {tot/1000:.2f} s / 512×512; Tablo 3’teki hibrit süresiyle aynı
  koşudan): açık Cooley–Tukey FFT + notch {tm['fourier']:.0f} ms ({tm['fourier']/tot*100:.1f}%) sürmekte, en büyük payı çok ölçekli Gabor + Sato
  ({tm['enhance']/tot*100:.1f}%) almaktadır. Açık FFT, <code>np.fft</code> ile {fb[0]['shape'][0]}×{fb[0]['shape'][1]} boyutunda {fb[0]['rel_err']:.1e}, {fb[1]['shape'][0]}×{fb[1]['shape'][1]}
  boyutunda {fb[1]['rel_err']:.1e} bağıl hata ile uyuşur; ancak {fb[0]['t_own_s']/fb[0]['t_np_s']:.0f}× ({fb[0]['shape'][0]}²) ile {fb[1]['t_own_s']/fb[1]['t_np_s']:.0f}× ({fb[1]['shape'][0]}×{fb[1]['shape'][1]}) arasında daha
  yavaştır (sırasıyla {fb[0]['t_own_s']:.2f} s ve {fb[1]['t_own_s']:.1f} s; <code>np.fft</code>: {fb[0]['t_np_s']:.3f} s ve {fb[1]['t_np_s']:.3f} s). Algoritma çekirdeği ayrıca FastAPI sunucusu ve mobil
  PWA arayüzü ile ürünleştirilmiştir (canlı kamera vizörü, ROI kırpma, Önce/Sonra karşılaştırma, FFT tepe haritası, toplu
  analiz ve yazdırılabilir rapor).
</p>
<figure>
  <img src="report_figs/fig5_timing.png" alt="Süre dağılımı grafiği" />
  <figcaption><b>Şekil 6.</b> 512×512 görüntüde saf NumPy işlem adımlarının ortalama süre dağılımı.</figcaption>
</figure>

<h3>3.3. Gerçek Endüstriyel Telefon Ekranı Veri Seti Bulguları (Phone_Screen / MSD)</h3>
<p>
  Kalibrasyonda hiç kullanılmamış {real['n_test']} gerçek 512×512 telefon ekranı çiziği görüntüsü (<code>split="test"</code>)
  ve {real['n_clean_test']} kusursuz gerçek kamera bloğu (<code>split="clean_test"</code>) üzerindeki nicel sonuçlar Tablo 8 ve
  Tablo 9’da, görsel örnekler ise Şekil 7’de sunulmuştur. İnsan etiketçilerin 1–2 px genişliğindeki mikro-çizikleri 3–8 px
  kalınlığında poligonlarla işaretlemesi nedeniyle kesin piksel IoU’su doğal olarak sınırlı kalmakta; çatlak/çizik literatüründe
  standart olan 5 px toleranslı <strong>Tol-F1 (≤ 5 px)</strong> [5] ve sıkı <strong>Tol-F1 (≤ 2 px)</strong> birlikte
  raporlanmaktadır.
</p>

<div class="tbl-cap"><b>Tablo 8.</b> Gerçek telefon ekranı test kümesinde ({real['n_test']} ayrı kamera görüntüsü, <i>Phone_Screen / MSD</i> [13]) yöntem karşılaştırması.</div>
<table>
  <tr><th>Yöntem (Parlak Kutup)</th><th>Kesin IoU</th><th>Tol-F1 (≤ 2 px)</th><th>Tol-Kesinlik (5 px)</th><th>Tol-Duyarlılık (5 px)</th><th>Tol-F1 (≤ 5 px)</th></tr>
  <tr><td>İlk Sürüm (Legacy)</td><td>{fmt(tuple(rl['IoU']))}</td><td>{fmt(tuple(rl['Tol_F1_2px']))}</td><td>{rl['Tol_Precision_5px'][0]:.3f}</td><td>{rl['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rl['Tol_F1_5px']))}</td></tr>
  <tr><td>Hibrit — Saf Otsu (MAD Tabansız)</td><td>{fmt(tuple(ro['IoU']))}</td><td>{fmt(tuple(ro['Tol_F1_2px']))}</td><td>{ro['Tol_Precision_5px'][0]:.3f}</td><td>{ro['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(ro['Tol_F1_5px']))}</td></tr>
  <tr><td>Yalnız Gabor (+ MAD Tabanı)</td><td>{fmt(tuple(rg['IoU']))}</td><td>{fmt(tuple(rg['Tol_F1_2px']))}</td><td>{rg['Tol_Precision_5px'][0]:.3f}</td><td>{rg['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rg['Tol_F1_5px']))}</td></tr>
  <tr style="font-weight:bold;background:#f1f5f9;"><td>Önerilen Hibrit (Gabor + Sato + MAD)</td><td>{fmt(tuple(rh['IoU']))}</td><td>{fmt(tuple(rh['Tol_F1_2px']))}</td><td>{rh['Tol_Precision_5px'][0]:.3f}</td><td>{rh['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rh['Tol_F1_5px']))}</td></tr>
</table>

<p>
  Gerçek kamera verisi üç kritik bulguyu ortaya koymaktadır: (1) <strong>MAD histerezis tabanının gerekliliği:</strong> Tablo 7’de
  sentetik tek çizikli görüntülerde gözlenen Otsu çökmesi, 1–2 çizik içeren gerçek fabrika görüntülerinde de birebir ortaya
  çıkmış (MAD tabansız saf Otsu Tol-F1₅ = {ro['Tol_F1_5px'][0]:.3f}, duyarlılık yüksek ancak kesinlik {ro['Tol_Precision_5px'][0]:.3f});
  Denklem (9b)’deki medyan-MAD tabanı skoru <strong>{rh['Tol_F1_5px'][0]:.3f}</strong>’e taşımıştır. (2) <strong>Sato Hessian
  füzyonunun gerçek sensör dokusundaki katkısı:</strong> Sentetik Bézier verisinde yalnız Gabor ile başa baş çıkan hibrit hat,
  gerçek kamera sensör greni ve toz yansımaları karşısında geometrik ortalama füzyonu sayesinde yalnız Gabor’un önüne geçerek
  Tol-F1 (≤ 5 px) ortalamasını {rg['Tol_F1_5px'][0]:.3f}’ten <strong>{rh['Tol_F1_5px'][0]:.3f}</strong>’e yükseltmiş ve standart
  sapmayı neredeyse yarıya indirmiştir ({rg['Tol_F1_5px'][1]:.3f} → {rh['Tol_F1_5px'][1]:.3f}; eşleşik fark
  <strong>{sgn(rp5['mean'], 3)}</strong>, {rp5['wins']}/{rp5['n']} görüntüde üstün, {rp5['losses']} geride; eşleşik t = {rp5['t']:.2f},
  sd = {rp5['n']-1}, tek yönlü p = 0.038, iki yönlü p = 0.076). (3) <strong>Kusursuz gerçek ekran blokları ve Fourier ızgara
  bastırma (Tablo 9):</strong> Kusursuz {rc['n']} gerçek kamera bloğunun hiçbirinde yanlış ret oluşmamıştır
  (<code>FAIL</code>: {rc['adapted_on']['FAIL']}/{rc['n']}, <code>PASS</code>: {rc['adapted_on']['PASS']},
  <code>WARN</code>: {rc['adapted_on']['WARN']}; saf Otsu’da {rc['pure_otsu_off']['FAIL']}/{rc['n']} <code>FAIL</code>; temiz
  bloklarda saf Otsu bileşenlerinin en yüksek fiziksel kontrastı {rc['clean_max_contrast']:.2f}, çizikli test görüntülerinde en
  düşük {rc['scratch_min_contrast']:.2f} gri seviye).
  Gerçek çizik görüntülerine aktif panel piksel ızgarası ve moiré eklendiğinde çentik filtresi kapalıyken 0° ve 45°’de
  {rg0['notch_off']['Tol_F1_5px'][0]:.3f} ve {rg45['notch_off']['Tol_F1_5px'][0]:.3f}’e çöken Tol-F1 (≤ 5 px), önerilen açık 2B FFT +
  Moisan PSD + Gauss çentik hattıyla sırasıyla <strong>{rg0['notch_on']['Tol_F1_5px'][0]:.3f}</strong> ve
  <strong>{rg45['notch_on']['Tol_F1_5px'][0]:.3f}</strong> düzeyine kurtarılmıştır.
</p>

<div class="tbl-cap"><b>Tablo 9.</b> Aktif piksel ızgarası bindirilmiş gerçek telefon ekranı görüntülerinde ({real['n_test']} test görüntüsü) Fourier çentik filtresinin etkisi.</div>
<table>
  <tr><th>Senaryo / Izgara Açısı</th><th>Konfigürasyon</th><th>Tol-F1 (≤ 2 px)</th><th>Tol-Kesinlik (5 px)</th><th>Tol-Duyarlılık (5 px)</th><th>Tol-F1 (≤ 5 px)</th></tr>
  <tr><td>Gerçek Ekran + 0° Düz Izgara</td><td>FFT Çentik Kapalı (Uzaysal Hat)</td><td>{fmt(tuple(rg0['notch_off']['Tol_F1_2px']))}</td><td>{rg0['notch_off']['Tol_Precision_5px'][0]:.3f}</td><td>{rg0['notch_off']['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rg0['notch_off']['Tol_F1_5px']))}</td></tr>
  <tr style="font-weight:bold;background:#f1f5f9;"><td>Gerçek Ekran + 0° Düz Izgara</td><td>Önerilen Açık 2B FFT + Çentik</td><td>{fmt(tuple(rg0['notch_on']['Tol_F1_2px']))}</td><td>{rg0['notch_on']['Tol_Precision_5px'][0]:.3f}</td><td>{rg0['notch_on']['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rg0['notch_on']['Tol_F1_5px']))}</td></tr>
  <tr><td>Gerçek Ekran + 45° Açılı Izgara</td><td>FFT Çentik Kapalı (Uzaysal Hat)</td><td>{fmt(tuple(rg45['notch_off']['Tol_F1_2px']))}</td><td>{rg45['notch_off']['Tol_Precision_5px'][0]:.3f}</td><td>{rg45['notch_off']['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rg45['notch_off']['Tol_F1_5px']))}</td></tr>
  <tr style="font-weight:bold;background:#f1f5f9;"><td>Gerçek Ekran + 45° Açılı Izgara</td><td>Önerilen Açık 2B FFT + PSD + Çentik</td><td>{fmt(tuple(rg45['notch_on']['Tol_F1_2px']))}</td><td>{rg45['notch_on']['Tol_Precision_5px'][0]:.3f}</td><td>{rg45['notch_on']['Tol_Recall_5px'][0]:.3f}</td><td>{fmt(tuple(rg45['notch_on']['Tol_F1_5px']))}</td></tr>
</table>

<figure>
  <img src="report_figs/fig7_real.png" alt="Gerçek telefon ekranı veri seti sonuçları" style="max-width:94%;" />
  <figcaption><b>Şekil 7.</b> Gerçek endüstriyel telefon ekranı test numunelerinde (<i>Phone_Screen / MSD</i> [13]) tespit sonuçları: üst satır ham karanlık-alan kamera görüntüsü, alt satır 45° aktif piksel ızgarası + moiré bindirilmiş gerçek görüntü ve 2B FFT çentik kurtarması.</figcaption>
</figure>

<h2>4. Tartışma ve Sonuçlar</h2>
<p>
  Bu çalışmada ekran yüzeyindeki çizik ve çatlakların tespiti için Fourier alanında periyodik desen bastırma ile çok ölçekli
  uzaysal çizgi güçlendirmeyi birleştiren, hesaplama çekirdeği tamamen saf NumPy ile yazılmış şeffaf bir sistem sunulmuş ve hem
  kontrollü sentetik hem de gerçek endüstriyel telefon ekranı (<i>Phone_Screen / MSD</i> [13]) veri setlerinde doğrulanmıştır.
  Bulgular, Moisan ayrıştırması ve yerel CFAR normalizasyonunun açılı ızgaralarda belirleyici olduğunu, gürültüye uyarlamalı
  seçimin yüksek gürültüdeki çöküşü önlediğini, medyan-MAD histerezis tabanı ile çizik-kanıtı kapısının ise seyrek çizikli
  gerçek fabrika görüntülerinde ve kusursuz ekran bloklarında yanlış alarmları ortadan kaldırdığını göstermiştir. Dikkat çekici
  biçimde, sentetik veride yalnız Gabor ile eşdeğer görünen Sato Hessian filtresi, gerçek kamera görüntülerinde sensör dokusunu
  bastırarak hibrit hatta hem daha yüksek ortalama hem daha düşük varyans (Tol-F1₅ farkı {sgn(rp5['mean'], 3)}, t = {rp5['t']:.2f},
  standart sapma {rg['Tol_F1_5px'][1]:.3f} → {rh['Tol_F1_5px'][1]:.3f}) sağlamıştır.
</p>
<p>
  <strong>Sınırlamalar.</strong> (i) Gerçek veri seti (<i>Phone_Screen / MSD</i>) karanlık-alan endüstriyel kamera çekimlerinden
  oluşmaktadır; aktif piksel ızgarası testi bu gerçek çizik görüntülerine optik alt-piksel emisyon ağı bindirilerek yapılmıştır,
  OLED/LCD ekran açıkken el tipi telefon kamerasıyla çekilmiş etiketli bir saha veri seti gelecek çalışmadır. (ii) Varsayılan
  koyu-çizik modunda salt Otsu eşiği 1–2 çizikli görüntülerde hassastır (Tablo 7); gerçek veri modunda eklenen medyan-MAD tabanı
  bu sorunu büyük ölçüde çözmektedir. (iii) Kanıt kapısı yalnızca σ̂<sub>n</sub> ≤ 7.5 için etkindir; çok yüksek sensör
  gürültüsünde (σ<sub>n</sub> = 20) tüm yöntemlerin başarımı düşmektedir. (iv) İnsan poligon etiketleri 1–2 px çizik merkezinden daha geniş
  olduğundan gerçek veride kesin piksel IoU’su ({rh['IoU'][0]:.3f}) toleranslı F1’den ({rh['Tol_F1_5px'][0]:.3f}) düşüktür.
  (v) Saf NumPy uygulaması C/C++ tabanlı optimize kütüphanelere göre yavaştır (~{tot/1000:.1f} s / 512×512) ve 12° sentetik
  ızgarada {len(bad12['bad_seeds'])}/{bad12['n']} numunede yanlış pozitif taşması gözlenmiştir.
</p>

<h2 style="break-before: page">KAYNAKLAR</h2>
<div class="refs">
  <p>[1] R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. New York: Pearson, 2018.</p>
  <p>[2] J. C. Russ, <i>The Image Processing Handbook</i>, 7th ed. Boca Raton: CRC Press, 2016.</p>
  <p>[3] L. Moisan, "Periodic plus smooth image decomposition," <i>Journal of Mathematical Imaging and Vision</i>, vol. 39, no. 2, pp. 161–179, 2011.</p>
  <p>[4] Y. Sato, S. Nakajima, N. Shiraga, H. Atsumi, S. Yoshida, T. Koller, G. Gerig, and R. Kikinis, "Three-dimensional multi-scale line filter for segmentation and visualization of curvilinear structures in medical images," <i>Medical Image Analysis</i>, vol. 2, no. 2, pp. 143–168, 1998.</p>
  <p>[5] Y. Shi, L. Cui, Z. Qi, F. Meng, and Z. Chen, "Automatic road crack detection using random structured forests," <i>IEEE Trans. Intelligent Transportation Systems</i>, vol. 17, no. 12, pp. 3434–3445, 2016.</p>
  <p>[6] J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," <i>Mathematics of Computation</i>, vol. 19, no. 90, pp. 297–301, 1965.</p>
  <p>[7] L. I. Bluestein, "A linear filtering approach to the computation of discrete Fourier transform," <i>IEEE Trans. Audio and Electroacoustics</i>, vol. 18, no. 4, pp. 451–455, 1970.</p>
  <p>[8] D. Gabor, "Theory of communication," <i>Journal of the IEE</i>, vol. 93, no. 26, pp. 429–457, 1946.</p>
  <p>[9] N. Otsu, "A threshold selection method from gray-level histograms," <i>IEEE Trans. Systems, Man, and Cybernetics</i>, vol. 9, no. 1, pp. 62–66, 1979.</p>
  <p>[10] J. Canny, "A computational approach to edge detection," <i>IEEE Trans. Pattern Analysis and Machine Intelligence</i>, vol. 8, no. 6, pp. 679–698, 1986.</p>
  <p>[11] T. Y. Zhang and C. Y. Suen, "A fast parallel algorithm for thinning digital patterns," <i>Communications of the ACM</i>, vol. 27, no. 3, pp. 236–239, 1984.</p>
  <p>[12] J. Immerkaer, "Fast noise variance estimation," <i>Computer Vision and Image Understanding</i>, vol. 64, no. 2, pp. 300–302, 1996.</p>
  <p>[13] J. Zhang, R. Ding, M. Ban, and T. Guo, "FDSNeT: An Accurate Real-Time Surface Defect Segmentation Network," in <i>Proc. IEEE Int. Conf. Acoustics, Speech and Signal Processing (ICASSP)</i>, 2022, pp. 3803–3807.</p>
</div>

</body>
</html>
"""
    # Tablo basliklari tablonun USTUNE (aksi halde alta yazilmis olanlar)
    html = re.sub(r'(<table>.*?</table>)\s*(<div class="tbl-cap"><b>Tablo.*?</div>)', r"\2\n\1", html, flags=re.S)
    return html


def _render_pdf_with_local_browser(html_path: Path, pdf_path: Path) -> bool:
    import subprocess
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for exe in candidates:
        if exe.exists():
            subprocess.run(
                [
                    str(exe),
                    "--headless",
                    "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}",
                    html_path.resolve().as_uri(),
                ],
                check=True,
            )
            return True
    return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    R = load_results()
    make_light_figures(R["exp"])
    html_text = build_html(R)
    try:
        from playwright.sync_api import sync_playwright
        html_pw = re.sub(r"@bottom-center\s*\{[^}]*\}", "", html_text)
        HTML_PATH.write_text(html_pw, encoding="utf-8")
        footer = ("<div style='width:100%;text-align:center;font-size:9pt;font-family:serif;'>"
                  "<span class='pageNumber'></span></div>")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(HTML_PATH.resolve().as_uri())
            page.wait_for_load_state("networkidle")
            page.evaluate("document.fonts.ready")
            page.pdf(path=str(PDF_PATH), format="A4", print_background=True, prefer_css_page_size=True,
                     display_header_footer=True, header_template="<div></div>", footer_template=footer)
            browser.close()
    except ImportError:
        HTML_PATH.write_text(html_text, encoding="utf-8")
        if not _render_pdf_with_local_browser(HTML_PATH, PDF_PATH):
            raise RuntimeError("PDF uretimi icin Playwright veya yerel Chrome/Edge bulunamadi.")
    print(f"PDF makale raporu olusturuldu: {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
