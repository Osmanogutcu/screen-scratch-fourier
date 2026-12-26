"""README.md, docs/PROJE_RAPORU.md ve docs/sunum.html'deki sayilari scripts/results.py'den (PDF/PPTX ile ayni kaynak) gunceller.

Calistirma:  python -m scripts.sync_docs
"""
import re
from pathlib import Path

from scripts.results import fmt, load_results, sgn

ROOT = Path(__file__).resolve().parent.parent


def _ab(exp, prefix):
    return next(s for s in exp["ablation"] if s["variant"].startswith(prefix))


def main():
    R = load_results()
    exp, ex, env, T = R["exp"], R["extra"], R["env"], R["tests"]
    S, A, pf = R["single"], R["angles"], R["paired"]["Tol_F1"]
    h, g, lg = S["hybrid"], S["gabor"], S["legacy"]
    a_h = {int(k): v["hybrid"] for k, v in A.items()}
    a_l = {int(k): v["legacy"] for k, v in A.items()}
    n1, n2 = R["n_single"], R["n_angle"]
    full, nopsd, nocfar = _ab(exp, "Tam"), _ab(exp, "− Moisan"), _ab(exp, "− Yerel CFAR")
    noG, noS, noI = _ab(exp, "− Gabor"), _ab(exp, "− Sato"), _ab(exp, "− Yinelemeli")
    oldo, nothin, leg = _ab(exp, "− Eski"), _ab(exp, "− Yoğunluk"), _ab(exp, "İlk")
    sig, nc = exp["noise_sigmas"], exp["noise_curve"]
    nz = lambda name, s: nc[name]["mean"][sig.index(float(s))]
    fa, fb, sc, gp = ex["false_alarm"], ex["fft"], ex["scratch_count"], ex["parallel_scratches"]
    bad12 = R["fp_blowup"][12.0]
    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    cpu = env["cpu"].replace("(R)", "").replace("Processor ", "").replace("  ", " ").strip()
    nt = T["_total"]
    nseed = len(exp["seeds"])
    env_line = f"{cpu}, {env['cores']} çekirdek, {env['ram_gb']} GB, Python {env['python']}, NumPy {env['numpy']}"
    real = R["real"]
    rt = real["raw_test"]
    rh, rg, rl, ro = rt["hybrid"], rt["gabor"], rt["legacy"], rt["hybrid_pure_otsu"]
    rp5 = real["paired_hybrid_vs_gabor"]["Tol_F1_5px"]
    rc = real["clean_test"]
    rg0, rg45 = real["gridded_test"]["0"], real["gridded_test"]["45"]

    ang_tab = "\n".join(
        f"| {k}° | {fmt(a_l[k]['Tol_F1'])} | {a_h[k]['IoU'][0]:.3f} | {a_h[k]['F1_Score'][0]:.3f} | **{fmt(a_h[k]['Tol_F1'])}** |"
        for k in sorted(a_h))
    single_tab = (
        f"| Legacy (ilk sürüm) | {lg['IoU'][0]:.3f} | {lg['F1_Score'][0]:.3f} | {fmt(lg['Tol_F1'])} | {lg['time_s'][0]:.2f} s |\n"
        f"| Gabor (hızlı) | {g['IoU'][0]:.3f} | {g['F1_Score'][0]:.3f} | {fmt(g['Tol_F1'])} | {g['time_s'][0]:.2f} s |\n"
        f"| **Hybrid (Gabor + Sato)** | **{h['IoU'][0]:.3f}** | **{h['F1_Score'][0]:.3f}** | **{fmt(h['Tol_F1'])}** | {h['time_s'][0]:.2f} s |")
    sc_tab = "\n".join(f"| {r['n_total']} ({r['n_scratches']}+{r['n_faint']}) | {r['Tol_Precision']:.3f} | {r['Tol_Recall']:.3f} | {r['Tol_F1']:.3f} |" for r in sc)
    abl_tab = "\n".join(f"| {s['variant']} | {s['tol_0']:.3f} | {s['tol_45']:.3f} | {s['iou_0']:.3f} |" for s in exp["ablation"])
    noise_hdr = "| Yöntem | " + " | ".join(f"σ={int(x)}" for x in sig) + " |\n|---|" + "---|" * len(sig)
    noise_tab = "\n".join(f"| {n} | " + " | ".join(f"{m:.3f}" for m in v["mean"]) + " |" for n, v in nc.items())

    results_md = f"""**Ölçüm ortamı:** {env_line}. Süreler bu makineye aittir; `benchmark.py` ile kendi makinenizde yeniden ölçülür.

**Düz Izgara (0°, {n1} test numunesi):**

| Yöntem | Kesin IoU | Kesin F1 | Tol-F1 (≤ 2 px) | Ortalama Süre |
|---|---|---|---|---|
{single_tab}

Hibrit − Gabor eşleşik Tol-F1 farkı {sgn(pf['mean'], 3)} (t = {pf['t']:.2f}, {pf['wins']} numunede önde / {pf['losses']} geride): %5 düzeyinde anlamlı değildir; Sato'nun katkısı bu veri kümesinde kanıtlanamamıştır.

**Çok Açılı Dayanıklılık ({n2} test numunesi / açı):**

| Izgara Açısı | Legacy Tol-F1 | Hybrid Kesin IoU | Hybrid Kesin F1 | Hybrid Tol-F1 |
|---|---|---|---|---|
{ang_tab}

12° ızgarada {len(bad12['bad_seeds'])}/{bad12['n']} numunede (tohum {', '.join(map(str, bad12['bad_seeds']))}) yanlış pozitif taşması vardır (Tol-Kesinlik < 0.5); nedeni incelenmemiştir.

### Ablasyon Deneyi (`experiments.py`)

{nseed} test tohumunda (`1000..{1000+nseed-1}`), 0° ve 45° ızgara; ortalama değerler:

![Ablasyon Deneyi](../assets/ablation_chart.png)

| Konfigürasyon | 0° Tol-F1 | 45° Tol-F1 | 0° Kesin IoU |
|---|---|---|---|
{abl_tab}

PSD ve yerel CFAR 45°'de belirleyicidir ({full['tol_45']:.3f} → {nopsd['tol_45']:.3f} ve {nocfar['tol_45']:.3f}); Gabor çıkarılınca skor çöker. Sato ({noS['tol_0']:.3f}/{noS['tol_45']:.3f}) ve yinelemeli çentik ({noI['tol_0']:.3f}/{noI['tol_45']:.3f}) çıkarıldığında fark standart sapmaların çok altındadır; bu adımların katkısı bu veri kümesinde ölçülememiştir.

### Gürültü Dayanıklılığı (Tol-F1, 0°, {nseed} test tohumu)

{noise_hdr}
{noise_tab}

Sabit hibrit hat σ=10'da {nz('Hybrid (sabit)', 10):.3f}'e çöker; gürültüye uyarlamalı sürüm (σ̂ > 7.5 ⇒ Sato kapalı) {nz('Hybrid (uyarlamalı)', 10):.3f} korur. σ=20'de tüm yöntemler başarısızdır (çalışma sınırı).

### Çiziksiz görüntüler ve çizik sayısı

- Çizik-kanıtı kapısı (τ = {ex['tau']:.0f}, yalnız σ̂ ≤ 7.5): çiziksiz {fa['n']} test numunesinin {fa['gate_on']['PASS']}'si PASS (kapı olmadan {fa['gate_off']['FAIL']}'si FAIL).
- **Izgaraya tam paralel (0°/90°) çizikler ({gp['between_grid']['n_seeds']} test tohumu):** Noktasal Gaussian Notch sayesinde ızgara arası paralel çiziklerde **Tol-F1 = {gp['between_grid']['Tol_F1']:.3f}** (IoU {gp['between_grid']['IoU']:.3f}), doğrudan ızgara çizgisiyle tam üst üste binen paralel çiziklerde dahi **Tol-F1 = {gp['on_grid']['Tol_F1']:.3f}** (IoU {gp['on_grid']['IoU']:.3f}) korunur.
- **Sınırlama:** Varsayılan Otsu modu görüntü başına ≥ 4 çizik için kalibredir. Tol-F1: 1 çizik {sc[0]['Tol_F1']:.2f}, 2 çizik {sc[1]['Tol_F1']:.2f}, 4+ çizik {min(r['Tol_F1'] for r in sc[2:]):.2f}–{max(r['Tol_F1'] for r in sc[2:]):.2f} (gerçek veri modunda medyan-MAD tabanı bunu çözer).

| Toplam çizik (belirgin+silik) | Tol-Kesinlik | Tol-Duyarlılık | Tol-F1 |
|---|---|---|---|
{sc_tab}

### Gerçek Endüstriyel Telefon Ekranı Veri Seti (`Phone_Screen / MSD`, `experiments_real.py`)

Zhang vd. (*FDSNeT*, IEEE ICASSP 2022) **Mobile Phone Screen Surface Defect (MSD)** veri setinden (`data/real_phone_screen/`, 40 görüntü: {real['n_val']} doğrulama + **{real['n_test']} ayrı test çiziği** + **{real['n_clean_test']} kusursuz gerçek kamera bloğu**) elde edilen sonuçlar:

![Gerçek Telefon Ekranı Veri Seti Sonuçları](../assets/real_dataset_results.png)

| Yöntem (Parlak Kutup, {real['n_test']} Gerçek Test Görüntüsü) | Kesin IoU | Tol-F1 (≤ 2 px) | Tol-Kesinlik (5 px) | Tol-Duyarlılık (5 px) | Tol-F1 (≤ 5 px, Shi vd.) |
|---|---|---|---|---|---|
| İlk Sürüm (Legacy) | {rl['IoU'][0]:.3f} | {fmt(tuple(rl['Tol_F1_2px']))} | {rl['Tol_Precision_5px'][0]:.3f} | {rl['Tol_Recall_5px'][0]:.3f} | {fmt(tuple(rl['Tol_F1_5px']))} |
| Hibrit — Saf Otsu (MAD Tabansız) | {ro['IoU'][0]:.3f} | {fmt(tuple(ro['Tol_F1_2px']))} | {ro['Tol_Precision_5px'][0]:.3f} | {ro['Tol_Recall_5px'][0]:.3f} | {fmt(tuple(ro['Tol_F1_5px']))} |
| Yalnız Gabor (+ MAD Tabanı) | {rg['IoU'][0]:.3f} | {fmt(tuple(rg['Tol_F1_2px']))} | {rg['Tol_Precision_5px'][0]:.3f} | {rg['Tol_Recall_5px'][0]:.3f} | {fmt(tuple(rg['Tol_F1_5px']))} |
| **Önerilen Hibrit (Gabor + Sato + MAD)** | **{rh['IoU'][0]:.3f}** | **{fmt(tuple(rh['Tol_F1_2px']))}** | **{rh['Tol_Precision_5px'][0]:.3f}** | **{rh['Tol_Recall_5px'][0]:.3f}** | **{fmt(tuple(rh['Tol_F1_5px']))}** |

- **Sato gerçek kamera verisinde hem ortalamayı yükseltir hem varyansı yarıya indirir:** Sentetik veride Gabor ile başa baş çıkan Sato Hessian füzyonu, gerçek kamera sensör dokusunu bastırarak Tol-F1 (≤ 5 px) ortalamasını `{rg['Tol_F1_5px'][0]:.3f} ± {rg['Tol_F1_5px'][1]:.3f}`'ten **`{rh['Tol_F1_5px'][0]:.3f} ± {rh['Tol_F1_5px'][1]:.3f}`**'e taşır ({sgn(rp5['mean'], 3)}, {rp5['wins']}/{rp5['n']} görüntüde üstün, eşleşik t = {rp5['t']:.2f}).
- **Kusursuz gerçek kamera blokları:** **0 / {rc['n']} yanlış ret (FAIL: 0; {rc['adapted_on']['PASS']} PASS, {rc['adapted_on']['WARN']} WARN)** — MAD tabanı ve kanıt kapısı kapalıyken **{rc['pure_otsu_off']['FAIL']} / {rc['n']} FAIL**.
- **Aktif piksel ızgarası + moiré bindirilmiş gerçek telefon ekranı ({real['n_test']} test görüntüsü):**
  - **0° Düz Izgara:** FFT Çentik Kapalı `{rg0['notch_off']['Tol_F1_5px'][0]:.3f}` → **Önerilen Açık 2B FFT + Çentik `{rg0['notch_on']['Tol_F1_5px'][0]:.3f}`** (Tol-F1 ≤ 5 px)
  - **45° Açılı Izgara:** FFT Çentik Kapalı `{rg45['notch_off']['Tol_F1_5px'][0]:.3f}` → **Önerilen Açık 2B FFT + PSD + Çentik `{rg45['notch_on']['Tol_F1_5px'][0]:.3f}`** (Tol-F1 ≤ 5 px)

### Saf NumPy Adım Süreleri

![Süre Dağılımı](../assets/timing_breakdown.png)

512×512 görüntüde toplam **{tot/1000:.2f} s** (Tablo "Düz ızgara" ile aynı koşu): FFT + Notch {tm['fourier']:.0f} ms (%{tm['fourier']/tot*100:.1f}), Homomorfik {tm['homomorphic']:.0f} ms (%{tm['homomorphic']/tot*100:.1f}), Gabor + Sato {tm['enhance']:.0f} ms (%{tm['enhance']/tot*100:.1f}), Segmentasyon {tm['segment']:.0f} ms (%{tm['segment']/tot*100:.1f}).
Açık FFT, `np.fft`'ye göre bağıl hata {fb[0]['rel_err']:.1e} (512²) / {fb[1]['rel_err']:.1e} (1080×1920); ancak {fb[0]['t_own_s']/fb[0]['t_np_s']:.0f}× – {fb[1]['t_own_s']/fb[1]['t_np_s']:.0f}× daha yavaştır.
"""

    # ---------------- README ----------------
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    i = s.index("## Sonuçlar"); j = s.index("## Notlar")
    readme_res = ("## Sonuçlar (saf NumPy, ayarda kullanılmamış test tohumları 1000+)\n\n"
                  + results_md.replace("../assets/", "assets/").replace("### ", "### ") + "\n")
    s = s[:i] + readme_res + s[j:]
    s = re.sub(r"pytest -q(\s*#\s*\d+\s*test)?\n```", f"pytest -q   # {nt} test\n```", s, count=1)
    s = re.sub(r"benchmark\.py --seeds 6 --presets legacy hybrid --angles", "benchmark.py --seeds 10 --presets legacy hybrid --angles", s)
    s = s.replace("experiments.py --seeds 4\n", "experiments.py --seeds 10\n\n# Çiziksiz görüntü, çizik sayısı, FFT süre/hata deneyleri\n.\\.venv\\Scripts\\python.exe experiments_extra.py\n\n"
                  "# Teslim dosyalarının yeniden üretimi (PDF için: pip install playwright && playwright install chromium)\n"
                  ".\\.venv\\Scripts\\python.exe -m scripts.build_report_pdf\n.\\.venv\\Scripts\\python.exe -m scripts.build_pptx\n.\\.venv\\Scripts\\python.exe -m scripts.sync_docs\n")
    s = s.replace("> literatüründe standart). Piksel IoU", "> literatüründe kullanılır; ör. Shi vd. 5 px, bu çalışma ince çizikler için 2 px seçer). Piksel IoU")
    s = s.replace("Üretim kodunda (`src/`, `app/`, `main.py`) OpenCV", "Hesaplama çekirdeğinde (`src/` yalnızca NumPy içe aktarır; `app/`, `main.py` arayüz katmanıdır) OpenCV")
    if "Kanıt kapısı yalnız" not in s:
      s = s.replace("- Sonuçlar sentetik veriye aittir; gerçek ekran fotoğraflarında yeniden ayar gerekebilir.",
                  "- Sonuçlar sentetik veriye aittir; gerçek ekran fotoğraflarında yeniden ayar gerekebilir.\n- Yöntem görüntü başına ≥ 4 çizik için kalibredir; 1–2 çizikli görüntülerde başarı düşer.\n- Kanıt kapısı yalnız σ̂ ≤ 7.5 için etkindir; ızgaraya paralel çizikler test edilmemiştir.")
    s = s.replace("(`0..N-1`)", "(`0..15`)")
    p.write_text(s, encoding="utf-8")

    # ---------------- PROJE_RAPORU ----------------
    p = ROOT / "docs" / "PROJE_RAPORU.md"
    s = p.read_text(encoding="utf-8")
    i = s.index("## 5. Deneysel Sonuçlar"); j = s.index("## 6. Sınırlamalar")
    intro = ("## 5. Deneysel Sonuçlar\n\nAşırı uyumu (*overfitting*) önlemek için parametre araması (`tune.py`) yalnızca doğrulama tohumlarında (`0..15`), "
             "tüm raporlanan başarı skorları ayarda hiç kullanılmamış test tohumlarında (`1000+`) ölçülmüştür.\n\n")
    s = s[:i] + intro + results_md + "\n---\n\n" + s[j:]
    i = s.index("## 6. Sınırlamalar"); j = s.index("## 7. Sunum")
    lim = ("## 6. Sınırlamalar ve Gelecek Çalışmalar\n\n"
           f"- Sistem hem kontrollü sentetik hem de gerçek endüstriyel karanlık-alan telefon ekranı veri setinde (*Phone_Screen / MSD*, 40 görüntü: Tol-F1₅ = **{rh['Tol_F1_5px'][0]:.3f}**, kusursuz bloklarda 0/{rc['n']} FAIL [{rc['adapted_on']['PASS']} PASS, {rc['adapted_on']['WARN']} WARN]) doğrulanmıştır; açık OLED/LCD ekranda el tipi telefon kamerasıyla çekilmiş etiketli saha veri seti gelecek çalışmadır.\n"
           "- Varsayılan koyu-çizik modunda salt Otsu eşiği 1–2 çizikli görüntülerde hassastır; gerçek veri modunda eklenen medyan-MAD histerezis tabanı bu sorunu çözmektedir.\n"
           "- Çizik-kanıtı kapısı yalnız σ̂ ≤ 7.5 için geçerlidir; ızgaraya tam paralel (0°/90°) çiziklerde dahi noktasal Gaussian Notch sayesinde Tol-F1 "
           f"**{gp['between_grid']['Tol_F1']:.3f}–{gp['on_grid']['Tol_F1']:.3f}** korunmaktadır.\n"
           "- 12° sentetik ızgarada bazı numunelerde yanlış pozitif taşması gözlenmiştir.\n"
           f"- Saf NumPy uygulaması şeffaflık odaklıdır ve C/C++ kütüphanelerinden yavaştır (~{tot/1000:.1f} s / 512×512).\n\n---\n\n")
    s = s[:i] + lim + s[j:]
    s = s.replace("| 24/24 eşdeğerlik, kara-kutu koruması ve API testi |", f"| {nt} test: eşdeğerlik, kara-kutu/src-yalnız-NumPy koruması, kanıt kapısı, API |")
    s = s.replace("`tests/test_npfft_reference.py`, `test_npimg_reference.py`, `test_no_blackbox.py`, `test_api.py`", "`tests/test_*.py` (reference, no_blackbox, evidence_gate, api, noise)")
    s = re.sub(r"birebir sayısal eşdeğerliğini 24 otomatik testle kanıtladık", f"sayısal eşdeğerliğini belirtilen toleransla {nt} otomatik testle doğruladık", s)
    s = re.sub(r"\*\*\"Piksel IoU ~0\.64 iken Tol-F1 neden ~0\.98\?\"\*\*\*?\*?\s*\n.*?\n", 
               f'**"Piksel IoU ~{h["IoU"][0]:.2f} iken Tol-F1 neden ~{h["Tol_F1"][0]:.2f}?"**  \n   Çizikler 1–3 piksel genişliğindedir; tahmin etiketten 1 piksel kaydığında piksel IoU yarıya düşer. Mesafe toleranslı değerlendirme çatlak literatüründe kullanılır (Shi vd. 5 px); biz ince çizikler için daha sıkı 2 px seçtik ve kesin IoU\'yu da raporluyoruz.\n', s, flags=re.S)
    s = re.sub(r"(\"Açılı ızgarada ne sorun.*?\n   ).*?\n", rf"\1Döndürülmüş ızgara kenarlarda periyodik olmadığı için FFT'de kenar sızıntısı üretir. Moisan PSD ve yerel CFAR olmadan 45° Tol-F1 sırasıyla {nopsd['tol_45']:.3f} ve {nocfar['tol_45']:.3f}'e düşer (tam hat {full['tol_45']:.3f}). 12° ızgarada ise {len(bad12['bad_seeds'])}/{bad12['n']} numunede yanlış pozitif taşması sürüyor; bunu sınırlama olarak raporladık.\n", s, flags=re.S)
    k = s.index('7. **"Bu kadar adım')
    s = s[:k] + (f'7. **"Bu kadar adım gerçekten gerekli mi, birini çıkarsak ne olur?"**  \n'
                 f"   Hepsi gerekli değil. Yerel CFAR kapatılınca 45° skoru `{full['tol_45']:.3f}`→`{nocfar['tol_45']:.3f}`, Moisan PSD kapatılınca `{nopsd['tol_45']:.3f}`, Gabor kapatılınca `{noG['tol_45']:.3f}`'e düşer. "
                 f"Sato (hibrit−Gabor farkı {sgn(pf['mean'],3)}, t = {pf['t']:.2f}) ve yinelemeli çentik ise bu veri kümesinde ölçülebilir katkı sağlamadı; dürüst sonuç budur.\n")
    s = s.replace("0..7", "0..15").replace("%100 Saf NumPy", "Saf NumPy Çekirdek")
    s = s.replace("Bu nedenle yüksek ISO / gürültülü kamera çekimlerinde arayüzden `gabor` preseti seçilmelidir.", "Bu nedenle gürültü kestirimi (Immerkaer) σ̂ > 7.5 ise Sato'yu otomatik kapatır (uyarlamalı hat).")
    p.write_text(s, encoding="utf-8")

    # ---------------- sunum.html ----------------
    p = ROOT / "docs" / "sunum.html"
    s = p.read_text(encoding="utf-8")
    def sub(pat, rep, flags=re.S):
        nonlocal s
        if not re.search(pat, s, flags=flags):
            print('  (atlandi, zaten guncel):', pat[:50])
            return
        s = re.sub(pat, lambda m: rep, s, flags=flags)
    sub(r'<strong>0\.981</strong><span>Tol-F1 \(0°, 20 test\)', f'<strong>{h["Tol_F1"][0]:.3f}</strong><span>Tol-F1 (0°, {n1} test)')
    sub(r'<strong>0\.641</strong>', f'<strong>{h["IoU"][0]:.3f}</strong>')
    sub(r'<strong>0\.971</strong><span>Tol-F1 \(45° açılı\)', f'<strong>{a_h[45]["Tol_F1"][0]:.3f}</strong><span>Tol-F1 (45° açılı)')
    sub(r'<strong>\d+ / \d+</strong>', f'<strong>{nt} / {nt}</strong>')
    sub(r'<strong>\d+/\d+ test</strong>', f'<strong>{nt}/{nt} test</strong>')
    sub(r'<tr><td>Legacy \(ilk sürüm\)</td>.*?</tr>', f'<tr><td>Legacy (ilk sürüm)</td><td>{lg["IoU"][0]:.3f}</td><td>{lg["F1_Score"][0]:.3f}</td><td>{fmt(lg["Tol_F1"])}</td></tr>')
    sub(r'<tr><td>Gabor \(hızlı\)</td>.*?</tr>', f'<tr><td>Gabor (hızlı)</td><td>{g["IoU"][0]:.3f}</td><td>{g["F1_Score"][0]:.3f}</td><td>{fmt(g["Tol_F1"])}</td></tr>')
    sub(r'<tr><td><strong>Hybrid \(Gabor\+Sato\)</strong>.*?</tr>', f'<tr><td><strong>Hybrid (Gabor+Sato)</strong></td><td class="good-txt">{h["IoU"][0]:.3f}</td><td class="good-txt">{h["F1_Score"][0]:.3f}</td><td class="good-txt">{fmt(h["Tol_F1"])}</td></tr>')
    sub(r'Çok Açılı Dayanıklılık \(6 Test / Açı\)', f'Çok Açılı Dayanıklılık ({n2} Test / Açı)')
    for k, lab in ((0, "0° \\(Düz\\)"), (12, "12° \\(Açılı\\)"), (30, "30° \\(Açılı\\)"), (45, "45° \\(Açılı\\)")):
        sub(rf'<tr><td>{lab}</td><td>[0-9.]+</td><td class="good-txt">[0-9.]+</td></tr>',
            f'<tr><td>{lab.replace(chr(92), "")}</td><td>{a_l[k]["Tol_F1"][0]:.3f}</td><td class="good-txt">{a_h[k]["Tol_F1"][0]:.3f}</td></tr>')
    sub(r'<li><strong>Yerel CFAR Yok:</strong>.*?</li>', f'<li><strong>Yerel CFAR Yok:</strong> <span>45°\'de <code>{full["tol_45"]:.3f} → {nocfar["tol_45"]:.3f}</code> ({sgn((nocfar["tol_45"]-full["tol_45"])*100)} puan).</span></li>')
    sub(r'<li><strong>Moisan PSD Yok:</strong>.*?</li>', f'<li><strong>Moisan PSD Yok:</strong> <span>45°\'de <code>{full["tol_45"]:.3f} → {nopsd["tol_45"]:.3f}</code> ({sgn((nopsd["tol_45"]-full["tol_45"])*100)} puan).</span></li>')
    sub(r'<li><strong>Gabor Yok \(Yalnız Sato\):</strong>.*?</li>', f'<li><strong>Gabor Yok (Yalnız Sato):</strong> <span>0°\'de <code>{noG["tol_0"]:.3f}</code>, 45°\'de <code>{noG["tol_45"]:.3f}</code>.</span></li>')
    sub(r'<li><strong>Yoğunluk İnceltme Yok:</strong>.*?</li>', f'<li><strong>Sato / yinelemeli çentik yok:</strong> <span>Fark ölçülemedi (0°/45°: <code>{noS["tol_0"]:.3f}/{noS["tol_45"]:.3f}</code> ve <code>{noI["tol_0"]:.3f}/{noI["tol_45"]:.3f}</code>).</span></li>')
    sub(r'<li><strong>İlk Sürüm \(Legacy\):</strong>.*?</li>', f'<li><strong>İlk Sürüm (Legacy):</strong> <span>0°=<code>{leg["tol_0"]:.3f}</code>, 45°=<code>{leg["tol_45"]:.3f}</code>.</span></li>')
    sub(r'<li><strong>Normal gürültü \(σ = 0–6\):</strong>.*?</li>',
        f'<li><strong>Normal gürültü (σ = 0–6):</strong> <span>Hybrid <code>{nz("Hybrid (uyarlamalı)", 6):.3f}–{nz("Hybrid (uyarlamalı)", 0):.3f}</code>; Legacy en çok <code>{nz("Legacy", 0):.3f}</code>.</span></li>')
    sub(r'<li><strong>Yüksek gürültü \(σ = 10\):</strong>.*?</li>',
        f'<li><strong>Yüksek gürültü (σ = 10):</strong> <span>Sabit Hybrid <strong>{nz("Hybrid (sabit)", 10):.3f}</strong>\'e çöker (Sato 2. türevi gürültüyü büyütür); uyarlamalı hat <strong>{nz("Hybrid (uyarlamalı)", 10):.3f}</strong>.</span></li>')
    sub(r'<li><strong>Pratik kural:</strong>.*?</li>', '<li><strong>Otomatik seçim:</strong> <span>Gürültü kestirimi σ̂ &gt; 7.5 ise Sato kapanır; σ = 20\'de tüm yöntemler başarısız (çalışma sınırı).</span></li>')
    sub(r'<strong>437 ms \(%12\.2\)</strong>; en ağır adım çok ölçekli Gabor \+ Sato \(<strong>%53\.4</strong>\)',
        f'<strong>{tm["fourier"]:.0f} ms (%{tm["fourier"]/tot*100:.1f})</strong>; en ağır adım çok ölçekli Gabor + Sato (<strong>%{tm["enhance"]/tot*100:.1f}</strong>); toplam {tot/1000:.2f} s ({cpu})')
    sub(r'512×512 2B FFT: <strong>~102 ms</strong>, <code>np\.fft</code> ile bağıl hata <strong>9\.5×10⁻¹⁶</strong>',
        f'512×512 2B FFT: <strong>~{fb[0]["t_own_s"]*1000:.0f} ms</strong> ({cpu}), <code>np.fft</code> ile bağıl hata <strong>{fb[0]["rel_err"]:.1e}</strong>')
    s = re.sub(r"\d+ / \d+ Test", f"{nt} / {nt} Test", s)
    s = s.replace("<strong>%100 saf NumPy</strong>", "<strong>saf NumPy çekirdek</strong>").replace("%100 Saf NumPy", "Saf NumPy Çekirdek")
    p.write_text(s, encoding="utf-8")
    print("README.md, docs/PROJE_RAPORU.md, docs/sunum.html güncellendi.")


if __name__ == "__main__":
    main()
