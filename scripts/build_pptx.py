"""5 dakikalik canli sunum icin PowerPoint (.pptx) ureticisi (teslim/Sunum_5dk.pptx).

* 8 slayt; anlatim ~4:20 + guvenlik payi (toplam hedef <= 5:00). Her slaytin konusma notunda sure plani vardir.
* Tum sayilar scripts/results.py uzerinden benchmark/deney ciktilarindan okunur (elle sayi yok).
* Metin kutulari icin font otomatik kucultulur (taskin onleme) ve sigmayanlar uyarilir.
"""
from pathlib import Path

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from scripts.results import load_results

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "teslim" / "Sunum_5dk.pptx"

BG = RGBColor(7, 11, 20)
CARD = RGBColor(15, 23, 42)
BORDER = RGBColor(51, 65, 85)
TEXT = RGBColor(241, 245, 249)
MUTED = RGBColor(148, 163, 184)
ACCENT = RGBColor(56, 189, 248)
ACCENT2 = RGBColor(129, 140, 248)
GOOD = RGBColor(52, 211, 153)
WARN = RGBColor(251, 191, 36)

_FONT_CACHE: dict = {}
WARNINGS: list[str] = []


def _font(size_pt: float, bold: bool = False):
    key = (round(size_pt * 4), bold)
    if key not in _FONT_CACHE:
        for name in (("calibrib.ttf" if bold else "calibri.ttf"), ("arialbd.ttf" if bold else "arial.ttf"),
                     ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
                     ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
            try:
                _FONT_CACHE[key] = ImageFont.truetype(name, int(round(size_pt * 4)))
                break
            except OSError:
                continue
    return _FONT_CACHE[key]


def _text_height_in(lines: list[tuple[str, float, bool]], width_in: float) -> float:
    """lines: (metin, pt, kalin). Satir sarma tahmini ile gereken yuksekligi (inc) dondurur."""
    total_pt = 0.0
    for text, size, bold in lines:
        f = _font(size, bold)
        max_w = width_in * 72 * 4  # font 4x olcekli
        words, cur, n = text.split(), "", 1
        for w in words:
            trial = (cur + " " + w).strip()
            if f.getlength(trial) <= max_w:
                cur = trial
            else:
                n += 1
                cur = w
        total_pt += n * size * 1.22 + size * 0.45  # satir araligi + paragraf sonrasi bosluk
    return total_pt / 72.0


def fit_size(heading: str, bullets: list[str], w: float, h: float, start: float = 14.5, floor: float = 10.5) -> float:
    inner_w, inner_h = w - 0.46, h - 0.36
    size = start
    while size >= floor:
        lines = ([(heading, size + 2.5, True)] if heading else []) + [(f"•  {b}", size, False) for b in bullets]
        if _text_height_in(lines, inner_w) <= inner_h:
            return size
        size -= 0.5
    WARNINGS.append(f"SIGMAYABILIR: '{heading}' ({w}x{h} in)")
    return floor


def new_slide(prs, eyebrow="", title="", note="", num=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    if eyebrow:
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.3), Inches(11), Inches(0.32))
        p = tb.text_frame.paragraphs[0]
        p.text = eyebrow.upper(); p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = ACCENT
    if title:
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.6), Inches(11.9), Inches(0.75))
        tb.text_frame.word_wrap = True
        p = tb.text_frame.paragraphs[0]
        p.text = title; p.font.size = Pt(27); p.font.bold = True; p.font.color.rgb = TEXT
        if _text_height_in([(title, 27, True)], 11.9) > 0.85:
            WARNINGS.append(f"BASLIK UZUN: {title}")
    if num:
        tb = slide.shapes.add_textbox(Inches(11.6), Inches(7.08), Inches(1.2), Inches(0.3))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT; p.text = num; p.font.size = Pt(11); p.font.color.rgb = MUTED
    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def add_card(slide, x, y, w, h, heading="", bullets=None, border=BORDER):
    bullets = bullets or []
    size = fit_size(heading, bullets, w, h)
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.04
    shape.fill.solid(); shape.fill.fore_color.rgb = CARD
    shape.line.color.rgb = border; shape.line.width = Pt(1)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.23)
    tf.margin_top, tf.margin_bottom = Inches(0.18), Inches(0.12)
    from pptx.enum.text import MSO_ANCHOR
    tf.vertical_anchor = MSO_ANCHOR.TOP
    first = True
    if heading:
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.text = heading; p.font.size = Pt(size + 2.5); p.font.bold = True; p.font.color.rgb = ACCENT
        p.space_after = Pt(size * 0.45)
        first = False
    for b in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT
        p.text = f"•  {b}"; p.font.size = Pt(size); p.font.color.rgb = TEXT
        p.space_after = Pt(size * 0.45)


def add_kpi(slide, x, y, w, h, value, label, color=ACCENT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = CARD; s.line.color.rgb = color; s.line.width = Pt(1.2)
    tf = s.text_frame; tf.word_wrap = True
    p1 = tf.paragraphs[0]; p1.alignment = PP_ALIGN.CENTER
    p1.text = value; p1.font.size = Pt(28); p1.font.bold = True; p1.font.color.rgb = color
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    p2.text = label; p2.font.size = Pt(11.5); p2.font.color.rgb = MUTED


def add_picture_fit(slide, path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2), width=Inches(w))


def main():
    R = load_results()
    S, A, exp = R["single"], R["angles"], R["exp"]
    h, lg, g = S["hybrid"], S["legacy"], S["gabor"]
    a_h = {int(k): v["hybrid"] for k, v in A.items()}
    full = next(s for s in exp["ablation"] if s["variant"].startswith("Tam"))
    nocfar = next(s for s in exp["ablation"] if s["variant"].startswith("− Yerel CFAR"))
    nopsd = next(s for s in exp["ablation"] if s["variant"].startswith("− Moisan"))
    sig, nc = exp["noise_sigmas"], exp["noise_curve"]
    i10 = sig.index(10.0)
    fixed10, adapt10 = nc["Hybrid (sabit)"]["mean"][i10], nc["Hybrid (uyarlamalı)"]["mean"][i10]
    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    ex, env, pf = R["extra"], R["env"], R["paired"]["Tol_F1"]
    fa, fb = ex["false_alarm"], ex["fft"]
    cpu = env["cpu"].replace("(R)", "").replace("Processor ", "").replace("  ", " ").strip()
    noSato = next(x for x in exp["ablation"] if x["variant"].startswith("− Sato"))
    t_h = h["time_s"][0]
    ang_vals = [a_h[k]["Tol_F1"][0] for k in (12, 30, 45)]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # 1 KAPAK  (0:00-0:15)
    s1 = new_slide(prs, num="1 / 8", note=(
        "[0:00-0:15] SURE PLANI: toplam ~4:20 + 40 sn güvenlik payı. DEMO ÖNCESİ: sunum başlamadan baslat.bat'ı çalıştırıp "
        "tarayıcıda http://127.0.0.1:8000 sekmesini hazır tut.\n"
        "Merhaba hocam, ben Osman. Ekran fotoğraflarındaki çizikleri piksel ızgarasından Fourier alanında ayıran ve "
        "tamamen saf NumPy ile, kara kutu kütüphane kullanmadan geliştirdiğim projeyi anlatacağım."))
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "GÖRÜNTÜ İŞLEME VE SİNYAL ANALİZİ PROJESİ"
    p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ACCENT
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.6), Inches(1.9))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Screen Scratch Fourier"; p.font.size = Pt(46); p.font.bold = True; p.font.color.rgb = TEXT
    p2 = tf.add_paragraph(); p2.text = "Saf NumPy ve Açık FFT Tabanlı Ekran Çiziği Tespit Sistemi"
    p2.font.size = Pt(22); p2.font.color.rgb = ACCENT2; p2.space_before = Pt(8)
    add_kpi(s1, 0.9, 4.15, 2.75, 1.25, f"{h['Tol_F1'][0]:.3f}", "Tol-F1 (0°, test seti)", GOOD)
    add_kpi(s1, 3.9, 4.15, 2.75, 1.25, "Saf NumPy", "Çekirdekte kara kutu yok", ACCENT)
    add_kpi(s1, 6.9, 4.15, 2.75, 1.25, "Açık FFT", "Cooley–Tukey / Bluestein", GOOD)
    add_kpi(s1, 9.9, 4.15, 2.5, 1.25, "Web + PWA", "Mobil kamera, Docker", ACCENT2)
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(6.05), Inches(11.5), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = "Hazırlayan: Osman Öğütçü   •   github.com/Osmanogutcu/screen-scratch-fourier"
    p.font.size = Pt(14); p.font.color.rgb = MUTED

    # 2 PROBLEM (0:15-0:50)
    s2 = new_slide(prs, "01 • Problem ve Temel Fikir", "Çizik mi, piksel ızgarası mı? Fourier alanı ayırır", num="2 / 8", note=(
        "[0:15-0:50] Ekranı yakından çekince piksel ızgarası, moiré ve parlama çiziklerle aynı kalınlıkta ve koyulukta görünür; "
        "sabit eşik veya kenar bulma yetmez. Temel fikrim: ızgara periyodik, çizik düzensizdir. Fourier alanında ızgara "
        "nokta tepeler olur, onları silince çizikler kalır. Soldaki görüntü ham, sağdaki sistem çıktısı."))
    add_card(s2, 0.7, 1.55, 5.7, 5.25, "Zorluk ve yaklaşım", [
        "Izgara ve moiré, 1–3 px çiziklerle aynı görsel profile sahip.",
        "Parlama ve vinyet sabit eşiklemeyi geçersiz kılıyor.",
        "Çözüm: 2B FFT'de periyodik tepeleri bulup Gaussian Notch ile bastırmak.",
        "Eğitim verisi gerekmez; her adım matematiksel olarak açıklanabilir.",
        "Kural: üretim kodunda OpenCV, SciPy, scikit-image ve np.fft yasak.",
    ])
    add_picture_fit(s2, ROOT / "app" / "static" / "showcase" / "before.jpg", 6.7, 1.55, 3.0, 3.0)
    add_picture_fit(s2, ROOT / "app" / "static" / "showcase" / "after.jpg", 9.85, 1.55, 3.0, 3.0)
    tb = s2.shapes.add_textbox(Inches(6.7), Inches(4.75), Inches(6.2), Inches(1.4))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    p.text = "Sol: ham görüntü (ızgara + parlama + moiré).\nSağ: sistem çıktısı — yeşil: doğru, kırmızı: fazla, mavi: kaçan."
    p.font.size = Pt(13); p.font.color.rgb = MUTED

    # 3 MIMARI (0:50-1:25)
    s3 = new_slide(prs, "02 • Sistem Mimarisi", "5 aşamalı saf NumPy işlem hattı", num="3 / 8", note=(
        "[0:50-1:25] Beş aşama: Önce Moisan ayrıştırması, çünkü döndürülmüş ızgarada kenarlar süreksiz ve FFT'de sızıntı yapıyor. "
        "Sonra kendi yazdığım FFT ve üç turlu hibrit Notch. Tasarım kararı: Notch'u homomorfik filtreden önce uyguluyorum, "
        "çünkü logaritma doğrusal değil; dürüst olmak gerekirse ablasyonda bu sıranın etkisi küçük çıktı. Sonra Gabor + Sato füzyonu, histerezis ve PASS/WARN/FAIL kararı."))
    steps = [("01", "Moisan PSD", "Kenar süreksizliğini ayırır; açılı ızgara sızıntısını önler."),
             ("02", "2B FFT + Notch", "Açık Cooley–Tukey FFT, hibrit tepe bulma, 3 turlu Gaussian Notch."),
             ("03", "Homomorfik", "Log alanında parlama ve vinyeti dengeler."),
             ("04", "Gabor + Sato", "12 yönlü Gabor + 4 ölçekli Sato, CFAR; gürültüye uyarlamalı."),
             ("05", "Histerezis", "Otsu tabanlı eşik, şekil filtresi, PASS/WARN/FAIL.")]
    for i, (n, hd, d) in enumerate(steps):
        add_card(s3, 0.65 + i * 2.45, 1.6, 2.28, 3.3, f"{n} • {hd}", [d], border=ACCENT if i in (1, 3) else BORDER)
    old_order = next(s for s in exp["ablation"] if s["variant"].startswith("− Eski Sıra"))
    d_order = full["tol_0"] - old_order["tol_0"]
    add_card(s3, 0.65, 5.15, 12.1, 1.65, "Tasarım kararı", [
        f"Notch → Homomorfik sırası: log dönüşümü doğrusal olmadığı için ızgara önce silinir (kuramsal gerekçe); ablasyonda etkisi küçük: Tol-F1 farkı {d_order:+.3f}.",
        "Her çalıştırma sayısal iz (FFT tepeleri, Otsu eşikleri, bileşen sayıları, gürültü kestirimi, süreler) üretir.",
    ], border=GOOD)

    # 4 SEFFAF MATEMATIK (1:25-1:55)
    s4 = new_slide(prs, "03 • Şeffaf Hesaplama", "Kara kutu yok: src/npfft.py ve src/npimg.py", num="4 / 8", note=(
        "[1:25-1:55] FFT dahil hiçbir fonksiyon hazır alınmadı. npfft.py'de 2'nin kuvvetleri için Cooley–Tukey radix-2, "
        "diğer boyutlar için Bluestein var; np.fft ile bağıl hata yaklaşık 1e-15 mertebesinde (ama kendi FFT'm daha yavaş). npimg.py'de Gabor, Sato, morfoloji, "
        "union-find ve Zhang–Suen iskelet açık yazıldı. Testler hem yasaklı import'u engelliyor hem OpenCV/SciPy/scikit-image ile sayısal eşdeğerliği belirli toleransla doğruluyor."))
    add_card(s4, 0.7, 1.55, 5.85, 5.25, "Açık Fourier çekirdeği (npfft.py)", [
        "Cooley–Tukey radix-2: bit-ters sıralama + vektörize kelebek işlemi.",
        "Bluestein (chirp-z): 2'nin kuvveti olmayan boyutlar için.",
        "2B FFT ayrılabilirlik ile satır sonra sütun olarak hesaplanır.",
        f"np.fft ile bağıl hata {fb[0]['rel_err']:.0e} (512²) ve {fb[1]['rel_err']:.0e} (1080×1920).",
    ], border=ACCENT)
    add_card(s4, 6.8, 1.55, 5.85, 5.25, "Görüntü işleme temelleri ve test koruması", [
        "npimg.py: Gabor, blok korelasyon, Sato Hessian, morfoloji, medyan, Otsu, histerezis.",
        "Vektörize union-find bileşen etiketleme ve Zhang–Suen iskelet.",
        "test_no_blackbox.py: cv2, skimage, scipy ve np.fft kullanımını engeller.",
        f"Referans testleri belirtilen toleransla eşdeğerliği doğrular ({R['tests']['_total']} test).",
    ], border=GOOD)

    # 5 PANEL (1:55-2:15)
    s5 = new_slide(prs, "04 • Görsel Akış", "Şeffaf analiz paneli (örnek numune)", num="5 / 8", note=(
        "[1:55-2:15] 3. ve 4. karede ızgara tepeleri frekans alanında yakalanıp bastırılıyor. 5. karede ızgara kayboluyor, "
        "6'da parlama dengeleniyor, 7'de Gabor+Sato çizikleri parlatıyor, 8'de yeşil doğru tespit."))
    add_picture_fit(s5, ROOT / "assets" / "analiz_paneli.jpg", 0.9, 1.45, 11.55, 5.5)

    # 6 SONUCLAR (2:15-2:55)
    s6 = new_slide(prs, "05 • Deneysel Bulgular", "Sonuçlar ve ablasyon (ayarda kullanılmamış test seti)", num="6 / 8", note=(
        f"[2:15-2:55] Tüm skorlar ayarda hiç kullanılmamış test tohumlarında ölçüldü. Düz ızgarada ilk sürüm {lg['Tol_F1'][0]:.2f} iken "
        f"hibrit hat {h['Tol_F1'][0]:.2f} Tol-F1 aldı. Tol-F1, 2 piksel toleranslı F1; ince çizgilerde piksel IoU'su 1 px kaymaya aşırı duyarlı olduğu için ikisini birlikte veriyorum. "
        f"Sağdaki ablasyon grafiğine göre 45'de CFAR çıkınca {full['tol_45']:.2f}'den {nocfar['tol_45']:.2f}'e, "
        f"Moisan PSD çıkınca {nopsd['tol_45']:.2f}'e düşüyor. Dürüst olmak gerekirse Sato filtresinin katkısı küçük: eşleşik farkı {pf['mean']:+.3f}, istatistiksel olarak anlamlı değil. "
        f"12 derecede 10 numunenin 2'sinde yanlış pozitif taşması var; bunu sınırlama olarak raporladım."))
    add_card(s6, 0.7, 1.55, 4.75, 5.25, f"Test sonuçları (0°, {R['n_single']} numune)", [
        f"Legacy: Tol-F1 {lg['Tol_F1'][0]:.3f}, IoU {lg['IoU'][0]:.3f}",
        f"Gabor: Tol-F1 {g['Tol_F1'][0]:.3f}, IoU {g['IoU'][0]:.3f}",
        f"Hibrit: Tol-F1 {h['Tol_F1'][0]:.3f}, IoU {h['IoU'][0]:.3f}",
        f"Açılı (hibrit): 12°={a_h[12]['Tol_F1'][0]:.3f}, 30°={a_h[30]['Tol_F1'][0]:.3f}, 45°={a_h[45]['Tol_F1'][0]:.3f}",
        f"Ablasyon (45°): CFAR yok {nocfar['tol_45']-full['tol_45']:+.3f}, PSD yok {nopsd['tol_45']-full['tol_45']:+.3f}",
        f"Hibrit − Gabor farkı {pf['mean']:+.3f} (t = {pf['t']:.2f}), anlamlı değil",
    ], border=GOOD)
    add_picture_fit(s6, ROOT / "assets" / "ablation_chart.png", 5.65, 1.55, 7.1, 5.25)

    # 7 GURULTU ve SURE (2:55-3:25)
    s7 = new_slide(prs, "06 • Dayanıklılık ve Performans", "Gürültüye uyarlamalı seçim ve adım süreleri", num="7 / 8", note=(
        f"[2:55-3:25] İlginç bir bulgu: sensör gürültüsü σ=10'a çıkınca sabit hibrit hat çöküyor ({fixed10:.2f}), çünkü Sato ikinci türev alıp gürültüyü büyütüyor. "
        f"Çözüm olarak Immerkaer yöntemiyle gürültüyü kestirip yüksekse Sato'yu otomatik kapatıyorum: skor {adapt10:.2f}'e çıkıyor. "
        f"σ=20'de tüm yöntemler başarısız; bu çalışma sınırımız. Sağda süre dağılımı ({cpu} üzerinde ölçüldü): toplam {tot/1000:.1f} s; açık FFT + Notch yalnızca %{tm['fourier']/tot*100:.0f}."))
    add_picture_fit(s7, ROOT / "assets" / "noise_robustness.png", 0.65, 1.5, 6.1, 3.6)
    add_picture_fit(s7, ROOT / "assets" / "timing_breakdown.png", 6.9, 1.7, 5.9, 3.2)
    add_card(s7, 0.65, 5.25, 12.1, 1.65, "Bulgu", [
        f"σ=10 gürültüde sabit hibrit {fixed10:.3f} → uyarlamalı {adapt10:.3f}; yöntem σ̂ > 7.5 olunca Sato'yu otomatik kapatır.",
        f"Açık FFT + Notch toplam sürenin %{tm['fourier']/tot*100:.0f}'si ({tm['fourier']:.0f} ms); toplam {tot/1000:.1f} s / 512×512 ({cpu}).",
        f"Çizik-kanıtı kapısı: çiziksiz {fa['n']} numunenin {fa['gate_on']['PASS']}'si PASS (kapı olmadan {fa['gate_off']['FAIL']}'si FAIL).",
    ], border=WARN)

    # 8 DEMO + KAPANIS (3:25-4:20)
    s8 = new_slide(prs, "07 • Canlı Demo ve Kapanış", "Web uygulaması, mobil PWA ve gelecek çalışmalar", num="8 / 8", note=(
        "[3:25-4:20] CANLI DEMO (hazır sekmede, ~35 sn): giriş ekranında '45° Açılı Izgara' senaryo kartına tıkla (analiz birkaç saniye sürer); "
        "Önce/Sonra kaydırıcısını göster; bir adım kartında '</> Kod' butonuna basıp gerçek NumPy kodunu göster; PASS/WARN/FAIL kararını işaret et.\n"
        "DEMO ÇALIŞMAZSA: 5. slayttaki panele dön ve aynı adımları panel üzerinden anlat.\n"
        "KAPANIŞ (~20 sn): Sınırlama: nicel testler sentetik veride; gerçek kamera veri setiyle doğrulama gelecek çalışma. "
        "Teşekkürler, sorularınızı alabilirim. Sınırlama olarak ayrıca: yöntem görüntü başına en az dört çizik için kalibre; tek veya iki çizikli görüntülerde başarı düşüyor."))
    add_card(s8, 0.7, 1.55, 6.0, 5.25, "Canlı demo (baslat.bat)", [
        "45° açılı ızgara senaryosu: tek tıkla analiz.",
        "Önce/Sonra kaydırıcısı ve FFT tepe haritası.",
        "Her adımda </> Kod & Formül: gerçek NumPy kodu.",
        "PASS / WARN / FAIL kararı, toplu analiz (CSV), PDF rapor.",
        "Mobil: canlı kamera + ekran kırpma (ROI).",
    ], border=ACCENT)
    add_card(s8, 6.95, 1.55, 5.7, 5.25, "Sınırlamalar ve gelecek çalışma", [
        "Nicel sonuçlar sentetik veride; gerçek kamera verisiyle doğrulama planlı.",
        "Yöntem görüntü başına ≥ 4 çizik için kalibre; 1–2 çizikte başarı düşer.",
        "Izgaraya paralel çizikler ayrıca test edilmeli.",
        "Gelecek: çizik derinliği tahmini, HTTPS bulut yayını.",
        "Dinlediğiniz için teşekkürler. Sorular?",
    ], border=GOOD)

    prs.save(str(OUT_PATH))
    print(f"PowerPoint olusturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")
    if WARNINGS:
        print("UYARILAR:\n  " + "\n  ".join(WARNINGS))
    else:
        print("Metin sigma kontrolu: tum kutular sigiyor.")


if __name__ == "__main__":
    main()
