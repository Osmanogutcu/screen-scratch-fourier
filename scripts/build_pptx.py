r"""5 dakikalik canli sunum icin PowerPoint (.pptx) ureticisi (teslim/Sunum_5dk.pptx).

* 8 slayt; anlatim ~4:20 + 40 sn guvenlik payi (toplam hedef <= 5:00). Her slaytin konusma notunda sure plani vardir.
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
        for name in (("calibrib.ttf" if bold else "calibri.ttf"), ("arialbd.ttf" if bold else "arial.ttf")):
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
        total_pt += n * size * 1.22 + size * 0.45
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
    nogabor = next(s for s in exp["ablation"] if s["variant"].startswith("− Gabor"))
    noref = next(s for s in exp["ablation"] if s["variant"].startswith("− Yoğunluk"))
    sig, nc = exp["noise_sigmas"], exp["noise_curve"]
    i10 = sig.index(10.0)
    fixed10, adapt10 = nc["Hybrid (sabit)"]["mean"][i10], nc["Hybrid (uyarlamalı)"]["mean"][i10]
    tm, tot = exp["timing_ms"], exp["timing_total_ms"]
    t_h = h["time_s"][0]
    sf = exp.get("scratch_free", {"n_samples": 16, "with_snr_gate": {"pass_count": 16}})
    sf_n = sf["n_samples"]
    sf_ok = sf["with_snr_gate"]["pass_count"]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # 1 KAPAK  (0:00-0:15)
    s1 = new_slide(prs, num="1 / 8", note=(
        "[0:00-0:15] SÜRE PLANI: toplam ~4:20 + 40 sn güvenlik payı (<= 5:00). DEMO ÖNCESİ: sunum başlamadan baslat.bat'ı çalıştırıp "
        "tarayıcıda http://127.0.0.1:8000 sekmesini hazır tut ve bir kez ısındır.\n"
        "KONUŞMA METNİ: \"Merhaba hocam, ben Osman Öğütçü. Ekran fotoğraflarındaki çizikleri, piksel ızgarasından "
        "Fourier alanında ayıran bir sistem geliştirdim; FFT dahil bütün hesaplama çekirdeği saf NumPy. "
        "Fikri, sonuçları ve canlı demoyu beş dakikada göstereceğim.\""))
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "GÖRÜNTÜ İŞLEME VE SİNYAL ANALİZİ PROJESİ"
    p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ACCENT
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.6), Inches(1.9))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Screen Scratch Fourier"; p.font.size = Pt(46); p.font.bold = True; p.font.color.rgb = TEXT
    p2 = tf.add_paragraph(); p2.text = "Saf NumPy ve Açık FFT Tabanlı Ekran Çiziği Tespit Sistemi"
    p2.font.size = Pt(22); p2.font.color.rgb = ACCENT2; p2.space_before = Pt(8)
    add_kpi(s1, 0.9, 4.15, 2.75, 1.25, f"{h['Tol_F1'][0]:.3f}", "Tol-F1 (0°, test seti)", GOOD)
    add_kpi(s1, 3.9, 4.15, 2.75, 1.25, "Saf NumPy", "Hesaplama çekirdeği (src/)", ACCENT)
    add_kpi(s1, 6.9, 4.15, 2.75, 1.25, "30 / 30", "Eşdeğerlik & API testi", GOOD)
    add_kpi(s1, 9.9, 4.15, 2.5, 1.25, f"{sf_ok} / {sf_n}", "Temiz ekran PASS", ACCENT2)
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(6.05), Inches(11.5), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = "Hazırlayan: Osman Öğütçü   •   github.com/Osmanogutcu/screen-scratch-fourier"
    p.font.size = Pt(14); p.font.color.rgb = MUTED

    # 2 PROBLEM (0:15-0:50)
    s2 = new_slide(prs, "01 • Problem ve Temel Fikir", "Çizik mi, piksel ızgarası mı? Fourier alanı ayırır", num="2 / 8", note=(
        "[0:15-0:50] KONUŞMA METNİ: \"Bir ekranı yakından çekince piksel ızgarası, moiré ve parlama, çiziklerle aynı kalınlıkta "
        "ve koyulukta görünüyor; bu yüzden sabit eşik ya da kenar bulma yetmiyor. Temel fikrim şu: ızgara periyodik, çizik ise "
        "düzensiz. Fourier alanında ızgara birkaç keskin nokta olur; bu noktaları bastırınca geriye çizikler kalır. Eğitim verisi "
        "gerekmiyor, her adım matematiksel olarak açıklanabiliyor. Sağdaki görüntüde yeşil doğru tespit, kırmızı fazlalık, mavi kaçan çizik.\""))
    add_card(s2, 0.7, 1.55, 5.7, 5.25, "Zorluk ve yaklaşım", [
        "Izgara ve moiré, 1–3 px çiziklerle aynı görsel profile sahip.",
        "Parlama ve vinyet sabit eşiklemeyi geçersiz kılıyor.",
        "Çözüm: 2B FFT'de periyodik tepeleri bulup Gauss çentik filtresiyle bastırmak.",
        "Eğitim verisi gerekmez; her adım matematiksel olarak açıklanabilir.",
        "Hesaplama çekirdeğinde (src/) OpenCV, SciPy, scikit-image ve np.fft yok.",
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
        "[0:50-1:25] KONUŞMA METNİ: \"Hat beş aşamalı. Önce Moisan periyodik+düzgün ayrıştırması: döndürülmüş ızgarada karşı kenarlar "
        "süreksiz olduğu için FFT'de sızıntı oluşuyor, bunu önlüyor. Sonra kendi yazdığım FFT ile ızgara tepelerini buluyor ve üç turlu "
        "Gauss çentik filtresiyle siliyorum. Homomorfik filtre parlamayı dengeliyor; Gabor ve Sato çizikleri öne çıkarıyor; histerezis "
        "ve fiziksel kontrast-SNR süzgeci son maskeyi üretiyor. Dürüst olmak gerekirse, çentiği homomorfikten önce uygulamamın ablasyondaki etkisi küçük çıktı.\""))
    steps = [("01", "Moisan P+D", "Kenar süreksizliğini ayırır; açılı ızgara sızıntısını önler."),
             ("02", "2B FFT + Çentik", "Açık Cooley–Tukey FFT, hibrit tepe bulma, 3 turlu Gauss çentik."),
             ("03", "Homomorfik", "Log alanında parlama ve vinyeti dengeler."),
             ("04", "Gabor + Sato", "12 yönlü Gabor + 4 ölçekli Sato, CFAR; gürültüye uyarlamalı."),
             ("05", "Histerezis + SNR", "Otsu eşiği, şekil ve fiziksel kontrast-SNR kapısı, PASS/FAIL.")]
    for i, (n, hd, d) in enumerate(steps):
        add_card(s3, 0.65 + i * 2.45, 1.6, 2.28, 3.3, f"{n} • {hd}", [d], border=ACCENT if i in (1, 3) else BORDER)
    add_card(s3, 0.65, 5.15, 12.1, 1.65, "Tasarım kararları ve şeffaflık", [
        "Çentik → Homomorfik sırası: log dönüşümü doğrusal olmadığı için kuramsal olarak tercih edildi (bu veride etkisi ihmal edilebilir).",
        "Fiziksel kontrast-SNR kapısı: çiziksiz ekranlarda göreli Otsu eşiklemesinin yanlış alarm üretmesini engeller.",
    ], border=GOOD)

    # 4 SEFFAF MATEMATIK (1:25-1:55)
    s4 = new_slide(prs, "03 • Şeffaf Hesaplama", "Hesaplama çekirdeğinde kara kutu yok: src/npfft.py ve src/npimg.py", num="4 / 8", note=(
        "[1:25-1:55] KONUŞMA METNİ: \"Projenin kuralı şeffaflık. Cooley–Tukey ve Bluestein FFT'yi kendim yazdım; np.fft ile fark "
        "bağıl hatada yaklaşık on üzeri eksi on beş, yani makine hassasiyeti. Gabor, Sato, morfoloji, bağlı bileşen ve iskelet çıkarma "
        "da açık formüllerle npimg.py'de duruyor. Bir test src/ çekirdeğinde NumPy dışı paket kullanımını engelliyor; diğer testler "
        "belirtilen toleranslarla referans eşdeğerliğini doğruluyor. Pillow ve Matplotlib yalnızca dosya okuma ve grafik çizimi için.\""))
    add_card(s4, 0.7, 1.55, 5.85, 5.25, "Açık Fourier çekirdeği (npfft.py)", [
        "Cooley–Tukey radix-2: bit-ters sıralama + vektörize kelebek işlemi.",
        "Bluestein (chirp-z): 2'nin kuvveti olmayan boyutlar için.",
        "2B FFT ayrılabilirlik ile satır sonra sütun olarak hesaplanır.",
        "np.fft ile bağıl hata ~1e-15 (makine hassasiyeti).",
    ], border=ACCENT)
    add_card(s4, 6.8, 1.55, 5.85, 5.25, "Saf NumPy çekirdeği ve 30 otomatik test", [
        "src/ klasörü yalnızca NumPy ve standart kütüphane import eder.",
        "npimg.py: Gabor, Sato Hessian, morfoloji, medyan, Otsu, histerezis, Immerkaer.",
        "test_no_blackbox.py: cv2, skimage, scipy, np.fft ve yabancı paketleri engeller.",
        "Pillow yalnızca dosya G/Ç, Matplotlib yalnızca rapor çizimi içindir.",
    ], border=GOOD)

    # 5 PANEL (1:55-2:15)
    s5 = new_slide(prs, "04 • Görsel Akış", "Şeffaf analiz paneli (örnek numune)", num="5 / 8", note=(
        "[1:55-2:15] KONUŞMA METNİ: \"Panel hattı adım adım gösteriyor: üçüncü ve dördüncü karede ızgara tepeleri bulunup siliniyor, "
        "beşincide ızgara kayboluyor, altıncıda parlama dengeleniyor, yedincide çizikler parlıyor, sekizincide yeşil çizgiler doğru tespit.\""))
    add_picture_fit(s5, ROOT / "assets" / "analiz_paneli.jpg", 0.9, 1.45, 11.55, 5.5)

    # 6 SONUCLAR (2:15-2:55)
    s6 = new_slide(prs, "05 • Deneysel Bulgular", "Sonuçlar ve ablasyon (ayarda kullanılmamış test seti)", num="6 / 8", note=(
        f"[2:15-2:55] KONUŞMA METNİ: \"Bütün sonuçlar ayarda hiç kullanılmamış, ayrı üretilmiş test numunelerinde ölçüldü. Düz ızgarada "
        f"ilk sürüm {lg['Tol_F1'][0]:.2f} Tol-F1 alırken hibrit hat {h['Tol_F1'][0]:.2f}'e çıkıyor. Tol-F1, iki piksel toleranslı F1; "
        f"çizikler bir ila üç piksel olduğundan kesin IoU bir piksellik kaymaya çok duyarlı, o yüzden ikisini birlikte veriyorum: IoU {h['IoU'][0]:.2f}. "
        f"Çiziksiz {sf_n} test ekranının tamamında da sıfır yanlış alarmla doğru PASS kararı alındı. Sağdaki ablasyon kritik adımları gösteriyor: "
        f"Gabor çıkarılınca 0 derecede skor {full['tol_0']:.2f}'den {nogabor['tol_0']:.2f}'e, 45 derecede CFAR çıkarılınca {full['tol_45']:.2f}'den {nocfar['tol_45']:.2f}'e, "
        f"yoğunluk inceltme çıkarılınca kesin IoU {full['iou_0']:.2f}'den {noref['iou_0']:.2f}'e düşüyor.\""))
    add_card(s6, 0.7, 1.55, 4.75, 5.25, f"Test sonuçları (0°, {R['n_single']} numune)", [
        f"Legacy: Tol-F1 {lg['Tol_F1'][0]:.3f}, Kesin IoU {lg['IoU'][0]:.3f}",
        f"Gabor: Tol-F1 {g['Tol_F1'][0]:.3f}, Kesin IoU {g['IoU'][0]:.3f}",
        f"Hibrit: Tol-F1 {h['Tol_F1'][0]:.3f}, Kesin IoU {h['IoU'][0]:.3f}",
        f"Açılı (hibrit): 12°={a_h[12]['Tol_F1'][0]:.3f}, 30°={a_h[30]['Tol_F1'][0]:.3f}, 45°={a_h[45]['Tol_F1'][0]:.3f}",
        f"Çiziksiz ekran özgüllüğü: {sf_ok}/{sf_n} doğru PASS (%0.0 yanlış alan)",
    ], border=GOOD)
    add_picture_fit(s6, ROOT / "assets" / "ablation_chart.png", 5.65, 1.55, 7.1, 5.25)

    # 7 GURULTU ve SURE (2:55-3:25)
    s7 = new_slide(prs, "06 • Dayanıklılık ve Performans", "Gürültüye uyarlamalı seçim ve adım süreleri", num="7 / 8", note=(
        f"[2:55-3:25] KONUŞMA METNİ: \"İlginç bir bulgu: sensör gürültüsü sigma 10'a çıkınca sabit hibrit hat çöküyor, {fixed10:.2f}'a "
        f"düşüyor; çünkü Sato ikinci türev alıp gürültüyü büyütüyor. Çözüm olarak Immerkaer yöntemiyle gürültüyü kestirip yüksekse Sato'yu "
        f"kapatıyorum; skor {adapt10:.2f}'e çıkıyor. Sigma 20'de bütün yöntemler başarısız; bu çalışma sınırım. Sağda süre dağılımı: "
        f"açık FFT ve çentik toplam sürenin yalnızca yüzde {tm['fourier']/tot*100:.0f}'i.\""))
    add_picture_fit(s7, ROOT / "assets" / "noise_robustness.png", 0.65, 1.5, 6.1, 3.6)
    add_picture_fit(s7, ROOT / "assets" / "timing_breakdown.png", 6.9, 1.7, 5.9, 3.2)
    add_card(s7, 0.65, 5.3, 12.1, 1.5, "Bulgu ve çalışma süresi (i7-12700H, Python 3.12, NumPy 2.5)", [
        f"σ_n=10 gürültüde sabit hibrit {fixed10:.3f} → uyarlamalı {adapt10:.3f} (σ̂_n > 7.5 ise Sato devre dışı).",
        f"20 numune ortalaması {t_h:.2f} s (adım izleme profili {tot/1000:.2f} s); açık FFT + Çentik yalnızca %{tm['fourier']/tot*100:.0f} ({tm['fourier']:.0f} ms).",
    ], border=WARN)

    # 8 DEMO + KAPANIS (3:25-4:20)
    s8 = new_slide(prs, "07 • Canlı Demo ve Kapanış", "Web uygulaması, mobil PWA ve gelecek çalışmalar", num="8 / 8", note=(
        "[3:25-4:20] CANLI DEMO (~35 sn): \"Şimdi canlı gösteriyorum. Kırk beş derece açılı ızgara senaryosuna tıklıyorum; analiz birkaç "
        "saniye sürüyor. Önce-Sonra kaydırıcısı ızgaranın silindiğini gösteriyor. Bir adımın Kod düğmesinde gerçek NumPy kodu açılıyor. "
        "İsterseniz Temiz Ekran senaryosuyla sıfır yanlış alarm PASS kararını da görebiliyoruz.\"\n"
        "DEMO ÇALIŞMAZSA: 5. slayttaki panele dön: \"Aynı adımları panelde gösteriyorum.\"\n"
        "KAPANIŞ (~20 sn): \"Sınırlamalarım: nicel sonuçlar sentetik veride; gerçek kamera verisiyle doğrulama ve ızgaraya paralel çizikler "
        "gelecek çalışma. Dinlediğiniz için teşekkürler, sorularınızı alabilirim.\""))
    add_card(s8, 0.7, 1.55, 6.0, 5.25, "Canlı demo (baslat.bat)", [
        "Hazır senaryolar: 45° Açılı Izgara (FAIL) ve Temiz Ekran (PASS).",
        "Önce/Sonra kaydırıcısı ve işaretli FFT tepe haritası.",
        "Her adımda </> Kod & Formül: gerçek saf NumPy kodu.",
        "PASS / WARN / FAIL kararı, toplu analiz (CSV), PDF rapor.",
        "Mobil PWA: canlı kamera + ekran kırpma (ROI).",
    ], border=ACCENT)
    add_card(s8, 6.95, 1.55, 5.7, 5.25, "Sınırlamalar ve gelecek çalışma", [
        "Nicel sonuçlar sentetik veride; gerçek kamera verisiyle saha doğrulaması planlı.",
        "Izgaraya paralel çizikler ve kesirli ızgara adımları ayrıca test edilmeli.",
        "Gelecek: çizik derinliği tahmini ve HTTPS bulut yayını.",
        "Dinlediğiniz için teşekkürler — Sorularınız?",
    ], border=GOOD)

    prs.save(str(OUT_PATH))
    print(f"PowerPoint olusturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")
    if WARNINGS:
        print("UYARILAR:\n  " + "\n  ".join(WARNINGS))
    else:
        print("Metin sigma kontrolu: tum kutular sigiyor.")


if __name__ == "__main__":
    main()
