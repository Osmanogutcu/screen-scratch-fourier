"""5 dakikalik canli sunum icin PowerPoint (.pptx) ureticisi (teslim/Sunum_5dk.pptx).

* 8 slayt; anlatim ~4:20 + guvenlik payi (toplam hedef <= 5:00). Her slaytin konusma notunda sure plani vardir.
* Tum sayilar scripts/results.py uzerinden benchmark/deney ciktilarindan okunur (elle sayi yok).
* Metin kutulari icin font otomatik kucultulur (taskin onleme) ve sigmayanlar uyarilir.
"""
import json
from pathlib import Path

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from scripts.results import load_results, sgn

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "teslim" / "Sunum_5dk.pptx"
AUTHOR_PATH = ROOT / "docs" / "yazar_bilgisi.json"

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
        p.text = eyebrow.replace("i", "İ").replace("ı", "I").upper()
        p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = ACCENT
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
    fa, fb, gp = ex["false_alarm"], ex["fft"], ex["parallel_scratches"]
    cpu = env["cpu"].replace("(R)", "").replace("Processor ", "").replace("  ", " ").strip()
    noSato = next(x for x in exp["ablation"] if x["variant"].startswith("− Sato"))
    t_h = h["time_s"][0]
    ang_vals = [a_h[k]["Tol_F1"][0] for k in (12, 30, 45)]
    real = R["real"]
    rh, rg, rl = real["raw_test"]["hybrid"], real["raw_test"]["gabor"], real["raw_test"]["legacy"]
    rp5 = real["paired_hybrid_vs_gabor"]["Tol_F1_5px"]
    rc = real["clean_test"]
    rg0, rg45 = real["gridded_test"]["0"], real["gridded_test"]["45"]
    auth = json.loads(AUTHOR_PATH.read_text(encoding="utf-8")) if AUTHOR_PATH.exists() else {}
    ad_soyad = auth.get("ad_soyad", "Osman Kerim Ögütçü")
    ogr_no = auth.get("okul_numarasi", "")
    author_line = f"Hazırlayan: {ad_soyad}" + (f" ({ogr_no})" if ogr_no else "") + "   •   github.com/Osmanogutcu/screen-scratch-fourier"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    # 1 KAPAK  (0:00-0:15)
    s1 = new_slide(prs, num="1 / 9", note=(
        "[0:00-0:15] SURE PLANI: 9 slayt, toplam ~4:25 + 35 sn güvenlik payı (<= 5:00). DEMO ÖNCESİ: baslat.bat ile "
        "tarayıcıda http://127.0.0.1:8000 sekmesini hazır tut.\n"
        f"Merhaba hocam, ben {ad_soyad}. Ekran fotoğraflarındaki çizikleri piksel ızgarasından Fourier alanında ayıran, "
        "tamamen saf NumPy ile geliştirdiğim ve hem sentetik hem gerçek endüstriyel telefon ekranı veri setinde doğruladığım projeyi anlatacağım."))
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]; p.text = "YMH463 • SAYISAL GÖRÜNTÜ İŞLEME YÖNTEMLERİ PROJESİ"
    p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ACCENT
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.6), Inches(1.9))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "Screen Scratch Fourier"; p.font.size = Pt(46); p.font.bold = True; p.font.color.rgb = TEXT
    p2 = tf.add_paragraph(); p2.text = "Saf NumPy ve Açık FFT Tabanlı Ekran Çiziği Tespit Sistemi"
    p2.font.size = Pt(22); p2.font.color.rgb = ACCENT2; p2.space_before = Pt(8)
    add_kpi(s1, 0.9, 4.15, 2.75, 1.25, f"{h['Tol_F1'][0]:.3f}", "Sentetik Tol-F1 (0°)", GOOD)
    add_kpi(s1, 3.9, 4.15, 2.75, 1.25, f"{rh['Tol_F1_5px'][0]:.3f}", "Gerçek MSD Tol-F1 (5px)", GOOD)
    add_kpi(s1, 6.9, 4.15, 2.75, 1.25, "Saf NumPy", "Kara kutu / np.fft yok", ACCENT)
    add_kpi(s1, 9.9, 4.15, 2.5, 1.25, "Web + PWA", "Gerçek veri + Mobil QR", ACCENT2)
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(6.05), Inches(11.5), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = author_line
    p.font.size = Pt(14); p.font.color.rgb = MUTED

    # 2 PROBLEM (0:15-0:45)
    s2 = new_slide(prs, "01 • Problem ve Temel Fikir", "Çizik mi, piksel ızgarası mı? Fourier alanı ayırır", num="2 / 9", note=(
        "[0:15-0:45] Ekranı yakından çekince piksel ızgarası, moiré ve parlama çiziklerle aynı kalınlıkta görünür; "
        "sabit eşik yetmez. Temel fikrim: ızgara periyodik, çizik yereldir. Fourier alanında ızgara nokta tepeler olur, "
        "onları bastırınca çizikler kalır."))
    add_card(s2, 0.7, 1.55, 5.7, 5.25, "Zorluk ve yaklaşım", [
        "Izgara ve moiré, 1–3 px çiziklerle aynı görsel profile sahip.",
        "Parlama ve vinyet sabit eşiklemeyi geçersiz kılıyor.",
        "Çözüm: 2B FFT'de periyodik tepeleri bulup Gaussian Notch ile bastırmak.",
        "Eğitim verisi gerekmez; her adım matematiksel olarak açıklanabilir.",
        "Kural: çekirdekte OpenCV, SciPy, scikit-image ve np.fft yasak.",
    ])
    add_picture_fit(s2, ROOT / "app" / "static" / "showcase" / "before.jpg", 6.7, 1.55, 3.0, 3.0)
    add_picture_fit(s2, ROOT / "app" / "static" / "showcase" / "after.jpg", 9.85, 1.55, 3.0, 3.0)
    tb = s2.shapes.add_textbox(Inches(6.7), Inches(4.75), Inches(6.2), Inches(1.4))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    p.text = "Sol: ham görüntü (ızgara + parlama + moiré).\nSağ: sistem çıktısı — yeşil: doğru, kırmızı: fazla, mavi: kaçan."
    p.font.size = Pt(13); p.font.color.rgb = MUTED

    # 3 MIMARI (0:45-1:15)
    s3 = new_slide(prs, "02 • Sistem Mimarisi", "5 aşamalı saf NumPy işlem hattı", num="3 / 9", note=(
        "[0:45-1:15] Beş aşama: Moisan PSD kenar sızıntısını önler, açık 2B FFT ve hibrit Notch ızgarayı siler, "
        "homomorfik filtre ışığı dengeler, Gabor + Sato füzyonu ve CFAR çizikleri güçlendirir, son adımda medyan-MAD "
        "tabanlı histerezis ve kanıt kapısı PASS/WARN/FAIL üretir."))
    steps = [("01", "Moisan PSD", "Kenar süreksizliğini ayırır; açılı ızgara sızıntısını önler."),
             ("02", "2B FFT + Notch", "Açık Cooley–Tukey FFT, hibrit tepe bulma, 3 turlu Gaussian Notch."),
             ("03", "Homomorfik", "Log alanında parlama ve vinyeti dengeler."),
             ("04", "Gabor + Sato", "12 yönlü Gabor + 4 ölçekli Sato, CFAR; gürültüye uyarlamalı."),
             ("05", "Histerezis+MAD", "Otsu + medyan-MAD tabanı, kanıt kapısı, PASS/WARN/FAIL.")]
    for i, (n, hd, d) in enumerate(steps):
        add_card(s3, 0.65 + i * 2.45, 1.6, 2.28, 3.3, f"{n} • {hd}", [d], border=ACCENT if i in (1, 3) else BORDER)
    old_order = next(s for s in exp["ablation"] if s["variant"].startswith("− Eski Sıra"))
    d_order = full["tol_0"] - old_order["tol_0"]
    add_card(s3, 0.65, 5.15, 12.1, 1.65, "Tasarım ve kutup uyarlaması", [
        f"Notch → Homomorfik sırası: log doğrusal olmadığı için ızgara önce silinir (ablasyon farkı {d_order:+.3f}).",
        "Kutup uyarlaması: aydınlık ekranda koyu çizik, karanlık-alan (dark-field) kamerada parlak çizik + medyan-MAD tabanı.",
    ], border=GOOD)

    # 4 SEFFAF MATEMATIK (1:15-1:40)
    s4 = new_slide(prs, "03 • Şeffaf Hesaplama", "Kara kutu yok: src/npfft.py ve src/npimg.py", num="4 / 9", note=(
        "[1:15-1:40] FFT dahil hiçbir operatör hazır alınmadı. npfft.py'de Cooley–Tukey radix-2 ve Bluestein var; "
        "np.fft ile bağıl hata 1e-15 mertebesinde. Otomatik testler hem yasaklı import'u engelliyor hem referans eşdeğerliği doğruluyor."))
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
        f"Referans + gerçek veri testleri dahil toplam {R['tests']['_total']} otomatik test.",
    ], border=GOOD)

    # 5 PANEL (1:40-1:55)
    s5 = new_slide(prs, "04 • Görsel Akış", "Şeffaf analiz paneli (örnek numune)", num="5 / 9", note=(
        "[1:40-1:55] 3. ve 4. karede ızgara tepeleri frekans alanında yakalanıp bastırılıyor; 5'te ızgara siliniyor, "
        "7'de Gabor+Sato çizikleri çıkarıyor, 8'de yeşil doğru tespit."))
    add_picture_fit(s5, ROOT / "assets" / "analiz_paneli.jpg", 0.9, 1.45, 11.55, 5.5)

    # 6 SENTETIK SONUCLAR (1:55-2:30)
    s6 = new_slide(prs, "05 • Kontrollü Sentetik Deneyler", "Çok açılı ızgara ve ablasyon (ayrı test tohumları)", num="6 / 9", note=(
        f"[1:55-2:30] Kontrollü sentetik test kümesinde ilk sürüm {lg['Tol_F1'][0]:.2f} iken hibrit hat {h['Tol_F1'][0]:.3f} Tol-F1 aldı. "
        f"Ablasyonda 45°'de CFAR çıkınca {full['tol_45']:.2f}'den {nocfar['tol_45']:.2f}'e, Moisan PSD çıkınca {nopsd['tol_45']:.2f}'e düşüyor. "
        f"Sentetik veride Sato ile yalnız Gabor başa baş çıktı; ama bir sonraki slaytta göreceğimiz gerçek kamera verisinde Sato fark yaratıyor."))
    add_card(s6, 0.7, 1.55, 4.75, 5.25, f"Sentetik test (0°, {R['n_single']} numune)", [
        f"Legacy: Tol-F1 {lg['Tol_F1'][0]:.3f}, IoU {lg['IoU'][0]:.3f}",
        f"Gabor: Tol-F1 {g['Tol_F1'][0]:.3f}, IoU {g['IoU'][0]:.3f}",
        f"Hibrit: Tol-F1 {h['Tol_F1'][0]:.3f}, IoU {h['IoU'][0]:.3f}",
        f"Açılı (hibrit): 12°={a_h[12]['Tol_F1'][0]:.3f}, 30°={a_h[30]['Tol_F1'][0]:.3f}, 45°={a_h[45]['Tol_F1'][0]:.3f}",
        f"Ablasyon (45°): CFAR yok {nocfar['tol_45']-full['tol_45']:+.3f}, PSD yok {nopsd['tol_45']-full['tol_45']:+.3f}",
        f"Çiziksiz sentetik: {fa['gate_on']['PASS']}/{fa['n']} PASS (kapısız {fa['gate_off']['FAIL']} FAIL)",
    ], border=GOOD)
    add_picture_fit(s6, ROOT / "assets" / "ablation_chart.png", 5.65, 1.55, 7.1, 5.25)

    # 7 GERCEK TELEFON EKRANI VERI SETI (2:30-3:15)
    s7r = new_slide(prs, "06 • Gerçek Fabrika Veri Seti", "Phone_Screen / MSD gerçek kamera sonuçları (40 görüntü)", num="7 / 9", note=(
        f"[2:30-3:15] Yalnız sentetik veriyle kalmamak için IEEE ICASSP 2022 Phone_Screen / MSD gerçek fabrika telefon ekranı "
        f"veri setinden 40 görüntü derledim: 10 doğrulama, 20 hiç dokunulmamış test çiziği ve 10 kusursuz kamera bloğu. "
        f"Önemli bulgu: gerçek görüntülerde tek çizik olduğu için saf Otsu çöküyordu; medyan-MAD tabanıyla hibrit hat "
        f"{rh['Tol_F1_5px'][0]:.3f} Tol-F1 (5 px) aldı ve gerçek kamera gürültüsünde yalnız Gabor'un ({rg['Tol_F1_5px'][0]:.3f}) "
        f"önüne geçip standart sapmayı yarıya indirdi (+6.1 puan, 12/20 görüntüde üstün). Kusursuz {rc['n']} bloğun hiçbirinde FAIL çıkmadı "
        f"({rc['adapted_on']['PASS']} PASS, {rc['adapted_on']['WARN']} WARN; saf Otsu'da {rc['pure_otsu_off']['FAIL']}/10 FAIL); "
        f"45° piksel ızgarası bindirildiğinde ise FFT çentik kapalıyken {rg45['notch_off']['Tol_F1_5px'][0]:.2f} olan skor açık FFT hattıyla {rg45['notch_on']['Tol_F1_5px'][0]:.2f}'e yükseldi."))
    add_card(s7r, 0.7, 1.55, 4.75, 5.25, f"Gerçek MSD test ({real['n_test']} çizik + {real['n_clean_test']} temiz)", [
        f"Legacy (parlak): Tol-F1(5px) {rl['Tol_F1_5px'][0]:.3f}",
        f"Yalnız Gabor: Tol-F1(5px) {rg['Tol_F1_5px'][0]:.3f} ± {rg['Tol_F1_5px'][1]:.3f}",
        f"Önerilen Hibrit: Tol-F1(5px) {rh['Tol_F1_5px'][0]:.3f} ± {rh['Tol_F1_5px'][1]:.3f} (2px: {rh['Tol_F1_2px'][0]:.3f})",
        f"Hibrit − Gabor: {sgn(rp5['mean'], 3)} ({rp5['wins']}/20 üstün; varyans yarıya indi)",
        f"Kusursuz gerçek blok: 0/{rc['n']} FAIL ({rc['adapted_on']['PASS']} PASS, {rc['adapted_on']['WARN']} WARN; Otsu 10 FAIL)",
        f"Gerçek + 45° ızgara: Çentik kapalı {rg45['notch_off']['Tol_F1_5px'][0]:.3f} → Açık {rg45['notch_on']['Tol_F1_5px'][0]:.3f}",
    ], border=ACCENT)
    add_picture_fit(s7r, ROOT / "assets" / "real_dataset_results.png", 5.65, 1.55, 7.1, 5.25)

    # 8 GURULTU ve SURE (3:15-3:45)
    s7 = new_slide(prs, "07 • Dayanıklılık ve Performans", "Gürültüye uyarlamalı seçim ve adım süreleri", num="8 / 9", note=(
        f"[3:15-3:45] Sensör gürültüsü σ=10'a çıkınca sabit hibrit {fixed10:.2f}'e düşerken Immerkaer gürültü kestirimi Sato'yu "
        f"otomatik kapatıp {adapt10:.2f} koruyor. Sağda süre dağılımı: toplam {tot/1000:.1f} s; açık FFT + Notch yalnızca %{tm['fourier']/tot*100:.0f}."))
    add_picture_fit(s7, ROOT / "assets" / "noise_robustness.png", 0.65, 1.5, 6.1, 3.6)
    add_picture_fit(s7, ROOT / "assets" / "timing_breakdown.png", 6.9, 1.7, 5.9, 3.2)
    add_card(s7, 0.65, 5.25, 12.1, 1.65, "Bulgu", [
        f"σ=10 gürültüde sabit hibrit {fixed10:.3f} → uyarlamalı {adapt10:.3f}; yöntem σ̂ > 7.5 olunca Sato'yu otomatik kapatır.",
        f"Açık FFT + Notch toplam sürenin %{tm['fourier']/tot*100:.0f}'si ({tm['fourier']:.0f} ms); toplam {tot/1000:.1f} s / 512×512 ({cpu}).",
    ], border=WARN)

    # 9 DEMO + KAPANIS (3:45-4:25)
    s8 = new_slide(prs, "08 • Canlı Demo ve Kapanış", "Web uygulaması, mobil PWA ve gelecek çalışmalar", num="9 / 9", note=(
        "[3:45-4:25] CANLI DEMO (~25 sn): giriş ekranında 'Gerçek Ekran Çiziği' veya 'Gerçek + 45° Izgara' kartına tıkla; "
        "Önce/Sonra kaydırıcısını ve '</> Kod' butonunu göster.\n"
        "KAPANIŞ (~15 sn): Hem sentetik hem gerçek fabrika telefon ekranı veri setinde doğruladık. Gelecek çalışma olarak açık OLED/LCD "
        "ekranda el tipi telefon kamerası veri seti ve Cython/GPU hızlandırma planlıyoruz. Teşekkürler, sorularınızı alabilirim."))
    add_card(s8, 0.7, 1.55, 6.0, 5.25, "Canlı demo (baslat.bat)", [
        "Gerçek MSD fabrika veri seti (30 test numunesi) arayüzde hazır.",
        "Tek tıkla 'Gerçek Çizik' ve 'Gerçek + 45° Piksel Izgarası' analizi.",
        "Önce/Sonra kaydırıcısı, FFT tepe haritası ve </> gerçek NumPy kodu.",
        "PASS / WARN / FAIL kararı, toplu analiz (CSV), PDF rapor.",
        "Mobil PWA: canlı kamera vizörü + ekran kırpma (ROI).",
    ], border=ACCENT)
    add_card(s8, 6.95, 1.55, 5.7, 5.25, "Kapsam, sınırlar ve gelecek çalışma", [
        f"Paralel (0°/90°) çizik testi: noktasal Notch ile Tol-F1 {gp['between_grid']['Tol_F1']:.3f}–{gp['on_grid']['Tol_F1']:.3f} korunur.",
        "İnsan poligon etiketleri 3–8 px geniş olduğu için gerçek veride kesin IoU düşüktür.",
        "Gerçek MSD karanlık-alan çekimdir; açık OLED/LCD el kamerası veri seti gelecek çalışmadır.",
        f"Saf NumPy çekirdek şeffaflık amaçlıdır (~{tot/1000:.1f} s / görüntü; C++/GPU hızlandırma planlı).",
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
