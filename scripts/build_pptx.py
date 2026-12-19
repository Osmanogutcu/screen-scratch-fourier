"""5 dakikalik canli sunum icin native PowerPoint (.pptx) ureticisi (teslim/Sunum_5dk.pptx).

8 slayt (yaklasik 4 dk anlatim + 1 dk canli demo = <= 5 dk), 16:9 genis ekran,
koyu bilimsel tema, gercek deney grafikleri ve her slaytta konusma notlari.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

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


def new_slide(prs: Presentation, eyebrow: str = "", title: str = "", note: str = "", num: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG

    # Ust ince vurgu cizgisi
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()

    if eyebrow:
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.32), Inches(10.5), Inches(0.32))
        p = tb.text_frame.paragraphs[0]
        p.text = eyebrow.upper()
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = ACCENT

    if title:
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(0.62), Inches(11.9), Inches(0.72))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = TEXT

    if num:
        tb = slide.shapes.add_textbox(Inches(11.6), Inches(7.05), Inches(1.2), Inches(0.32))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        p.text = num
        p.font.size = Pt(11)
        p.font.color.rgb = MUTED

    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def add_card(slide, x, y, w, h, heading="", bullets=None, border_color=BORDER):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.22)
    tf.margin_right = Inches(0.22)
    tf.margin_top = Inches(0.18)
    tf.margin_bottom = Inches(0.14)

    first = True
    if heading:
        p = tf.paragraphs[0]
        p.text = heading
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = ACCENT
        p.space_after = Pt(8)
        first = False

    for b in (bullets or []):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = f"•  {b}"
        p.font.size = Pt(13.5)
        p.font.color.rgb = TEXT
        p.space_after = Pt(6)
    return shape


def add_kpi(slide, x, y, w, h, value: str, label: str, color=ACCENT):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = CARD
    shape.line.color.rgb = color
    shape.line.width = Pt(1.2)
    tf = shape.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = value
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = label
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = MUTED


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # SLAYT 1: KAPAK (~20 sn)
    s1 = new_slide(
        prs,
        note="[0:00 - 0:20] Merhaba hocam, ben Osman. Bugün ekran yüzeyindeki çizikleri piksel ızgarasından "
             "Fourier alanında ayıran ve tamamen saf NumPy ile, kara kutu kütüphane kullanmadan geliştirdiğim "
             "Screen Scratch Fourier projesini sunacağım.",
        num="1 / 8",
    )
    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.45), Inches(11.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.text = "GÖRÜNTÜ İŞLEME VE SİNYAL ANALİZİ PROJESİ"
    p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = ACCENT

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.95), Inches(11.5), Inches(1.7))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Screen Scratch Fourier"
    p.font.size = Pt(46); p.font.bold = True; p.font.color.rgb = TEXT
    p2 = tf.add_paragraph()
    p2.text = "Saf NumPy ve Açık FFT Tabanlı Ekran Çiziği Tespit Sistemi"
    p2.font.size = Pt(22); p2.font.color.rgb = ACCENT2; p2.space_before = Pt(8)

    add_kpi(s1, 0.9, 4.15, 2.6, 1.25, "0.981", "Tol-F1 (0° Test)", GOOD)
    add_kpi(s1, 3.75, 4.15, 2.6, 1.25, "0", "Kara Kutu Kütüphane", ACCENT)
    add_kpi(s1, 6.6, 4.15, 2.6, 1.25, "24 / 24", "Referans Testi", GOOD)
    add_kpi(s1, 9.45, 4.15, 2.9, 1.25, "Web + PWA", "Mobil Kamera & Docker", ACCENT2)

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(6.05), Inches(11.5), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = "Hazırlayan: Osman Öğütçü   •   GitHub: github.com/Osmanogutcu/screen-scratch-fourier"
    p.font.size = Pt(14); p.font.color.rgb = MUTED

    # SLAYT 2: PROBLEM VE TEMEL FİKİR (~40 sn)
    s2 = new_slide(
        prs,
        eyebrow="01 • Problem & Temel Fikir",
        title="Ekran Fotoğrafında Çizik Neden Zor, Çözümümüz Ne?",
        note="[0:20 - 1:00] Yakın çekim ekran fotoğrafında piksel ızgarası, moiré ve parlama çiziklerle "
             "aynı kalınlık ve koyuluktadır. Temel fikrimiz şu: ızgara periyodik, çizik düzensizdir. "
             "Fourier alanında ızgarayı nokta tepeler olarak siliyoruz. İkinci ilkemiz ise şeffaflık: "
             "OpenCV, SciPy, scikit-image ve hazır np.fft olmadan her şeyi saf NumPy ile yazdık.",
        num="2 / 8",
    )
    add_card(s2, 0.7, 1.55, 5.7, 5.2, "Zorluklar & Temel Yaklaşım", [
        "Piksel ızgarası ve moiré, 1–2 px çiziklerle aynı görsel profile sahiptir.",
        "Parlama (glare) ve vinyet, sabit eşiklemeyi geçersiz kılar.",
        "Çözüm: 2B Fourier alanında periyodik tepeleri otomatik bulup Gaussian Notch ile bastırmak.",
        "Şeffaf Hesaplama: Üretim kodunda OpenCV, SciPy, scikit-image ve np.fft yasaktır.",
        "Doğrulama: Tüm operatörler referans kütüphanelerle 24 otomatik testte eşleştirilmiştir.",
    ])
    s2.shapes.add_picture(str(ROOT / "app" / "static" / "showcase" / "before.jpg"), Inches(6.75), Inches(1.55), width=Inches(2.9))
    s2.shapes.add_picture(str(ROOT / "app" / "static" / "showcase" / "after.jpg"), Inches(9.85), Inches(1.55), width=Inches(2.9))
    tb = s2.shapes.add_textbox(Inches(6.75), Inches(4.65), Inches(6.0), Inches(1.9))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Sol: Ham ızgaralı, parlamalı ve moiré'li ekran.\nSağ: Sistem çıktısı (yeşil = TP, kırmızı = FP, mavi = FN)."
    p.font.size = Pt(13); p.font.color.rgb = MUTED

    # SLAYT 3: SİSTEM MİMARİSİ (~40 sn)
    s3 = new_slide(
        prs,
        eyebrow="02 • Sistem Mimarisi",
        title="5 Aşamalı Saf NumPy İşlem Hattı",
        note="[1:00 - 1:40] Hattımız 5 aşamadan oluşur. Önce Moisan ayrıştırmasıyla açılı ızgaradaki kenar "
             "sızıntısını ayırıyoruz. Sonra kendi yazdığımız Cooley–Tukey FFT ve 3 turlu hibrit Gaussian Notch "
             "ile ızgarayı siliyoruz. Kritik nokta: Notch'u homomorfikten önce uygulamak logaritmik karışım "
             "harmoniklerini engelliyor. Sonra 12 yönlü Gabor + Sato füzyonu ve histerezis ile maske + PASS/WARN/FAIL üretiyoruz.",
        num="3 / 8",
    )
    steps = [
        ("01", "Moisan PSD", "Kenar süreksizliğini periyodik bileşenden ayırır (45° ızgara çözümü)."),
        ("02", "2B FFT + Notch", "Açık Cooley–Tukey FFT, hibrit tepe tespiti ve 3 turlu Gaussian Notch."),
        ("03", "Homomorfik", "Log alanında parlama ve vinyeti dengeler (Notch'tan sonra)."),
        ("04", "Gabor + Sato", "12 yönlü Gabor + 4 ölçekli Sato füzyonu ve yerel CFAR normalizasyon."),
        ("05", "Histerezis", "Otsu tabanlı histerezis, şekil filtresi, medyan inceltme, PASS/WARN/FAIL."),
    ]
    for i, (n, h, d) in enumerate(steps):
        x = 0.65 + i * 2.45
        add_card(s3, x, 1.65, 2.25, 3.25, f"{n} • {h}", [d], border_color=ACCENT if i in (1, 3) else BORDER)

    add_card(s3, 0.65, 5.2, 12.05, 1.55, "Neden Bu Tasarım?", [
        "Notch → Homomorfik sırası: log(I) doğrusal olmadığı için önce ızgarayı silmek düz ızgarada Tol-F1'i 0.92 → 0.98'e taşır.",
        "Her çalıştırmada ara değerler (FFT tepeleri, Otsu eşikleri, bileşen sayıları, süreler) sayısal iz (trace) olarak kaydedilir.",
    ], border_color=GOOD)

    # SLAYT 4: AÇIK MATEMATİK VE DOĞRULAMA (~35 sn)
    s4 = new_slide(
        prs,
        eyebrow="03 • Şeffaf Hesaplama",
        title="Kara Kutu Yok: src/npfft.py & src/npimg.py",
        note="[1:40 - 2:15] Projenin kalbi olan FFT dahil hiçbir görüntü işleme fonksiyonu hazır alınmadı. "
             "npfft.py içinde 2'nin kuvvetleri için Cooley–Tukey radix-2, keyfi boyutlar için Bluestein yazdık; "
             "np.fft ile bağıl hata 9.5e-16. npimg.py içinde Gabor, Sato, morfoloji, union-find ve Zhang–Suen "
             "iskelet yer alıyor. 24 otomatik testle hem yasaklı import koruması hem sayısal eşdeğerlik kanıtlı.",
        num="4 / 8",
    )
    add_card(s4, 0.7, 1.55, 5.8, 5.2, "Açık Fourier Çekirdeği (src/npfft.py)", [
        "Cooley–Tukey radix-2 (N = 2ᵖ): bit-ters sıralama + vektörize kelebek.",
        "Bluestein (chirp-z): keyfi boyutlar için konvolüsyon tabanlı DFT.",
        "512×512 2B FFT: ~102 ms, np.fft ile bağıl hata 9.5 × 10⁻¹⁶.",
        "fftshift, ifftshift, fftfreq tamamen açık olarak implemente edildi.",
    ], border_color=ACCENT)
    add_card(s4, 6.8, 1.55, 5.8, 5.2, "Saf NumPy Temelleri & Test Koruması", [
        "src/npimg.py: Gabor, blok korelasyon, Sato Hessian, morfoloji, medyan.",
        "Vektörize union-find bağlı bileşen + kovaryans elips + Zhang–Suen iskelet.",
        "tests/test_no_blackbox.py: cv2, skimage, scipy, np.fft importunu engeller.",
        "24 / 24 pytest testi: referans kütüphanelerle birebir sayısal doğrulama.",
    ], border_color=GOOD)

    # SLAYT 5: 8 ADIMLI GÖRSEL PANEL (~30 sn)
    s5 = new_slide(
        prs,
        eyebrow="04 • Görsel Akış",
        title="8 Adımlı Şeffaf Analiz Çıktısı (seed = 42)",
        note="[2:15 - 2:45] Burada 512x512 sentetik bir numunenin 8 adımını görüyoruz. 3. ve 4. karede "
             "ızgara tepeleri frekans alanında yakalanıp bastırılıyor. 5. karede ızgara tamamen kayboluyor, "
             "6'da parlama dengeleniyor, 7'de Gabor+Sato çizikleri parlatıyor ve 8'de Tol-F1 0.98 ile tespit tamamlanıyor.",
        num="5 / 8",
    )
    s5.shapes.add_picture(str(ROOT / "assets" / "analiz_paneli.jpg"), Inches(0.85), Inches(1.4), width=Inches(11.6))

    # SLAYT 6: DENEYSEL SONUÇLAR VE ABLASYON (~45 sn)
    s6 = new_slide(
        prs,
        eyebrow="05 • Deneysel Bulgular & Ablasyon",
        title="Sayısal Sonuçlar ve Her Adımın Katkısı (Test Tohumları 1000+)",
        note="[2:45 - 3:30] Tüm skorlar ayarda hiç kullanılmamış ayrı test tohumlarında ölçüldü. Düz ızgarada "
             "ilk sürüm 0.59 iken hibrit hattımız 0.981 Tol-F1 ve 0.641 IoU aldı. Sağdaki ablasyon grafiği "
             "her adımın gerekliliğini kanıtlıyor: 45°'de yerel CFAR kapatılınca skor 0.968'den 0.786'ya, "
             "Moisan PSD kapatılınca 0.881'e düşüyor.",
        num="6 / 8",
    )
    add_card(s6, 0.7, 1.55, 4.7, 5.2, "20 Test Numunesi & Çoklu Açı", [
        "0° Legacy (ilk sürüm): Tol-F1 0.593, IoU 0.262",
        "0° Yalnız Gabor: Tol-F1 0.972, IoU 0.634",
        "0° Hibrit (Gabor+Sato): Tol-F1 0.981, IoU 0.641",
        "Çoklu Açı (Hybrid): 0°=0.971 | 12°=0.874 | 30°=0.942 | 45°=0.966",
        "Ablasyon: CFAR yok → −18.2 puan, PSD yok → −8.7 puan (45°).",
    ], border_color=GOOD)
    s6.shapes.add_picture(str(ROOT / "assets" / "ablation_chart.png"), Inches(5.6), Inches(1.55), width=Inches(7.15))

    # SLAYT 7: GÜRÜLTÜ DAYANIKLILIĞI & PERFORMANS (~35 sn)
    s7 = new_slide(
        prs,
        eyebrow="06 • Dayanıklılık & Performans",
        title="Gürültü Analizi ve Saf NumPy Adım Süreleri",
        note="[3:30 - 4:05] Sol grafikte ilginç bir mühendislik bulgusu var: normal gürültüde (sigma<=6) "
             "Hybrid ve Gabor 0.97-0.99 bandında. Aşırı gürültüde (sigma=10) Sato 2. türevden ötürü gürültüyü "
             "büyütürken Gabor 0.949'da sağlam kalıyor; bu yüzden yüksek ISO çekimlerde Gabor preseti seçilebiliyor. "
             "Sağda 512x512 görüntüde ortalama 3.58 saniye süre dağılımı görülüyor.",
        num="7 / 8",
    )
    s7.shapes.add_picture(str(ROOT / "assets" / "noise_robustness.png"), Inches(0.65), Inches(1.6), width=Inches(5.9))
    s7.shapes.add_picture(str(ROOT / "assets" / "timing_breakdown.png"), Inches(6.75), Inches(1.95), width=Inches(6.0))
    tb = s7.shapes.add_textbox(Inches(0.65), Inches(5.85), Inches(12.0), Inches(1.0))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Bulgu: Normal çekimde Hybrid (0.981), aşırı gürültülü (σ=10) çekimde Gabor (0.949) üstündür. Açık FFT + Notch toplam sürenin yalnızca %12.2'sidir (437 ms)."
    p.font.size = Pt(13.5); p.font.color.rgb = WARN

    # SLAYT 8: CANLI DEMO & KAPANIŞ (~55 sn)
    s8 = new_slide(
        prs,
        eyebrow="07 • Canlı Demo & Kapanış",
        title="Web Uygulaması, Mobil PWA ve Canlı Gösterim",
        note="[4:05 - 5:00] Şimdi baslat.bat ile canlı uygulamayı göstereceğim: girişteki Önce/Sonra vitrini, "
             "45° açılı demo, FFT tepe haritası, her adımda </> Kod inceleyici, PASS/WARN/FAIL kararı ve "
             "mobil kamera + kırpma desteği. Sınırlamalarımız sentetik veri odağı; gelecek adımda gerçek "
             "etiketli ekran fotoğrafları ve bulut HTTPS yayını hedefliyoruz. Teşekkürler, sorularınızı alabilirim.",
        num="8 / 8",
    )
    add_card(s8, 0.7, 1.55, 6.0, 5.2, "Ürünleştirme Özellikleri", [
        "FastAPI + Mobil PWA (baslat.bat ile tek tık başlatma + Wi-Fi QR).",
        "Canlı kamera vizörü + ekran çerçevesini kesmek için ROI kırpma.",
        "Önce/Sonra kaydırıcı, FFT tepe halkaları ve canlı parametre ayarı.",
        "Her adımda </> Kod & Formül inceleyici, toplu analiz (CSV) & PDF rapor.",
        "Docker & render.yaml ile ücretsiz HTTPS bulut yayınına hazır.",
    ], border_color=ACCENT)
    add_card(s8, 6.95, 1.55, 5.7, 5.2, "Sınırlamalar & Gelecek Çalışmalar", [
        "Nicel testler sentetik veride; gerçek kamera veri seti ile saha doğrulaması planlanıyor.",
        "Izgaraya tam paralel çok uzun çizikler notch filtresinde kısmen zayıflayabilir.",
        "Gelecek: Çizik derinlik/şiddet tahmini ve tam çevrimdışı bulut PWA.",
        "",
        "Dinlediğiniz için teşekkürler — Canlı Demo & Sorular!",
    ], border_color=GOOD)

    prs.save(str(OUT_PATH))
    print(f"PowerPoint sunumu olusturuldu: {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
