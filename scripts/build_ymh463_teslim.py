"""YMH463 ders teslim kurallarina birebir uygun 3 resmi teslim dosyasini uretir:
  1) 230541048_YMH463_Kodlar.zip  (Kodlar + README.md; veri setinin kendisi ve teslim PDF/PPTX dosyalari HARIC)
  2) 230541048_YMH463_Rapor.pdf   (Makale formatinda A4 PDF rapor)
  3) 230541048_YMH463_Sunum.pdf   (5 dakikalik 9 slaytlik sunumun PDF formati - PowerPoint degil!)

Dosyalar hem `teslim/` altina hem de kullanicinin kolayca yukleyebilmesi icin `Downloads/` klasorune kopyalanir.
"""
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TESLIM_DIR = ROOT / "teslim"
AUTHOR_PATH = ROOT / "docs" / "yazar_bilgisi.json"

# Kod paketinden HARIC tutulacak klasor/dosya on-ekleri (veri setinin kendisi kesinlikle girmeyecek!)
EXCLUDED_PREFIXES = (
    ".git/",
    ".venv/",
    "venv/",
    "__pycache__/",
    ".pytest_cache/",
    ".vscode/",
    ".idea/",
    "data/real_phone_screen/",
    "data/raw/",
    "data/processed/",
    "teslim/",
)
EXCLUDED_NAMES = {"Thumbs.db", ".DS_Store"}


def _export_pptx_to_pdf(pptx_path: Path, pdf_path: Path) -> None:
    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        "$app = New-Object -ComObject PowerPoint.Application; "
        "try { "
        f"$pres = $app.Presentations.Open('{pptx_path.resolve()}', $true, $false, $false); "
        f"$pres.SaveAs('{pdf_path.resolve()}', 32); "
        "$pres.Close() "
        "} finally { $app.Quit() }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)


def _build_code_zip(zip_path: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if path.name in EXCLUDED_NAMES or path.suffix in (".pyc", ".pyo"):
                continue
            if "__pycache__/" in rel:
                continue
            if rel in ("data/raw/.gitkeep", "data/processed/.gitkeep"):
                zf.write(path, rel)
                count += 1
                continue
            if any(rel.startswith(p) for p in EXCLUDED_PREFIXES):
                continue
            zf.write(path, rel)
            count += 1
    return count


def main():
    TESLIM_DIR.mkdir(parents=True, exist_ok=True)
    auth = json.loads(AUTHOR_PATH.read_text(encoding="utf-8"))
    ogr_no = auth["okul_numarasi"].strip()
    assert ogr_no.isdigit(), f"Gecersiz ogrenci numarasi: {ogr_no}"

    kod_name = f"{ogr_no}_YMH463_Kodlar.zip"
    rapor_name = f"{ogr_no}_YMH463_Rapor.pdf"
    sunum_name = f"{ogr_no}_YMH463_Sunum.pdf"

    kod_out = TESLIM_DIR / kod_name
    rapor_out = TESLIM_DIR / rapor_name
    sunum_out = TESLIM_DIR / sunum_name

    # 1) Rapor PDF
    src_rapor = TESLIM_DIR / "Makale_Raporu.pdf"
    if not src_rapor.exists():
        raise FileNotFoundError("Once scripts.build_report_pdf calistirilmalidir.")
    shutil.copy2(src_rapor, rapor_out)

    # 2) Sunum PDF (PowerPoint -> PDF, ppSaveAsPDF = 32)
    src_pptx = TESLIM_DIR / "Sunum_5dk.pptx"
    if not src_pptx.exists():
        raise FileNotFoundError("Once scripts.build_pptx calistirilmalidir.")
    _export_pptx_to_pdf(src_pptx, sunum_out)

    # 3) Kodlar ZIP (veri seti HARIC, README.md DAHIL)
    n_files = _build_code_zip(kod_out)

    # Kullanicinin PC'de hemen bulabilmesi icin Downloads klasorune de kopyala
    dl_dir = Path.home() / "Downloads"
    copied_dl = False
    if dl_dir.exists():
        for f in (kod_out, rapor_out, sunum_out):
            shutil.copy2(f, dl_dir / f.name)
        copied_dl = True

    for f in (kod_out, rapor_out, sunum_out):
        print(f"HAZIR: {f} ({f.stat().st_size / 1024:.1f} KB)")
    print(f"Kodlar.zip icindeki dosya sayisi: {n_files} (veri seti dahil degil)")
    if copied_dl:
        print(f"Ayrica İndirilenler klasorune kopyalandi: {dl_dir}")


if __name__ == "__main__":
    main()
