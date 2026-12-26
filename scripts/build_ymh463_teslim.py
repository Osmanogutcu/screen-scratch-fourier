"""YMH463 ders teslim kurallarina birebir uygun 3 resmi teslim dosyasini uretir:
  1) 230541048_YMH463_Kodlar.zip  (YALNIZCA proje kodlari + README.md; veri seti, rapor gorselleri, fontlar ve dokumanlar HARIC)
  2) 230541048_YMH463_Rapor.pdf   (Makale formatinda A4 PDF rapor)
  3) 230541048_YMH463_Sunum.pdf   (5 dakikalik 9 slaytlik sunumun PDF formati - PowerPoint degil!)

Dosyalar hem `teslim/` altina hem de kullanicinin kolayca yukleyebilmesi icin `Downloads/` klasorune kopyalanir.
"""
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TESLIM_DIR = ROOT / "teslim"
AUTHOR_PATH = ROOT / "docs" / "yazar_bilgisi.json"

# Kodlar.zip icine YALNIZCA calisan kaynak kodlar ve README.md dahil edilir (beyaz liste):
ALLOWED_TOP_FILES = {
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "baslat.bat",
    "main.py",
    "benchmark.py",
    "tune.py",
    "experiments.py",
    "experiments_extra.py",
    "experiments_real.py",
}
ALLOWED_DIRS = (
    "src/",
    "app/",
    "tests/",
)
ALLOWED_EXTRA_FILES = {
    "scripts/download_real_dataset.py",
}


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


def _clean_readme_for_code_zip(readme_text: str) -> str:
    """Kod ZIP'inde assets/ ve docs/ klasorleri yer almadigi icin kirik gorsel satirlarini temizler."""
    lines = [ln for ln in readme_text.splitlines() if not re.match(r"^\s*!\[.*\]\((assets|docs)/.*\)\s*$", ln)]
    text = "\n".join(lines) + "\n"
    text = re.sub(r"\[docs/([^\]]+)\]\(docs/[^)]+\)", r"`docs/\1` (GitHub deposunda mevcuttur)", text)
    return text


def _build_code_zip(zip_path: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if "__pycache__/" in rel or path.suffix in (".pyc", ".pyo"):
                continue
            if path.name in ("Thumbs.db", ".DS_Store"):
                continue

            allowed = (
                rel in ALLOWED_TOP_FILES
                or rel in ALLOWED_EXTRA_FILES
                or any(rel.startswith(d) for d in ALLOWED_DIRS)
            )
            if not allowed:
                continue

            if rel == "README.md":
                cleaned = _clean_readme_for_code_zip(path.read_text(encoding="utf-8"))
                zf.writestr("README.md", cleaned.encode("utf-8"))
            else:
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

    # 3) Kodlar ZIP (YALNIZCA kod + README.md; veri seti, rapor, sunum ve gorseller HARIC)
    n_files = _build_code_zip(kod_out)

    dl_dir = Path.home() / "Downloads"
    copied_dl = False
    if dl_dir.exists():
        for f in (kod_out, rapor_out, sunum_out):
            shutil.copy2(f, dl_dir / f.name)
        copied_dl = True

    for f in (kod_out, rapor_out, sunum_out):
        print(f"HAZIR: {f} ({f.stat().st_size / 1024:.1f} KB)")
    print(f"Kodlar.zip icindeki dosya sayisi: {n_files} (yalnizca kod + README.md)")
    if copied_dl:
        print(f"Ayrica İndirilenler klasorune kopyalandi: {dl_dir}")


if __name__ == "__main__":
    main()
