"""Gercek telefon ekrani cizik veri seti indirici ve on-isleyici (Phone_Screen / MSD).

Kaynak:
  - KLIVIS/SAM-IVD `Datasets/phone_screen512x512_ade` (512x512 fabrika telefon ekrani bloklari)
  - Temel veri seti: J. Zhang vd., "FDSNeT: An Accurate Real-Time Surface Defect Segmentation
    Network," IEEE ICASSP, 2022 (Mobile Phone Screen Surface Defect Dataset - MSD).

Bu betik:
  1. Yalnizca Sinif 2 (Scratch / Cizik) etiketi iceren, telefon dis cerceve yansimasi bulunmayan
     (ic ekran yuzeyi, ROI kirpma sonrasi esdegeri) ve artirilmis kopyalardan arindirilmis
     (benzersiz alan + dusuk goruntu benzerligi) 30 gercek 512x512 goruntuyu secer:
       - 10 dogrulama/kalibrasyon goruntusu (`split="val"`)
       - 20 ayri tutulan test goruntusu (`split="test"`)
  2. Ayrica gercek kamera arka planindan kusursuz (etiketten >=32 px uzak) 10 adet 256x256
     temiz ekran blogu (`split="clean_test"`) cikarir (yanlis alarm testi icin).
  3. Tum goruntuleri, ikili Ground Truth maskelerini (0/255 PNG) ve SHA-256 dogrulama ozetlerini
     `data/real_phone_screen/` altina kaydeder.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

from src import npimg

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "real_phone_screen"
TREE_URL = "https://api.github.com/repos/KLIVIS/SAM-IVD/git/trees/main?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/KLIVIS/SAM-IVD/main/Datasets/phone_screen512x512_ade"


def _get_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "screen-scratch-fourier/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


def _list_candidates() -> list[tuple[str, str]]:
    tree = json.loads(_get_bytes(TREE_URL).decode("utf-8"))["tree"]
    prefix = "Datasets/phone_screen512x512_ade/annotations/"
    out = []
    for item in tree:
        p = item.get("path", "")
        if p.startswith(prefix) and p.endswith(".png"):
            rest = p[len(prefix):]  # validation/10001.png veya training/...
            subset, fname = rest.split("/", 1)
            out.append((subset, fname[:-4]))
    # once validation, sonra training (deterministik sira)
    out.sort(key=lambda x: (0 if x[0] == "validation" else 1, x[1]))
    return out


def _inspect_one(item: tuple[str, str]):
    subset, stem = item
    try:
        gt_raw = _get_bytes(f"{RAW_BASE}/annotations/{subset}/{stem}.png")
        gt = np.asarray(Image.open(io.BytesIO(gt_raw)))
        u = set(np.unique(gt).tolist())
        if u != {0, 2}:
            return None
        m = gt == 2
        area = int(m.sum())
        if area < 180 or area > 12000:
            return None
        im_raw = _get_bytes(f"{RAW_BASE}/images/{subset}/{stem}.jpg")
        im = np.asarray(Image.open(io.BytesIO(im_raw)).convert("L"))
        # Dis kasa/cerceve parlak yansimasi iceren kenar bloklarini ele
        if int(((im > 120) & (~m)).sum()) > 30:
            return None
        labels, n = npimg.connected_components(m, 8)
        maj, mn = npimg.region_axes(labels, n)
        elong = float(np.max(maj / np.maximum(mn, 1.0))) if n else 0.0
        if elong < 4.5:
            return None
        p95 = float(np.percentile(im[m], 95))
        bg = float(np.median(im[~m]))
        if p95 - bg < 3.0:
            return None
        return {
            "subset": subset,
            "stem": stem,
            "area": area,
            "elongation": round(elong, 2),
            "bg_median": round(bg, 2),
            "scratch_p95": round(p95, 2),
            "im": im,
            "im_raw": im_raw,
            "mask": (m.astype(np.uint8) * 255),
        }
    except Exception:
        return None


def main(target_scratches: int = 30, target_clean: int = 10):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "images"
    msk_dir = OUT_DIR / "masks"
    img_dir.mkdir(exist_ok=True)
    msk_dir.mkdir(exist_ok=True)

    cands = _list_candidates()
    print(f"Toplam aday blok: {len(cands)} (validation + training)")

    selected = []
    vecs = []
    areas = []

    # 200'luk gruplar halinde paralel tara, 30 benzersiz ornege ulasinca dur
    batch_size = 200
    for start in range(0, len(cands), batch_size):
        batch = cands[start:start + batch_size]
        with ThreadPoolExecutor(max_workers=24) as ex:
            results = [r for r in ex.map(_inspect_one, batch) if r is not None]
        for r in results:
            im = r["im"]
            v = im[::16, ::16].ravel().astype(np.float64)
            v = (v - v.mean()) / (np.linalg.norm(v - v.mean()) + 1e-8)
            if any(abs(r["area"] - a) <= 5 for a in areas) or any(abs(float(v @ u)) > 0.88 for u in vecs):
                continue
            areas.append(r["area"])
            vecs.append(v)
            selected.append(r)
            if len(selected) >= target_scratches:
                break
        print(f"  Taranan: {min(start + batch_size, len(cands))} -> secilen benzersiz cizik: {len(selected)}")
        if len(selected) >= target_scratches:
            break

    if len(selected) < target_scratches:
        raise RuntimeError(f"Yeterli benzersiz ornek bulunamadi: {len(selected)} < {target_scratches}")

    manifest_items = []
    clean_patches = []
    se_margin = npimg.rect_se(49, 49)

    for idx, r in enumerate(selected):
        split = "val" if idx < 10 else "test"
        sample_id = f"real_{idx + 1:02d}_{r['stem']}"
        img_path = img_dir / f"{sample_id}.jpg"
        msk_path = msk_dir / f"{sample_id}.png"
        img_path.write_bytes(r["im_raw"])
        Image.fromarray(r["mask"]).save(msk_path)

        manifest_items.append({
            "id": sample_id,
            "source_subset": r["subset"],
            "source_id": r["stem"],
            "split": split,
            "defect_class": "scratch",
            "gt_pixels": r["area"],
            "max_elongation": r["elongation"],
            "bg_median": r["bg_median"],
            "scratch_p95": r["scratch_p95"],
            "image": f"images/{sample_id}.jpg",
            "mask": f"masks/{sample_id}.png",
            "sha256_image": hashlib.sha256(r["im_raw"]).hexdigest(),
        })

        # Kusurdan >=24 px uzak tamamen temiz 256x256 gercek kamera bolgelerini yalnizca test goruntulerinden topla
        if split == "test" and len(clean_patches) < target_clean:
            forbidden = npimg.dilate(r["mask"] > 0, se_margin)
            boxes = (("tl", 0, 0), ("tr", 0, 256), ("bl", 256, 0), ("br", 256, 256), ("mid", 128, 128))
            for qname, r0, c0 in boxes:
                if not forbidden[r0:r0 + 256, c0:c0 + 256].any():
                    patch = r["im"][r0:r0 + 256, c0:c0 + 256]
                    if float(patch.std()) > 0.3:
                        clean_patches.append((f"clean_{len(clean_patches) + 1:02d}_{r['stem']}_{qname}", patch, r["stem"]))
                        break

    for cid, patch, src_id in clean_patches[:target_clean]:
        c_img_path = img_dir / f"{cid}.png"
        c_msk_path = msk_dir / f"{cid}.png"
        Image.fromarray(patch).save(c_img_path)
        Image.fromarray(np.zeros_like(patch, dtype=np.uint8)).save(c_msk_path)
        manifest_items.append({
            "id": cid,
            "source_subset": "clean_quadrant_test",
            "source_id": src_id,
            "split": "clean_test",
            "defect_class": "none",
            "gt_pixels": 0,
            "image": f"images/{cid}.png",
            "mask": f"masks/{cid}.png",
            "sha256_image": hashlib.sha256(c_img_path.read_bytes()).hexdigest(),
        })

    manifest = {
        "dataset_name": "Phone_Screen / MSD Real Mobile Screen Scratch Benchmark",
        "source_repo": "https://github.com/KLIVIS/SAM-IVD (Datasets/phone_screen512x512_ade)",
        "primary_citation": "J. Zhang, R. Ding, M. Ban, and T. Guo, 'FDSNeT: An Accurate Real-Time Surface Defect Segmentation Network,' IEEE ICASSP, pp. 3803-3807, 2022.",
        "n_val_scratch": sum(1 for x in manifest_items if x["split"] == "val"),
        "n_test_scratch": sum(1 for x in manifest_items if x["split"] == "test"),
        "n_clean_test": sum(1 for x in manifest_items if x["split"] == "clean_test"),
        "items": manifest_items,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Tamamlandi: {OUT_DIR} -> val={manifest['n_val_scratch']}, test={manifest['n_test_scratch']}, clean={manifest['n_clean_test']}")


if __name__ == "__main__":
    main()
