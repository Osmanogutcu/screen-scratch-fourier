"""Gercek telefon ekrani yuzey cizigi veri seti (Phone_Screen / MSD) deney betigi.

Kalibrasyon yalnizca `split="val"` (10 goruntu) uzerinde yapilmistir. Bu betik hic dokunulmamis
ayri `split="test"` (20 gercek 512x512 cizik goruntusu) ve `split="clean_test"` (10 gercek 256x256
kusursuz kamera blogu) uzerinde su deneyleri calistirir:
  1. Ham gercek telefon ekrani goruntuleri: Legacy vs Yalniz Gabor vs Onerilen Hibrit (Gabor+Sato)
     + Saf Otsu (MAD tabansiz) karsilastirmasi ve eslesik t-testi.
  2. Kusursuz gercek kamera bloklari (clean_test): Cizik-kaniti kapisi + MAD tabani acik vs kapali
     yanlis alarm (PASS / WARN / FAIL) testi.
  3. Aktif ekran simülasyonu (gercek goruntu + 0° ve 45° periyodik piksel izgarasi + moire):
     FFT Centik Kapali vs Onerilen Tam Fourier Hatti (Moisan PSD + Acik 2B FFT + Centik).
  4. Makale (acik tema) ve sunum/README (koyu tema) gorsellerini uretir.
"""
from dataclasses import replace
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import npimg
from src.evaluator import (
    analyze_damage,
    classify_quality,
    compute_academic_metrics,
    compute_tolerance_metrics,
)
from src.pipeline import make_real_config, run_pipeline
from src.real_dataset import add_optical_subpixel_grid
from src.visualize import annotate_fft_peaks, error_overlay

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "real_phone_screen"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "docs" / "report_figs"
ASSETS_DIR = ROOT / "assets"


def _load_item(item: dict) -> tuple[np.ndarray, np.ndarray]:
    im = np.asarray(Image.open(DATA_DIR / item["image"]).convert("L"))
    gt = (np.asarray(Image.open(DATA_DIR / item["mask"])) > 0).astype(np.uint8) * 255
    return im, gt


def _eval_one(im: np.ndarray, gt: np.ndarray, cfg) -> tuple[dict, dict]:
    out = run_pipeline(im, cfg)
    acad = compute_academic_metrics(out["mask"], gt)
    tol2 = compute_tolerance_metrics(out["mask"], gt, tol=2.0)
    tol5 = compute_tolerance_metrics(out["mask"], gt, tol=5.0)
    row = {
        "IoU": acad["IoU"],
        "Precision": acad["Precision"],
        "Recall": acad["Recall"],
        "F1_Score": acad["F1_Score"],
        "Tol_F1_2px": tol2["Tol_F1"],
        "Tol_Precision_2px": tol2["Tol_Precision"],
        "Tol_Recall_2px": tol2["Tol_Recall"],
        "Tol_F1_5px": tol5["Tol_F1"],
        "Tol_Precision_5px": tol5["Tol_Precision"],
        "Tol_Recall_5px": tol5["Tol_Recall"],
        "time_s": float(out["timings"]["total"]),
        "evidence_contrast": float(out["trace"]["evidence_contrast"] or 0.0),
    }
    return row, out


def _agg_rows(rows: list[dict]) -> dict:
    keys = (
        "IoU", "F1_Score",
        "Tol_F1_2px", "Tol_Precision_2px", "Tol_Recall_2px",
        "Tol_F1_5px", "Tol_Precision_5px", "Tol_Recall_5px",
        "time_s",
    )
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = [round(float(vals.mean()), 4), round(float(vals.std()), 4)]
    return out


def _paired_stats(rows_a: list[dict], rows_b: list[dict], key: str) -> dict:
    d = np.array([a[key] - b[key] for a, b in zip(rows_a, rows_b)], dtype=np.float64)
    n = len(d)
    sd = float(d.std(ddof=1))
    t_val = float(d.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0
    return {
        "n": n,
        "mean": round(float(d.mean()), 4),
        "std": round(sd, 4),
        "t": round(t_val, 2),
        "wins": int((d > 1e-6).sum()),
        "losses": int((d < -1e-6).sum()),
    }


def _boost_dark_field(gray: np.ndarray) -> np.ndarray:
    """Karanlik alan goruntusunu insan gozuyle inceleme icin yuzdelik dilimle [0, 255]'e acar."""
    lo, hi = np.percentile(gray, [5.0, 99.7])
    if hi <= lo:
        return gray
    return np.clip((gray.astype(np.float64) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _save_figures(sample_raw: tuple, sample_grid: tuple) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    sid_r, im_r, gt_r, out_r, row_r = sample_raw[:5]
    sid_g, im_g, gt_g, out_g_on, row_g_on, out_g_off, row_g_off = sample_grid

    vis_r = _boost_dark_field(im_r)
    ov_r = error_overlay(vis_r, out_r["mask"], gt_r)
    mag_g = annotate_fft_peaks(npimg.normalize_minmax(out_g_on["magnitude"]), out_g_on["peaks"])
    ov_g_on = error_overlay(_boost_dark_field(out_g_on["notched"]), out_g_on["mask"], gt_g)

    for dark in (False, True):
        bg = "#070b14" if dark else "white"
        fg = "#f1f5f9" if dark else "#111827"
        plt.rcParams.update({"font.family": "sans-serif" if dark else "serif", "font.size": 9.0})
        fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.6), facecolor=bg)

        panels = [
            (axes[0, 0], vis_r, "gray", f"(a) Gerçek Kamera ({sid_r})"),
            (axes[0, 1], gt_r, "gray", "(b) İnsan Etiketi (Ground Truth)"),
            (axes[0, 2], out_r["enhanced"], "inferno", "(c) Gabor + Sato + CFAR Yanıtı"),
            (axes[0, 3], ov_r, None, f"(d) Hibrit Sonuç (Tol-F1₅={row_r['Tol_F1_5px']:.3f})"),
            (axes[1, 0], im_g, "gray", f"(e) Gerçek + 45° Izgara ({sid_g})"),
            (axes[1, 1], mag_g, None, f"(f) 2B FFT + Tepeler ({out_g_on['trace']['n_peaks']} tepe)"),
            (axes[1, 2], _boost_dark_field(out_g_on["notched"]), "gray", "(g) IFFT (Izgara Bastırıldı)"),
            (axes[1, 3], ov_g_on, None,
             f"(h) Çentik Açık {row_g_on['Tol_F1_5px']:.3f} (Kapalı {row_g_off['Tol_F1_5px']:.3f})"),
        ]
        for ax, arr, cmap, title in panels:
            if cmap:
                ax.imshow(arr, cmap=cmap)
            else:
                ax.imshow(arr)
            ax.set_title(title, fontsize=8.8, fontweight="bold", color=fg)
            ax.axis("off")

        plt.tight_layout()
        target = (ASSETS_DIR / "real_dataset_results.png") if dark else (FIG_DIR / "fig7_real.png")
        plt.savefig(target, dpi=175, facecolor=bg)
        plt.close(fig)


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_items = [x for x in manifest["items"] if x["split"] == "val"]
    test_items = [x for x in manifest["items"] if x["split"] == "test"]
    clean_items = [x for x in manifest["items"] if x["split"] == "clean_test"]

    print(f"Gercek veri seti yuklendi: val={len(val_items)}, test={len(test_items)}, clean_test={len(clean_items)}")

    # 1. Ham gercek telefon ekrani goruntuleri (20 test goruntusu)
    cfg_map = {
        "legacy": make_real_config("legacy"),
        "gabor": make_real_config("gabor"),
        "hybrid": make_real_config("hybrid"),
        "hybrid_pure_otsu": replace(
            make_real_config("hybrid"), bg_low_sigma=0.0, bg_high_sigma=0.0, min_evidence_contrast=0.0
        ),
    }
    per_method_rows: dict[str, list[dict]] = {k: [] for k in cfg_map}
    best_raw_sample = None

    for idx, item in enumerate(test_items, 1):
        im, gt = _load_item(item)
        for name, cfg in cfg_map.items():
            row, out = _eval_one(im, gt, cfg)
            row["id"] = item["id"]
            per_method_rows[name].append(row)
            if name == "hybrid":
                ys, xs = np.nonzero(gt > 0)
                cy, cx = (float(ys.mean()), float(xs.mean())) if len(xs) else (0.0, 0.0)
                interior = 55.0 <= cx <= 457.0 and 55.0 <= cy <= 457.0
                score_fig = row["Tol_F1_5px"] + (0.15 if interior else 0.0)
                if best_raw_sample is None or score_fig > best_raw_sample[5]:
                    best_raw_sample = (item["id"], im, gt, out, row, score_fig)
        print(
            f"  [{idx:02d}/{len(test_items)}] {item['id']}: "
            f"Legacy={per_method_rows['legacy'][-1]['Tol_F1_5px']:.3f} | "
            f"Gabor={per_method_rows['gabor'][-1]['Tol_F1_5px']:.3f} | "
            f"Hybrid={per_method_rows['hybrid'][-1]['Tol_F1_5px']:.3f}"
        )

    raw_summary = {name: _agg_rows(rows) for name, rows in per_method_rows.items()}
    paired_5px = _paired_stats(per_method_rows["hybrid"], per_method_rows["gabor"], "Tol_F1_5px")
    paired_2px = _paired_stats(per_method_rows["hybrid"], per_method_rows["gabor"], "Tol_F1_2px")
    ev_vals = [r["evidence_contrast"] for r in per_method_rows["hybrid"]]

    # 2. Kusursuz gercek kamera bloklari (10 clean_test goruntusu)
    cfg_on = make_real_config("hybrid")
    cfg_off = replace(cfg_on, bg_low_sigma=0.0, bg_high_sigma=0.0, min_evidence_contrast=0.0)
    clean_on = {"PASS": 0, "WARN": 0, "FAIL": 0}
    clean_off = {"PASS": 0, "WARN": 0, "FAIL": 0}
    clean_ev_off = []
    for item in clean_items:
        im, _ = _load_item(item)
        out_on = run_pipeline(im, cfg_on)
        st_on = classify_quality(analyze_damage(out_on["mask"], out_on["skeleton"]))["status"]
        clean_on[st_on] += 1

        out_off = run_pipeline(im, cfg_off)
        st_off = classify_quality(analyze_damage(out_off["mask"], out_off["skeleton"]))["status"]
        clean_off[st_off] += 1
        from src.segmenter import max_component_contrast
        clean_ev_off.append(max_component_contrast(out_off["mask"], out_off["notched"], polarity="bright"))

    # 3. Gercek telefon ekrani goruntuleri + periyodik piksel izgarasi & moire (0° ve 45°)
    cfg_notch_on = make_real_config("hybrid")
    cfg_notch_off = replace(cfg_notch_on, peak_k_sigma=999.0, peak_threshold_ratio=2.0)
    grid_summary = {}
    best_grid_sample = None

    for ang in (0.0, 45.0):
        rows_on, rows_off = [], []
        for item in test_items:
            im, gt = _load_item(item)
            im_grid = add_optical_subpixel_grid(im, grid_angle=ang)
            r_on, out_on = _eval_one(im_grid, gt, cfg_notch_on)
            r_off, out_off = _eval_one(im_grid, gt, cfg_notch_off)
            rows_on.append(r_on)
            rows_off.append(r_off)
            if ang == 45.0:
                gain = r_on["Tol_F1_5px"] - r_off["Tol_F1_5px"]
                if best_grid_sample is None or gain > (best_grid_sample[4]["Tol_F1_5px"] - best_grid_sample[6]["Tol_F1_5px"]):
                    best_grid_sample = (item["id"], im_grid, gt, out_on, r_on, out_off, r_off)
        grid_summary[str(int(ang))] = {
            "notch_off": _agg_rows(rows_off),
            "notch_on": _agg_rows(rows_on),
        }
        print(
            f"  Izgarali gercek ({int(ang)}°): Centik Kapali Tol5={grid_summary[str(int(ang))]['notch_off']['Tol_F1_5px'][0]:.3f} -> "
            f"Centik Acik Tol5={grid_summary[str(int(ang))]['notch_on']['Tol_F1_5px'][0]:.3f}"
        )

    _save_figures(best_raw_sample, best_grid_sample)

    summary = {
        "dataset_name": manifest["dataset_name"],
        "source_repo": manifest["source_repo"],
        "primary_citation": manifest["primary_citation"],
        "n_val": len(val_items),
        "n_test": len(test_items),
        "n_clean_test": len(clean_items),
        "calibration": {
            "polarity": "bright",
            "bg_low_sigma": 2.5,
            "bg_high_sigma": 4.5,
            "min_evidence_contrast": 1.0,
        },
        "raw_test": raw_summary,
        "paired_hybrid_vs_gabor": {
            "Tol_F1_5px": paired_5px,
            "Tol_F1_2px": paired_2px,
        },
        "clean_test": {
            "n": len(clean_items),
            "adapted_on": clean_on,
            "pure_otsu_off": clean_off,
            "clean_max_contrast": round(float(max(clean_ev_off) if clean_ev_off else 0.0), 2),
            "scratch_min_contrast": round(float(min(ev_vals) if ev_vals else 0.0), 2),
            "scratch_max_contrast": round(float(max(ev_vals) if ev_vals else 0.0), 2),
        },
        "gridded_test": grid_summary,
        "per_image_hybrid": per_method_rows["hybrid"],
    }
    out_json = PROC_DIR / "real_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {out_json}")


if __name__ == "__main__":
    main()
