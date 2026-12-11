import argparse
import json
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import npimg
from src.synthetic import generate_screen_sample
from src.pipeline import PRESETS, run_pipeline
from src.evaluator import compute_academic_metrics, compute_tolerance_metrics, analyze_damage, classify_quality
from src.visualize import error_overlay


def save_panel(out: dict, gt, metrics: dict, path: str, preset: str, notch_first: bool = True):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    if notch_first:
        step5 = (out["notched"], "gray", "5. IFFT (Izgara Temizlendi)")
        step6 = (out["homomorphic"], "gray", "6. Homomorfik Duzeltme")
    else:
        step5 = (out["homomorphic"], "gray", "5. Homomorfik Duzeltme")
        step6 = (out["restored"], "gray", "6. IFFT (Izgara Temizlendi)")

    panels = [
        (out["gray"], "gray", "1. Ham Goruntu"),
        (gt if gt is not None else np.zeros_like(out["gray"]), "gray", "2. Ground Truth" if gt is not None else "2. (GT yok)"),
        (out["magnitude"], "gray", "3. FFT Genlik Spektrumu"),
        (out["notch_mask"], "gray", f"4. Notch Maskesi ({len(out['peaks'])} tepe)"),
        step5,
        step6,
        (out["enhanced"], "inferno", f"7. Iyilestirme ({preset})"),
    ]
    for ax, (img, cmap, title) in zip(axes.flat, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)

    axes[1, 3].imshow(error_overlay(out["gray"], out["mask"], gt))
    if gt is not None:
        axes[1, 3].set_title(f"8. Tespit  F1={metrics['F1_Score']}  Tol-F1={metrics['Tol_F1']}\n"
                             "yesil=TP  kirmizi=FP  mavi=FN")
    else:
        axes[1, 3].set_title("8. Tespit")
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def _load_gray(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise SystemExit(f"Goruntu okunamadi: {path}")
    return npimg.rgb_to_gray(np.asarray(Image.open(path).convert("RGB")))


def main():
    ap = argparse.ArgumentParser(description="FFT tabanli ekran cizigi tespiti (saf NumPy)")
    ap.add_argument("--image", help="Analiz edilecek goruntu (verilmezse sentetik numune uretilir)")
    ap.add_argument("--gt", help="Opsiyonel Ground Truth maskesi")
    ap.add_argument("--seed", type=int, default=42, help="Sentetik numune tohumu")
    ap.add_argument("--grid-angle", type=float, default=0.0, help="Sentetik izgara acisi (derece)")
    ap.add_argument("--preset", default="hybrid", choices=list(PRESETS))
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    if args.image:
        print(f"[1/4] Goruntu yukleniyor: {args.image}")
        raw_img = _load_gray(args.image)
        gt_mask = _load_gray(args.gt) if args.gt else None
    else:
        print(f"[1/4] Sentetik numune uretiliyor (seed={args.seed}, izgara acisi={args.grid_angle})...")
        raw_img, gt_mask, meta = generate_screen_sample(seed=args.seed, grid_angle=args.grid_angle)
        Image.fromarray(raw_img).save("data/raw/sample_screen.png")
        Image.fromarray(gt_mask).save("data/raw/ground_truth.png")
        print(f"      {meta}")

    print(f"[2/4] Pipeline calisiyor (preset={args.preset})...")
    cfg = PRESETS[args.preset]
    out = run_pipeline(raw_img, cfg)
    tr = out["trace"]
    print(f"      Hesap izi: tepe={tr['n_peaks']}, d0={tr['notch_d0']}, "
          f"otsu={tr['otsu']}, low/high={tr['low_thr']}/{tr['high_thr']}, "
          f"bilesen={tr['n_components_before']}->{tr['n_components_after_shape_filter']}")
    print("      Sureler: " + ", ".join(f"{k}={v*1000:.0f}ms" for k, v in out["timings"].items()))

    print("[3/4] Metrikler hesaplaniyor...")
    metrics = {}
    if gt_mask is not None:
        metrics.update(compute_academic_metrics(out["mask"], gt_mask))
        metrics.update(compute_tolerance_metrics(out["mask"], gt_mask, tol=2))
    damage = analyze_damage(out["mask"], out["skeleton"])
    quality = classify_quality(damage)

    print("\n" + "=" * 50)
    print("      AKADEMIK VE MUHENDISLIK METRIKLERI")
    print("=" * 50)
    for k, v in metrics.items():
        print(f"  * {k:<25}: {v}")
    print("-" * 50)
    for k, v in damage.items():
        print(f"  * {k:<25}: {v}")
    print("-" * 50)
    print(f"  * {'Kalite Karari':<25}: [{quality['status']}] {quality['label']} - {quality['reason']}")
    print("=" * 50 + "\n")

    print("[4/4] Ciktilar kaydediliyor...")
    panel_path = os.path.join(args.out, "detayli_analiz_paneli.png")
    save_panel(out, gt_mask, metrics, panel_path, args.preset, notch_first=cfg.notch_before_homomorphic)
    Image.fromarray(out["mask"]).save(os.path.join(args.out, "pred_mask.png"))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"preset": args.preset, "config": cfg.to_dict(), "metrics": metrics,
                   "damage": damage, "quality": quality, "trace": tr, "timings_s": out["timings"]},
                  f, indent=2, ensure_ascii=False)
    print(f"Analiz paneli: {panel_path}")


if __name__ == "__main__":
    main()
