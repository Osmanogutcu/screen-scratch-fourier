"""Parametre ayari (grid search).

Asiri uyumu (overfitting) onlemek icin ayar yalnizca DOGRULAMA tohumlarinda (0..N-1) yapilir;
nihai basari `benchmark.py` ile ayri TEST tohumlarinda (1000+) raporlanir.

Hesap maliyetini dusurmek icin asamali onbellek kullanilir:
  Fourier ciktisi  -> (peak_k_sigma, notch_d0) basina bir kez
  Iyilestirme      -> (+ gabor_scales, ridge_sigmas) basina bir kez
  Segmentasyon     -> ucuz; tum kombinasyonlar denenir

Ornek:
    python tune.py --seeds 8 --top 10
"""
import argparse
import itertools
import json
import os
from dataclasses import replace

import numpy as np

from src.synthetic import generate_screen_sample
from src.pipeline import PipelineConfig, run_pipeline, enhance, segment
from src.evaluator import compute_academic_metrics, compute_tolerance_metrics

ANGLES = [0.0, 12.0, 30.0, 45.0]
FOURIER_GRID = {"peak_k_sigma": [4.0], "notch_d0": [3.0, 4.0, 5.0]}
ENHANCE_GRID = {
    "gabor_scales": [((1.5, 5.0), (2.5, 8.0)), ((1.0, 4.0), (1.5, 5.0), (2.5, 8.0))],
    "ridge_sigmas": [(1.0, 1.5, 2.0, 3.0)],
}
SEGMENT_GRID = {
    "low_k": [0.3, 0.5, 0.7],
    "high_k": [1.0, 1.4],
    "min_length": [15.0, 30.0],
    "refine": [False, True],
    "refine_delta": [1.0, 2.0, 4.0],
}


def grid(d):
    keys = list(d)
    for vals in itertools.product(*(d[k] for k in keys)):
        yield dict(zip(keys, vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default="data/processed/tuning.json")
    args = ap.parse_args()

    samples = [generate_screen_sample(seed=s, grid_angle=ANGLES[s % 4])[:2] for s in range(args.seeds)]
    base = PipelineConfig(enhancer="hybrid")
    results = []

    for fp in grid(FOURIER_GRID):
        cfg_f = replace(base, **fp)
        restored = [run_pipeline(img, cfg_f)["restored"] for img, _ in samples]
        for ep in grid(ENHANCE_GRID):
            cfg_e = replace(cfg_f, **ep)
            enhanced = [enhance(r, cfg_e) for r in restored]
            for sp in grid(SEGMENT_GRID):
                if sp["low_k"] >= sp["high_k"] or (not sp["refine"] and sp["refine_delta"] != 2.0):
                    continue
                cfg = replace(cfg_e, **sp)
                tol, iou = [], []
                for (img, gt), r, e in zip(samples, restored, enhanced):
                    mask = segment(e, r, cfg)
                    tol.append(compute_tolerance_metrics(mask, gt)["Tol_F1"])
                    iou.append(compute_academic_metrics(mask, gt)["IoU"])
                results.append({"params": {**fp, **ep, **sp},
                                "Tol_F1": float(np.mean(tol)), "Tol_F1_std": float(np.std(tol)),
                                "IoU": float(np.mean(iou))})
        print(f"  {fp} tamamlandi ({len(results)} kombinasyon)", flush=True)

    results.sort(key=lambda r: (r["Tol_F1"], r["IoU"]), reverse=True)
    print(f"\nEn iyi {args.top} (dogrulama, {args.seeds} numune):")
    for r in results[: args.top]:
        print(f"  Tol_F1={r['Tol_F1']:.4f}±{r['Tol_F1_std']:.3f}  IoU={r['IoU']:.4f}  {r['params']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results[:50], f, indent=2)
    print(f"\nKaydedildi: {args.out}")


if __name__ == "__main__":
    main()
