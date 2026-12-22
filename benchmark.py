"""Yontem karsilastirmasi (benchmark).

Ornek:
    python benchmark.py --seeds 10
    python benchmark.py --seeds 20 --presets legacy gabor hybrid --angles 0 --csv data/processed/benchmark.csv
    python benchmark.py --seeds 6 --presets legacy hybrid --angles 0 12 30 45 --csv data/processed/benchmark_angles.csv
"""
import argparse
import csv
import json
import os
import platform

import numpy as np

from src.synthetic import generate_screen_sample
from src.pipeline import PRESETS, run_pipeline
from src.evaluator import compute_academic_metrics, compute_tolerance_metrics

METRIC_KEYS = ("IoU", "F1_Score", "Tol_Precision", "Tol_Recall", "Tol_F1")
STAGES = ("fourier", "homomorphic", "enhance", "segment")


def environment_info() -> dict:
    """Sure olcumlerinin yorumlanabilmesi icin donanim ve yazilim surumlerini toplar."""
    cpu, ram_gb = platform.processor() or platform.machine(), None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo", encoding="utf-8") as f:
            ram_gb = round(int(f.readline().split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_gb": ram_gb, "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__}


def evaluate(cfg, seeds, sample_kwargs=None):
    sample_kwargs = sample_kwargs or {}
    rows = []
    for seed in seeds:
        img, gt, _ = generate_screen_sample(seed=seed, **sample_kwargs)
        out = run_pipeline(img, cfg)
        m = compute_academic_metrics(out["mask"], gt)
        m.update(compute_tolerance_metrics(out["mask"], gt, tol=2))
        m["time_s"] = out["timings"]["total"]
        for st in STAGES:
            m["t_" + st] = out["timings"][st]
        m["seed"] = seed
        rows.append(m)
    return rows


def summarize(rows):
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
            for k in METRIC_KEYS + ("time_s",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="Test edilecek numune sayisi")
    ap.add_argument("--seed-offset", type=int, default=1000, help="Tohum baslangici (ayar setinden ayri tutmak icin)")
    ap.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    ap.add_argument("--angles", nargs="+", type=float, default=[0.0], help="Test edilecek izgara acilari (derece)")
    ap.add_argument("--csv", default="data/processed/benchmark.csv")
    args = ap.parse_args()

    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    all_rows = []
    header = f"{'Yontem':<10}" + "".join(f"{k:>18}" for k in METRIC_KEYS) + f"{'Sure(s)':>12}"
    sep = "-" * (10 + 18 * len(METRIC_KEYS) + 12)

    for angle in args.angles:
        print(f"\n[Aci: {angle} deg]")
        print(header)
        print(sep)
        for name in args.presets:
            rows = evaluate(PRESETS[name], seeds, {"grid_angle": angle})
            for r in rows:
                r["preset"] = name
                r["angle"] = angle
            all_rows += rows
            s = summarize(rows)
            print(f"{name:<10}" + "".join(f"{s[k][0]:>11.4f} ±{s[k][1]:.3f}" for k in METRIC_KEYS) + f"{s['time_s'][0]:>12.2f}")

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["preset", "angle", "seed", *METRIC_KEYS, "time_s",
                                                "Precision", "Recall", *("t_" + st for st in STAGES)])
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nDetayli sonuclar: {args.csv}")

    env_path = os.path.join("data", "processed", "environment.json")
    os.makedirs(os.path.dirname(env_path), exist_ok=True)
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(environment_info(), f, indent=2, ensure_ascii=False)
    print(f"Ortam bilgisi: {env_path}")


if __name__ == "__main__":
    main()
