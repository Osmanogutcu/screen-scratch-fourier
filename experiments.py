"""Akademik deney betigi: Ablasyon, Gurultu Dayanikliligi ve Sure Dagilimi.

Tum deneyler ayarda hic kullanilmamis ayri TEST tohumlarinda (1000+) calisir.
Ciktilar:
  - assets/ablation_chart.png
  - assets/noise_robustness.png
  - assets/timing_breakdown.png
  - data/processed/ablation.csv
  - data/processed/noise_robustness.csv
  - data/processed/experiments_summary.json
"""
import argparse
import csv
from dataclasses import replace
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.synthetic import generate_screen_sample
from src.pipeline import LEGACY_CONFIG, PRESETS, PipelineConfig, run_pipeline
from src.evaluator import analyze_damage, classify_quality, compute_academic_metrics, compute_tolerance_metrics

DARK_BG = "#0b1120"
CARD_BG = "#111827"
TEXT_FG = "#f1f5f9"
MUTED_FG = "#94a3b8"
GRID_COL = "#1f2937"


def _style_ax(ax):
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT_FG, labelsize=9)
    ax.xaxis.label.set_color(TEXT_FG)
    ax.yaxis.label.set_color(TEXT_FG)
    ax.title.set_color(TEXT_FG)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linestyle="--", alpha=0.7)


def run_ablation(seeds: list[int], angles=(0.0, 45.0)):
    base = PipelineConfig()
    variants = [
        ("Tam Hat (Hybrid)", base),
        ("− Moisan PSD Yok", replace(base, use_psd=False)),
        ("− Yinelemeli Notch Yok", replace(base, notch_iterations=1)),
        ("− Eski Sıra (Homo→Notch)", replace(base, notch_before_homomorphic=False)),
        ("− Yerel CFAR Yok", replace(base, response_norm_sigma=0.0)),
        ("− Sato Yok (Yalnız Gabor)", replace(base, enhancer="gabor")),
        ("− Gabor Yok (Yalnız Sato)", replace(base, enhancer="ridge")),
        ("− Yoğunluk İnceltme Yok", replace(base, refine=False)),
        ("İlk Sürüm (Legacy)", LEGACY_CONFIG),
    ]

    # Numuneleri bir kez uret
    samples = {ang: [generate_screen_sample(seed=s, grid_angle=ang)[:2] for s in seeds] for ang in angles}
    rows = []
    summary = []
    hybrid_timings = []

    print("\n=== ABLASYON DENEYI ===", flush=True)
    for name, cfg in variants:
        entry = {"variant": name}
        for ang in angles:
            tols, ious, times = [], [], []
            for s, (img, gt) in zip(seeds, samples[ang]):
                out = run_pipeline(img, cfg)
                m = compute_academic_metrics(out["mask"], gt)
                tm = compute_tolerance_metrics(out["mask"], gt, tol=2.0)
                tols.append(tm["Tol_F1"])
                ious.append(m["IoU"])
                times.append(out["timings"]["total"])
                if name == "Tam Hat (Hybrid)" and ang == 0.0:
                    hybrid_timings.append(out["timings"])
                rows.append({
                    "variant": name, "angle": ang, "seed": s,
                    "IoU": m["IoU"], "F1": m["F1_Score"],
                    "Tol_F1": tm["Tol_F1"], "time_s": round(out["timings"]["total"], 3),
                })
            entry[f"tol_{int(ang)}"] = round(float(np.mean(tols)), 4)
            entry[f"tol_{int(ang)}_std"] = round(float(np.std(tols)), 4)
            entry[f"iou_{int(ang)}"] = round(float(np.mean(ious)), 4)
            entry[f"time_{int(ang)}"] = round(float(np.mean(times)), 2)
        summary.append(entry)
        print(f"  {name:<28} 0°={entry['tol_0']:.4f}  45°={entry['tol_45']:.4f}  IoU(0°)={entry['iou_0']:.4f}", flush=True)

    return rows, summary, hybrid_timings


def run_noise_curve(seeds: list[int], sigmas=(0.0, 3.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)):
    methods = [
        ("Legacy", LEGACY_CONFIG),
        ("Gabor", PRESETS["gabor"]),
        ("Hybrid (sabit)", replace(PRESETS["hybrid"], noise_adaptive=False)),
        ("Hybrid (uyarlamalı)", PRESETS["hybrid"]),
    ]
    rows = []
    curve = {m[0]: {"mean": [], "std": []} for m in methods}

    print("\n=== GURULTU DAYANIKLILIGI ===", flush=True)
    for sg in sigmas:
        samples = [generate_screen_sample(seed=s, grid_angle=0.0, noise_sigma=sg)[:2] for s in seeds]
        line = []
        for name, cfg in methods:
            tols = []
            for s, (img, gt) in zip(seeds, samples):
                out = run_pipeline(img, cfg)
                tf1 = compute_tolerance_metrics(out["mask"], gt, tol=2.0)["Tol_F1"]
                tols.append(tf1)
                rows.append({"method": name, "noise_sigma": sg, "seed": s, "Tol_F1": tf1})
            mu, sd = float(np.mean(tols)), float(np.std(tols))
            curve[name]["mean"].append(round(mu, 4))
            curve[name]["std"].append(round(sd, 4))
            line.append(f"{name}={mu:.4f}")
        print(f"  sigma={sg:4.1f}: " + "  ".join(line), flush=True)
    return rows, list(sigmas), curve


def run_scratch_free_eval(seeds: list[int], angles=(0.0, 12.0, 30.0, 45.0)) -> dict:
    """Ciziksiz (temiz) numunelerde yanlis alarm oranini SNR suzgeci oncesi ve sonrasi olcer."""
    print("\n=== CIZIKSIZ EKRAN OZGULLUK (YANLIS ALARM) TESTI ===", flush=True)
    cfg_on = PRESETS["hybrid"]
    cfg_off = replace(cfg_on, min_contrast=0.0, snr_k=0.0)
    total = 0
    pass_on, pass_off = 0, 0
    fp_pct_on, fp_pct_off = [], []
    fp_cnt_on, fp_cnt_off = [], []
    for ang in angles:
        for s in seeds:
            img, _, _ = generate_screen_sample(seed=s, grid_angle=ang, n_scratches=0, n_faint=0)
            total += 1
            for is_on, cfg in ((False, cfg_off), (True, cfg_on)):
                out = run_pipeline(img, cfg)
                dmg = analyze_damage(out["mask"], out["skeleton"])
                ok = classify_quality(dmg)["status"] == "PASS"
                if is_on:
                    pass_on += int(ok)
                    fp_pct_on.append(dmg["Damage_Percentage"])
                    fp_cnt_on.append(dmg["Independent_Scratch_Count"])
                else:
                    pass_off += int(ok)
                    fp_pct_off.append(dmg["Damage_Percentage"])
                    fp_cnt_off.append(dmg["Independent_Scratch_Count"])
    res = {
        "n_samples": total,
        "angles": list(angles),
        "without_snr_gate": {
            "pass_count": pass_off,
            "mean_fp_area_pct": round(float(np.mean(fp_pct_off)), 3),
            "mean_fp_count": round(float(np.mean(fp_cnt_off)), 1),
        },
        "with_snr_gate": {
            "pass_count": pass_on,
            "mean_fp_area_pct": round(float(np.mean(fp_pct_on)), 4),
            "mean_fp_count": round(float(np.mean(fp_cnt_on)), 2),
        },
    }
    print(f"  SNR Suzgeci Yok : PASS={pass_off}/{total}  Ort. Yanlis Alan=%{res['without_snr_gate']['mean_fp_area_pct']}  Ort. Bilesen={res['without_snr_gate']['mean_fp_count']}", flush=True)
    print(f"  Onerilen (SNR)  : PASS={pass_on}/{total}  Ort. Yanlis Alan=%{res['with_snr_gate']['mean_fp_area_pct']}  Ort. Bilesen={res['with_snr_gate']['mean_fp_count']}", flush=True)
    return res


def plot_ablation(summary: list[dict], out_path: str):
    labels = [s["variant"] for s in summary][::-1]
    v0 = [s["tol_0"] for s in summary][::-1]
    v45 = [s["tol_45"] for s in summary][::-1]
    y = np.arange(len(labels))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.8), facecolor=DARK_BG)
    _style_ax(ax)
    b1 = ax.barh(y + h / 2, v0, h, label="0° Düz Izgara", color="#38bdf8", edgecolor="none")
    b2 = ax.barh(y - h / 2, v45, h, label="45° Açılı Izgara", color="#818cf8", edgecolor="none")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(min(w + 0.012, 1.03), bar.get_y() + bar.get_height() / 2,
                    f"{w:.3f}", va="center", ha="left", color=TEXT_FG, fontsize=8.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Tol-F1 Skoru (≤ 2 px)")
    ax.set_title("Ablasyon Deneyi — Her Adımın Tespit Başarısına Katkısı", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_FG, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=DARK_BG)
    plt.close(fig)


def plot_noise(sigmas: list[float], curve: dict, out_path: str):
    colors = {"Legacy": "#f87171", "Gabor": "#fbbf24", "Hybrid (sabit)": "#94a3b8", "Hybrid (uyarlamalı)": "#34d399"}
    styles = {"Hybrid (sabit)": "--"}
    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor=DARK_BG)
    _style_ax(ax)
    x = np.array(sigmas)
    for name, vals in curve.items():
        mu = np.array(vals["mean"])
        sd = np.array(vals["std"])
        c = colors[name]
        ax.plot(x, mu, marker="o", linewidth=2.4, label=name, color=c, linestyle=styles.get(name, "-"))
        ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=c, alpha=0.12)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Sensör Gürültüsü Standart Sapması (σ)")
    ax.set_ylabel("Tol-F1 Skoru (≤ 2 px)")
    ax.set_title("Gürültü Dayanıklılık Eğrisi (Test Tohumları, 0° Izgara)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_FG, loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=DARK_BG)
    plt.close(fig)


def plot_timings(hybrid_timings: list[dict], summary: list[dict], out_path: str):
    stages = ["fourier", "homomorphic", "enhance", "segment"]
    stage_labels = {"fourier": "FFT + Notch", "homomorphic": "Homomorfik", "enhance": "Gabor + Sato", "segment": "Segmentasyon"}
    stage_colors = {"fourier": "#38bdf8", "homomorphic": "#818cf8", "enhance": "#f59e0b", "segment": "#34d399"}
    means = {k: float(np.mean([t[k] for t in hybrid_timings])) * 1000.0 for k in stages}
    total_ms = sum(means.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=DARK_BG)
    _style_ax(ax1)
    _style_ax(ax2)

    # Sol: Adim bazli sure (ms ve %)
    ys = np.arange(len(stages))
    vals = [means[k] for k in stages]
    bars = ax1.barh(ys, vals, color=[stage_colors[k] for k in stages])
    for bar, v in zip(bars, vals):
        ax1.text(v + total_ms * 0.02, bar.get_y() + bar.get_height() / 2,
                 f"{v:.0f} ms ({v/total_ms*100:.1f}%)", va="center", color=TEXT_FG, fontsize=9, fontweight="bold")
    ax1.set_yticks(ys)
    ax1.set_yticklabels([stage_labels[k] for k in stages])
    ax1.set_xlim(0, max(vals) * 1.38)
    ax1.set_xlabel("Ortalama Süre (ms)")
    ax1.set_title(f"Saf NumPy Adım Süreleri (Toplam {total_ms/1000:.2f} s)", fontsize=11, fontweight="bold")

    # Sag: Yontem bazli toplam sure
    pick = ["İlk Sürüm (Legacy)", "− Sato Yok (Yalnız Gabor)", "Tam Hat (Hybrid)"]
    short = ["Legacy", "Gabor", "Hybrid"]
    t_vals = [next(s["time_0"] for s in summary if s["variant"] == p) for p in pick]
    b2 = ax2.bar(short, t_vals, color=["#94a3b8", "#fbbf24", "#38bdf8"], width=0.52)
    for bar, v in zip(b2, t_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f} s", ha="center", color=TEXT_FG, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, max(t_vals) * 1.25)
    ax2.set_ylabel("Toplam Süre (saniye / 512×512)")
    ax2.set_title("Yöntemlere Göre Çalışma Süresi", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, facecolor=DARK_BG)
    plt.close(fig)
    return {k: round(v, 1) for k, v in means.items()}, round(total_ms, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=4, help="Test tohumu sayisi (1000+)")
    args = ap.parse_args()

    seeds = list(range(1000, 1000 + args.seeds))
    os.makedirs("assets", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    ab_rows, ab_summary, h_timings = run_ablation(seeds)
    n_rows, sigmas, n_curve = run_noise_curve(seeds)
    sf_summary = run_scratch_free_eval(seeds)

    with open("data/processed/ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "angle", "seed", "IoU", "F1", "Tol_F1", "time_s"])
        w.writeheader()
        w.writerows(ab_rows)

    with open("data/processed/noise_robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "noise_sigma", "seed", "Tol_F1"])
        w.writeheader()
        w.writerows(n_rows)

    plot_ablation(ab_summary, "assets/ablation_chart.png")
    plot_noise(sigmas, n_curve, "assets/noise_robustness.png")
    stage_ms, total_ms = plot_timings(h_timings, ab_summary, "assets/timing_breakdown.png")

    with open("data/processed/experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "seeds": seeds,
            "ablation": ab_summary,
            "noise_sigmas": sigmas,
            "noise_curve": n_curve,
            "scratch_free": sf_summary,
            "timing_ms": stage_ms,
            "timing_total_ms": total_ms,
        }, f, indent=2, ensure_ascii=False)

    print("\nGrafikler ve JSON kaydedildi: assets/ablation_chart.png, assets/noise_robustness.png, assets/timing_breakdown.png")


if __name__ == "__main__":
    main()
