"""Ek deneyler: ciziksiz goruntu (yanlis alarm), cizik sayisi duyarliligi ve kanit-kapisi payi.

Tum numuneler ayarda kullanilmamis TEST tohumlarindadir (1000+). Cikti:
  data/processed/extra_summary.json

Calistirma:
    python experiments_extra.py
"""
import json
import os
import time
from dataclasses import replace

import numpy as np

from src import npfft, npimg
from src.evaluator import analyze_damage, classify_quality, compute_academic_metrics, compute_tolerance_metrics
from src.pipeline import PRESETS, run_pipeline
from src.synthetic import generate_screen_sample

ANGLES = [0.0, 12.0, 30.0, 45.0]


def _status(out) -> str:
    return classify_quality(analyze_damage(out["mask"], out["skeleton"]))["status"]


def false_alarm(seeds):
    """Ciziksiz numunelerde kalite karari; kapi acik / kapali karsilastirmasi."""
    off_cfg = replace(PRESETS["hybrid"], min_evidence_contrast=0.0)
    res = {"n": len(seeds), "gate_on": {"PASS": 0, "WARN": 0, "FAIL": 0},
           "gate_off": {"PASS": 0, "WARN": 0, "FAIL": 0}, "evidence": []}
    for s in seeds:
        img, gt, _ = generate_screen_sample(seed=s, grid_angle=ANGLES[s % 4], n_scratches=0, n_faint=0)
        assert gt.sum() == 0
        on = run_pipeline(img, PRESETS["hybrid"])
        off = run_pipeline(img, off_cfg)
        res["gate_on"][_status(on)] += 1
        res["gate_off"][_status(off)] += 1
        res["evidence"].append(on["trace"]["evidence_contrast"])
        print(f"  ciziksiz seed={s}: kapi acik={_status(on)} kapi kapali={_status(off)} kanit={on['trace']['evidence_contrast']}", flush=True)
    res["evidence_max"] = float(np.max(res["evidence"]))
    return res


def scratched_evidence(seeds):
    """Normal (5 + 2 cizikli) test numunelerinde kanit kontrastinin dagilimi (kapi payi)."""
    vals = []
    for s in seeds:
        img, _, _ = generate_screen_sample(seed=s, grid_angle=ANGLES[s % 4])
        vals.append(run_pipeline(img, PRESETS["hybrid"])["trace"]["evidence_contrast"])
        print(f"  cizikli seed={s}: kanit={vals[-1]}", flush=True)
    return {"n": len(vals), "min": float(np.min(vals)), "median": float(np.median(vals))}


def validation_margin(seeds=range(8, 16), sigmas=(3.0, 6.0)):
    """Esigin (tau) secildigi DOGRULAMA tohumlarinda: ciziksiz maksimum ve cizikli minimum kanit kontrasti."""
    out = []
    for sg in sigmas:
        clean, scratched = [], []
        for s in seeds:
            for kw, bucket in ((dict(n_scratches=0, n_faint=0), clean), ({}, scratched)):
                img, _, _ = generate_screen_sample(seed=s, grid_angle=ANGLES[s % 4], noise_sigma=sg, **kw)
                bucket.append(run_pipeline(img, PRESETS["hybrid"])["trace"]["evidence_contrast"])
        out.append({"noise_sigma": sg, "n_seeds": len(list(seeds)),
                    "clean_max": float(np.max(clean)), "scratched_min": float(np.min(scratched))})
        print(f"  dogrulama sigma={sg}: ciziksiz maks={out[-1]['clean_max']:.1f}  cizikli min={out[-1]['scratched_min']:.1f}", flush=True)
    return out


def fft_benchmark(shapes=((512, 512), (1080, 1920))):
    """Acik FFT (src/npfft.py) ile np.fft: bagil hata ve sure (referans yalnizca olcum icin kullanilir)."""
    rng = np.random.default_rng(0)
    out = []
    for shape in shapes:
        x = rng.normal(size=shape)
        t0 = time.perf_counter(); got = npfft.fft2(x); t_own = time.perf_counter() - t0
        t0 = time.perf_counter(); ref = np.fft.fft2(x); t_np = time.perf_counter() - t0
        rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        out.append({"shape": list(shape), "t_own_s": t_own, "t_np_s": t_np, "rel_err": rel})
        print(f"  FFT {shape}: acik={t_own:.3f}s np.fft={t_np:.4f}s bagil hata={rel:.2e}", flush=True)
    return out


def scratch_count_sweep(seeds, configs=((1, 0), (2, 0), (3, 1), (5, 2), (8, 3))):
    rows = []
    for nsc, nf in configs:
        p, r, f = [], [], []
        for s in seeds:
            img, gt, _ = generate_screen_sample(seed=s, grid_angle=0.0, n_scratches=nsc, n_faint=nf)
            m = compute_tolerance_metrics(run_pipeline(img, PRESETS["hybrid"])["mask"], gt)
            p.append(m["Tol_Precision"]); r.append(m["Tol_Recall"]); f.append(m["Tol_F1"])
        rows.append({"n_total": nsc + nf, "n_scratches": nsc, "n_faint": nf, "n_seeds": len(seeds),
                     "Tol_F1": float(np.mean(f)), "Tol_Precision": float(np.mean(p)), "Tol_Recall": float(np.mean(r))})
        print(f"  toplam cizik={nsc + nf}: Tol_F1={rows[-1]['Tol_F1']:.3f}", flush=True)
    return rows


def grid_parallel_scratches(seeds=range(1000, 1010), grid_step: int = 16):
    """Izgara eksenlerine tam paralel (0° yatay ve 90° dikey) dogrusal cizik deneyi.

    Iki uc senaryo ayri ayri olculur:
      - between_grid: 0°/90° paralel cizikler izgara hatlarinin arasinda (16k + 8)
      - on_grid:      0°/90° paralel cizikler dogrudan izgara cizgilerinin tam ustunde (16k)
    Noktasal Gaussian Notch (d0=4) tum frekans eksenini degil yalniz ayrik harmonik tepeleri
    bastirdigi icin tekil paralel ciziklerin ne olcude korundugunu nicel olarak gosterir.
    """
    out = {}
    for mode, offset in (("between_grid", grid_step // 2), ("on_grid", 0)):
        tol_f1, tol_p, tol_r, iou_l = [], [], [], []
        for s in seeds:
            rng = np.random.default_rng(s)
            # Izgarali, parlamali, moire'li temiz arka plan (bulaniklik ve gurultu ciziklerden sonra eklenir)
            base_img, _, _ = generate_screen_sample(
                seed=s, grid_angle=0.0, n_scratches=0, n_faint=0, blur_sigma=0.0, noise_sigma=0.0
            )
            canvas = base_img.astype(np.float32)
            depth = np.zeros((512, 512), dtype=np.uint8)
            gt = np.zeros((512, 512), dtype=np.uint8)

            # 5 adet 0° (yatay) veya 90° (dikey) tam paralel dogrusal cizik
            used_idx = rng.choice(np.arange(3, 29), size=5, replace=False)
            for idx_i, k_line in enumerate(used_idx):
                coord = int(k_line * grid_step + offset)
                start = int(rng.integers(35, 180))
                length = int(rng.integers(140, 290))
                end = min(476, start + length)
                thick = int(rng.choice([1, 2, 2, 3]))
                contrast = int(rng.integers(35, 50) if idx_i >= 4 else rng.integers(55, 95))
                if idx_i % 2 == 0:  # yatay (0°) -> p=(x, y)
                    p, q = (start, coord), (end, coord)
                else:               # dikey (90°) -> p=(x, y)
                    p, q = (coord, start), (coord, end)
                layer = np.zeros_like(depth)
                npimg.draw_line(layer, p, q, contrast, thick, antialias=True)
                npimg.draw_line(gt, p, q, 255, thick, antialias=False)
                np.maximum(depth, layer, out=depth)

            sample = canvas - depth.astype(np.float32)
            sample = npimg.gaussian_blur(sample, 0.6, mode="symmetric").astype(np.float32)
            sigma_n = float(rng.uniform(2.0, 6.0))
            sample += rng.normal(0.0, sigma_n, sample.shape).astype(np.float32)
            img_u8 = np.clip(sample, 0, 255).astype(np.uint8)

            pred = run_pipeline(img_u8, PRESETS["hybrid"])["mask"]
            tm = compute_tolerance_metrics(pred, gt, tol=2.0)
            am = compute_academic_metrics(pred, gt)
            tol_f1.append(tm["Tol_F1"])
            tol_p.append(tm["Tol_Precision"])
            tol_r.append(tm["Tol_Recall"])
            iou_l.append(am["IoU"])

        out[mode] = {
            "n_seeds": len(list(seeds)),
            "Tol_F1": round(float(np.mean(tol_f1)), 4),
            "Tol_F1_std": round(float(np.std(tol_f1)), 4),
            "Tol_Precision": round(float(np.mean(tol_p)), 4),
            "Tol_Recall": round(float(np.mean(tol_r)), 4),
            "IoU": round(float(np.mean(iou_l)), 4),
        }
        print(f"  paralel ({mode}): Tol_F1={out[mode]['Tol_F1']:.3f} ± {out[mode]['Tol_F1_std']:.3f} (IoU={out[mode]['IoU']:.3f})", flush=True)
    return out


def main():
    print("=== CIZIKSIZ GORUNTU ===", flush=True)
    fa = false_alarm(list(range(1000, 1016)))
    print("=== KAPI PAYI (cizikli numuneler) ===", flush=True)
    ev = scratched_evidence(list(range(1000, 1020)))
    print("=== ESIK PAYI (dogrulama tohumlari 8-15) ===", flush=True)
    vm = validation_margin()
    print("=== FFT OLCUMU ===", flush=True)
    fb = fft_benchmark()
    print("=== CIZIK SAYISI DUYARLILIGI ===", flush=True)
    sw = scratch_count_sweep(list(range(1000, 1008)))
    print("=== IZGARAYA PARALEL CIZIKLER ===", flush=True)
    gp = grid_parallel_scratches(list(range(1000, 1010)))
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/extra_summary.json", "w", encoding="utf-8") as f:
        json.dump({"tau": PRESETS["hybrid"].min_evidence_contrast, "false_alarm": fa,
                   "scratched_evidence": ev, "validation_margin": vm, "fft": fb,
                   "scratch_count": sw, "parallel_scratches": gp}, f, indent=2, ensure_ascii=False)
    print("Kaydedildi: data/processed/extra_summary.json")


if __name__ == "__main__":
    main()
