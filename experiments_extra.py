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

from src import npfft
from src.evaluator import analyze_damage, classify_quality, compute_tolerance_metrics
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
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/extra_summary.json", "w", encoding="utf-8") as f:
        json.dump({"tau": PRESETS["hybrid"].min_evidence_contrast, "false_alarm": fa,
                   "scratched_evidence": ev, "validation_margin": vm, "fft": fb, "scratch_count": sw}, f, indent=2, ensure_ascii=False)
    print("Kaydedildi: data/processed/extra_summary.json")


if __name__ == "__main__":
    main()
