"""Teslim dosyalari (PDF rapor, PPTX sunum) icin TEK SONUC KAYNAGI.

Sayilar elle yazilmaz; benchmark.py / experiments.py ciktilarindan (CSV, JSON) okunur.
Boylece rapor ve sunumdaki tum degerler her zaman en son calistirilan deneyle tutarlidir.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _agg(rows: list[dict], key: str) -> tuple[float, float]:
    v = np.array([float(r[key]) for r in rows])
    return float(v.mean()), float(v.std())


def load_results() -> dict:
    """benchmark.csv (0°, 20 numune) ve benchmark_angles.csv (cok acili) ozetlerini dondurur."""
    res = {"single": {}, "angles": {}, "n_single": 0, "n_angle": 0}

    single = _read_csv(PROC / "benchmark.csv")
    for preset in sorted({r["preset"] for r in single}):
        rows = [r for r in single if r["preset"] == preset]
        res["n_single"] = len(rows)
        res["single"][preset] = {
            k: _agg(rows, k) for k in ("IoU", "F1_Score", "Tol_F1", "time_s")
        }

    # Eslesik (paired) Hybrid vs Gabor analizi (tohum bazli)
    h_by_seed = {r["seed"]: float(r["Tol_F1"]) for r in single if r["preset"] == "hybrid"}
    g_by_seed = {r["seed"]: float(r["Tol_F1"]) for r in single if r["preset"] == "gabor"}
    common = sorted(set(h_by_seed) & set(g_by_seed))
    if common:
        diffs = np.array([h_by_seed[s] - g_by_seed[s] for s in common])
        res["paired_hg"] = {
            "n": len(common),
            "wins": int((diffs > 0).sum()),
            "ties": int((diffs == 0).sum()),
            "losses": int((diffs < 0).sum()),
            "mean_diff": float(diffs.mean()),
        }

    ang = _read_csv(PROC / "benchmark_angles.csv")
    for a in sorted({float(r["angle"]) for r in ang}):
        res["angles"][a] = {}
        for preset in sorted({r["preset"] for r in ang}):
            rows = [r for r in ang if r["preset"] == preset and float(r["angle"]) == a]
            res["n_angle"] = len(rows)
            res["angles"][a][preset] = {k: _agg(rows, k) for k in ("IoU", "F1_Score", "Tol_F1")}

    res["exp"] = json.loads((PROC / "experiments_summary.json").read_text(encoding="utf-8"))
    return res


def fmt(m_s: tuple[float, float], d: int = 3) -> str:
    return f"{m_s[0]:.{d}f} ± {m_s[1]:.{d}f}"
