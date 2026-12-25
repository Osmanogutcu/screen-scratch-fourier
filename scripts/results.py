"""Teslim dosyalari (PDF rapor, PPTX sunum) icin TEK SONUC KAYNAGI.

Sayilar elle yazilmaz; benchmark.py / experiments.py ciktilarindan (CSV, JSON) okunur.
Boylece rapor ve sunumdaki tum degerler her zaman en son calistirilan deneyle tutarlidir.
"""
import csv
import json
import re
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

    ang = _read_csv(PROC / "benchmark_angles.csv")
    for a in sorted({float(r["angle"]) for r in ang}):
        res["angles"][a] = {}
        for preset in sorted({r["preset"] for r in ang}):
            rows = [r for r in ang if r["preset"] == preset and float(r["angle"]) == a]
            res["n_angle"] = len(rows)
            res["angles"][a][preset] = {k: _agg(rows, k) for k in ("IoU", "F1_Score", "Tol_F1")}

    res["exp"] = json.loads((PROC / "experiments_summary.json").read_text(encoding="utf-8"))
    res["env"] = json.loads((PROC / "environment.json").read_text(encoding="utf-8"))
    res["extra"] = json.loads((PROC / "extra_summary.json").read_text(encoding="utf-8"))
    real_path = PROC / "real_summary.json"
    if real_path.exists():
        res["real"] = json.loads(real_path.read_text(encoding="utf-8"))
    res["tests"] = count_tests()

    # SURE: tek kaynak benchmark.csv (Tablo 3 ile ayni kosu). Adim dokumu de buradan hesaplanir.
    hyb = [r for r in single if r["preset"] == "hybrid"]
    stages = {k: float(np.mean([float(r["t_" + k]) for r in hyb])) * 1000.0
              for k in ("fourier", "homomorphic", "enhance", "segment")}
    res["exp"]["timing_ms"] = {k: round(v, 1) for k, v in stages.items()}
    res["exp"]["timing_total_ms"] = round(sum(stages.values()), 1)

    # Eslesik analiz (hibrit - yalniz Gabor), ayni test tohumlari uzerinde
    by = {p: {int(r["seed"]): r for r in single if r["preset"] == p} for p in ("hybrid", "gabor")}
    seeds = sorted(set(by["hybrid"]) & set(by["gabor"]))
    res["paired"] = {}
    for key in ("Tol_F1", "IoU"):
        d = np.array([float(by["hybrid"][k][key]) - float(by["gabor"][k][key]) for k in seeds])
        n = len(d)
        sd = float(d.std(ddof=1))
        t = float(d.mean() / (sd / np.sqrt(n))) if sd > 0 else float("inf")
        res["paired"][key] = {"n": n, "mean": float(d.mean()), "t": t,
                              "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}

    # Aci bazinda "yanlis pozitif tasmasi" olan numune sayisi (Tol_Precision < 0.5)
    res["fp_blowup"] = {}
    for a in sorted({float(r["angle"]) for r in ang}):
        rows = [r for r in ang if r["preset"] == "hybrid" and float(r["angle"]) == a]
        bad = sorted(int(r["seed"]) for r in rows if float(r["Tol_Precision"]) < 0.5)
        res["fp_blowup"][a] = {"n": len(rows), "bad_seeds": bad}
    return res


def count_tests() -> dict:
    """tests/ klasorundeki test fonksiyonlarini dosya bazinda sayar."""
    out = {}
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        out[f.stem] = len(re.findall(r"^def test_", f.read_text(encoding="utf-8"), flags=re.M))
    out["_total"] = sum(out.values())
    return out


def sgn(x: float, d: int = 1) -> str:
    """Isaretli sayi; tipografik eksi (U+2212) kullanir."""
    return f"{x:+.{d}f}".replace("-", "\u2212")


def fmt(m_s: tuple[float, float], d: int = 3) -> str:
    return f"{m_s[0]:.{d}f} ± {m_s[1]:.{d}f}"
