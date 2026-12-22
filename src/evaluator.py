import numpy as np
from src import npimg


def _prf(tp_p: float, n_pred: float, tp_g: float, n_gt: float) -> tuple:
    precision = tp_p / (n_pred + 1e-8)
    recall = tp_g / (n_gt + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


def compute_academic_metrics(prediction_mask: np.ndarray, ground_truth_mask: np.ndarray) -> dict:
    """Piksel bazli kesin (strict) metrikler."""
    pred = prediction_mask > 0
    gt = ground_truth_mask > 0
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    if n_pred == 0 and n_gt == 0:
        return {"IoU": 1.0, "Precision": 1.0, "Recall": 1.0, "F1_Score": 1.0}

    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = tp / (union + 1e-8)
    precision, recall, f1 = _prf(tp, n_pred, tp, n_gt)

    return {
        "IoU": round(float(iou), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1_Score": round(float(f1), 4),
    }


def compute_tolerance_metrics(prediction_mask: np.ndarray, ground_truth_mask: np.ndarray, tol: float = 2.0) -> dict:
    """Mesafe toleransli metrikler (catlak tespiti literaturunde standart, orn. CrackForest).

    Tahmin pikseli, en yakin GT pikseline <= tol uzaklikta ise dogru sayilir (precision);
    GT pikseli, en yakin tahmin pikseline <= tol uzaklikta ise yakalanmis sayilir (recall).
    Uzaklik testi, yari capi `tol` olan disk yapi elemaniyla genlesme (dilate) uzerinden yapilir.
    """
    pred = prediction_mask > 0
    gt = ground_truth_mask > 0
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    if n_pred == 0 and n_gt == 0:
        return {"Tol_Precision": 1.0, "Tol_Recall": 1.0, "Tol_F1": 1.0}
    if n_pred == 0 or n_gt == 0:
        return {"Tol_Precision": 0.0, "Tol_Recall": 0.0, "Tol_F1": 0.0}

    se = npimg.disk_se(tol)
    tp_p = int(np.logical_and(pred, npimg.dilate(gt, se)).sum())
    tp_g = int(np.logical_and(gt, npimg.dilate(pred, se)).sum())
    precision, recall, f1 = _prf(tp_p, n_pred, tp_g, n_gt)
    return {
        "Tol_Precision": round(float(precision), 4),
        "Tol_Recall": round(float(recall), 4),
        "Tol_F1": round(float(f1), 4),
    }


def analyze_damage(binary_mask: np.ndarray, skeleton_mask: np.ndarray) -> dict:
    total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
    defect_pixels = int(np.count_nonzero(binary_mask))
    scratch_length_pixels = int(np.count_nonzero(skeleton_mask))

    _, scratch_count = npimg.connected_components(binary_mask > 0, connectivity=8)
    mean_width = defect_pixels / scratch_length_pixels if scratch_length_pixels else 0.0

    return {
        "Damage_Percentage": round((defect_pixels / total_pixels) * 100.0, 4),
        "Total_Defect_Pixels": defect_pixels,
        "Total_Scratch_Length_px": scratch_length_pixels,
        "Mean_Scratch_Width_px": round(float(mean_width), 2),
        "Independent_Scratch_Count": int(scratch_count),
    }


def classify_quality(damage: dict, warn_pct: float = 0.05, fail_pct: float = 0.50,
                     fail_count: int = 4) -> dict:
    """Hasar metriklerine gore otomatik kalite muayene karari (PASS / WARN / FAIL)."""
    pct = float(damage.get("Damage_Percentage", 0.0))
    cnt = int(damage.get("Independent_Scratch_Count", 0))
    length = int(damage.get("Total_Scratch_Length_px", 0))

    if cnt == 0 or pct < warn_pct:
        return {
            "status": "PASS",
            "label": "Sağlam (Geçti)",
            "reason": f"Önemli çizik tespit edilmedi (hasar %{pct:.3f}).",
        }
    if pct < fail_pct and cnt < fail_count:
        return {
            "status": "WARN",
            "label": "İnceleme Gerekli",
            "reason": f"Hafif yüzey çizikleri mevcut ({cnt} çizik, %{pct:.3f}, {length} px).",
        }
    return {
        "status": "FAIL",
        "label": "Hasarlı (Ret)",
        "reason": f"Eşik aşıldı ({cnt} bağımsız çizik, %{pct:.3f} hasar, {length} px uzunluk).",
    }
