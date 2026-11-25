import numpy as np
import cv2


def _prf(tp_p: float, n_pred: float, tp_g: float, n_gt: float) -> tuple:
    precision = tp_p / (n_pred + 1e-8)
    recall = tp_g / (n_gt + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return precision, recall, f1


def compute_academic_metrics(prediction_mask: np.ndarray, ground_truth_mask: np.ndarray) -> dict:
    """Piksel bazli kesin (strict) metrikler."""
    pred = prediction_mask > 0
    gt = ground_truth_mask > 0

    tp = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = tp / (union + 1e-8)
    precision, recall, f1 = _prf(tp, pred.sum(), tp, gt.sum())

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
    1-2 px'lik etiket kaymalarini cezalandirmaz.
    """
    pred = (prediction_mask > 0).astype(np.uint8)
    gt = (ground_truth_mask > 0).astype(np.uint8)
    n_pred, n_gt = pred.sum(), gt.sum()
    if n_pred == 0 or n_gt == 0:
        return {"Tol_Precision": 0.0, "Tol_Recall": 0.0, "Tol_F1": 0.0}

    dist_to_gt = cv2.distanceTransform(1 - gt, cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform(1 - pred, cv2.DIST_L2, 3)
    tp_p = np.count_nonzero((dist_to_gt <= tol) & (pred > 0))
    tp_g = np.count_nonzero((dist_to_pred <= tol) & (gt > 0))
    precision, recall, f1 = _prf(tp_p, n_pred, tp_g, n_gt)
    return {
        "Tol_Precision": round(float(precision), 4),
        "Tol_Recall": round(float(recall), 4),
        "Tol_F1": round(float(f1), 4),
    }


def analyze_damage(binary_mask: np.ndarray, skeleton_mask: np.ndarray) -> dict:
    total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
    defect_pixels = np.count_nonzero(binary_mask)
    scratch_length_pixels = np.count_nonzero(skeleton_mask)

    num_labels, _, _, _ = cv2.connectedComponentsWithStats((binary_mask > 0).astype(np.uint8), connectivity=8)
    scratch_count = max(0, num_labels - 1)
    mean_width = defect_pixels / scratch_length_pixels if scratch_length_pixels else 0.0

    return {
        "Damage_Percentage": round((defect_pixels / total_pixels) * 100.0, 4),
        "Total_Defect_Pixels": int(defect_pixels),
        "Total_Scratch_Length_px": int(scratch_length_pixels),
        "Mean_Scratch_Width_px": round(float(mean_width), 2),
        "Independent_Scratch_Count": int(scratch_count),
    }
