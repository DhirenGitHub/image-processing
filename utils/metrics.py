import os

import cv2
import numpy as np
import pandas as pd


def compute_metrics(pred_mask, gt_mask):
    """
    Compute segmentation metrics from binary masks.

    Args:
        pred_mask: numpy array, uint8, 0/255
        gt_mask:   numpy array, uint8, 0/255 (same shape)

    Returns:
        dict with keys: miou, dice, precision, recall, f1
    """
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    miou = intersection / union if union > 0 else 0.0
    dice = (2 * intersection) / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) > 0 else 0.0
    precision = intersection / pred.sum() if pred.sum() > 0 else 0.0
    recall = intersection / gt.sum() if gt.sum() > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "miou": miou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _load_binary(path):
    """Load any image as a binary uint8 mask (0/255)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return binary


def compute_batch_metrics(pred_dir, gt_dir):
    """
    Match prediction masks to ground-truth masks by filename stem and compute
    metrics for each pair.

    Matching rules:
      - Prediction files must end with ``_mymask.png``.
      - The corresponding ground-truth file is ``<stem>_mask.png`` where
        ``<stem>`` is the prediction filename with ``_mymask.png`` stripped.
      - If the ground-truth is not found under that name, a direct filename
        match (same basename) is tried as a fallback.
      - Ground-truth masks are resized to the prediction mask shape when they
        differ (nearest-neighbour, to preserve binary values).

    Args:
        pred_dir: directory containing ``*_mymask.png`` prediction files
        gt_dir:   directory containing ground-truth mask files

    Returns:
        df: pandas DataFrame with columns
            [image, miou, dice, precision, recall, f1, gt_found]
            Rows are sorted by image name. A summary MEAN row is appended.
    """
    pred_files = sorted(
        f for f in os.listdir(pred_dir) if f.endswith("_mymask.png")
    )

    rows = []
    for pred_fname in pred_files:
        stem = pred_fname[: -len("_mymask.png")]

        # Primary match: <stem>_mask.png
        gt_fname = stem + "_mask.png"
        gt_path = os.path.join(gt_dir, gt_fname)

        # Fallback: exact same basename
        if not os.path.isfile(gt_path):
            gt_path_fallback = os.path.join(gt_dir, pred_fname)
            if os.path.isfile(gt_path_fallback):
                gt_path = gt_path_fallback
            else:
                rows.append(
                    {"image": stem, "miou": None, "dice": None,
                     "precision": None, "recall": None, "f1": None,
                     "gt_found": False}
                )
                continue

        pred_mask = _load_binary(os.path.join(pred_dir, pred_fname))
        gt_mask   = _load_binary(gt_path)

        if pred_mask.shape != gt_mask.shape:
            gt_mask = cv2.resize(
                gt_mask,
                (pred_mask.shape[1], pred_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        m = compute_metrics(pred_mask, gt_mask)
        rows.append({"image": stem, **m, "gt_found": True})

    df = pd.DataFrame(rows, columns=["image", "miou", "dice", "precision", "recall", "f1", "gt_found"])

    # Append a MEAN row over matched pairs only
    matched = df[df["gt_found"] == True][["miou", "dice", "precision", "recall", "f1"]]
    if not matched.empty:
        mean_row = matched.mean().to_dict()
        mean_row.update({"image": "MEAN", "gt_found": None})
        df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)

    return df
