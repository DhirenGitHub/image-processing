import cv2
import numpy as np
import os


def preprocess(img_bgr, save_dir=None):
    """
    Stage 1 — Preprocessing.

    Applies CLAHE on the L-channel then bilateral filtering to normalise
    image quality before segmentation.

    Args:
        img_bgr:  numpy array, BGR, uint8
        save_dir: if provided, saves intermediate images here

    Returns:
        denoised: preprocessed image, same shape/dtype as input
    """
    # --- save original ---
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "01_original.jpg"), img_bgr)

    # 1. Convert to LAB
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    # 2. CLAHE on L-channel only
    #    clipLimit=2.0, tileGridSize=(8,8) — do NOT change without re-tuning thresholds
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "02_clahe.jpg"), enhanced)

    # 3. Bilateral filter — edge-preserving denoise
    #    d=9, sigmaColor=75, sigmaSpace=75 — tuned for blood smear images
    denoised = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "03_denoised.jpg"), denoised)

    return denoised
