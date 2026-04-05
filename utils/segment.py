import cv2
import numpy as np
import os

# HSV hue range for PMY (purple/violet staining)
# Tune HSV_LOWER/UPPER if performance is poor on a subset — but use ONE set for all images.
HSV_LOWER = np.array([125, 45, 30])    # hue, sat, val lower bounds
HSV_UPPER = np.array([165, 255, 255])  # hue, sat, val upper bounds


def extract_colour_channels(img_bgr):
    """Return (a_channel, hsv) from a BGR image."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    a_channel = lab[:, :, 1]   # A-channel: green(−) → magenta(+)
    return a_channel, hsv


def segment(img_bgr, save_dir=None):
    """
    Stage 2 & 3 — Colour-space analysis + multi-cue segmentation.

    Combines an Otsu threshold on the LAB A-channel with an HSV hue-range
    mask via intersection to minimise false positives.

    Args:
        img_bgr:  preprocessed BGR image, uint8
        save_dir: if provided, saves intermediate images here

    Returns:
        combined:   intersection mask (uint8, 0/255)
        otsu_mask:  A-channel Otsu mask
        hsv_mask:   HSV hue-range mask
    """
    a_channel, hsv = extract_colour_channels(img_bgr)

    # Cue 1: Otsu threshold on A-channel
    _, otsu_mask = cv2.threshold(
        a_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Cue 2: HSV hue range mask
    hsv_mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)

    # Intersection: pixel must pass BOTH tests
    combined = cv2.bitwise_and(otsu_mask, hsv_mask)

    if save_dir:
        # Visualise A-channel as greyscale
        a_vis = cv2.cvtColor(a_channel, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(save_dir, "04_lab_a_channel.jpg"), a_vis)
        cv2.imwrite(os.path.join(save_dir, "05_hsv_mask.jpg"), hsv_mask)
        cv2.imwrite(os.path.join(save_dir, "06_intersection_mask.jpg"), combined)

    return combined, otsu_mask, hsv_mask
