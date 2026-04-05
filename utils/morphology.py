import cv2
import numpy as np
import os


def refine_mask(binary_mask, save_dir=None):
    """
    Stage 4 — Morphological refinement.

    Runs: CLOSE → fill holes → OPEN → largest contour, in strict order.

    Args:
        binary_mask: uint8 0/255 mask from segment()
        save_dir:    if provided, saves intermediate images here

    Returns:
        largest_mask: uint8 0/255 mask of the largest blob
        largest:      contour array (or None if no contours found)
    """
    # Step 1: CLOSE — bridge small gaps in the PMY boundary
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "07_after_close.jpg"), closed)

    # Step 2: FILL HOLES via flood-fill from corner + invert
    filled = closed.copy()
    h, w = filled.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(filled, flood_mask, (0, 0), 255)
    filled_inv = cv2.bitwise_not(filled)
    filled = cv2.bitwise_or(closed, filled_inv)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "08_after_fill.jpg"), filled)

    # Step 3: OPEN — remove noise blobs smaller than the PMY
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel_open)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "09_after_open.jpg"), opened)

    # Step 4: LARGEST CONTOUR — keep only the biggest blob
    contours, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.zeros_like(binary_mask), None

    largest = max(contours, key=cv2.contourArea)
    largest_mask = np.zeros_like(opened)
    cv2.drawContours(largest_mask, [largest], -1, 255, thickness=cv2.FILLED)

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "10_largest_contour.jpg"), largest_mask)

    return largest_mask, largest


def finalise(img_bgr, largest_contour, save_dir=None):
    """
    Stage 5 — Contour refinement + output generation.

    Applies convex hull + approxPolyDP smoothing, then produces:
      - seg_output:    white background with PMY in original colour
      - binary_output: white PMY, black background (for semantic part)

    Args:
        img_bgr:          original (preprocessed) BGR image
        largest_contour:  contour array from refine_mask()
        save_dir:         if provided, saves intermediate images here

    Returns:
        seg_output:    uint8 BGR image
        binary_output: uint8 single-channel mask
    """
    h, w = img_bgr.shape[:2]

    # Smooth contour directly — approxPolyDP removes jagged pixels without
    # filling the natural concavities that convex hull would destroy.
    # epsilon=0.005 * perimeter keeps the shape faithful while removing noise.
    epsilon = 0.005 * cv2.arcLength(largest_contour, True)
    smooth = cv2.approxPolyDP(largest_contour, epsilon, True)

    if save_dir:
        smooth_vis = np.zeros((h, w), np.uint8)
        cv2.drawContours(smooth_vis, [smooth], -1, 255, thickness=cv2.FILLED)
        cv2.imwrite(os.path.join(save_dir, "11_convex_hull.jpg"), smooth_vis)

    # Segmentation output: white background, PMY in original colour
    pmy_mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(pmy_mask, [smooth], -1, 255, thickness=cv2.FILLED)
    seg_output = np.where(pmy_mask[:, :, np.newaxis] > 0, img_bgr, 255).astype(np.uint8)

    # Binary mask output: white PMY, black background
    binary_output = pmy_mask

    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "12_final_output.jpg"), seg_output)

    return seg_output, binary_output
