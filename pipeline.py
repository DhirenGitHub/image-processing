"""
pipeline.py — PMY segmentation pipeline (single image or batch of 9).

Usage
-----
Single image:
    python pipeline.py --input path/to/image.png \
                       --output "Results 2026 IIP - GroupXXX/" \
                       --difficulty easy --index 1 \
                       [--gt_dir "Ground Truth/Ground Truth/PMY/"]

Batch (all 9 images):
    python pipeline.py --batch \
                       --input_dir  "Results 2026 IIP - GroupXXX/001 - Input Images/" \
                       --output_dir "Results 2026 IIP - GroupXXX/" \
                       [--gt_dir "Ground Truth/Ground Truth/PMY/"]

Expected input_dir layout for batch mode:
    001 - Input Images/
    ├── 001 - Easy/    (3 images)
    ├── 002 - Medium/  (3 images)
    └── 003 - Hard/    (3 images)
"""

import argparse
import os
import sys

import cv2
import numpy as np

from utils.preprocess import preprocess
from utils.segment import segment
from utils.morphology import refine_mask, finalise
from utils.visualise import save_montage, STAGE_LABELS
from utils.metrics import compute_metrics

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIFFICULTIES = ("easy", "medium", "hard")

# Map sub-folder names found in 001 - Input Images → canonical difficulty
FOLDER_TO_DIFF = {
    "001 - Easy":   "easy",
    "002 - Medium": "medium",
    "003 - Hard":   "hard",
    "easy":         "easy",
    "medium":       "medium",
    "hard":         "hard",
}

# Canonical difficulty → output sub-folder name (003 / 002)
DIFF_TO_FOLDER = {
    "easy":   "001 - Easy",
    "medium": "002 - Medium",
    "hard":   "003 - Hard",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def _read_stage(save_dir, filename):
    """Read a saved intermediate back as BGR; return None on failure."""
    if save_dir is None:
        return None
    path = os.path.join(save_dir, filename)
    img = cv2.imread(path)
    return img  # None if file missing


def run_pipeline(img_bgr, save_dir=None):
    """
    Execute all five pipeline stages on one BGR image.

    Intermediate arrays that are not returned by the util functions are read
    back from save_dir (if provided) so the full 13-element list for the
    montage can always be assembled.

    Args:
        img_bgr:  uint8 BGR numpy array
        save_dir: directory for numbered intermediate JPEGs (None = skip)

    Returns:
        seg_output:    uint8 BGR — white background, PMY in original colour
        binary_output: uint8 single-channel — white PMY, black background
        stages:        list of 13 arrays (BGR or grayscale) aligned to
                       STAGE_LABELS; entries may be None when save_dir=None
    """
    h, w = img_bgr.shape[:2]
    original = img_bgr.copy()

    # ------------------------------------------------------------------
    # Stage 1 — preprocess  (saves 01_original, 02_clahe, 03_denoised)
    # ------------------------------------------------------------------
    denoised = preprocess(img_bgr, save_dir=save_dir)

    # ------------------------------------------------------------------
    # Stage 2 & 3 — segment  (saves 04_lab_a_channel, 05_hsv_mask,
    #                          06_intersection_mask)
    # ------------------------------------------------------------------
    combined, _otsu, hsv_mask = segment(denoised, save_dir=save_dir)

    # ------------------------------------------------------------------
    # Stage 4 — morphological refinement
    #           (saves 07_after_close, 08_after_fill, 09_after_open,
    #            10_largest_contour)
    # ------------------------------------------------------------------
    largest_mask, largest_contour = refine_mask(combined, save_dir=save_dir)

    # ------------------------------------------------------------------
    # Stage 5 — finalise  (saves 11_convex_hull, 12_final_output)
    # ------------------------------------------------------------------
    if largest_contour is None:
        seg_output    = np.full_like(img_bgr, 255)
        binary_output = np.zeros((h, w), np.uint8)
    else:
        seg_output, binary_output = finalise(denoised, largest_contour, save_dir=save_dir)

    # Save binary mask as stage 13
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "13_binary_mask.jpg"), binary_output)

    # ------------------------------------------------------------------
    # Assemble 13-element stage list for the montage.
    # Stages returned directly by utils are used as-is; the rest are read
    # back from the saved JPEGs (grayscale masks are stored as BGR on disk).
    # ------------------------------------------------------------------
    stages = [
        original,                                        # 01
        _read_stage(save_dir, "02_clahe.jpg"),           # 02 — inside preprocess
        denoised,                                        # 03
        _read_stage(save_dir, "04_lab_a_channel.jpg"),   # 04 — inside segment
        hsv_mask,                                        # 05
        combined,                                        # 06
        _read_stage(save_dir, "07_after_close.jpg"),     # 07 — inside refine_mask
        _read_stage(save_dir, "08_after_fill.jpg"),      # 08
        _read_stage(save_dir, "09_after_open.jpg"),      # 09
        largest_mask,                                    # 10
        _read_stage(save_dir, "11_convex_hull.jpg"),     # 11 — inside finalise
        seg_output,                                      # 12
        binary_output,                                   # 13
    ]

    return seg_output, binary_output, stages


# ---------------------------------------------------------------------------
# GT lookup
# ---------------------------------------------------------------------------

def _find_gt(stem, gt_dir):
    """
    Return path to the ground-truth mask for *stem*, or None if not found.

    Tries:
      1. <gt_dir>/<stem>_mask.png   (dataset convention)
      2. <gt_dir>/<stem>.png
    """
    if gt_dir is None:
        return None
    for suffix in ("_mask.png", ".png"):
        candidate = os.path.join(gt_dir, stem + suffix)
        if os.path.isfile(candidate):
            return candidate
    return None


def _print_miou(stem, seg_binary, gt_path):
    """Load GT mask, compute mIoU against seg_binary, and print."""
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        print(f"  [warn] could not read GT: {gt_path}")
        return
    _, gt_bin = cv2.threshold(gt, 127, 255, cv2.THRESH_BINARY)
    if seg_binary.shape != gt_bin.shape:
        gt_bin = cv2.resize(
            gt_bin,
            (seg_binary.shape[1], seg_binary.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    m = compute_metrics(seg_binary, gt_bin)
    print(
        f"  mIoU={m['miou']:.4f}  Dice={m['dice']:.4f}  "
        f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
    )


# ---------------------------------------------------------------------------
# Single-image processing
# ---------------------------------------------------------------------------

def process_single(input_path, output_root, difficulty, index, gt_dir=None):
    """
    Process one image and write all outputs to the correct spec locations.

    Writes:
      002 - Image Processing Pipeline/<diff_folder>/<stem>/  — 13 JPEGs + montage
      003 - Output Images/<diff_folder>/<stem>-<diff>_<idx>.jpg
      003 - Output Images/<diff_folder>/<stem>_mymask.png
    """
    img = cv2.imread(input_path)
    if img is None:
        print(f"ERROR: cannot read '{input_path}'", file=sys.stderr)
        sys.exit(1)

    stem = os.path.splitext(os.path.basename(input_path))[0]
    diff_folder = DIFF_TO_FOLDER[difficulty]

    # ---- 002 intermediate directory ----------------------------------------
    inter_dir = os.path.join(
        output_root, "002 - Image Processing Pipeline", diff_folder, stem
    )
    os.makedirs(inter_dir, exist_ok=True)

    # ---- Run pipeline -------------------------------------------------------
    seg_output, binary_output, stages = run_pipeline(img, save_dir=inter_dir)

    # ---- 003 segmentation output (white bg + original PMY colour) ----------
    out_dir = os.path.join(output_root, "003 - Output Images", diff_folder)
    os.makedirs(out_dir, exist_ok=True)

    seg_name  = f"{stem}-{difficulty}_{index}.jpg"
    mask_name = f"{stem}_mymask.png"

    cv2.imwrite(os.path.join(out_dir, seg_name),  seg_output)
    cv2.imwrite(os.path.join(out_dir, mask_name), binary_output)

    print(f"[{difficulty}_{index}] {stem}")
    print(f"  seg  -> {os.path.join(out_dir, seg_name)}")
    print(f"  mask -> {os.path.join(out_dir, mask_name)}")

    # ---- Optional mIoU vs ground truth -------------------------------------
    gt_path = _find_gt(stem, gt_dir)
    gt_img = None
    if gt_path:
        _print_miou(stem, binary_output, gt_path)
        gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    elif gt_dir:
        print(f"  [warn] no GT found for '{stem}' in '{gt_dir}'")

    # ---- Montage (all stages + GT at the end) -------------------------------
    montage_stages = stages + [gt_img]
    montage_labels = STAGE_LABELS + ["14 Ground Truth"]

    # Save into 002 sub-folder (archive copy)
    save_montage(montage_stages, os.path.join(inter_dir, "00_MONTAGE.jpg"), labels=montage_labels)

    # Also save to FINAL/output/ for quick viewing
    quick_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(quick_dir, exist_ok=True)
    quick_path = os.path.join(quick_dir, f"{stem}-{difficulty}_{index}_MONTAGE.jpg")
    save_montage(montage_stages, quick_path, labels=montage_labels)
    print(f"  montage -> {quick_path}")


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_batch(input_dir, output_dir, gt_dir=None):
    """
    Process all 9 images organised under difficulty sub-folders.

    Iterates sub-folders in sorted order; within each sub-folder images are
    sorted alphabetically so the index (1, 2, 3) is deterministic.
    """
    counters = {"easy": 0, "medium": 0, "hard": 0}

    for folder_name in sorted(os.listdir(input_dir)):
        difficulty = FOLDER_TO_DIFF.get(folder_name)
        if difficulty is None:
            continue
        sub_dir = os.path.join(input_dir, folder_name)
        if not os.path.isdir(sub_dir):
            continue

        for fname in sorted(os.listdir(sub_dir)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                continue
            counters[difficulty] += 1
            idx = counters[difficulty]
            process_single(
                os.path.join(sub_dir, fname),
                output_dir,
                difficulty,
                idx,
                gt_dir=gt_dir,
            )

    total = sum(counters.values())
    print(f"\nDone — {total} image(s) processed "
          f"(easy={counters['easy']}, medium={counters['medium']}, hard={counters['hard']})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="PMY segmentation pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input",      help="Path to a single input image")
    parser.add_argument("--output",     help="Output root (Results folder) — single-image mode")
    parser.add_argument("--difficulty", choices=DIFFICULTIES,
                        help="Difficulty label: easy | medium | hard")
    parser.add_argument("--index",      type=int, choices=(1, 2, 3),
                        help="Image index within difficulty: 1 | 2 | 3")
    parser.add_argument("--batch",      action="store_true",
                        help="Process all 9 images from --input_dir")
    parser.add_argument("--input_dir",  help="Input root for batch mode")
    parser.add_argument("--output_dir", help="Output root for batch mode")
    parser.add_argument("--gt_dir",     default=None,
                        help="(Optional) Ground-truth mask directory for mIoU reporting")
    args = parser.parse_args()

    if args.batch:
        if not args.input_dir or not args.output_dir:
            parser.error("--batch requires --input_dir and --output_dir")
        process_batch(args.input_dir, args.output_dir, gt_dir=args.gt_dir)
    else:
        if not all([args.input, args.output, args.difficulty, args.index]):
            parser.error(
                "Single-image mode requires --input, --output, --difficulty, --index"
            )
        process_single(
            args.input, args.output, args.difficulty, args.index, gt_dir=args.gt_dir
        )


if __name__ == "__main__":
    main()
