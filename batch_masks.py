"""
batch_masks.py — Generate _mymask.png files for all 16K dataset images.

Usage:
  python batch_masks.py --input_dir dataset/images/ \\
                        --output_dir dataset/student_masks/ \\
                        --workers 8

Failed images are logged to failed_images.txt (not silently dropped).
"""

import argparse
import multiprocessing
import os
import traceback

import cv2
from tqdm import tqdm

from pipeline import run_pipeline


def _process_one(args):
    """Worker function — must be top-level for multiprocessing pickling."""
    img_path, output_dir = args
    try:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"cv2.imread returned None for {img_path}")

        _, binary_mask, _stages = run_pipeline(img, save_dir=None)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(output_dir, f"{stem}_mymask.png")
        cv2.imwrite(out_path, binary_mask)
        return None  # success
    except Exception:
        return f"{img_path}\n{traceback.format_exc()}"


def main():
    parser = argparse.ArgumentParser(description="Batch mask generation for 16K dataset")
    parser.add_argument("--input_dir", required=True, help="Directory containing input images")
    parser.add_argument("--output_dir", required=True, help="Directory for _mymask.png outputs")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, multiprocessing.cpu_count() - 1),
        help="Number of parallel worker processes",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    image_paths = sorted(
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in extensions
    )

    if not image_paths:
        print(f"No images found in {args.input_dir}")
        return

    print(f"Processing {len(image_paths)} images with {args.workers} workers...")

    tasks = [(p, args.output_dir) for p in image_paths]
    failed = []

    with multiprocessing.Pool(processes=args.workers) as pool:
        for result in tqdm(pool.imap_unordered(_process_one, tasks), total=len(tasks)):
            if result is not None:
                failed.append(result)

    if failed:
        fail_log = os.path.join(args.output_dir, "failed_images.txt")
        with open(fail_log, "w") as f:
            f.write("\n---\n".join(failed))
        print(f"\n{len(failed)} images failed. See {fail_log}")
    else:
        print("\nAll images processed successfully.")


if __name__ == "__main__":
    main()
