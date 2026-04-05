"""
evaluate.py — Evaluate predicted masks against ground truth.

Usage:
  python evaluate.py --pred_dir dataset/student_masks/ \
                     --gt_dir   "Ground Truth/Ground Truth/PMY/" \
                     --output   results.csv
"""

import argparse

from utils.metrics import compute_batch_metrics

METRIC_COLS = ["miou", "dice", "precision", "recall", "f1"]
COL_HEADERS = ["Image", "mIoU", "Dice", "Precision", "Recall", "F1"]
COL_WIDTHS  = [45,       7,      7,      10,          8,        7]


def _fmt(val):
    """Format a metric value, or '-' if missing."""
    if val is None:
        return "-"
    return f"{float(val):.4f}"


def _rule(char="-"):
    return "  ".join(char * w for w in COL_WIDTHS)


def _row(cells):
    return "  ".join(str(c).ljust(w) for c, w in zip(cells, COL_WIDTHS))


def print_table(df):
    """Print a fixed-width table; MEAN row separated by a rule."""
    data    = df[df["image"] != "MEAN"]
    mean_df = df[df["image"] == "MEAN"]

    print(_rule("="))
    print(_row(COL_HEADERS))
    print(_rule("="))

    for _, r in data.iterrows():
        gt_flag = "" if r.get("gt_found", True) else "  [no GT]"
        name = str(r["image"])[:COL_WIDTHS[0]]
        cells = [name] + [_fmt(r[c]) for c in METRIC_COLS]
        print(_row(cells) + gt_flag)

    if not mean_df.empty:
        print(_rule("-"))
        r = mean_df.iloc[0]
        cells = ["MEAN"] + [_fmt(r[c]) for c in METRIC_COLS]
        print(_row(cells))

    print(_rule("="))


def main():
    parser = argparse.ArgumentParser(description="Evaluate predicted masks vs ground truth")
    parser.add_argument("--pred_dir", required=True,       help="Directory of *_mymask.png files")
    parser.add_argument("--gt_dir",   required=True,       help="Directory of ground-truth masks")
    parser.add_argument("--output",   default="results.csv", help="Output CSV path")
    args = parser.parse_args()

    df = compute_batch_metrics(args.pred_dir, args.gt_dir)

    if df.empty or len(df) == 0:
        print("No prediction/ground-truth pairs found.")
        return

    matched   = df[(df["image"] != "MEAN") & (df.get("gt_found", True) == True)]
    unmatched = df[(df["image"] != "MEAN") & (df.get("gt_found", True) == False)] \
                if "gt_found" in df.columns else df.iloc[0:0]

    print(f"\nMatched: {len(matched)}  |  No GT found: {len(unmatched)}\n")
    print_table(df)

    df.to_csv(args.output, index=False, float_format="%.4f")
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
