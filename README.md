# COMP2032 — Blood Cell Segmentation (GroupXXX)

## Requirements

```bash
pip install -r requirements.txt
```

---

## Reproducing All Outputs

### 1 — Segment the 9 chosen images (batch)

Organise your 9 input images into difficulty sub-folders first:

```
Results 2026 IIP - GroupXXX/001 - Input Images/
├── 001 - Easy/   ← 3 images
├── 002 - Medium/ ← 3 images
└── 003 - Hard/   ← 3 images
```

Then run:

```bash
python pipeline.py --batch \
  --input_dir  "Results 2026 IIP - GroupXXX/001 - Input Images/" \
  --output_dir "Results 2026 IIP - GroupXXX/"
```

Outputs written to:
- `002 - Image Processing Pipeline/<difficulty>/<image_stem>/01_original.jpg` … `12_final_output.jpg`
- `003 - Output Images/<difficulty>/<stem>-<difficulty>_<index>.jpg`

### 2 — Single image (development / re-run one image)

```bash
python pipeline.py \
  --input path/to/PMY_0042.png \
  --output "Results 2026 IIP - GroupXXX/" \
  --difficulty easy \
  --index 1
```

### 3 — Generate masks for the full dataset (semantic part)

```bash
python batch_masks.py \
  --input_dir  "Naturalize Dataset/Naturalize Dataset/PMY/" \
  --output_dir dataset/student_masks/ \
  --workers 8
```

Produces `<stem>_mymask.png` for every image. Failed images logged to `dataset/student_masks/failed_images.txt`.

### 4 — Local evaluation vs ground truth

```bash
python evaluate.py \
  --pred_dir dataset/student_masks/ \
  --gt_dir   "Ground Truth/Ground Truth/PMY/" \
  --output   results.csv
```

Prints per-image mIoU, Dice, Precision, Recall, F1 and saves `results.csv`.

---

## Output Naming Convention

| Output type | Extension | Example |
|-------------|-----------|---------|
| Segmentation (003) | `.jpg` | `PMY_0042-easy_1.jpg` |
| Semantic mask | `.png` | `PMY_0042_mymask.png` |
| Pipeline intermediates | `.jpg` | `07_after_close.jpg` |

---

## Key Parameters

| Parameter | File | Default | Notes |
|-----------|------|---------|-------|
| `HSV_LOWER` | `utils/segment.py` | `[125, 45, 30]` | Hue/sat/val lower bound |
| `HSV_UPPER` | `utils/segment.py` | `[165, 255, 255]` | Hue/sat/val upper bound |
| `kernel_close` | `utils/morphology.py` | 15×15 ellipse | Gap bridging |
| `kernel_open` | `utils/morphology.py` | 5×5 ellipse | Noise removal |
| `clipLimit` (CLAHE) | `utils/preprocess.py` | 2.0 | Contrast normalisation |

**One parameter set for all images** — do not add per-image conditionals.
