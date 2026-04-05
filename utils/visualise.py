import cv2
import numpy as np
import os

STAGE_LABELS = [
    "01 Original",
    "02 CLAHE",
    "03 Denoised",
    "04 LAB A-Channel",
    "05 HSV Mask",
    "06 Intersection",
    "07 After Close",
    "08 After Fill",
    "09 After Open",
    "10 Largest Contour",
    "11 Convex Hull",
    "12 Final Output",
    "13 Binary Mask",
]

THUMB_W, THUMB_H = 220, 220
LABEL_H = 28
COLS = 4
BG_COLOUR = (30, 30, 30)        # dark background between tiles
LABEL_BG   = (50, 50, 50)       # label bar background
LABEL_FG   = (210, 210, 210)    # label text colour


def _make_tile(img, label):
    """
    Build one (THUMB_W) x (THUMB_H + LABEL_H) BGR tile.

    Args:
        img:   BGR or grayscale uint8 image, or None
        label: string to render in the label bar

    Returns:
        tile: uint8 BGR array of shape (THUMB_H + LABEL_H, THUMB_W, 3)
    """
    tile_h = THUMB_H + LABEL_H

    if img is None:
        tile = np.zeros((tile_h, THUMB_W, 3), np.uint8)
    else:
        # Grayscale → BGR
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        thumb = cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        tile = np.zeros((tile_h, THUMB_W, 3), np.uint8)
        tile[:THUMB_H] = thumb

    # Label bar
    tile[THUMB_H:] = LABEL_BG
    cv2.putText(
        tile,
        label,
        (6, THUMB_H + LABEL_H - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        LABEL_FG,
        1,
        cv2.LINE_AA,
    )
    return tile


def make_montage(images, labels=None, thumb_size=(THUMB_W, THUMB_H), cols=COLS):
    """
    Arrange a list of images into a grid montage.

    Args:
        images:     list of up to 13 BGR/grayscale uint8 arrays or None entries
        labels:     list of label strings — defaults to STAGE_LABELS
        thumb_size: (width, height) of each thumbnail (default 220×220)
        cols:       number of columns in the grid (default 4)

    Returns:
        montage: uint8 BGR numpy array
    """
    global THUMB_W, THUMB_H
    THUMB_W, THUMB_H = thumb_size

    if labels is None:
        labels = STAGE_LABELS

    # Pad to full grid
    n = len(images)
    rows = (n + cols - 1) // cols
    total = rows * cols
    images = list(images) + [None] * (total - n)
    labels = list(labels) + [""] * (total - len(labels))

    tiles = [_make_tile(img, lbl) for img, lbl in zip(images, labels)]

    tile_h = THUMB_H + LABEL_H
    row_imgs = []
    for r in range(rows):
        row_tiles = tiles[r * cols: (r + 1) * cols]
        # Add 1px separator between tiles
        row = np.full((tile_h, 1, 3), BG_COLOUR, np.uint8)
        for t in row_tiles:
            row = np.hstack([row, t, np.full((tile_h, 1, 3), BG_COLOUR, np.uint8)])
        row_imgs.append(row)

    # Add 1px separator between rows
    sep = np.full((1, row_imgs[0].shape[1], 3), BG_COLOUR, np.uint8)
    montage = sep.copy()
    for r in row_imgs:
        montage = np.vstack([montage, r, sep])

    return montage


def save_montage(images, out_path, labels=None, thumb_size=(THUMB_W, THUMB_H), cols=COLS):
    """
    Build and save a montage to disk.

    Args:
        images:     list of BGR/grayscale uint8 arrays or None entries
        out_path:   file path to write (extension determines format)
        labels:     label strings — defaults to STAGE_LABELS
        thumb_size: (width, height) per thumbnail
        cols:       grid columns

    Returns:
        out_path: the path that was written
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    montage = make_montage(images, labels=labels, thumb_size=thumb_size, cols=cols)
    cv2.imwrite(out_path, montage)
    return out_path
