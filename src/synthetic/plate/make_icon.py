"""Turn a picture into an LED icon.

$ python3 -m synthetic.plate.make_icon picture.png NAME

Writes plate/icons/NAME.txt (X is lit, . is off). Check it and touch it up by hand: thin lines
rarely survive a 16x14 grid. Lit means dark on a light background, or the opposite with --invert.
"""

import argparse

import cv2
import numpy as np

from synthetic.plate.geometry import COLS, ICON_DIR, ROWS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("picture")
    parser.add_argument("name")
    parser.add_argument("--size", type=int, default=12, help="longer side in LEDs")
    parser.add_argument("--invert", action="store_true", help="light icon on dark")
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="covered share that lights an LED"
    )
    args = parser.parse_args()

    image = cv2.imread(args.picture, cv2.IMREAD_UNCHANGED)
    if image is None:
        parser.error(f"cannot read {args.picture}")
    image = image.astype(float) / np.iinfo(image.dtype).max
    if image.ndim == 2:
        image = image[..., None]
    paper = 0.0 if args.invert else 1.0
    if image.shape[2] == 4:
        image = image[..., :3] * image[..., 3:] + paper * (1 - image[..., 3:])
    ink = (np.abs(image.mean(-1) - paper) > 0.5).astype("f4")
    if not ink.any():
        parser.error("nothing would be lit; try --invert")

    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    ink = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = ink.shape
    k = min(args.size / max(w, h), COLS / w, ROWS / h)
    size = max(1, round(w * k)), max(1, round(h * k))
    lit = cv2.resize(ink, size, interpolation=cv2.INTER_AREA) >= args.threshold

    path = ICON_DIR / f"{args.name}.txt"
    if path.exists():
        parser.error(f"{path} already exists")
    text = "\n".join("".join("X" if v else "." for v in row) for row in lit) + "\n"
    path.write_text(text)
    print(path, text, sep="\n")


if __name__ == "__main__":
    main()
