"""Armor plate dimensions, LED layout and LED light distribution (mm). No blender needed.

Object frame, shared by poses and labels: origin at the centre of the LED plane, seen from the
front +X is right, +Y is up along the plate and +Z points out of it.

[D] = manufacturer drawing, [P] = scaled off the manual's photo (about +/-0.5 mm),
[V] = fitted to DJI's footage of real plates, [G] = guess.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

ICON_DIR = Path(__file__).parent / "icons"

# envelope
PLATE_W, PLATE_L, PLATE_T = 141.0, 125.0, 21.3  # [D]
LEAN_DEG = 15.0  # [D] plate leans back from vertical
WALL_TO_FRONT = 76.6  # [D] mounting wall to front-bottom edge
BRACKET_W, BRACKET_SPACING, BRACKET_TOP = 15.0, 86.0, 133.0  # [D]

# frame, z measured from its front face
SIDE_BUMP, BUMP_HALF, BUMP_RAMP = 3.7, 31.0, 4.0  # [V], [P], [P]
CORNER, BEVEL_IN, BEVEL_DEPTH = 9.0, 4.9, 5.0  # [P], [P], [G]
OPEN_W, OPEN_H, OPEN_C = 61.8, 53.2, 7.6  # [P] opening, half sizes and chamfer
LIP_W, LIP_H, LIP_C = 59.2, 52.7, 8.6  # [P] window, half sizes and chamfer
WINDOW_Z, LED_Z, FLOOR_Z = -4.0, -4.4, -9.0  # [V] about 4 mm deep, [V], [G]

# LED matrix
PITCH, COLS, ROWS = 6.5, 16, 14  # [P], [V], [V]
BORDER_W, BORDER_H = 55.25, 48.75  # [P] half sizes of the border LED line, ratio checked in [V]

# Light per LED (mm^2 x floor brightness) for digit and border, share scattered by the cover, and
# scatter length in mm. [V], but LED centres are overexposed in the footage: their peak is a guess.
GLOW = {"red": (1176, 1824, 0.284, 1.8), "blue": (619, 1096, 0.19, 2.5)}
DOT_SIGMA, SCATTER_Z = 0.8, 1.1  # [V] LED size; scatter appears this far in front of the LEDs
GLOW_RES = 0.1  # mm per texel


@lru_cache
def load_icon(name: str) -> tuple[str, ...]:
    """rows of icons/NAME.txt: X is lit, . is off, # starts a comment"""
    path = ICON_DIR / f"{name}.txt"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in ICON_DIR.glob("*.txt")))
        raise ValueError(f"no icon {name!r} in {ICON_DIR} (found: {known})")

    lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
    rows = tuple(line for line in lines if line)

    if not rows or len({len(r) for r in rows}) != 1 or set("".join(rows)) - set("X."):
        raise ValueError(f"{path}: need equal-length rows of X and . only")
    if len(rows) > ROWS or len(rows[0]) > COLS:
        raise ValueError(f"{path}: larger than the {COLS}x{ROWS} matrix")

    return rows


def led_grid():
    xs = [(c - (COLS - 1) / 2) * PITCH for c in range(COLS)]
    ys = [((ROWS - 1) / 2 - r) * PITCH for r in range(ROWS)]
    return xs, ys


def icon_leds(icon: str) -> list[tuple[float, float]]:
    xs, ys = led_grid()
    rows = load_icon(icon)
    x0, y0 = (COLS - len(rows[0])) // 2, (ROWS - len(rows)) // 2
    return [
        (xs[x0 + c], ys[y0 + r])
        for r, row in enumerate(rows)
        for c, cell in enumerate(row)
        if cell == "X"
    ]


def border_leds() -> list[tuple[float, float]]:
    xs, ys = led_grid()
    points = [(x, s * BORDER_H) for x in xs for s in (1, -1)]
    points += [(s * BORDER_W, y) for y in ys for s in (1, -1)]
    points += [
        (sx * (BORDER_W - PITCH / 2), sy * (BORDER_H - PITCH / 2))
        for sx in (1, -1)
        for sy in (1, -1)
    ]
    return points


def border_corners() -> np.ndarray:
    """(4, 3) keypoints: where the border LED lines meet. TL, TR, BR, BL; object frame"""
    w, h = BORDER_W, BORDER_H
    return np.array([(-w, h, 0), (w, h, 0), (w, -h, 0), (-w, -h, 0)], dtype=float)


def octagon(w, h, c, z, bump=0.0):
    """chamfered rectangle (half sizes) with side bumps, counter-clockwise seen from +z"""
    b, b2 = BUMP_HALF, BUMP_HALF - BUMP_RAMP
    right = [(w, -h + c), (w, -b), (w + bump, -b2), (w + bump, b2), (w, b), (w, h - c)]
    half = [(w - c, -h), *right, (w - c, h)]
    return [(x, y, z) for x, y in half + [(-x, -y) for x, y in half]]


def frame_outline() -> np.ndarray:
    """(N, 3) points whose projection spans the whole plate, brackets excluded; object frame"""
    w, h = PLATE_W / 2 - SIDE_BUMP, PLATE_L / 2
    points = octagon(w, h, CORNER, -BEVEL_DEPTH, SIDE_BUMP)
    points += octagon(w, h, CORNER, -PLATE_T, SIDE_BUMP)
    points += octagon(w - 4.2, h - BEVEL_IN, CORNER - 1, 0)
    return np.array(points) - (0, 0, LED_Z)


def hull_points() -> np.ndarray:
    """(N, 3) points around everything that is rendered, brackets included; object frame"""
    lean = np.radians(LEAN_DEG)
    x = BRACKET_SPACING / 2 + BRACKET_W / 2
    # (distance from the wall, height) of the bracket ends, screw heads included
    side = [(0, 40), (0, BRACKET_TOP + 6), (45, BRACKET_TOP + 6)]
    foot = np.array([WALL_TO_FRONT, PLATE_T * np.sin(lean)])
    up, out = np.array([-np.sin(lean), np.cos(lean)]), np.array([np.cos(lean), np.sin(lean)])
    points = []
    for p in side:
        d = np.array(p) - foot
        points += [(s * x, d @ up - PLATE_L / 2, d @ out - LED_Z) for s in (-1, 1)]
    return np.vstack([frame_outline(), points])


def glow_layers(icon: str, team: str) -> tuple[np.ndarray, np.ndarray]:
    """(direct, scattered) light over the window, bottom row first, floor brightness = 1"""
    pad = 200
    nx, ny = (round(2 * v / GLOW_RES) + 2 * pad for v in (LIP_W, LIP_H))
    fx = np.fft.rfftfreq(nx, GLOW_RES)[None]
    fy = np.fft.fftfreq(ny, GLOW_RES)[:, None]
    x0, y0 = (nx - 1) / 2 * GLOW_RES, (ny - 1) / 2 * GLOW_RES
    digit, border, share, length = GLOW[team]

    spectrum = 0
    for points, energy in ((icon_leds(icon), digit), (border_leds(), border)):
        px, py = np.array(points).T
        ex = np.exp(-2j * np.pi * fx.T * (px + x0))
        ey = np.exp(-2j * np.pi * fy * (py + y0))
        spectrum = spectrum + energy * (ey @ ex.T)

    f2 = fx**2 + fy**2
    dot = np.exp(-2 * (np.pi * DOT_SIGMA) ** 2 * f2)
    halo = (1 + (2 * np.pi * length) ** 2 * f2) ** -1.5  # transform of exp(-r / length)

    def layer(otf):
        image = np.fft.irfft2(spectrum * dot * otf, s=(ny, nx))[pad:-pad, pad:-pad]
        return np.clip(image, 0, None).astype("f4") / GLOW_RES**2

    return layer(1 - share), layer(share * halo)
