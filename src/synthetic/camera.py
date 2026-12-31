"""From scene light to the 8-bit image our camera would deliver.

Fitted to photos of the legacy plates under our camera settings, so the color matrix and exposure
are ours. The glow in those photos passed through the old light bar covers, which makes BLOOM an
upper limit for the lens.
"""

import cv2
import numpy as np

# raw to linear sRGB, applied after clipping: that is what turns bright blue LEDs cyan
CCM = np.array([[1.596, -0.783, 0.187], [-0.284, 1.576, -0.291], [0.001, -0.220, 1.218]])
CCM /= CCM.sum(1, keepdims=True)
FLOOR_RAW = 0.08 * 2**-2.6  # floor brightness on the sensor at exposure 0, full scale is 1
BLOOM = ((0.0035, 12), (0.003, 40))  # share of the light, sigma in pixels
HUE = {"red": (1, 0.188, 0.033), "blue": (0.097, 0.316, 1)}  # LED color in raw RGB


def srgb_decode(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb_encode(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def picture_to_raw(bgr8: np.ndarray) -> np.ndarray:
    """undo `expose` for an ordinary picture, as far as clipping allows"""
    rgb = srgb_decode(bgr8[..., ::-1].astype("f4") / 255)
    return np.clip(rgb @ np.linalg.inv(CCM).T, 0, None).astype("f4")


def lens(image: np.ndarray, focus_sigma_px: float, bloom: float) -> np.ndarray:
    out = image * (1 - bloom * sum(share for share, _ in BLOOM))
    if focus_sigma_px > 0:
        out = cv2.GaussianBlur(out, (0, 0), focus_sigma_px)
    if bloom > 0:
        # wide blurs do not need full resolution
        h, w = image.shape[:2]
        small = cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        glow = sum(share * cv2.GaussianBlur(small, (0, 0), s / 4) for share, s in BLOOM)
        out += bloom * cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def expose(
    image: np.ndarray, exposure_ev: float, read_noise: float, full_well_e: float, bayer: bool, rng
) -> np.ndarray:
    """raw RGB scene light (floor = 1) to an 8-bit BGR image"""
    raw = np.clip(image * (FLOOR_RAW * 2**exposure_ev), 0, None)
    h, w = raw.shape[:2]
    if bayer:
        # RGGB mosaic
        mosaic = raw[..., 1].copy()
        mosaic[0::2, 0::2] = raw[0::2, 0::2, 0]
        mosaic[1::2, 1::2] = raw[1::2, 1::2, 2]
        raw = mosaic
    noise = np.sqrt(raw / full_well_e + read_noise**2)
    raw = np.clip(raw + noise * rng.standard_normal(raw.shape, "f4"), 0, 1)
    if bayer:
        # opencv names patterns after the second row's second and third pixel
        raw16 = np.round(raw * 65535).astype("u2")
        raw = cv2.cvtColor(raw16, cv2.COLOR_BayerBG2RGB).astype("f4") / 65535
    rgb = srgb_encode(np.clip(raw @ CCM.T.astype("f4"), 0, 1))
    return np.round(rgb[..., ::-1] * 255).astype("u1")
