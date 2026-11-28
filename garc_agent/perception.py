"""Frame perception: everything the policy knows comes from pixels.

No game-specific knowledge lives here — only generic, cheap image
statistics that work on any browser game: grayscale downscale, frame
differencing, the motion centroid and its per-tick drift, and a stall
detector based on an exact frame hash. Pure NumPy + Pillow, no model,
no network, runs on CPU in ~1 ms per frame at the sizes used here.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .types import Frame

_SMALL = (64, 48)  # (W, H) working resolution for perception


def to_gray_small(frame: Frame) -> np.ndarray:
    """Downscale to a small grayscale float array in [0, 1].

    Uses a real resample (not block averaging) so coordinates in the
    small frame stay proportional to coordinates on the real screen.
    """
    img = Image.fromarray(frame.pixels, mode="RGB").convert("L")
    img = img.resize(_SMALL, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def frame_hash(frame: Frame) -> str:
    """Stable hash of the downscaled frame, for stall detection."""
    small = to_gray_small(frame)
    q = (small * 15).astype(np.uint8)
    return hashlib.sha256(q.tobytes()).hexdigest()[:16]


@dataclass
class Motion:
    """What changed between the previous frame and this one."""

    amount: float  # fraction of pixels that changed materially
    centroid_y: float  # 0..1, vertical centre of the change
    centroid_x: float  # 0..1, horizontal centre of the change
    drift_y: float  # per-tick displacement of the change centroid
    drift_x: float  # per-tick displacement of the change centroid


def motion_between(prev: np.ndarray, cur: np.ndarray,
                   prev_centroid: tuple[float, float] | None) -> Motion:
    """Compare two downscaled grayscale frames."""
    diff = np.abs(cur - prev)
    mask = diff > 0.08
    amount = float(mask.mean())
    if amount < 1e-6:
        return Motion(0.0, 0.5, 0.5, 0.0, 0.0)
    ys, xs = np.nonzero(mask)
    weights = diff[mask]
    cy = float(np.average(ys, weights=weights) / cur.shape[0])
    cx = float(np.average(xs, weights=weights) / cur.shape[1])
    if prev_centroid is None:
        drift_y = drift_x = 0.0
    else:
        drift_y = cy - prev_centroid[0]
        drift_x = cx - prev_centroid[1]
    return Motion(amount, cy, cx, drift_y, drift_x)


@dataclass
class Perception:
    """Per-frame read-out handed to the policy."""

    gray: np.ndarray
    motion: Motion
    brightness: float
    frozen: bool  # identical to the previous frame
    frame_hash: str


class Perceptor:
    """Stateful frame reader: call `observe` once per tick."""

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._prev_hash: str | None = None
        self._prev_centroid: tuple[float, float] | None = None

    def observe(self, frame: Frame) -> Perception:
        gray = to_gray_small(frame)
        h = frame_hash(frame)
        frozen = h == self._prev_hash
        if self._prev_gray is None:
            motion = Motion(0.0, 0.5, 0.5, 0.0, 0.0)
        else:
            motion = motion_between(self._prev_gray, gray, self._prev_centroid)
        if motion.amount > 1e-6:
            self._prev_centroid = (motion.centroid_y, motion.centroid_x)
        self._prev_gray = gray
        self._prev_hash = h
        return Perception(
            gray=gray,
            motion=motion,
            brightness=float(gray.mean()),
            frozen=frozen,
            frame_hash=h,
        )
