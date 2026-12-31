"""2D geometry helpers for distance and segment intersection."""

from __future__ import annotations

import math
from typing import Tuple

Point2D = Tuple[int, int]


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ccw(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def crosses(p1: Point2D, p2: Point2D, a: Point2D, b: Point2D) -> bool:
    """True if segment p1-p2 properly crosses segment a-b."""
    if p1 == p2 or a == b:
        return False
    return _ccw(p1, a, b) != _ccw(p2, a, b) and _ccw(p1, p2, a) != _ccw(p1, p2, b)


def intersection_point(p1: Point2D, p2: Point2D, a: Point2D, b: Point2D) -> Point2D:
    """Exact intersection point of segments p1-p2 and a-b (midpoint fallback if parallel)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = a
    x4, y4 = b
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    t = max(0.0, min(1.0, t))
    return (int(round(x1 + t * (x2 - x1))), int(round(y1 + t * (y2 - y1))))
