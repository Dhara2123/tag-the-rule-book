"""Confidence calibration: maps the model's stated confidence to the observed acceptance rate.

Fitted offline on a labelled split (isotonic regression, pool-adjacent-violators) and stored as a small JSON
curve ({"x": [...], "y": [...]}); applied at tag time by linear interpolation. Monotone, so tag order is kept.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

_cache: dict[str, "Calibrator | None"] = {}
_lock = threading.Lock()


class Calibrator:
    def __init__(self, xs: list[float], ys: list[float]):
        self.x = np.asarray(xs, dtype=float)
        self.y = np.asarray(ys, dtype=float)

    def __call__(self, conf: float) -> float:
        return float(np.clip(np.interp(conf, self.x, self.y), 0.0, 1.0))

    def to_json(self) -> str:
        return json.dumps({"x": [round(v, 4) for v in self.x], "y": [round(v, 4) for v in self.y]})


def fit(points: Iterable[tuple[float, float]], min_bin: int = 5) -> Calibrator:
    """points: (stated confidence, credit in [0, 1]). Returns a monotone non-decreasing curve on [0, 1]."""
    grouped: dict[float, list[float]] = {}
    for c, y in points:
        g = grouped.setdefault(round(float(c), 4), [0.0, 0])
        g[0] += float(y)
        g[1] += 1
    if not grouped:
        return Calibrator([0.0, 1.0], [0.0, 1.0])
    blocks: list[list[float]] = []  # [sum_y, n, sum_x]
    for c in sorted(grouped):
        sy, n = grouped[c]
        blocks.append([sy, n, c * n])
        while len(blocks) > 1 and (
            blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1] or blocks[-2][1] < min_bin
        ):
            y2, n2, x2 = blocks.pop()
            blocks[-1][0] += y2
            blocks[-1][1] += n2
            blocks[-1][2] += x2
    xs = [b[2] / b[1] for b in blocks]
    ys = [b[0] / b[1] for b in blocks]
    if xs[0] > 0.0:
        xs.insert(0, 0.0)
        ys.insert(0, ys[0])
    if xs[-1] < 1.0:
        xs.append(1.0)
        ys.append(ys[-1])
    return Calibrator(xs, ys)


def load(path: str) -> Calibrator | None:
    if not path:
        return None
    with _lock:
        if path in _cache:
            return _cache[path]
    cal = None
    p = Path(path)
    if p.exists():
        d = json.loads(p.read_text())
        cal = Calibrator(d["x"], d["y"])
    with _lock:
        _cache[path] = cal
    return cal
