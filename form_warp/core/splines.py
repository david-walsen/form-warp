# SPDX-License-Identifier: GPL-3.0-or-later

"""Interpolating bases shared by Curve, Sheet and Cage."""

import numpy as np


def natural_basis(t, knots):
    """Cardinal weights and first derivatives of a natural cubic spline."""
    count = len(knots)
    widths = np.diff(knots)
    eye = np.eye(count)
    slopes = np.diff(eye, axis=0) / widths[:, None]
    system = np.diag(2 * (widths[:-1] + widths[1:]))
    system += np.diag(widths[1:-1], -1) + np.diag(widths[1:-1], 1)
    seconds = np.zeros_like(eye)
    seconds[1:-1] = np.linalg.solve(system, 6 * np.diff(slopes, axis=0))

    i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, count - 2)
    width = widths[i, None]
    b = (t[:, None] - knots[i, None]) / width
    a = 1 - b
    left, right = seconds[i], seconds[i + 1]
    value = a * eye[i] + b * eye[i + 1] + width**2 / 6 * ((a**3 - a) * left + (b**3 - b) * right)
    slope = slopes[i] + width / 6 * ((1 - 3 * a**2) * left + (3 * b**2 - 1) * right)
    return value, slope


def cr_basis(t, n):
    """Weights of n controls at parameters t in [0, 1]: uniform Catmull-Rom, ends extrapolated."""
    t = np.clip(np.asarray(t, float), 0, 1) * (n - 1)
    i = np.minimum(t.astype(int), n - 2)
    f = t - i
    w = np.stack([(-f + 2 * f**2 - f**3) / 2, (2 - 5 * f**2 + 3 * f**3) / 2,
                  (f + 4 * f**2 - 3 * f**3) / 2, (-f**2 + f**3) / 2], 1)
    padded = np.zeros((len(t), n + 2))
    rows = np.arange(len(t))
    for k in range(4):
        padded[rows, i + k] += w[:, k]
    out = padded[:, 1:n + 1].copy()
    out[:, 0] += 2 * padded[:, 0]
    out[:, 1] -= padded[:, 0]
    out[:, n - 1] += 2 * padded[:, n + 1]
    out[:, n - 2] -= padded[:, n + 1]
    return out
