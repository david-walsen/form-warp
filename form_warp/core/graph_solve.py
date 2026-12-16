# SPDX-License-Identifier: GPL-3.0-or-later

"""Preconditioned graph solves for Curve and Sheet coordinates.

Coarsening is confined to the preconditioner. Every residual, stopping
test and output sample is on the original graph.
"""

import numpy as np


def _laplacian(i, j, weight, degree):
    n = len(degree)
    if weight is None:

        def apply(x):
            return degree * x - np.bincount(i, x[j], n) - np.bincount(j, x[i], n)
    else:

        def apply(x):
            return (
                degree * x
                - np.bincount(i, weight * x[j], n)
                - np.bincount(j, weight * x[i], n)
            )

    return apply


def _groups(i, j, n):
    """Assign neighbors to local maxima of a fixed shuffle, independent of mesh ordering patterns."""
    priority = np.random.default_rng(0).permutation(n)
    best = priority.copy()
    np.maximum.at(best, i, priority[j])
    np.maximum.at(best, j, priority[i])
    owner = np.argsort(priority)[best]
    while not np.array_equal(owner, owner[owner]):
        owner = owner[owner]
    roots = owner == np.arange(n)
    return (roots.cumsum() - 1)[owner], int(roots.sum())


def _cycle(i, j, weight, degree, relaxation):
    """One symmetric V-cycle. The diagonal includes any edges to fixed vertices."""
    n = len(degree)
    if n <= 80:
        matrix = np.diag(degree)
        matrix[i, j] = matrix[j, i] = -1 if weight is None else -weight
        # The unpinned system has a constant null mode.
        inverse = np.linalg.pinv(matrix, hermitian=True, rcond=1e-12)
        return lambda r: inverse @ r

    group, count = _groups(i, j, n)
    damp = relaxation / degree
    if count >= 0.8 * n or count == 1:
        return lambda r: damp * r

    # Sum the energy of edges crossing each pair of aggregates. Internal
    # edges vanish for a constant correction within each aggregate.
    a, b = group[i], group[j]
    cross = a != b
    key = np.minimum(a, b) * count + np.maximum(a, b)
    pairs, index = np.unique(key[cross], return_inverse=True)
    u, v = np.divmod(pairs, count)
    w = np.bincount(index, None if weight is None else weight[cross]).astype(
        float, copy=False
    )
    lap = _laplacian(i, j, weight, degree)
    pins = np.maximum(lap(np.ones(n)), 0)
    diag = (
        np.bincount(group, pins, count)
        + np.bincount(u, w, count)
        + np.bincount(v, w, count)
    )
    coarse = _cycle(u, v, w, diag, relaxation)

    def step(r):
        x = damp * r
        residual = np.bincount(group, r - lap(x), count)
        # Constant interpolation overestimates the energy of smooth modes.
        # A doubled coarse correction compensates for that stiffness.
        x += 2 * coarse(residual)[group]
        return x + damp * (r - lap(x))

    return step


class Laplacian:
    """Reuse the hierarchy across right-hand sides. Pins have zero correction."""

    def __init__(self, edges, size, weight=None, fixed=None, *, relaxation=2 / 3):
        i, j = edges.T.copy()
        degree = np.bincount(i, weight, size) + np.bincount(j, weight, size)
        self.degree = degree.astype(float, copy=False)
        self.apply = _laplacian(i, j, weight, self.degree)
        self.fixed = fixed
        if size < 2048:
            self.precondition = lambda r: r / self.degree
            return

        if fixed is None:
            self.precondition = _cycle(i, j, weight, self.degree, relaxation)
        else:
            free = ~fixed
            keep = free[i] & free[j]
            index = free.cumsum() - 1
            cycle = _cycle(
                index[i[keep]],
                index[j[keep]],
                None if weight is None else weight[keep],
                self.degree[free],
                relaxation,
            )

            def restricted(r):
                z = np.zeros_like(r)
                z[free] = cycle(r[free])
                return z

            self.precondition = restricted

    def solve(self, x, residual, tolerance, limit):
        """Conjugate gradients on the free or zero-mean subspace.

        Return the estimate and iteration count (None if unconverged).
        Both the estimate and the residual are updated in place.
        """
        r = residual
        if self.fixed is not None:
            r[self.fixed] = 0
        if np.linalg.norm(r) <= tolerance:
            return x, 0
        p, previous = None, None
        for iteration in range(1, limit + 1):
            z = self.precondition(r)
            if self.fixed is None:
                z -= z.mean()
            rz = r @ z
            p = z if p is None else z + (rz / previous) * p
            ap = self.apply(p)
            if self.fixed is not None:
                ap[self.fixed] = 0
            energy = p @ ap
            if energy <= 0:
                break
            alpha = rz / energy
            x += alpha * p
            r -= alpha * ap
            if np.linalg.norm(r) <= tolerance:
                return x, iteration
            previous = rz
        return x, None
