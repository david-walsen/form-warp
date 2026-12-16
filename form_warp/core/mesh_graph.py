# SPDX-License-Identifier: GPL-3.0-or-later

"""Mesh connectivity, distances and area weights."""

import heapq

import numpy as np
from numpy.linalg import norm


def graph(V, E, *, lengths=None):
    a, b = E.T
    if lengths is None:
        lengths = norm(V[a] - V[b], axis=1)
    src = np.concatenate((a, b))
    order = np.argsort(src, kind="stable")
    ptr = np.empty(len(V) + 1, dtype=np.intp)
    ptr[0] = 0
    np.cumsum(np.bincount(src, minlength=len(V)), out=ptr[1:])
    return ptr, np.concatenate((b, a))[order], np.tile(lengths, 2)[order]


def distances(g, src):
    ptr, nbr, w = g
    d = np.full(len(ptr) - 1, np.inf)
    d[src] = 0
    heap = [(0.0, int(src))]
    ptr, nbr, w = ptr.tolist(), nbr.tolist(), w.tolist()
    dl = d.tolist()
    while heap:
        du, u = heapq.heappop(heap)
        if du > dl[u]:
            continue
        for k in range(ptr[u], ptr[u + 1]):
            nd = du + w[k]
            if nd < dl[nbr[k]]:
                dl[nbr[k]] = nd
                heapq.heappush(heap, (nd, nbr[k]))
    return np.array(dl)


def vertex_weights(V, E, F=None):
    w = np.zeros(len(V))
    if F is None:
        np.add.at(w, E.ravel(), np.repeat(norm(V[E[:, 0]] - V[E[:, 1]], axis=1), 2) / 2)
    else:
        a = norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 6
        np.add.at(w, F.ravel(), np.repeat(a, 3))
    return w


def face_edges(faces, n):
    """Distinct undirected edges and singly used directed edges, in vertex order."""
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    ids, at, counts = np.unique(key, return_index=True, return_counts=True)
    rim = at[counts == 1]
    return np.column_stack(np.divmod(ids, n)), np.column_stack((a[rim], b[rim]))


def protection_geometry(edges, triangles, polygons, mask):
    """Fill whole pinned polygons, trace their outline and keep loose strokes and pins."""
    # A rim can cover three corners of a quad without protecting the face.
    # Reject every triangle of a polygon if even one corner is unpinned.
    partial = polygons[~mask[triangles].all(axis=1)]
    faces = triangles[~np.isin(polygons, partial)]
    lines = edges[mask[edges].all(axis=1)]
    isolated = mask.copy()
    isolated[lines] = False
    if len(faces):
        # Hide the grid inside the fill. Only stroke authored mesh edges.
        def key(a, b):
            return np.minimum(a, b).astype(np.int64) * len(mask) + np.maximum(a, b)

        keys, counts = np.unique(key(faces, np.roll(faces, -1, axis=1)), return_counts=True)
        lines = lines[~np.isin(key(*lines.T), keys[counts > 1])]
    return faces, lines, np.flatnonzero(isolated)
