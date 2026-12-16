# SPDX-License-Identifier: GPL-3.0-or-later

"""Thickness-aware following for shell/lining attachments in the Cage."""
import numpy as np


_EPSILON = 64 * np.finfo(np.float64).eps


def _unit(vectors):
    lengths = np.linalg.norm(vectors, axis=1)
    return np.divide(vectors, lengths[:, None], out=np.zeros_like(vectors),
                     where=lengths[:, None] > 0), lengths


def _ramp(value, start, end):
    t = np.clip((value - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


class Lining:
    """Follow shell attachments for a selected subset of lining vertices.

    Provide consistently wound shell triangles and a closest triangle and
    barycentric foot for each lining vertex. Unusable attachments fall back to
    the supplied cage result. The method does not need lining connectivity.
    """

    def __init__(self, rest, faces, indices, face_ids, barycentric):
        rest = np.asarray(rest, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.intp)
        self.indices = np.asarray(indices, dtype=np.intp).copy()
        if not len(self.indices):
            return

        self.barycentric = np.asarray(barycentric, dtype=np.float64).copy()
        bound_ids, self.face_ids = np.unique(np.asarray(face_ids, dtype=np.intp),
                                            return_inverse=True)
        self.faces = faces[bound_ids]
        # Include adjacent driver faces when averaging vertex normals. Retain
        # the input winding and the supplied barycentric ordering.
        self.normal_faces = faces.copy()
        triangles = rest[self.normal_faces]
        edges = np.roll(triangles, -1, axis=1) - triangles
        self.face_scale = np.linalg.norm(edges, axis=2).max(axis=1)
        attached_triangles = rest[self.faces]
        attached_edges = np.roll(attached_triangles, -1, axis=1) - attached_triangles
        self.tangent_edge = np.linalg.norm(attached_edges, axis=2).argmax(axis=1)
        self.attached_scale = np.linalg.norm(attached_edges, axis=2).max(axis=1)
        origin, basis, self.rest_quality, self.rest_agreement, _ = self._geometry(rest)
        self.rest_offset = np.einsum("nij,nj->ni", basis, rest[self.indices] - origin)
        self.valid = (np.isfinite(self.rest_offset).all(axis=1)
                      & (self.rest_quality > _EPSILON) & (self.rest_agreement > 0.1))

    def _geometry(self, positions):
        triangles = positions[self.normal_faces]
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            divided_ab = ab / self.face_scale[:, None]
            divided_ac = ac / self.face_scale[:, None]
            normalized_area = np.cross(divided_ab, divided_ac)
        normalized_area[~np.isfinite(normalized_area).all(axis=1)] = 0
        # Weight by rest area scale. The common factor is irrelevant to normals.
        scale = self.face_scale / self.face_scale.max(initial=np.finfo(float).tiny)
        vertex_area = np.zeros_like(positions)
        np.add.at(vertex_area, self.normal_faces.ravel(),
                  np.repeat(normalized_area * scale[:, None]**2, 3, axis=0))
        normals, _ = _unit(vertex_area)

        triangles = positions[self.faces]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ab = (triangles[:, 1] - triangles[:, 0]) / self.attached_scale[:, None]
            ac = (triangles[:, 2] - triangles[:, 0]) / self.attached_scale[:, None]
            area = np.cross(ab, ac)
        area[~np.isfinite(area).all(axis=1)] = 0
        face_normal, quality = _unit(area)
        normal, confidence = _unit(np.einsum("ni,nij->nj", self.barycentric,
                                            normals[self.faces[self.face_ids]]))
        face_normal = face_normal[self.face_ids]
        agreement = np.einsum("ni,ni->n", normal, face_normal)
        normal = np.where((confidence > _EPSILON)[:, None], normal, face_normal)
        chosen = self.tangent_edge
        edges = triangles[np.arange(len(chosen)), (chosen + 1) % 3] - triangles[
            np.arange(len(chosen)), chosen]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            edges = (edges / self.attached_scale[:, None])[self.face_ids]
        edges[~np.isfinite(edges).all(axis=1)] = 0
        tangent, _ = _unit(edges - (edges * normal).sum(axis=1)[:, None] * normal)
        basis = np.stack((tangent, np.cross(normal, tangent), normal), axis=1)
        origin = np.einsum("ni,nij->nj", self.barycentric, triangles[self.face_ids])
        longest_squared = np.maximum.reduce(((ab * ab).sum(axis=1), (ac * ac).sum(axis=1),
                                             ((ab - ac)**2).sum(axis=1)))
        return origin, basis, quality[self.face_ids], agreement, longest_squared[self.face_ids]

    def follow(self, raw):
        """Return a copy of the cage result with the bound lining adjusted."""
        output = np.array(raw, dtype=np.float64, copy=True)
        if not len(self.indices):
            return output

        origin, basis, quality, agreement, longest_squared = self._geometry(output)
        area_ratio = np.divide(quality, self.rest_quality, out=np.zeros_like(quality),
                               where=self.rest_quality > _EPSILON)
        alignment = np.divide(agreement, self.rest_agreement, out=np.zeros_like(agreement),
                              where=self.rest_agreement > 0.1)
        shape_ratio = np.divide(area_ratio, longest_squared, out=np.zeros_like(area_ratio),
                                where=longest_squared > _EPSILON)
        quality_ratio = np.minimum(area_ratio, shape_ratio)
        influence = _ramp(quality_ratio, 0.03, 0.20) * _ramp(alignment, 0.10, 0.50)
        usable = self.valid & np.isfinite(origin).all(axis=1) & (influence > 0)
        goal = origin[usable] + np.einsum("ni,nij->nj", self.rest_offset[usable], basis[usable])
        lining = output[self.indices[usable]]
        # Let spacing correction keep some tangential motion from the cage in
        # strained patches. This can avoid adding stretch to the lining along
        # with the thickness correction. The limit follows the local stand-off.
        normal = basis[usable, 2]
        residual = lining - goal
        tangent = residual - (residual * normal).sum(axis=1)[:, None] * normal
        direction, distance = _unit(tangent)
        slip = np.minimum(distance, 0.5 * np.linalg.norm(self.rest_offset[usable], axis=1))
        slip *= _ramp(np.abs(area_ratio[usable] - 1), 0.01, 0.2)
        goal += slip[:, None] * direction
        output[self.indices[usable]] = lining + influence[usable, None] * (goal - lining)
        return output
