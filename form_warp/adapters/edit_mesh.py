# SPDX-License-Identifier: GPL-3.0-or-later

"""The Blender side of one live edit. Only this adapter writes mesh coordinates."""

import struct

import bmesh
import numpy as np

from ..core.session import Session


class SourceChanged(RuntimeError):
    """External changes invalidated the accepted mesh."""


class Selection:
    """The edit-mode selection includes element visibility and ordered history."""

    def __init__(self, bm):
        self.history = tuple(bm.select_history)
        self.active = bm.faces.active
        self.layers = []
        for elements in (bm.verts, bm.edges, bm.faces):
            self.layers.append(bytes(v.select | (v.hide << 1) for v in elements))

    def restore(self, bm):
        for elements, flags in zip((bm.verts, bm.edges, bm.faces), self.layers):
            for v, state in zip(elements, flags, strict=True):
                if v.hide != bool(state & 2):
                    v.hide = bool(state & 2)
                if v.select != bool(state & 1):
                    v.select = bool(state & 1)
        bm.faces.active = self.active
        if tuple(bm.select_history) != self.history:
            bm.select_history.clear()
            for v in self.history:
                bm.select_history.add(v)


def dependent_keys(keys, root):
    """Blender propagates a relative edit down every branch, including grandchildren."""
    children = {}
    for key in keys.key_blocks:
        children.setdefault(key.relative_key, []).append(key)
    seen = {root}
    pending = [root]
    while pending:
        for key in children.get(pending.pop(), ()):
            if key not in seen:
                seen.add(key)
                pending.append(key)
                yield key


class EditMesh:
    @classmethod
    def capture(cls, obj, cage):
        key = obj.active_shape_key
        if key is not None:
            if getattr(key, "lock_shape", False):
                raise ValueError("Unlock the active shape key before using Form Warp")
            # Ask Blender to synchronize pre-existing edits, including dependent
            # relative keys, before our first write. No mode change or Undo step.
            if not obj.update_from_editmode():
                raise ValueError("Could not capture the current shape keys")
        return cls(obj.data, cage, np.array(obj.matrix_world)[:3, :3], obj)

    def __init__(self, data, cage=False, linear=None, owner=None):
        self.data = data
        bm = self.bm = bmesh.from_edit_mesh(data)
        bm.verts.index_update()
        bm.verts.ensure_lookup_table()
        self.counts = len(bm.verts), len(bm.edges), len(bm.faces)
        # Preserve vertex identity for rollback even if an outside operation
        # changes the lookup table. Never apply an old index to a new vertex.
        self.vertices = tuple(bm.verts)
        points = np.fromiter((c for v in self.vertices for c in v.co), float, 3 * len(self.vertices)).reshape(-1, 3)
        # Work in world axes relative to the object origin. Translation
        # never enters a distance or spline fit. Keep local coordinates
        # for exact rollback, even under a mirrored or sheared transform.
        self.original = points
        self.owner = owner
        self.key = owner.active_shape_key if owner is not None else None
        self.dependents = []
        if self.key is not None and data.shape_keys.use_relative:
            for child in dependent_keys(data.shape_keys, self.key):
                coordinates = np.empty(points.shape, np.float32)
                child.data.foreach_get("co", coordinates.ravel())
                self.dependents.append((child, coordinates))
        self.inverse = None
        if linear is not None and not np.array_equal(linear, np.eye(3)):
            if not np.isfinite(linear).all() or np.linalg.cond(linear) > 1e8:
                raise ValueError("Form Warp needs an invertible object transform")
            self.inverse = np.linalg.inv(linear)
            points = points @ linear.T
        self.selection = Selection(bm)
        selected = np.frombuffer(self.selection.layers[0], np.uint8) & 1
        selected = selected.astype(bool)
        edges, self.polygons = self._connectivity(self.bm)
        bm.faces.index_update()
        loops = bm.calc_loop_triangles()
        self.triangle_faces = np.fromiter((tri[0].face.index for tri in loops), np.int32, len(loops))
        faces = np.fromiter((l.vert.index for tri in loops for l in tri), int, 3 * len(loops))
        del loops
        self.session = Session(points, edges.reshape(-1, 2), faces.reshape(-1, 3), selected, cage)
        self.displayed = self.session.baseline
        self.comparing = False
        self.saves = 0

    @staticmethod
    def _connectivity(bm):
        # Triangulation can change just by moving a quad. Compare the
        # authored polygon loops instead at edit boundaries.
        edges = np.fromiter((v.index for e in bm.edges for v in e.verts), int, 2 * len(bm.edges))

        def loops():
            for face in bm.faces:
                yield len(face.verts)
                for v in face.verts:
                    yield v.index

        return edges, np.fromiter(loops(), np.int32)

    def check_source(self):
        bm = self.bm
        if not bm.is_valid or not self.data.is_editmode:
            raise SourceChanged("The original edit mesh is no longer available")
        if self.owner is not None and (self.owner.data != self.data or self.owner.active_shape_key != self.key):
            raise SourceChanged("The active mesh or shape key changed")
        if self.key is not None and getattr(self.key, "lock_shape", False):
            raise SourceChanged("The shape key was locked")
        if self.counts != (len(bm.verts), len(bm.edges), len(bm.faces)):
            raise SourceChanged("The mesh topology changed during Form Warp")

    def _local(self, points, rows=slice(None)):
        if self.inverse is not None:
            delta = points - self.session.baseline[rows]
            points = self.original[rows] + delta @ self.inverse.T
            if not np.all(np.abs(points) <= np.finfo(np.float32).max):
                raise ValueError("The edit exceeds Blender's local coordinate range")
        return points

    def _write(self, points):
        # Stream triples without constructing a Python list for the whole mesh.
        verts = self.vertices
        rows = slice(None)
        if self.displayed is None:
            targets = verts
        else:
            changed = (points != self.displayed).any(1)
            if changed.all():
                targets = verts
            else:
                rows = np.flatnonzero(changed)
                targets, points = (verts[i] for i in rows.tolist()), points[rows]
        points = self._local(points, rows)
        triples = struct.iter_unpack("3d", np.ascontiguousarray(points, dtype=float))
        for vert, point in zip(targets, triples, strict=True):
            vert.co = point

    def _update(self):
        # Updating the edit mesh alone can leave smooth shading on the
        # previous shape, even after all coordinates have been written.
        self.bm.normal_update()
        bmesh.update_edit_mesh(self.data, loop_triangles=False, destructive=False)

    def display(self, points):
        self.check_source()
        if points is self.displayed:
            return
        try:
            self._write(points)
            self._update()
        except BaseException:
            # A partial write has no reliable change mask. Restore every vertex.
            self.displayed = None
            raise
        self.displayed = points

    def publish(self, points):
        accepted = self.session.prepare(points)
        self.display(accepted)
        self.session.shown = accepted

    def present(self):
        # Compare and saving are independent reasons to show the original.
        s = self.session
        self.display(s.baseline if self.comparing or self.saves else s.shown)

    def withdraw(self):
        self._validate_display()
        self.selection.restore(self.bm)
        self.saves += 1
        self.present()

    def resume(self):
        if self.saves:
            self.saves -= 1
            self.present()

    def apply(self):
        if self.saves or self.comparing:
            raise RuntimeError("Cannot apply while the preview is withdrawn")
        self._validate_display()
        self.selection.restore(self.bm)
        self.display(self.session.shown)

    def _validate_topology(self):
        self.check_source()
        if any(old != current for old, current in zip(self.vertices, self.bm.verts, strict=True)):
            raise SourceChanged("Vertex identity changed during Form Warp")
        self.bm.verts.index_update()
        edges, polygons = self._connectivity(self.bm)
        if not np.array_equal(edges, self.session.E.ravel()) or not np.array_equal(polygons, self.polygons):
            raise SourceChanged("The mesh topology changed during Form Warp")

    def _validate_display(self):
        self._validate_topology()
        actual = np.array([v.co[:] for v in self.vertices], dtype=np.float32)
        if self.displayed is None or not np.array_equal(actual, self._local(self.displayed).astype(np.float32)):
            raise SourceChanged("Mesh coordinates changed outside Form Warp")

    def _restore_flushed(self, reopened):
        # Mode exit and switching keys flush the preview and free the edit
        # mesh. A replacement may already exist by the next modal event.
        data = self.data
        if self.displayed is self.session.baseline:
            return
        if self.counts != (len(data.vertices), len(data.edges), len(data.polygons)):
            raise ReferenceError("Cannot restore the closed mesh after a topology change")
        edges = np.empty(len(data.edges) * 2, np.int32)
        data.edges.foreach_get("vertices", edges)
        loops = np.fromiter((j for f in data.polygons for j in (len(f.vertices), *f.vertices)), np.int32)
        if not np.array_equal(edges, self.session.E.ravel()) or not np.array_equal(loops, self.polygons):
            raise ReferenceError("Cannot restore the closed mesh after a connectivity change")
        current = np.empty(self.original.shape, np.float32)
        target = data.vertices if self.key is None else self.key.data
        target.foreach_get("co", current.ravel())
        if self.displayed is None or not np.array_equal(current, self._local(self.displayed).astype(np.float32)):
            raise ReferenceError("Cannot identify the preview after leaving Edit Mode")
        original = self.original.astype(np.float32)
        restore = []
        if self.key is not None:
            restore.append((self.key, original, current))
            delta = current - original
            for key, before in self.dependents:
                stored = np.empty_like(before)
                key.data.foreach_get("co", stored.ravel())
                if not (np.array_equal(stored, before) or np.array_equal(stored, before + delta)):
                    raise ReferenceError("A dependent shape key changed outside Form Warp")
                restore.append((key, before, stored))
        if reopened:
            self._restore_reopened(restore, current, original)
        for key, before, _ in restore:
            key.data.foreach_set("co", before.ravel())
        if self.key is None or self.key == data.shape_keys.reference_key:
            data.vertices.foreach_set("co", original.ravel())
        data.update()
        self.displayed = self.session.baseline

    def _restore_reopened(self, restore, current, original):
        """Repair the new edit layers too, or the next flush would reapply the preview."""
        bm = bmesh.from_edit_mesh(self.data)
        bm.verts.index_update()
        edges, faces = self._connectivity(bm)
        if (len(bm.verts) != len(original) or not np.array_equal(edges, self.session.E.ravel())
                or not np.array_equal(faces, self.polygons)):
            raise ReferenceError("Cannot restore a different edit mesh")
        active = self.owner.active_shape_key if self.owner is not None else None
        coordinates = (current, original) if self.key is None else None
        layers = []
        for key, before, stored in restore:
            layer = bm.verts.layers.shape.get(key.name)
            if layer is None or not np.array_equal([v[layer][:] for v in bm.verts], stored):
                raise ReferenceError("The reopened shape keys have changed")
            layers.append((layer, before))
            if key == active:
                coordinates = stored, before
        if coordinates is not None and not np.array_equal([v.co[:] for v in bm.verts], coordinates[0]):
            raise ReferenceError("The reopened mesh coordinates have changed")
        for layer, before in layers:
            for v, point in zip(bm.verts, before, strict=True):
                v[layer] = point
        if coordinates is not None:
            for v, point in zip(bm.verts, coordinates[1], strict=True):
                v.co = point
        bm.normal_update()
        bmesh.update_edit_mesh(self.data, loop_triangles=False, destructive=False)

    def cancel(self):
        try:
            editing = self.data.is_editmode
        except ReferenceError:
            # The mesh datablock itself was deleted. There is nothing left to restore.
            return
        if not editing or not self.bm.is_valid:
            self._restore_flushed(editing)
            return
        # Restore surviving vertices by identity, including after a partial
        # write. Any geometry added by an external operation is left alone.
        for v, point in zip(self.vertices, struct.iter_unpack("3d", self.original), strict=True):
            if v.is_valid:
                v.co = point
        try:
            self._validate_topology()
        except SourceChanged:
            # An external topology edit invalidated the element order.
            pass
        else:
            self.selection.restore(self.bm)
        self._update()
        self.displayed = self.session.baseline
