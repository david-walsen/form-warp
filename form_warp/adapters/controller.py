# SPDX-License-Identifier: GPL-3.0-or-later

"""Viewport input and interaction for Curve, Sheet and Cage guides."""
import math
import time

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from mathutils.geometry import intersect_line_plane

from . import host, overlay, preferences
from ..core.influence import Hover, prepare_reach, response
from ..core.cage_handles import Cage, Sections
from ..core.cage_relax import relax_steps
from ..core.section_turn import SectionFalloff, SectionTurn
from ..core.cage_lining import Lining
from ..core.curve_handles import Curve
from ..core.sheet_handles import Sheet
from ..core.span_handles import Spans, slide_selection
from ..core.history import History, View
from .edit_mesh import EditMesh


def lining_from_cursor(context, to_world, cage, mouse):
    """Pick the driver on the preview, then attach whole nearby islands at rest."""
    s = cage.s
    faces = s.F[s.sel[s.F].all(axis=1)]
    if not len(faces) or np.unique(cage.labels[s.sel]).size < 2:
        raise ValueError("Select a shell and a separate lining in the same mesh")
    region, rv = context.region, context.region_data
    inv = to_world.inverted()
    start = inv @ view3d_utils.region_2d_to_origin_3d(region, rv, mouse)
    direction = inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, rv, mouse)
    tree = BVHTree.FromPolygons(s.shown.tolist(), faces.tolist(), all_triangles=True)
    hit = tree.ray_cast(start, direction)[2]
    if hit is None:
        raise ValueError("Point at the outer shell and press T")
    driver = cage.labels[faces[hit, 0]]
    faces = faces[cage.labels[faces[:, 0]] == driver]
    rest = (s.V0 - cage.lo) / s.size
    a, b, c = rest[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    faces = faces[area > 1e-10 * np.linalg.norm(b-a, axis=1) * np.linalg.norm(c-a, axis=1)]
    if not len(faces):
        raise ValueError("No usable shell triangles")
    tree = BVHTree.FromPolygons(rest.tolist(), faces.tolist(), all_triangles=True)
    candidates = s.chosen[cage.labels[s.chosen] != driver]
    hits = [tree.find_nearest(p) for p in rest[candidates]]
    ids = np.array([h[2] for h in hits])
    near = np.array([h[3] for h in hits]) <= .12
    # Binding half a piece can tear it. Leave distant islands under the cage.
    labels = cage.labels[candidates]
    take = ~np.isin(labels, labels[~near])
    if not take.any():
        raise ValueError("No entire separate piece within 12% of the cage size")
    ids = ids[take]
    nearest = np.array([tuple(h[0]) for h in hits])[take]
    a, b, c = rest[faces[ids]].transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    nn = (n*n).sum(1)
    v = (np.cross(nearest-a, c-a)*n).sum(1)/nn
    w = (np.cross(b-a, nearest-a)*n).sum(1)/nn
    bary = np.clip(np.column_stack((1-v-w, v, w)), 0, 1)
    return Lining(s.V0, faces, candidates[take], ids, bary/bary.sum(1)[:, None])


def numpad_navigation(kind):
    # Plus and minus belong to the guide. Their release must leave the
    # result of the press visible, just like the main keyboard shortcuts.
    return kind.startswith("NUMPAD_") and kind not in {"NUMPAD_PLUS", "NUMPAD_MINUS", "NUMPAD_ENTER"}


class FormWarp:
    """Viewport interaction for one edit, independent of the operator lifetime."""

    NAVIGATE = {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "NDOF_MOTION"}
    TRANSFORM = {"G": "Move", "R": "Rotate", "S": "Scale"}
    ADJUST = {"F": "reach", "C": "conform", "E": "hold ends"}    # and the guide's own

    def __init__(self, context, cage, report):
        self.obj = context.edit_object
        self.source_matrix = self.obj.matrix_world.copy()
        self.to_world = Matrix.Translation(self.source_matrix.translation)
        self.mesh = EditMesh.capture(self.obj, cage)
        self.s = self.mesh.session
        self.report = report
        self.wm = context.window_manager
        self.handles = []
        self.overlays = None
        # mode: None, "press" (left button down, not yet a drag), "box", "corner" (dragging a corner
        # marker), a TRANSFORM key or an adjustment name
        self.reinferred()
        self.placing = False                         # K: corner markers shown and draggable
        self.by_drag = False                         # a move started by dragging, kept on release
        self.hover, self.hover_timer = Hover(), None
        self.notice, self.notice_until = None, 0.
        self.hover_region = context.region.as_pointer()
        self.hot_key, self.help_open, self.help_bounds = None, False, None
        self.help_rows, self.help_target, self.help_due = [], None, 0.
        self.has_surroundings = bool(np.any(~self.s.sel & np.isfinite(self.s.dist)))
        self.pin_mask = self.pin_geometry = None
        self.overlay_faces = self.s.F.astype("i4", copy=False)
        self.wire_edges = np.asarray([(e.verts[0].index, e.verts[1].index)
                                      for e in self.mesh.bm.edges if e.is_wire], dtype='i4').reshape(-1, 2)
        self.history = History(self.s)
        self.adjustment_field = None

    def start(self):
        self.refresh()
        add = bpy.types.SpaceView3D.draw_handler_add
        self.handles.append(add(self.draw_guide, (), "WINDOW", "POST_VIEW"))
        self.handles.append(add(self.draw_hud, (), "WINDOW", "POST_PIXEL"))

    @property
    def comparing(self):
        return self.mesh.comparing

    def refresh(self):
        reach = self.s.reach_weights()
        weights = self.s.weights(reach)
        evaluate = self.reach_preview if self.mode == "reach" else self.s.positions
        self.mesh.publish(evaluate(weights))
        self.adjustment_field = overlay.adjustment_field(self, reach, weights)

    def reinferred(self):
        self.selected, self.mode = np.zeros(len(self.s.guide.C), bool), None
        self.cut_hint = None

    def bindings(self):
        return preferences.bindings(bpy.context, isinstance(self.s.guide, Cage))

    def shortcut(self, event):
        """Resolve only guide actions. Gestures, axes and navigation keep their keys."""
        chord = preferences.chord(event)
        custom = self.bindings()
        for default, binding in custom.items():
            if binding == chord:
                return default
        # Shift is also precision. Preserve the original Shift-held
        # gestures unless a chord explicitly binds it (notably Refit).
        if chord != "Shift+F":
            chord = chord.replace("Shift+", "")
        return "" if chord in custom else chord

    def adjustments(self):
        if isinstance(self.s.guide, Cage):
            return self.s.guide.ADJUST
        return {**self.s.guide.ADJUST, **self.ADJUST}

    # ---- selection
    def which(self):
        """The selected controls; all of them when none is."""
        return np.flatnonzero(self.selected) if self.selected.any() else np.arange(len(self.s.guide.C))

    def on_screen(self, context, points):
        """Each point's region position; NaN when it is behind the view."""
        to_2d = lambda c: view3d_utils.location_3d_to_region_2d(context.region, context.region_data, self.to_world @ Vector(c))
        return np.array([p[:] if (p := to_2d(c)) else (np.nan, np.nan) for c in points]).reshape(-1, 2)

    def pick(self, context, mouse, radius=24):
        d = np.nan_to_num(np.linalg.norm(self.on_screen(context, self.s.guide.C) - mouse[:], axis=1), nan=np.inf)
        return int(d.argmin()) if d.min() < radius else None

    def project_vertices(self, context, positions):
        m = np.array(context.region_data.perspective_matrix @ self.to_world)
        xyzw = positions @ m[:, :3].T + m[:, 3]
        half = np.array([context.region.width, context.region.height]) / 2
        return (1 + xyzw[:, :2] / np.where(xyzw[:, 3:] > 0, xyzw[:, 3:], np.nan)) * half

    def add_surface_handle(self, context, mouse):
        s = self.s
        faces = s.F[s.sel[s.F].all(axis=1)]
        if len(faces):
            inv = self.to_world.inverted()
            region, rv = context.region, context.region_data
            origin = inv @ view3d_utils.region_2d_to_origin_3d(region, rv, mouse)
            direction = inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, rv, mouse)
            tree = BVHTree.FromPolygons(s.shown.tolist(), faces.tolist(), all_triangles=True)
            point, _, index, _ = tree.ray_cast(origin, direction)
            if index is not None:
                face = faces[index]
                vertex = face[np.linalg.norm(s.shown[face] - point[:], axis=1).argmin()]
                try:
                    handle = s.guide.add_surface_handle(vertex)
                except ValueError as error:
                    self.announce(context, "Ctrl+click", str(error))
                    return
                self.reinferred()
                self.selected[handle] = True
                return
        self.announce(context, "Ctrl+click", "Point at a selected face to add a surface handle")

    def moving_surface_handles(self):
        g = self.s.guide
        return (self.mode == "G" and isinstance(g, Sections) and bool(g.local)
                and self.selected.any() and not self.selected[:len(g.active)].any())

    def protect(self, context, clear=False):
        s, g = self.s, self.s.guide
        g.protected = g.protected.copy()
        if clear:
            g.protected[:] = False
        else:
            xy = self.project_vertices(context, s.shown[s.sel])
            lo, hi = np.minimum(self.at, self.last), np.maximum(self.at, self.last)
            inside = ((xy >= lo-2) & (xy <= hi+2)).all(axis=1)
            g.protected[s.chosen[inside]] = not self.additive
        self.update_distance()

    def update_distance(self):
        s, g = self.s, self.s.guide
        anchors = s.V0[g.protected]
        if not len(anchors):
            g.distance = np.full(len(s.V0), np.inf)
            return
        tree = KDTree(len(anchors))
        for i, point in enumerate(anchors):
            tree.insert(point, i)
        tree.balance()
        g.distance = np.array([tree.find(point)[2] for point in s.V0])
        g.distance[g.protected] = 0

    def borders(self):
        # Boundary of the selected faces, including holes and open seams.
        s = self.s
        if hasattr(s, "border_paths"):
            return s.border_paths
        triangles = s.F[s.sel[s.F].all(1)]
        edges = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=2).reshape(-1, 2)
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        graph = {}
        for a, b in pairs[counts == 1]:
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
        paths = []
        while graph:
            start = next(iter(graph))
            path = [start]
            while path[-1] in graph:
                v = path[-1]
                w = next(iter(graph[v]))
                for u, other in ((v,w),(w,v)):
                    graph[u].remove(other)
                    if not graph[u]:
                        del graph[u]
                path.append(w)
                if w == start:
                    break
            paths.append(np.array(path))
        s.border_paths = paths
        return paths

    def nearest_path(self, context, mouse, paths):
        if not paths:
            return None
        ids = np.concatenate(paths)
        xy = self.project_vertices(context, self.s.shown[ids])
        d = np.diff(xy, axis=0)
        offset = mouse[:] - xy[:-1]
        t = np.clip((offset*d).sum(1) / np.maximum((d*d).sum(1), 1e-12), 0, 1)
        dist = np.linalg.norm(offset - t[:,None]*d, axis=1)
        ends = np.cumsum([len(path) for path in paths])
        dist[ends[:-1]-1] = np.inf
        dist[~np.isfinite(dist)] = np.inf
        if not np.isfinite(dist).any():
            return None
        return int(np.searchsorted(ends, np.argmin(dist), side="right"))

    def pick_border(self, context, mouse):
        s, g = self.s, self.s.guide
        paths = self.borders()
        k = self.nearest_path(context, mouse, paths)
        if k is None:
            return []
        # Match an adjacent rim across layers only if the entire border
        # agrees in both directions. Never match another hole on this island.
        path = paths[k]
        if not hasattr(s, "border_matches"):
            s.border_matches = {}
        if k not in s.border_matches:
            def close(a, b):
                tree = KDTree(len(b))
                for i, point in enumerate(s.V0[b]):
                    tree.insert(point, i)
                tree.balance()
                return all(tree.find(point)[2] < .045*s.size for point in s.V0[a])
            s.border_matches[k] = [path]+[p for p in paths if g.labels[p[0]] != g.labels[path[0]]
                                          and close(p, path) and close(path, p)]
        return s.border_matches[k]

    def pick_loop(self, context, mouse):
        s = self.s
        if not hasattr(self, "pick_tree"):
            faces = [f for f in self.mesh.bm.faces if all(v.select for v in f.verts)]
            if not faces:
                return []
            self.pick_faces = faces
            self.pick_tree = BVHTree.FromPolygons(s.shown.tolist(),
                [[v.index for v in f.verts] for f in faces])
        region, rv = context.region, context.region_data
        inv = self.to_world.inverted()
        origin = inv @ view3d_utils.region_2d_to_origin_3d(region, rv, mouse)
        direction = inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, rv, mouse)
        hit = self.pick_tree.ray_cast(origin, direction)[2]
        if hit is None:
            return []
        edges = list(self.pick_faces[hit].edges)
        index = self.nearest_path(context, mouse, [[v.index for v in e.verts] for e in edges])
        if index is None:
            return []
        edge = edges[index]
        visited = {edge}
        def walk(v):
            path = [v.index]
            last = edge
            while len(v.link_edges) == 4:
                if any(len(f.verts) != 4 for f in v.link_faces):
                    break
                choices = [e for e in v.link_edges if e != last and not set(e.link_faces).intersection(last.link_faces)]
                if len(choices) != 1 or choices[0] in visited:
                    break
                last = choices[0]
                visited.add(last)
                v = last.other_vert(v)
                if not s.sel[v.index]:
                    break
                path.append(v.index)
            return path
        return [np.array(walk(edge.verts[0])[::-1] + walk(edge.verts[1]))]

    def preview_pin(self, context, mouse):
        self.paths = (self.pick_border if self.mode == "border" else self.pick_loop)(context, mouse)

    def select_line(self, context, mouse, additive, section=False):
        g = self.s.guide
        xyz = g.lines()
        xy = self.project_vertices(context, xyz.reshape(-1, 3)).reshape(*xyz.shape[:2], 2)
        a, d = xy[:, :-1], np.diff(xy, axis=1)
        offset = mouse[:] - a
        t = np.clip((offset*d).sum(2) / np.maximum((d*d).sum(2), 1e-12), 0, 1)
        dist = np.linalg.norm(offset - t[:, :, None]*d, axis=2)
        dist[~np.isfinite(dist)] = np.inf
        nearest = dist.min(axis=1)
        if nearest.min() > 14 * context.preferences.system.ui_scale:
            return
        k = nearest.argmin()
        if section:
            ui = context.preferences.system.ui_scale
            if k >= g.rail_start:
                # Pixel rounding can put a crossing rail slightly closer
                # than the section edge. Only the latter selects a ring.
                ring = nearest[:g.rail_start].argmin()
                if nearest[ring] > min(5 * ui, nearest[k] + ui):
                    return False
                k = ring
            # On a narrow projected ring the generous dot hit areas can
            # cover the entire wire. Prefer a direct edge hit outside the
            # visible disc, keeping the usual tolerance for near misses.
            radius = 10*ui if nearest[k] <= 5*ui else 24
            if self.pick(context,mouse,radius) is not None:
                return False
        if not additive:
            self.selected[:] = False
        if section:
            ids = g.grids[k//4] if k < 4*g.n else g.line_ids[k]
            self.selected[ids] = True
            return True
        if isinstance(g, Cage):
            self.selected[g.line_ids[k]] = True
            return
        grid = self.selected.reshape(g.counts)
        if k < g.counts[0]:
            grid[k, :] = True
        else:
            grid[:, k - g.counts[0]] = True

    def cut_target(self, context, mouse, dissolve):
        """Pick the edge as drawn, including curved rails and interior edges."""
        g = self.s.guide
        if dissolve and isinstance(g, Curve):
            index = self.pick(context, mouse, 22 * context.preferences.system.ui_scale)
            if index is not None and 0 < index < g.n - 1 and g.can_remove(0):
                return 0, index
            return None
        xyz = g.lines()
        xy = self.project_vertices(context, xyz.reshape(-1,3)).reshape(*xyz.shape[:2],2)
        a, d = xy[:,:-1], np.diff(xy,axis=1)
        delta = mouse[:] - a
        t = np.clip((d*delta).sum(2)/np.maximum((d*d).sum(2),1e-12),0,1)
        dist = np.linalg.norm(delta-t[:,:,None]*d,axis=2)
        dist[~np.isfinite(dist)] = np.inf
        radius = 22 * context.preferences.system.ui_scale
        if dissolve:
            # Only wire segments which disappear are candidates, including
            # the two parts of a loop that straddles the shared face.
            best, target = radius, None
            nearest = dist.min(1)
            for axis,index in g.slide_targets():
                if isinstance(g, Sheet):
                    score = nearest[index + axis * g.counts[0]]
                    # Resolve crossings in favor of an already selected line.
                    if score < 6 and self.selected[g.slice_ids(axis,index)].all():
                        score -= 6
                    if score < best and g.can_remove(axis):
                        best, target = score, (axis, index)
                    continue
                if axis == 2 and index not in g.removable():
                    continue
                ids = g.slice_ids(axis,index)
                mask = np.zeros(len(g.C),bool)
                mask[ids] = True
                score = min(nearest[k] for k,line in enumerate(g.line_ids) if mask[line].all())
                if score < best:
                    best, target = score, (axis,index)
            return target
        edge, seg = np.unravel_index(dist.argmin(), dist.shape)
        if dist[edge,seg] > radius:
            return None
        axis,start = g.directions[edge]
        pos = (seg+t[edge,seg]) / dist.shape[1]
        knots = g.line_knots(edge)
        k = int(np.clip(np.searchsorted(knots,pos)-1,0,len(knots)-2))
        self.cut_fraction = (pos-knots[k])/(knots[k+1]-knots[k])
        # Use the on-screen orientation of this particular edge for slide.
        # A short projected edge still gives enough travel for fine control.
        along = d[edge,seg] * dist.shape[1] * (knots[k+1]-knots[k])
        length = np.linalg.norm(along)
        self.cut_motion = along / (max(length,1e-6)*max(length*.5,55))
        return axis, start+k

    def begin_loop_slide(self, context, mouse):
        # Only GG has a provisional grab to undo. A click on Slide
        # starts directly from the current selection and displayed mesh.
        if self.mode == "G":
            self.put_back()
            self.refresh()
        g = self.s.guide
        self.slide_ids = np.flatnonzero(self.selected)
        if isinstance(g, Sheet) and len(self.slide_ids) == 1:
            k = self.slide_ids[0]
            self.cut_poses = g.posed_samples()
            rails = g.point_rails(k,self.cut_poses)
            if not rails:
                self.end_cut()
                self.announce(context, "K", "Move the corner markers along the rim to reposition corners")
                return
            self.point_paths = {}
            for axis,(offsets,points) in rails.items():
                xy = self.project_vertices(context,points)
                self.point_paths[axis] = offsets, xy-xy[len(xy)//2]
            self.mode, self.last, self.slide = "point_slide", mouse, 0.
            self.point_axis, self.cursor = None, np.zeros(2)
            self.slide_view = g
            return
        target = slide_selection(g, self.selected)
        if target is None:
            self.end_cut()
            self.announce(context, "GG", overlay.slide_tip(g))
            return
        self.cut_poses = g.posed_samples()
        self.dissolve = False
        self.cut_hint = target
        self.slide_groups = [g.slice_ids(target[0],i) for i in target[1]]
        # Use a local rail near the pointer. A loop crossing a curved
        # surface can have quite different directions on its far side.
        def projected(guide):
            return self.project_vertices(context,guide.C[self.slide_ids])
        center = projected(g)
        lo,hi = (projected(g.slide_preview(*target,f,self.cut_poses)) for f in (-1.,1.))
        lengths = np.linalg.norm(hi-lo,axis=1)
        dist = np.linalg.norm(center-mouse[:],axis=1)
        usable = np.isfinite(dist+lengths) & (lengths > 4.)
        if usable.any():
            k = np.where(usable,dist,np.inf).argmin()
            self.slide_dir = (hi[k]-lo[k])/lengths[k]
            self.travel = (max(55.,np.linalg.norm(center[k]-lo[k])),
                           max(55.,np.linalg.norm(hi[k]-center[k])))
        else:
            self.slide_dir, self.travel = np.array([1.,0.]), (160.,160.)
        if isinstance(g, Curve):
            # A chord can be perpendicular to the handle's path on a bend.
            # Project onto the visible portion between its two neighbors.
            # Measure the gesture at the closest selected handle.
            # Other selected handles travel the same distance along the curve.
            k = np.where(np.isfinite(dist),dist,np.inf).argmin()
            indices = target[1]
            self.mid = g.ids[indices[k]]
            self.lo = g.slide_value(0,indices,-1.)[k]
            self.hi = g.slide_value(0,indices,1.)[k]
            self.rail = self.project_vertices(context,self.cut_poses[self.lo:self.hi+1])
            self.cursor = self.rail[self.mid-self.lo].copy()
        self.mode, self.last, self.slide = "loop_slide", mouse, 0.
        self.slide_view = g
        self.preview_slide()

    def preview_slide(self):
        self.cut_preview = [line for ids in self.slide_groups for line in self.slide_view.wires(ids)]

    def loop_slide_event(self,context,event,mouse,press):
        g,kind = self.s.guide,event.type
        confirm = press and kind in {"LEFTMOUSE","RET","SPACE","NUMPAD_ENTER"}
        if press and kind in {"RIGHTMOUSE","ESC"}:
            self.end_cut()
        elif self.mode == "point_slide":
            k = self.slide_ids[0]
            if confirm:
                if self.slide:
                    g.slide_point(k,self.preview_axis,self.slide)
                self.end_cut()
            elif kind == "MOUSEMOVE":
                self.cursor += np.asarray((mouse-self.last)[:]) * (.1 if event.shift else 1.)
                self.last = mouse
                candidates = []
                for axis,(offsets,xy) in self.point_paths.items():
                    if self.point_axis is not None and axis != self.point_axis:
                        continue
                    # Project onto segments so Shift is continuous even on
                    # a short rail. Ignore edge-on, fully collapsed paths.
                    segments = np.diff(xy,axis=0)
                    offset = self.cursor-xy[:-1]
                    lengths = (segments**2).sum(1)
                    t = np.clip((offset*segments).sum(1)/np.maximum(lengths,1e-12),0,1)
                    distances = np.linalg.norm(offset-t[:,None]*segments,axis=1)
                    distances[(lengths<1e-12) | ~np.isfinite(distances)] = np.inf
                    i = distances.argmin()
                    value = offsets[i]+t[i]*(offsets[i+1]-offsets[i])
                    candidates.append((distances[i],axis,value))
                distance,axis,value = min(candidates)
                if np.isfinite(distance):
                    if np.linalg.norm(self.cursor)>7:
                        self.point_axis = axis
                    self.slide = value
                    self.preview_axis = axis
                    self.slide_view = g.point_preview(k,axis,self.slide,self.cut_poses)
        elif kind=="MOUSEMOVE":
            delta = np.asarray((mouse-self.last)[:]) * (.1 if event.shift else 1.)
            self.last = mouse
            if isinstance(g, Curve) and np.isfinite(self.rail).all():
                self.cursor += delta
                nearest = np.linalg.norm(self.rail - self.cursor, axis=1).argmin() + self.lo
                room = self.hi-self.mid if nearest>self.mid else self.mid-self.lo
                self.slide = (nearest-self.mid)/max(1,room)
            else:
                pixels = self.slide*self.travel[int(self.slide>0)] + np.dot(delta,self.slide_dir)
                self.slide = float(np.clip(pixels/self.travel[int(pixels>0)],-1,1))
            self.slide_view = g.slide_preview(*self.cut_hint,self.slide,self.cut_poses)
            self.preview_slide()
        elif confirm:
            g.slide_loop(*self.cut_hint,self.slide)
            self.end_cut()

    def display_guide(self):
        return self.slide_view if self.mode in {"loop_slide","point_slide"} else self.s.guide

    def preview_cut(self):
        g = self.s.guide
        self.cut_preview = []
        if self.cut_hint is None:
            return
        if self.dissolve:
            self.cut_preview = g.wires(g.slice_ids(*self.cut_hint))
            return
        self.cut_values = g.cut_values(*self.cut_hint,self.cut_count,self.slide)
        if self.follow_cursor and len(self.cut_values)==1:
            axis,i = self.cut_hint
            lo,hi = g.stations[axis][i:i+2]
            value = np.clip(lo+self.cut_fraction*(hi-lo),lo+g.min_gap,hi-g.min_gap)
            self.cut_values = g.snap(np.array([value]))
        if len(self.cut_values):
            self.cut_preview = g.cut_preview(*self.cut_hint,self.cut_values,self.cut_poses)

    def end_cut(self):
        self.mode = self.cut_hint = self.cut_poses = self.slide_view = None
        self.cut_preview = []

    def commit_cut(self):
        g = self.s.guide
        axis,index = self.cut_hint
        if self.dissolve:
            if isinstance(g, Spans):
                g.dissolve(axis, index)
            elif axis == 2:
                g.resize(-1,index=index)
            else:
                g.resize_across(axis,-1,index)
            chosen = []
        else:
            chosen = g.cut(axis,index,self.cut_values)
        self.end_cut()
        self.reinferred()
        self.selected[chosen] = True
        # Changing the control topology never writes to the mesh.

    def begin_cut(self,context,mouse,quick=0,from_strip=False):
        self.mode = "cut"
        self.follow_cursor = bool(quick) and isinstance(self.s.guide, Spans)
        self.cut_count, self.slide, self.dissolve = 1, 0., quick < 0
        # A tool button can overlap the guide. Let the next pointer
        # movement choose the span instead of cutting underneath the HUD.
        self.cut_hint = None if from_strip else self.cut_target(context,mouse,self.dissolve)
        self.cut_poses = self.s.guide.posed_samples()
        self.preview_cut()
        if quick and len(self.cut_preview):
            self.commit_cut()

    def cut_event(self,context,mouse,kind,press):
        if press and (kind=="ESC" or (kind=="RIGHTMOUSE" and self.mode=="cut")):
            self.end_cut()
            return
        if self.mode=="slide":
            if kind=="MOUSEMOVE":
                self.slide = float(np.clip(np.dot((mouse-self.at)[:],self.cut_motion),-1,1))
                self.preview_cut()
            elif press and kind in {"LEFTMOUSE","RET","NUMPAD_ENTER","SPACE","RIGHTMOUSE"}:
                if kind=="RIGHTMOUSE":
                    self.slide = 0.
                    self.preview_cut()
                self.commit_cut()
            return
        if press and kind=="X":
            self.dissolve = not self.dissolve
        elif press and kind in {"WHEELUPMOUSE","WHEELDOWNMOUSE","PLUS","EQUAL","NUMPAD_PLUS","MINUS","NUMPAD_MINUS"}:
            if not self.dissolve and self.cut_hint is not None:
                step = 1 if kind in {"WHEELUPMOUSE","PLUS","EQUAL","NUMPAD_PLUS"} else -1
                limit = self.s.guide.capacity(*self.cut_hint)
                self.cut_count = max(1,min(self.cut_count+step,limit))
        elif kind!="MOUSEMOVE" and not (press and kind in {"LEFTMOUSE","RET","NUMPAD_ENTER","SPACE"}):
            return
        self.cut_hint = self.cut_target(context,mouse,self.dissolve)
        self.preview_cut()
        if press and kind in {"LEFTMOUSE","RET","NUMPAD_ENTER","SPACE"} and len(self.cut_preview):
            if self.dissolve or kind!="LEFTMOUSE" or (self.follow_cursor and len(self.cut_values)==1):
                self.commit_cut()
            else:
                self.mode, self.at = "slide", mouse

    def add_handle(self, context, mouse):
        g = self.s.guide
        d = np.linalg.norm(self.on_screen(context, g.posed_samples()) - mouse[:], axis=1)
        d[~np.isfinite(d)] = np.inf
        if d.min() > 18 * context.preferences.system.ui_scale:
            self.announce(context, "Ctrl+click", "Point at the curve to add a handle")
            return
        i = g.insert(int(d.argmin()))
        if i is None:
            reason = ("Remove a handle first. The curve has reached its limit"
                      if g.n >= g.RANGE[1] else "Choose a spot farther from the nearest handle")
            self.announce(context, "Ctrl+click", reason)
            return
        self.reinferred()
        self.selected[i] = True

    def marker_points(self, context):
        """The corner markers' region positions, on the mesh as shown; the one being dragged where it would go."""
        s, at = self.s, self.s.guide.markers().copy()
        if self.mode == "corner":
            at[self.marker] = self.slot
        return self.on_screen(context, s.shown[s.chosen[at]])

    def pick_marker(self, context, mouse):
        """The corner marker under the mouse while placing corners; it wins over the corner's control beneath it."""
        if not self.placing:
            return None
        d = np.nan_to_num(np.linalg.norm(self.marker_points(context) - mouse[:], axis=1), nan=np.inf)
        return int(d.argmin()) if d.min() < 8 * context.preferences.system.ui_scale else None

    def click(self):
        if self.hit is None:
            self.selected[:] &= self.additive
        elif self.additive:
            self.selected[self.hit] ^= True
        else:
            self.selected[:] = np.arange(len(self.selected)) == self.hit

    def box(self, context):
        lo, hi = np.minimum(self.at, self.last), np.maximum(self.at, self.last)
        p = self.on_screen(context, self.s.guide.C)
        self.selected = ((p >= lo) & (p <= hi)).all(1) | (self.selected & self.additive)

    # ---- transforms and adjustments
    def values(self):
        s = self.s
        edits = {k: getattr(s.guide, k).copy() for k in s.guide.EDITS}
        if isinstance(s.guide, Cage):
            edits["relief"] = s.guide.relief  # Replaced as a whole, never edited in place.
        return edits, s.reach, s.conform, s.ends

    def put_back(self):
        s = self.s
        edits, s.reach, s.conform, s.ends = self.before
        if self.mode == "conform":
            s.guide.detail = self.before_detail
        if isinstance(s.guide, Sheet):
            s.guide.set_profile(s.conform)
        for k, v in edits.items():
            setattr(s.guide, k, v)
        if isinstance(s.guide, Curve):
            s.guide.limited = False

    def begin(self, context, mode, mouse):
        if mode in self.TRANSFORM:
            self.center = self.to_world @ Vector(self.s.guide.C[self.which()].mean(0))
            self.center_2d = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, self.center)
            if self.center_2d is None:
                # A perspective view can pass the pivot while orbiting or
                # zooming. Decline this gesture before changing the guide.
                self.mode = None
                self.announce(context, mode, "Bring the selection center back into view")
                return
            self.radius = max((mouse - self.center_2d).length, 1.0)
        self.mode, self.before, self.axis, self.by_drag = mode, self.values(), None, False
        self.start = self.virtual = self.last = mouse
        self.angle = 0.0
        self.section_fit = None
        g = self.s.guide
        if mode in self.TRANSFORM and isinstance(g, Sections) and g.is_section(self.which()):
            try:
                world = np.eye(3)
                if mode == "R":
                    self.section_fit = SectionTurn(g, self.which(), world)
                else:
                    self.section_fit = SectionFalloff(g, self.which(), world, scaling=mode == "S")
            except (ValueError, np.linalg.LinAlgError):
                self.announce(context, "B", "Balance unavailable here. Using the standard transform")
            else:
                self.before[0].update(source=g.source, poses=g.poses)
        if self.moving_surface_handles():
            self.before[0].update(local=g.local, weights=g.weights)
        self.balance = self.section_fit is not None
        self.amount = 0.
        if mode == "conform":
            self.before_detail = g.detail
        if mode == "reach":
            self.reach_preview = prepare_reach(self.s)
        elif mode == "relax" and isinstance(self.s.guide, Sheet):
            self.relax_target = self.s.guide.prepare_relax(self.before[0])
        elif mode == "relax" and isinstance(g, Cage):
            self.relax_target = relax_steps(g, np.eye(3))
            if not self.relax_target.any():
                self.relax_target = None
        if mode == "crown":
            self.targets = self.s.guide.crown_targets(self.which())
            if not self.targets.any():
                self.announce(context, "B", overlay.crown_tip(g))
                self.mode = None
                return

    def move(self, context, mouse, fine):
        if self.mode == "corner":
            s, slots = self.s, self.s.guide.slots(self.marker)
            d = np.linalg.norm(self.on_screen(context, s.shown[s.chosen[slots]]) - mouse[:], axis=1)
            self.slot = slots[np.nan_to_num(d, nan=np.inf).argmin()]
            return
        if self.mode in {"press", "section"}:
            if (mouse - self.at).length < context.preferences.inputs.drag_threshold_mouse:
                return
            if self.mode == "press" and self.hit is not None and not self.selected[self.hit]:
                self.click()
            self.begin(context, "box" if self.mode == "press" and self.hit is None else "G", self.at)
            if self.mode is None:
                return
            self.by_drag = True
        step = (mouse - self.last) * (0.1 if fine else 1)   # increments, so Shift never makes the value jump
        self.last = mouse
        if self.mode in self.TRANSFORM:
            a, b = self.virtual - self.center_2d, self.virtual + step - self.center_2d
            self.angle += math.atan2(a.x * b.y - a.y * b.x, a.dot(b))
            self.virtual = self.virtual + step
            self.transform(context)
        elif self.mode not in {"box", "protect"}:
            self.adjust(step.x)

    def toggle_balance(self, context):
        self.balance = not self.balance
        if self.balance:
            self.transform(context)
        else:
            self.section_fit.restore(self.s.guide)

    def transform(self, context):
        """Like Blender's own G, R and S, on the controls as they were when it started; world axes."""
        region, rv3d, c, c_2d = context.region, context.region_data, self.center, self.center_2d
        view = view3d_utils.region_2d_to_vector_3d(region, rv3d, c_2d)
        i, plane = self.axis or (None, False)
        n = view if i is None else Vector(np.eye(3)[i])
        if self.mode == "G":
            if i is not None and not plane:          # the mouse motion projected onto the axis as drawn
                tip = view3d_utils.location_3d_to_region_2d(region, rv3d, c + n)
                # A unit step can cross the camera when working close up.
                if tip is None:
                    back = view3d_utils.location_3d_to_region_2d(region, rv3d, c - n)
                    if back is None:
                        return  # Navigation took the whole axis behind the eye.
                    a = c_2d - back
                else:
                    a = tip - c_2d
                offset = n * ((self.virtual - self.start).dot(a) / a.length_squared) if a.length > .001 else Vector()
            else:                                    # where the mouse ray meets the view plane, or the plane across n
                p = c_2d + self.virtual - self.start
                origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, p)
                hit = intersect_line_plane(origin, origin + view3d_utils.region_2d_to_vector_3d(region, rv3d, p), c, n)
                offset = Vector() if hit is None else hit - c
            A = Matrix.Translation(offset)
        else:
            if self.mode == "R":                     # turn the way the mouse turns on screen
                axis = n if n.dot(view) < 0 else -n
                A = Matrix.Rotation(self.angle, 4, axis)
            else:
                f = (self.virtual - c_2d).length / self.radius
                if isinstance(self.s.guide, Curve) and len(self.which()) == len(self.s.guide.C):
                    f = max(f, 1e-4)  # Keep the moving frame invertible at the pivot.
                A = Matrix.Diagonal([*(np.full(3, f) if i is None else np.where((np.arange(3) == i) != plane, f, 1)), 1])
            A = Matrix.Translation(c) @ A @ Matrix.Translation(-c)
        M = self.to_world
        L = np.array(M.inverted() @ A @ M)
        which = self.which()
        g = self.s.guide
        g.C[which] = self.before[0]["C"][which] @ L[:3, :3].T + L[:3, 3]
        if self.balance:
            if self.mode == "R":
                self.section_fit.apply(g, np.array(axis), self.angle)
            else:
                self.section_fit.apply(g)
        if len(which) == len(g.C) and self.mode in {"R", "S"}:
            g.transform_all(self.before[0], L)
        if isinstance(g, Curve):
            g.guard(self.before[0])

    def adjust(self, pixels):
        s, which = self.s, self.which()
        if self.mode == "relax":
            limit = 2 if isinstance(s.guide, Cage) else 1
            self.amount = float(np.clip(self.amount + pixels/250, 0, limit))
            if isinstance(s.guide, (Sheet, Cage)):
                s.guide.relax(self.before[0], self.amount, self.relax_target)
            else:
                s.guide.relax(self.before[0], self.amount)
        elif self.mode == "crown":
            self.amount += pixels/200
            old = self.before[0]["crown"][self.targets]
            s.guide.crown[self.targets] = np.clip(old + self.amount, -2, 1)
            if isinstance(s.guide, Curve):
                s.guide.guard(self.before[0])
        elif self.mode == "twist":
            s.guide.twist[which] += np.radians(0.5) * pixels
        elif self.mode == "section scale":
            s.guide.scale[which] *= np.exp(pixels / 200)
        elif self.mode == "protection fade":
            s.guide.fade = np.clip(s.guide.fade + pixels/400, 0, 1)
        elif self.mode == "reach":
            s.reach = max(0.0, s.reach + pixels * s.size / 300)
        elif self.mode == "conform":
            s.conform = float(np.clip(s.conform + pixels / 300, 0, 1))
        else:
            s.ends = float(np.clip(s.ends + pixels / 600, 0, 0.5))

    # ---- input
    def announce(self, context, key, label, value=""):
        """Briefly show a changed value or give time to read a next step."""
        self.notice = overlay.Hint(key, label, value)
        self.notice_until = time.monotonic() + (1.6 if value else 3.0)
        self.ensure_timer(context)

    def ensure_timer(self, context):
        if self.hover_timer is None:
            self.hover_timer = context.window_manager.event_timer_add(1/60, window=context.window)

    def clear_hover(self, context):
        self.notice = None
        self.hover, self.hot_key, self.help_target = Hover(), None, None
        if self.hover_timer is not None:
            context.window_manager.event_timer_remove(self.hover_timer)
            self.hover_timer = None

    def hover_pending(self, now):
        return (self.notice is not None or self.hover.animating(now)
                or (self.help_target is not None and now < self.help_due))

    def hover_tick(self, context):
        now = time.monotonic()
        if now >= self.notice_until:
            self.notice = None
        self.hover.tick(now, lambda ids: response(self.s, ids, np.eye(3)))
        if not self.hover_pending(now) and self.hover_timer is not None:
            context.window_manager.event_timer_remove(self.hover_timer)
            self.hover_timer = None
        context.area.tag_redraw()

    def aim(self, context, mouse):
        ui = context.preferences.system.ui_scale
        previous = self.hot_key
        self.hot_key = overlay.button(self, context, mouse)
        hit = None
        if (not self.hot_key and not self.placing and 0 <= mouse.x < context.region.width
                and 0 <= mouse.y < context.region.height):
            hit = self.pick(context, mouse, 12*ui)
        row = self.hot_key
        if self.hot_key == "panel":
            row = next((r.key for r in self.help_rows if r.contains(mouse)), None)
        if hit is None and self.hover.hit is None and previous == self.hot_key and row == self.help_target:
            return  # No target change. An outgoing fade has its own timer.
        ids = None
        if hit is not None:
            ids = tuple(np.flatnonzero(self.selected)) if self.selected[hit] else (hit,)
        now = time.monotonic()
        if row != self.help_target:
            if self.help_target is None or now < self.help_due:
                self.help_due = now + 0.45
            self.help_target = row
        self.hover.point(now, hit, ids, np.array(mouse), 4*ui)
        self.hover_tick(context)
        if self.hover_pending(now):
            self.ensure_timer(context)

    def route(self, context, event):
        kind = event.type
        press = event.value in {"PRESS", "DOUBLE_CLICK"}
        if kind == "TIMER":
            if self.hover_timer is not None:
                self.hover_tick(context)
            return {"PASS_THROUGH"}
        # Blender routes modal keys to the original region even over another
        # viewport. Let a drag cross the edge, but don't start an unseen edit.
        if (press and self.mode is None and not self.comparing and kind != "ESC"
                and not (0 <= event.mouse_region_x < context.region.width
                         and 0 <= event.mouse_region_y < context.region.height)):
            return {"PASS_THROUGH"} if kind in self.NAVIGATE else {"RUNNING_MODAL"}
        if kind == "MOUSEMOVE" and self.mode is None and not self.comparing:
            self.aim(context, Vector((event.mouse_region_x, event.mouse_region_y)))
            return {"RUNNING_MODAL"}
        if press or kind in self.NAVIGATE or kind == "WINDOW_DEACTIVATE" or numpad_navigation(kind):
            self.clear_hover(context)
            context.area.tag_redraw()
        # Blender's overlay shortcut is independent of the active gesture.
        # Consume it before Z can constrain a transform or travel history.
        if kind == "Z" and event.shift and event.alt and not (event.ctrl or event.oskey):
            if press and not event.is_repeat:
                if self.overlays is None:
                    self.overlays = host.OverlayToggle(context)
                    self.overlays.apply()
                else:
                    self.overlays.restore()
                    self.overlays = None
                state = "On" if context.space_data.overlay.show_overlays else "Off"
                self.announce(context, "Shift+Alt+Z", "Overlays", state)
            return {"RUNNING_MODAL"}
        command = None
        if not self.comparing and self.mode is None and press:
            if kind == "LEFTMOUSE":
                command = overlay.button(self, context, (event.mouse_region_x, event.mouse_region_y))
            if command == "?" or kind == "SLASH" or (kind == "H" and not (event.ctrl or event.alt or event.shift)):
                self.help_open = not self.help_open
                return {"RUNNING_MODAL"}
            if self.help_open and kind in {"ESC", "RIGHTMOUSE"}:
                self.help_open = False
                return {"RUNNING_MODAL"}
            if command == "panel":
                return {"RUNNING_MODAL"}
        if self.comparing:
            if kind in self.NAVIGATE:
                return {"PASS_THROUGH"}
            if (kind == "TAB" and event.value == "RELEASE" or kind == "WINDOW_DEACTIVATE"
                    or press and kind in {"ESC", "RIGHTMOUSE", "RET", "NUMPAD_ENTER", "SPACE"}):
                self.mesh.comparing = False
                self.mesh.present()
                context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if kind == "TAB" and press and not event.is_repeat and self.mode is None:
            self.mesh.comparing = True
            self.mesh.present()
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if kind == "Z" and (event.ctrl or event.oskey) and not event.alt:
            if press and not event.is_repeat:
                restored = self.history.travel(self.s, self.selected, self.placing, event.shift)
                if restored is not None:
                    self.adjustment_field = None
                    self.selected, self.placing = restored
                    self.end_cut()
                    self.by_drag = False
                    if hasattr(self, "pick_tree"):
                        del self.pick_tree, self.pick_faces
                    self.mesh.present()
                    context.area.tag_redraw()
            return {"RUNNING_MODAL"}

        # Capture once at the start of an interaction. A cut and its slide,
        # a drag and all its mouse events, or G followed by G are one edit.
        if self.mode is None and press and kind not in self.NAVIGATE:
            self.history.begin(self.s, self.selected, self.placing)
        result = self.step(context, event, command)
        if self.mode is None and self.history is not None:
            self.history.finish(self.s)
        return result

    def step(self, context, event, command=None):
        s, kind, press = self.s, event.type, event.value in {"PRESS", "DOUBLE_CLICK"}
        context.area.tag_redraw()
        mouse = Vector((event.mouse_region_x, event.mouse_region_y))
        if self.mode in {"loop_slide","point_slide"}:
            if kind in self.NAVIGATE:
                return {"PASS_THROUGH"}
            self.loop_slide_event(context,event,mouse,press)
            return {"RUNNING_MODAL"}
        if self.mode in {"cut","slide"}:
            if kind in self.NAVIGATE and kind not in {"WHEELUPMOUSE","WHEELDOWNMOUSE"}:
                return {"PASS_THROUGH"}
            if press and len(kind) == 1:
                kind = self.shortcut(event)
            self.cut_event(context,mouse,kind,press)
            return {"RUNNING_MODAL"}
        if self.mode in {"border", "loop"}:
            if kind == "MOUSEMOVE":
                self.preview_pin(context, mouse)
            elif kind == self.pin_release and event.value == "RELEASE":
                g = s.guide
                if self.paths:
                    ids = np.unique(np.concatenate(self.paths))
                    g.protected = g.protected.copy()
                    g.protected[ids] = not g.protected[ids].all()
                    self.update_distance()
                    self.refresh()
                else:
                    target = "an open border of the selection" if self.pin_key == "P" else "an edge on a selected quad"
                    self.announce(context, self.pin_key, f"Hold over {target}, then release")
                self.mode = None
            elif kind in {"ESC", "RIGHTMOUSE"} and press:
                self.mode = None
            if self.mode is None and hasattr(self, "pick_tree"):
                del self.pick_tree, self.pick_faces
            return {"RUNNING_MODAL"}
        if kind in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"} and self.moving_surface_handles():
            if event.value != "RELEASE":
                s.guide.scale_surface_handles(self.selected, 1.15 if kind == "WHEELUPMOUSE" else 1 / 1.15)
                self.refresh()
            return {"RUNNING_MODAL"}
        if kind in self.NAVIGATE or numpad_navigation(kind):
            return {"PASS_THROUGH"}
        key = "Ctrl " * event.ctrl + "Alt " * event.alt + kind
        if press and len(kind) == 1:
            key = self.shortcut(event).replace("+", " ")
        if event.is_repeat and key in {"D", "M", "K", "T", "Alt P"}:
            return {"RUNNING_MODAL"}
        if command == "GG":
            self.begin_loop_slide(context, mouse)
            return {"RUNNING_MODAL"}
        if command is not None:
            # Use the same edit and history paths as the keyboard.
            key = kind = {"+": "PLUS", "−": "MINUS"}.get(command, command.replace("+", " "))
        if kind == "MOUSEMOVE":
            if self.mode is None:
                return {"RUNNING_MODAL"}
            self.move(context, mouse, event.shift)
            if self.mode in {None, "press", "section", "box", "corner", "protect"}:
                return {"RUNNING_MODAL"}
        elif kind == "LEFTMOUSE" and event.value == "RELEASE":
            changed = self.mode in {"corner", "protect"}
            if self.mode == "press":
                self.click()
            elif self.mode == "section":
                self.mode = None
                return {"RUNNING_MODAL"}
            elif self.mode == "protect":
                self.last = mouse
                if (isinstance(s.guide, Sections) and not self.additive
                        and (mouse - self.at).length < context.preferences.inputs.drag_threshold_mouse):
                    self.add_surface_handle(context, self.at)
                else:
                    self.protect(context)
            elif self.mode == "box":
                self.box(context)
            elif self.mode == "corner":
                if self.slot != s.guide.markers()[self.marker]:
                    # A different rim mapping starts a fresh Sheet. Fit it to
                    # the visible edit so it cannot discard another guide's work.
                    previous = View(s)
                    s.V0, s.Vs = s.shown, s.shown[s.sel]
                    s.size = float(np.ptp(s.Vs, axis=0).max())
                    s.conform = 0.
                    s.attachment = None
                    try:
                        s.guide.move_corner(self.marker, self.slot)
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                        previous.activate(s)
                        self.report({"WARNING"}, f"{error}. Keeping previous corners")
                    else:
                        self.reinferred()
            elif not self.by_drag:
                return {"RUNNING_MODAL"}
            # The last movement already wrote the preview. Selection
            # and drag confirmation only need the redraw requested above.
            self.mode, self.by_drag = None, False
            if not changed:
                return {"RUNNING_MODAL"}
        elif not press:
            return {"RUNNING_MODAL"}
        elif (key == "G" and self.mode == "G" and not self.by_drag
              and isinstance(s.guide, (Sections, Spans)) and not event.is_repeat):
            self.begin_loop_slide(context,mouse)
            return {"RUNNING_MODAL"}
        elif self.mode not in {None, "press"}:
            if kind in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"}:
                self.mode = None
                self.adjustment_field = None
                return {"RUNNING_MODAL"}
            elif kind in {"RIGHTMOUSE", "ESC"}:
                self.put_back()
                self.mode = None
            elif self.mode == "conform" and key == "D" and not event.is_repeat:
                s.guide.detail = not s.guide.detail
            elif self.mode in self.TRANSFORM and key == "B" and self.section_fit is not None and not event.is_repeat:
                self.toggle_balance(context)
            elif kind in {"X", "Y", "Z"} and self.mode in self.TRANSFORM:
                axis = ("XYZ".index(kind), event.shift and self.mode != "R")
                self.axis = None if axis == self.axis else axis
                self.transform(context)
            else:
                return {"RUNNING_MODAL"}
        elif key == "V" or (key == "W" and not isinstance(s.guide, Cage)):
            try:
                selection = s.switch(key == "V", self.selected)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                self.announce(context, key, f"{error}. Keeping {overlay.title(s.guide)}")
            else:
                self.reinferred()
                self.selected = selection
                self.placing = False
            return {"RUNNING_MODAL"}
        elif key == "Ctrl R" and isinstance(s.guide, (Sections, Spans)):
            self.begin_cut(context,mouse)
            return {"RUNNING_MODAL"}
        elif key == "Q" and isinstance(s.guide, Cage):
            s.swap_fit()
            self.reinferred()
        elif key == "Shift F" and isinstance(s.guide, Sections):
            s.guide.refit(s.shown)
        elif key == "Shift F" and isinstance(s.guide, Spans):
            if not event.is_repeat:
                try:
                    s.refit()
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                    self.report({"WARNING"}, f"{error}. Keeping previous guide")
            return {"RUNNING_MODAL"}
        elif key in {"P", "L"} and isinstance(s.guide, Cage):
            self.mode, self.pin_key = ("border" if key == "P" else "loop"), key
            self.pin_release = kind
            self.preview_pin(context, mouse)
            return {"RUNNING_MODAL"}
        elif key == "Ctrl LEFTMOUSE" and isinstance(s.guide, Cage):
            self.begin(context, "protect", mouse)
            self.at, self.additive = mouse, event.shift
            return {"RUNNING_MODAL"}
        elif key == "Alt P" and isinstance(s.guide, Cage):
            self.protect(context, clear=True)
            self.announce(context, "Alt+P", "Protection", "Cleared")
        elif key == "T" and isinstance(s.guide, Cage):
            if s.guide.lining is not None:
                s.guide.lining = None
                self.announce(context, "T", "Lining", "Off")
            else:
                try:
                    s.guide.lining = lining_from_cursor(context, self.to_world, s.guide, mouse)
                    self.announce(context, "T", "Lining", "On")
                except ValueError as error:
                    self.announce(context, "T", str(error))
        elif key == "Alt LEFTMOUSE" and isinstance(s.guide, (Sheet, Cage)):
            self.select_line(context, mouse, event.shift)
            return {"RUNNING_MODAL"}
        elif key == "Ctrl LEFTMOUSE" and isinstance(s.guide, Curve):
            self.add_handle(context, mouse)
        elif key == "X" and isinstance(s.guide, Sections):
            if s.guide.remove_surface_handles(self.selected):
                self.reinferred()
            else:
                self.announce(context, "X", "Select a surface handle, or use − over a loop")
        elif key == "X" and isinstance(s.guide, Curve):
            if s.guide.remove(np.flatnonzero(self.selected)):
                self.reinferred()
            else:
                self.announce(context, "X", "Select interior handles to remove and leave at least three")
        elif key == "M" and isinstance(s.guide, Curve):
            s.guide.attached = not s.guide.attached
            self.announce(context, "M", "Motion", "Attached" if s.guide.attached else "Smooth")
        elif (key == "LEFTMOUSE" and isinstance(s.guide, Sections)
              and self.select_line(context, mouse, event.shift, section=True)):
            self.mode, self.at, self.before = "section", mouse, self.values()
            return {"RUNNING_MODAL"}
        elif kind == "LEFTMOUSE" and (k := self.pick_marker(context, mouse)) is not None:
            self.mode, self.before, self.marker, self.slot = "corner", self.values(), k, s.guide.markers()[k]
            return {"RUNNING_MODAL"}
        elif kind == "LEFTMOUSE":
            self.mode, self.at, self.last, self.hit, self.additive = "press", mouse, mouse, self.pick(context, mouse), event.shift
            return {"RUNNING_MODAL"}
        elif key in self.TRANSFORM or key in self.adjustments():
            self.begin(context, self.adjustments().get(key, key), mouse)
            if self.mode in {"reach", "hold ends", "protection fade"}:
                reach = s.reach_weights()
                self.adjustment_field = overlay.adjustment_field(self, reach, s.weights(reach))
            return {"RUNNING_MODAL"}
        elif key in {"A", "Alt A"}:
            self.selected[:] = key == "A"
            return {"RUNNING_MODAL"}
        elif kind in {"RET", "NUMPAD_ENTER", "SPACE"}:
            return {"FINISHED"}
        elif kind in {"ESC", "RIGHTMOUSE"}:
            return {"CANCELLED"}
        elif key == "D" and not isinstance(s.guide, Cage):
            s.guide.detail = not s.guide.detail
            self.announce(context, "D", "Conform", s.guide.DETAIL[s.guide.detail].capitalize())
        elif kind in {"NUMPAD_PLUS", "EQUAL", "PLUS", "NUMPAD_MINUS", "MINUS"}:
            step = 1 if kind in {"NUMPAD_PLUS", "EQUAL", "PLUS"} else -1
            if step < 0 and isinstance(s.guide, Sections) and s.guide.local:
                hit = self.pick(context, mouse, 10 * context.preferences.system.ui_scale)
                if hit is not None and hit >= len(s.guide.active):
                    s.guide.remove_surface_handles(np.arange(len(s.guide.C)) == hit)
                    self.reinferred()
                    self.refresh()
                    return {"RUNNING_MODAL"}
            if isinstance(s.guide, Sections) or (isinstance(s.guide, Spans) and not event.ctrl):
                self.begin_cut(context, mouse, step, from_strip=command is not None)
                return {"RUNNING_MODAL"}
            count = len(s.guide.C)
            s.guide.resize(step, event.shift)
            if len(s.guide.C) == count:
                limit = "maximum" if step > 0 else "minimum"
                self.announce(context, "+" if step > 0 else "−", f"Already at the {limit} control count")
                return {"RUNNING_MODAL"}
            self.reinferred()
        elif key == "K" and len(s.guide.markers()):
            self.placing = not self.placing
            if not self.placing:
                self.announce(context, "K", "Place corners", "Off")
        elif kind == "BACK_SPACE":
            try:
                s.reset()
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                self.report({"WARNING"}, f"{error}. Keeping current edit")
                return {"RUNNING_MODAL"}
            if len(self.selected) != len(s.guide.C):
                self.reinferred()
        else:
            return {"RUNNING_MODAL"}
        self.refresh()
        return {"RUNNING_MODAL"}

    # ---- drawing
    def draw_guide(self):
        if self.visible() and not self.comparing:
            overlay.draw_guide(self)

    def visible(self):
        return (host.active is self and not self.mesh.saves and bpy.context.region is not None
                and bpy.context.region.as_pointer() == self.hover_region)

    def hud(self):
        """Plain text of the same status and key reference used by the viewport."""
        labels = self.bindings()

        def text(row):
            return " ".join(part for part in (labels.get(row.key, row.key), row.label, row.value) if part)

        gesture = overlay.hints(self)
        lines = [text(row) for row in gesture]
        if not self.comparing:
            if not lines:
                lines.append(overlay.heading(self))
            if feedback := overlay.feedback(self):
                lines.append(text(feedback))
            if not gesture:
                lines.extend(f"{labels.get(key, key)} {label}" for key, label, _ in overlay.commands(self))
            for column in overlay.shortcuts(self):
                for heading, rows in column:
                    lines.append(heading)
                    lines.extend(map(text, rows))
        return lines

    def draw_hud(self):
        if self.visible():
            overlay.draw_hud(self, bpy.context)
