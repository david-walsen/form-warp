# Form Warp architecture

The [core](../form_warp/core/) owns geometry, guide state and local
history. [Adapters](../form_warp/adapters/) own Blender mesh writes,
input, viewport drawing, preferences and registration. The installable
ZIP contains the runtime, manifest and license. Fixtures and experiments
live in [tests/warp](../tests/warp/).

## Sheet fitting

On a rectangular quad grid, linear row and column coordinates already
solve the perimeter fit, even when the surface bends. Form Warp checks
the result against every interior vertex and uses the general harmonic
solver if the grid cannot be verified. An irregular selection can still
take longer to open.

Form Warp projects surrounding vertices in blocks and prepares their
spline weights and local frames as Reach grows. Newly covered vertices
inherit earlier cuts, slides and bends. A wider Reach can therefore cost
more on the first adjustment than on subsequent drags.

## A live edit

- The [session](../form_warp/core/session.py) owns the input geometry, guide state and
  accepted coordinates. Local history can restore an edit without Blender.
  Snapshots own immutable storage so a later drag cannot overwrite an edit.
- The [mesh adapter](../form_warp/adapters/edit_mesh.py) owns the original vertex references.
  A preview becomes accepted only after its coordinates pass validation
  and the mesh update succeeds. After a partial write, Cancel restores all
  surviving original vertices by identity. It refreshes normals on preview
  and rollback. Apply checks edge endpoints and polygon loops as well as
  vertex identities.
- The session uses world axes relative to the object origin. The adapter
  converts displacements back to mesh coordinates. A reflected or scaled
  object keeps its transform, including when the edit is cancelled.
- Compare and Save independently request the original mesh. Saving during
  a drag writes the original to the file and resumes the drag. Saving while
  holding Tab leaves the original visible until release.
- The [Blender host](../form_warp/adapters/host.py) allows one live edit across both entry
  points. Apply commits the accepted coordinates and gives Blender one
  Undo step. File load and disable cancel the edit. Failed resource releases
  remain available for retry on the next invocation, save or disable.
- A live edit owns the active mesh. All objects using that mesh see
  the edit. Separate meshes in multi-object Edit Mode stay unchanged.
  Apply and Save check the presented coordinates against Blender's
  float32 storage. Cancel restores selection, visibility and ordered
  history on an intact edit mesh.
- Starting a gesture requires the original viewport. A drag can cross the
  edge. Replacing the viewport ends the warp. Blender's own Undo and Redo
  withdraw the preview before replacing mesh data. Ctrl+Z during a warp
  still uses the local history.
- Leaving Edit Mode or switching shape keys can flush the preview before
  Blender sends another input event. Recovery checks the topology and
  flushed coordinates, then restores the edited key and its relative
  descendants, including their layers if Edit Mode has already reopened.
  It refuses to overwrite a replacement mesh it cannot identify.

See the [verification guide](../.agents/skills/verify-form-warp/features/form-warp.md)
for the packaged Blender journey and geometry checks.

## Release checks

Qualify the exact archive on each target platform. Exercise a new install
and, when an earlier release exists, an upgrade with custom shortcuts and colors. Run the
installed-package journey at the minimum version and on a current build.
Check real artist meshes with modifiers and relative shape keys, and
record end-to-end drag latency and peak resident memory for dense cases.
Include the OS, Blender version and graphics backend with results.
Linux OpenGL checks do not establish compatibility with Windows, macOS,
Metal or Vulkan. Other add-ons, custom keymaps, UI scaling and window
layouts can affect the experience.
