# Form Warp product contracts

[Form Warp](docs/guide.md) shapes the active mesh in Blender Edit Mode
through temporary Curve, Sheet and Cage guides. Select at least three vertices.
Fitting proposes controls and leaves the mesh unchanged on entry.

- **Form Warp** infers a Curve for paths, bands and tubes or a Sheet for
  open patches. Try the other guide with W on a connected selection.
- **Form Warp Cage** also accepts disconnected parts of the active mesh.
  Q switches between fitted and box layouts. V carries the edit between
  Cage and a supported surface guide.
- Reach extends influence along the mesh. Guide cuts, slides and dissolves
  change the layout without changing mesh topology. Linked users see the
  edit. Separate meshes in multi-object Edit Mode stay untouched.

## One live edit

The session owns the accepted coordinates. Publish a new preview only after
validation and a successful mesh update. Refusing a gesture because its pivot
is behind the camera must preserve the live edit and local history.

Local Undo and Redo travel between confirmed edits. A new edit after Undo
discards the redo branch. Hold Tab to compare with the original geometry.
Saving during a warp stores the original coordinates and overlay setting,
then resumes the edit, including after a failed save.

Apply commits the accepted result synchronously in the modal operator as
one native Undo step. Cancel restores the captured geometry, selection,
visibility, ordered history and owned viewport settings on an intact mesh.
On interruption, restore only data that can be identified safely. Report
cleanup failures and retain the resources needed for retry. A warning after
a committed Apply must leave that edit undoable.

See [live edit ownership](docs/architecture.md#a-live-edit),
[recovery](docs/guide.md#recovering-an-edit) and
[limitations](docs/guide.md#scope-and-limitations).
