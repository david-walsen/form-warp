# Form Warp

From the repository root, build, validate and install the ZIP into an
isolated Blender profile. Use the same Blender executable throughout.

```bash
python3 tests/build.py
.agents/skills/verify-form-warp/drive.sh 'FORM_WARP_ZIP="$PWD/dist/form-warp-1.0.0-rc.3.zip" ./tests/run_blender_runner.sh tests/warp/blender_smoke.py'
```

Check the exit code, the new receipt's `passed` field and every entry in
`checks`. Confirm the package version, enabled state, disposable installation
path and installed file comparison.
Require a clean Blender log apart from expected operator reports. The
failure tests deliberately provoke one file write error for
`not-a-directory/failed-save.blend` and one cleanup retry warning. Check
that the save handler saw the original coordinates and overlays, the
live edit resumed and Apply succeeded. Treat any unrelated error as a
failure. During box selection the journey also checks that the HUD returns
the incoming GPU blend mode to other viewport callbacks, both after a normal
draw and after an injected drawing error. Record the Blender build, backend
and renderer from the receipt.
Look for coordinate refusal, ordered selection restoration, forced mode
exit including relative shape keys, linked vs separate meshes, transform
change, cleanup retry on new invocation, one Undo, script reload, disable
during a live edit, and start after re-enable. Leaving FORM_WARP_ZIP
unset tests sources only and omits the install and reload route.

When a previous release exists, save its ZIP as `dist/previous.zip` and
run a second journey with the exact candidate archive. Skip this step for
the first release. Both packages must have the ID `form_warp`.

```bash
.agents/skills/verify-form-warp/drive.sh 'FORM_WARP_UPGRADE_FROM="$PWD/dist/previous.zip" FORM_WARP_ZIP="$PWD/dist/form-warp-1.0.0-rc.3.zip" ./tests/run_blender_runner.sh tests/warp/blender_smoke.py'
```

Blender enables the older version
first, then installs the newer one in the same temporary profile.
Check the Blender version in the receipt, both enabled versions and
both file comparisons. The upgrade sets launch
keys, two guide shortcuts and a color in the previous version. Check that
the extension is listed as Form Warp and the existing launchers now read
Form Warp and Form Warp Cage. Check that the new package
preserves them and the first edit uses the new controller before Reload
Scripts. Test a fresh installation separately without the upgrade variable.

## Coverage and additional checks

The smoke builds its own fixtures. Named example scenes below are optional
external artist files for manual checks. Report only the checks performed.

Check the installed extension in Preferences → Add-ons. The two launch
shortcuts should be blank on a fresh profile. Record a shortcut for each
in the Mesh keymap and press it over the viewport in Edit Mode. Use the
in-tool shortcut buttons to rebind an action, try a conflicting shortcut,
then use the arrow to restore it. Confirm the label updates in Keys, on
the strip and during the action. Changing a Colors swatch should affect
the next redraw. Test on a light and a dark theme. Check that roundness
and the selected fill follow the theme while switching between commands.

The installed journey checks both launchers, Crown and border protection
on the same custom key in separate guides, resets, and rendered pixels.
In custom-keys.png look for square buttons, a magenta Keys highlight and
green handles. The constraint shots exercise a selected corner with
custom axis colors. G X shows one red line, S Shift+Z shows red and green,
and R Y shows green. Each must disappear on repeating the chord. For a
visual check looking straight down Z, G Z should show a blue ring at
the pivot. Use a disposable profile for any Save Preferences check.
The native launcher creates the config directory before starting Blender
so Blender can resolve preference writes inside that profile.

On Linux, Blender 4.x can crash on simulated input in a headless Weston
session without a pointer. This also happens on the factory cube with
no extension enabled. For those builds use a `BLENDER` launcher running
Xwayland inside the wrapper's private Weston display. Keep the same
wrapper, isolated profile, lease and simulated events.

For an artist-file check, append a rigged mesh and its armature to a
disposable scene with scripts disabled. Choose an unlocked relative key
with no children. Record all key coordinates, enable the Armature
modifier in Edit Mode and move one cage handle. Use the evaluated
object's `to_mesh()` and `to_mesh_clear()` for the live surface. In Edit
Mode the raw data can have an empty vertex array. Cancel must recover
the entire stack. After Apply only the active key should change. Check
every key again after one native Undo and leaving Edit Mode.
With Shape Key Edit Mode enabled, set the active relative key to zero
after entering Edit Mode. Look for the amber guidance in key-visibility.png.
The hint must clear if the weight becomes positive or the blend display
is turned off. It must stay absent for Basis.

Check Shift+Alt+Z during a grab with Solidify enabled. Only the owning
view should toggle. Apply, Cancel, editor replacement and saved copies
must preserve the original overlay setting. The live modifier must follow
the edited mesh. Run `tests/run_pure_python.sh -m tests.warp.span_probe` for
reindexed and irregular Sheet grids and expanding Reach after layout edits.

For a visual check, set FORM_WARP_SHOTS to an existing directory.
Inspect clean-sheet.png for the guide, HUD and solidified edge with
Blender overlays hidden.
Inspect protected_rims.png for continuous blue strokes and protected.png
for translucent fill with an outline and no interior grid. In covered_rim.png
the line should dim as it passes behind the square. The journey samples
the covered stroke. On a dense
panel, Ctrl+drag to protect an area, then Ctrl+Shift+drag to erase a hole.
The hole should have its own outline. Undo should restore the fill.
Press E and check that the soft fade is distinct from the fixed boundary.

The fitted cage journey starts with two pinned rims. Ctrl+R over a rail
previews a cut. Scrolling requests a second loop. Esc during slide must
restore the original controls without dropping the pins or exiting the
warp. Right-click during a new cut centers one loop and selects it.
The next G starts a grab. A second G restores the mesh after pointer motion
between keypresses and starts sliding the loop. Right-click cancels this
slide. Shift makes the same pointer movement smaller. Both confirmed slides
preserve the pinned rims, all other controls and the mesh. Ctrl+R, X and a
click dissolve the loop and preserve the mesh. Ctrl+R remains an alias.
The idle HUD shows + to cut, - to dissolve and GG to slide.

Run `tests/run_pure_python.sh -m tests.warp.cage_probe` for the bent
junction, cuts in all directions, multiple cuts, preservation of edits,
refitting and switching between the box and fitted layouts. The slide
checks cover a fractional move on the boot, fixed junctions, moving the
peak influence of a handle, and centering a fresh cut after dissolution. To check the
overlay visually, try Ctrl+R over two perpendicular edges in the Studio
chair scene. Look for gold lines following the cage and cyan lines showing
the loop to be dissolved. The cut preview is checked visually.

To check GG on a bent cage, cut through the seat of the chair, then move
the new controls with G and confirm. Keep the new loop selected, hover another loop and press G twice.
The moving wires and dots should turn gold. The chair should keep its
edited shape while the handles move. Confirm, press Shift+F twice, then
press Q twice. Both round trips should recover the same slid controls.

The rotated bend fixture turns a solid L in mesh coordinates while keeping
the object transform fixed. It must launch with twenty fitted controls on
the rotated arms, leave the mesh untouched on entry, move the upright
while the foot stays fixed, and restore the mesh on Cancel. The pure cage
probe also checks rotated two-layer profiles and equal-length arms. For
a visual comparison, rotate the entire boot in Edit Mode, including the
reference sole if visible, before invoking Form Warp Cage. Look for the
cuff controls and toe controls to follow the silhouette.

For Curve and Sheet span edits, run
`tests/run_pure_python.sh -m tests.warp.span_probe`. This checks the slopes
of the interpolation at unequal spacing, a one-unit lift beside a narrow
span, and the positions and tangents after alternating cuts, edits, slides
and dissolves in both directions.

In the windowed journey, a cut on the bowed tube previews one point. GG
moves that point along the curve. Removing it must retain the bend, twist
and radius. On the crossed arches, + over a span selects the new transverse
line. GG followed by Esc restores the layout. Confirming GG must match
the preview. Removing the moved line recovers the original controls and
keeps both arch profiles. Away from the guide, + and - must
enter preview without changing the controls. Hover a span to preview a gold insertion at the cursor, or an
interior control or row for cyan removal. Click places one control or
line, Esc cancels. Ctrl +/- redistributes the guide. Ctrl Shift +/-
redistributes the other Sheet direction.

GG with one Sheet dot selected moves that crossing along the line picked
by the first mouse motion, even when hovering another dot. Other controls stay put. Confirming, cancelling and
resizing after that slide must preserve both arches. The pure span probe
also checks the location of the next edit, the guide preview, tangent
preservation, and that Crown cannot bend a flat patch from a sideways
slide alone. The cage probe checks that a 60-degree cuff tilt on a wide
upright keeps the toe fixed and limits the worst stretch on the fixture.


GG always acts on the existing selection. Check Curve handles, complete
parallel Sheet lines and fitted cage loops with the mouse on a different
control. Confirm and Cancel must preserve the selection. An empty or
mixed selection must undo the first G without starting another operation.
The pure probes cover moving adjacent cuts together and preserving their
spacing, including cuts on each cage axis.

For Sheet Relax, lift a temporary line on the double arch, then dissolve
it. L and a rightward mouse motion should ease the retained bend without
moving visible controls. Cancel restores the crease. At full strength both
original arches should return in one pass. Repeat after sliding a dot
and changing the grid. The span probe checks that the sharpest bend on a
uniform panel softens, a second full pass is stable, and later cuts and
slides keep the relaxed surface and tangents.

For fitted Cage Balance, select one complete section by clicking its
perimeter or inserting one cut. Check both ends and internal sections.
Try G, S, R and dragging the section perimeter. Balance starts on.
Press B for the ordinary transform, preserving every control and every
pinned vertex. Press B again
to recover the initial balanced preview exactly. Cancel with Esc and
check that the shell returns to its starting position. Turning Balance off
lasts only until the current gesture ends. With G followed by G, the
preliminary displacement must disappear before the slide starts.
The windowed shell
journey also checks that cancellation leaves the new interior cut selected
and ready to slide. The pure cage probe checks all three cut directions,
including the shared heel, movement on both sides of a new upright
section, and the fixed toe and cuff. It also checks stretch, object
scale and rotation, and a later cut and removal.

On the Playground boot, move the cuff along Z and scale it along X.
Compare the two previews. The rim should follow the same motion in
both, the ankle transition should change, and the toe should stay fixed.
Drag the cuff, confirm a scale, then check Q twice, Apply and Undo.

On the Playground boot, rotate the entire cuff about Y. Compare both
directions at roughly 60 degrees. Keep Balance on, confirm, switch to
the box and back with Q twice, apply, and undo. Check the mesh after
each transition. The correction eases the rim as well as the ankle.
Compare similar resulting rim angles when judging strain. Inspect the
lining separately since reduced edge strain does not guarantee clearance.

For Cage Relax, use Alt+L in either layout. Holding L alone still previews
a loop for protection. Relax at rest should report no local bends, and
Esc should return to the active cage. Insert a loop, move it, and dissolve
it. Alt+L and a rightward mouse movement should soften the retained bend
without moving controls or pinned vertices. Shift gives fine control.
Continue past 100% to 200% for a wider second pass. Check the midpoint of
each pass. Scrub back to 100%, to zero, then back to maximum and cancel.
Check that the exact starting
shape returns. Switch with Q, accept the same adjustment in the other
layout, switch back, and check Apply and one native Undo.

The windowed journey covers these steps on two pinned shells. The pure
cage probe also checks that Relax reduces a concentrated change in slope
on a two-layer boot, preserves an affine edit and the distant toe, and
survives refitting, a new cut, a box reduction and a whole-cage rotation.

For local history, Ctrl+Z and Ctrl+Shift+Z travel one confirmed edit at
a time. A pending grab cancels before consuming history. Handle selection,
cancelled previews and comparisons leave redo available. A confirmed
edit after Undo discards redo. The windowed journey checks these on the
twisted tube, including restoring an edited handle after dissolution.
On the panel it reverses Reset, Relax, redistribution and a single-point
slide, then redoes them exactly. The untouched sheet must return its
original coordinates, including exact zeros. The cage checks cover pins,
cuts, GG, dissolution, layout switches and Relax through Apply and native
Undo. Hold Tab between edits on each guide to see the original coordinates
and release it to recover the edit. Check visually that the controls and
wires disappear while comparing. On the Playground boot, refit after a
cut, undo to the start, redo through the refit and try Shift+F again.

V should carry a Cage deformation back onto the previous Sheet grid. Undo V returns to the other guide at the same shape. Tab still
compares against the original invocation. On a band, raise a Sheet control,
switch to Curve with W and immediately return. The exact Sheet controls
should come back. Add a Curve lift and switch again. The Sheet must keep
both changes, including after a selection refresh. Undo and redo across W.
The panel case checks that another V preserves the box span count and the
combined shape and that Reset and Cancel reach the original. A disconnected
Cage must stay active on an unsupported V.

For a combined check, start Form Warp Cage on a connected elongated panel.
Use Q for fitted, insert and move a loop, then V for Sheet. Lift a crossing
and use W for Curve. Twist, return through W and V, check both Q layouts,
and verify that the fitted cage retained the inserted loop. Undo and redo
the whole sequence locally, Apply, then undo once in Blender.

For live guide settings, start on a tube, add Conform and a 30 degree
twist, then lift the entire Cage with V, G, Z. Return with V and dial
the twist back to zero. Check that the lift and Conform remain. On a
Sheet, raise the two perpendicular middle rows to different heights,
select one of them, and give that arch a full crown with B. Use V, S, X
to widen the Cage. V must bring back the widened grid with that same row
selected and the crown still at +100%. Moving a K corner refits on the
visible shape. Undo that gesture to get the live crown back. Dial it back
to zero and check both profiles against their heights before the crown,
with the new width intact. Undo through both switches.

Run the geometry checks with `tests/run_pure_python.sh -m tests.warp.span_probe`.
These cover uneven scale, a local bulge on a slid Sheet, cutting after the
switch, and taking twist off an enlarged tube.

For Shift+F on Curve and Sheet, dissolve a moved handle on the twisted tube
and a raised line on the crossed arches. In both examples refit must move
the existing controls, keep the selection and leave every vertex unchanged
even after selecting all. Cancel a Reach adjustment and confirm that the
HUD still offers restoration. Make a control edit, undo it and undo the
refit. Redo the refit and use Shift+F again to restore the old layout.
The widened arch also gets a refit before the crown is dialed back to zero.
Check that the original two heights and the new width survive.

The span probe checks placement on an off-center bend and a retained ridge,
a cut and point slide after refit, the tips of a sparse path, and a hairpin
with varying twist and section scale. For a visual check in the Canopy
scene, lift a new line a quarter of the way across and dissolve it.
Select the middle line, press Shift+F and lift it again. Confirm Apply and
one Blender Undo from the same scene.

For a variable-width form, the windowed journey opens Cage on a flared
vessel. It should start fitted with a ring at the neck. Move the neck,
check that the base stays put, toggle Q twice, undo and redo the sequence,
then Apply and check one Blender Undo. The pure cage probe also checks
rotational stability, a split across a changing outline, a slide and
restoration of a refit.

In the Studio, open Form Warp Cage on the fluted carafe and parlor guitar.
Check for rings at the belly and narrow neck of the carafe, and at the
waist and both bouts of the guitar. Select the waist by a section edge,
scale it across the long axis, and check that the headstock stays put.
Cut across a changing width, slide the new loop, then compare both fits
with Shift+F. The dense outline along the rails should still meet the
adjusted sections without spikes.

For a continuous bent quad sleeve, the windowed journey opens the fitted
cage on a return bend. Pick the four corners of its upper end, lift that
end and check that the lower arm stays still. Switch to the box and back,
then cancel to recover the entire mesh. The pure cage probe shuffles
vertices and edges, checks both ends and the turn, and exercises a cut,
slide, refit and dissolve on the edited bend.

In the Bends example file try the same edit by clicking a section edge.
On the wave rail, look for a ring on each crest. On the horn, scale the
mouth and check the narrow tip. On the branch joint,
pick an end ring by one edge and lift it. The opposite arm and stem
should stay fixed. Scale the other arm's middle ring, then select the six
controls around the split and move them together. Check that all three
ends hold their positions. Make a cut on a single arm, slide it, refit
and restore. Check Q twice, Apply and one native Undo.

The windowed fork journey checks a click on a wire near a visible handle,
a one-arm lift, both layouts, local undo and redo, Apply and native Undo.
The pure cage probe checks all three tips, edits at the seam, cuts in
each direction, dissolution, and the response to new rings near the split.
The same fork journey runs on quads, triangles and a closed fork with
rounded ends. The pure cage probe
also splits quads along random diagonals and checks that the controls
and the resulting edit match the originals. Adding vertices inside faces
on one side tests recovery when the edge counts no longer agree.

On a voxel remesh, use a return bend and a three-way junction with
distinct flat ends. The bend should have a separate ring at each tip.
Lift the upper tip and check that the lower arm stays still. On the fork,
lift one tip and check that the opposite arm and stem stay still. Switch
layouts twice with Q, refit and restore with Shift+F, Apply, then Undo.

In the Rounded file, lift the short branch in scene 01, then the upper
grip in scene 02. The other ends should stay fixed. In scene 08 check
both the flat rim and the rounded tip. The end rings should sit at the
extremities and remain wide enough to select. The pure cage probe checks
ring placement and independent motion on a capped return bend, a fork
with one short arm and a full-length fork. When there is too little
evidence for a sweep or a fork, ordinary cage inference still applies.

The double-fork journey opens a continuous trunk with a split at each
end. It checks that the trunk has a single middle ring and lifting one
tip keeps the other three still through Q, local history, Apply and
native Undo. The pure cage probe checks all four tips on quads and
triangles, bends the middle, bounds the change across neighboring
vertices and preserves the bend through cuts, slides, refit and Q.

In the Branches file, try the sapling and antlers first. Pick a ring
between junctions by one edge, lift it, then check every tip. Next lift
one foot on the four-legged example. The other feet must stay fixed.
On the fawn, check that the head and tail have separate end rings.
Try a cut on a leg and another on the torso. The preview should follow
the chosen rail and stop at the next junction.

The hand journey selects the tallest finger by an edge, lifts it and
checks the other fingertips and wrist before canceling. The cage probe
moves all six ends in turn and checks cuts and slides after an edit.
In the Hands file, try the close fingers in scene 02 and the curled
fingers in scene 03. The curled fingers should have a middle section.
Lift a fingertip by its ring, switch to the box and back with Q, then
refit and restore with Shift+F. The edit should survive both round trips.
On the fawn, orbit to check that wires behind the surface look fainter
and that a selected ring stays bright even when partly hidden.

For the split rail, the windowed journey opens Form Warp Cage with the
entire mesh selected. It expects independent rings on both ends of the
rail and both branches. Clicking a perimeter edge on the shorter spur
and lifting it must leave the other three ends fixed. Check both Q
switches, Apply and native Undo. Run
`tests/run_pure_python.sh -m tests.warp.cage_candidate_probe` for
the placement and motion checks across sampling densities, rotations,
wrist lengths, return to a fitted guide and unbranched fallbacks.

In the Discovery file, try the short cuff and curled fingers. Click a
fingertip edge and lift with G then Z. Look for a separate wrist ring
and five independent fingers. On the split rail lift the top spur,
switch to the box and back with Q twice, then refit with Shift+F.


In Hands scene 06, frame the long fingers and look at the second fingertip
from the left. Click the visible perimeter where it crosses a rail, clear
of the control dots. The entire ring should select. Clicking a dot should
still select that corner alone. Lift the ring, switch layouts twice,
refit twice, apply and undo.

In the fitted cage, Ctrl+click a selected face in the middle of the palm.
One cyan-outlined handle should appear at a nearby vertex. Press G and
drag out from the unprotected palm. The picked vertex should stay on
the handle throughout the move, including while scrolling.
The bend should fill the open span and settle toward the surrounding
controls. Place a point close to one edge of a broad panel. The longer side should have a longer transition. Scroll
up for a fuller arch or down for a tighter arch. The peak travel and
the surrounding stops stay fixed. Esc restores the prior shape and fullness.

Place a second point beside the first. Move it and check that the
first point and its vertex stay still. Cancel and Shift+click the first
to select both. Drag together for a broad crest. Each picked vertex
should follow its own point. Relax should leave both attached. X removes
selected handles. Hovering one and pressing minus removes only that
handle. Either removal keeps the edit.
Ctrl+drag still protects through the mesh.

The hand journey checks insertion, joint selection and grab, backing
out of the second insertion, wheel adjustment, cancel, a palm lift
with stationary ends, two layout changes, refit and restore, X, local
Undo and Redo, Apply and native Undo. The candidate probe checks the
sides of the arch, off-center placement, a shared crest, opposing
moves, adjacent points, Relax, the back of the hand, a cut, slide,
dissolution, and carrying a box translation back to the remaining
handle. The vessel in the cage
probe checks rotation and a second, disconnected layer immediately
under the picked surface.

## Influence and command strip

For the idle viewport, check the lower left command strip in the Playground
and Discovery examples. Keys stays at the left. The remaining buttons
offer Insert, Dissolve, Slide, Relax and Crown on both Curve and Sheet.
Curve also offers Twist. The fitted cage offers Cut, Dissolve,
Slide, Refit and Box. Hovering a handle should leave the buttons still.
The four-way grip next to the guide name starts a move.
Rest on Slide for 450 ms, then move straight to Crown. Check strip-tip.png
for the immediate change of explanation. In slide-guidance.png, clicking
Slide without selecting a handle should leave the strip anchored and the
mesh untouched. Check that a minimum-size Sheet keeps the same selected
corner after Ctrl+minus. Crown should suggest Alt+click and GG should
point to K. In split-keys.png the groups should fit inside the narrow
viewport. Wrapping the Detail explanation must leave the hovered row still.

Click Keys or press ? or H to see commands for the active guide. The
reference includes Compare and Reset. Standard transforms, axis shortcuts,
Undo, Redo, Apply and Cancel are omitted. Esc closes the list first.
Click Insert and check that it waits for a target. Click Slide with an
interior handle selected and check that it slides that selection. During
an adjustment, the live value takes the place of the idle tools. When
moving, check the axis and amount and the Balance hint for a complete
fitted section. With Tab held only the comparison message should remain.

On the glove, select a fingertip section and hover a dot. Look for the
immediate white outline and the amber surface tint after a 120 ms pause.
The tint eases in over 900 ms. Moving within the selected group should
keep it steady. Cross to another finger and look for a faster handoff
after 85 ms. Leaving the guides should clear the tint after a short grace
period and a 210 ms fade. Starting a drag should clear it immediately.
Repeat on the hose and canopy and check that protected vertices stay clear
when hovering the fitted cage. Check that occluded cage dots are hollow
and the central curve stays legible through a tube.

Run the packaged windowed journey above for the idle fade, unchanged
geometry, stable selections and local history, opening and closing Keys,
using Move from the strip, cancellation and the fingertip group. The
windowed checks inspect the field sent to the renderer. Review screenshots
and the Blender log for drawing faults as well. The deterministic timing
checks in span_probe.py cover the pause, sweep, two overlapping fields,
same-group transition and fade-out independent of display frame rate.

## Capped selections and shortcut reference

In the Discovery split rail, select the downward branch from below its
junction through its rounded tip. Run Form Warp. Check for a short Curve
with controls inside the branch. W should leave that Curve and the mesh
intact. A patch down one side should still accept a Sheet. The windowed
journey checks both on the rail. The span probe repeats the comparison
at ten selection heights, including two cuts where independently chosen
corners can coincide.

Check the rounded keycaps on both sides of the thin divider. All strip
buttons should highlight on hover. Press H on a fresh fitted cage. Check
that the Protection group at the top right includes border, loop, box
protection, erase, fade and clear. Press E and move right 88 pixels.
The same row should highlight and the value should change from 18% to
40% in both the strip and that group. Esc should restore 18% and keep
the panel open. Press Q to switch to Box and check the same group.
Esc again should close just the panel.

On a fitted cage, check Select & move for line selection, moving controls
together and Balance. Click an edge around the cage. The heading should
count the selected controls. Start a move and tap B to compare Balance.
Open Keys and hover a command for 450 ms. Its explanation should replace
the heading without moving the panel. Moving off it restores the heading.
On Curve, Alt+S reads Thickness. On both Curve and Sheet, check that Influence
pairs Reach with Hold ends or Hold rim, and Conform pairs the amount
with Detail. The windowed checks cover the shortcut headings and values.
Inspect the viewport for placement and clipping.

Before moving a control, adjust F on part of a tube. Amber should taper
beyond the selection. E on Curve or Sheet should show the motion held
back at the ends or rim in blue. In Cage, protect a few vertices and try
E. Blue should fade away from the pins. Confirm, revert and undo during
adjustment should all clear the preview. Check that a fully selected
mesh explains the lack of Reach and an unprotected cage explains the
lack of a Fade preview.

Zoom in between the controls on the capped branch. The centerline should
stay smooth through the end. The span probe also checks an oblique cut
at the junction, where the mesh can leave gaps in the inferred stations.

### Whole Curve transforms

Select all controls on a curved tube. Rotate about X, then undo and redo.
The entire cross section should turn with the guide, including a stripe
running along the tube. Press V twice and scale the selection. Both tube
diameter and length should follow the scale. Cancel should restore the
rotated result. The windowed journey covers these edits and local Undo.
The span probe also checks an elliptical profile after bending, twisting,
conforming, and returning from a different guide. It checks both motion
modes and the continuity of partial influence through 180 degrees.

### Dense Curve fitting

The span probe checks the guide on a 5,001-vertex S path, the two arms of
a hairpin with the orientation reversed, and a tapered profile with known
detail. Simple Conform should keep the oval and smooth away the six lobes.
Detailed should retain both. The windowed journey switches between the two
on a partial selection and checks the Reach cutoff and return to Simple.

For timing, compare the same mesh in both installed versions. Time the
operator invocation through its return to the modal loop, excluding the
first redraw. Cancel between runs and compare medians of three starts.
Check the guide and the result of a drag and both Conform settings as well.

### Dense Sheet fitting

The span probe checks a dense quad panel with two independent arches and
opposing Crown settings. It also checks that Fine Height preserves a taper
on a long band only three vertices wide. The windowed journey opens a
noisy saddle, selects and lifts the central control, checks the four
corners stay fixed and undoes the edit.

For a startup comparison use the same triangulation and noise seed on
both versions, including a partial selection. Time invocation through
return to the modal loop. Compare controls, the edited mesh, both Conform
modes and exact restoration after Cancel separately from the timing.

### Continuous drags

Run `tests/run_pure_python.sh -m tests.warp.attachment_probe` to check
that bending a tube after changes to influence, twist and Conform matches
a fresh edit. The span probe checks that clearing both Crown directions
restores the original crossed arches. In the windowed journey, moving a
control away and back to the same cursor position must reproduce every
mesh coordinate before the drag is cancelled.

For timing, replay the same pointer positions in both builds after the
first movement. Include the mesh write and edit mesh update in each
event. Measure redraw separately. Check the resulting vertices, Undo,
Redo and Cancel independently of timing.

### Partial selections and Reach

The windowed journey lifts an interior Sheet control, reduces Reach to
zero and extends it again in the same gesture. Verify the selected
vertices stay fixed throughout, the exterior returns to Baseline at zero,
and cancelling clears the highlight and restores the previous result.
The span probe covers Sheet scale through zero and verifies that a
partially weighted half turn preserves radius and axial displacement.

For performance comparisons keep the same object and vary the selected
area. Include a small patch, a broad patch with Reach, a partial tube and
a fitted cage. Measure dragging separately from adjusting F on the edited
mesh. For end-to-end timings, send the next move only after the matching
viewport POST_PIXEL draw. Report handler and draw callback times separately
from the time to that draw. Compare the resulting coordinates, including
after cancellation, Undo and Redo, against the previous build.

### Live edits and saving

Run `tests/run_pure_python.sh -m tests.warp.span_probe` to exercise
local Undo and Redo after input buffer reuse and rejected coordinates.

The windowed journey above checks that a second Warp cannot start and
that Cancel repairs an interrupted mesh write. It saves copies during
a Curve grab, after a Sheet lift and while holding Tab on a layered Cage.
The receipt must show all three copies contain the original coordinates.
The active edit must remain usable, including the next mouse movement
and release of Tab. At the end, the journey opens a saved copy during
another live edit. Check that the original mesh reopens in Edit Mode,
a fresh Warp starts, and Cancel restores that mesh.


### Interruptions

Start a Sheet, confirm a bend, then move the perspective view past
the controls so the pivot is behind the camera. G, R and S should each
decline the gesture without exiting the warp. Return to the original
view. One local Undo removes the bend. Lift again and Cancel to check
exact restoration. The installed journey covers this sequence.

The installed run edits a five-key stack with a branch and a grandchild.
Check exact restoration after a mode exit and after switching keys and
saving a copy before the next input event. Check the active edit layer,
the saved stack and the final coordinates after another mode exit.
External Undo and Redo should land on the two known pre-warp meshes.
An immediate mode round trip must leave no preview. Removing a vertex
must restore only the survivors, and deleting the mesh must release Warp.
In the second viewport G must leave the first view's edit unchanged.
Changing the first editor type must cancel the preview, and a new edit
must start after restoring the view.

### Crown, Smooth and world geometry

Run `tests/run_pure_python.sh -m tests.warp.span_probe`. On a Curve,
the peak and feet stay fixed as the shoulders pass through +100%, -100%
and -200% Crown. Check that twist, thickness and straight spans survive.
On a Sheet, the probe reopens a cropped double arch. It checks the
three-by-three control net and the lines between controls against both
known profiles. It also checks Smooth against a cubic surface over the
whole selection and repeats the check after a cut. After refitting,
the next increase to full Smooth must also remove any remaining offsets.

The windowed journey checks B on a bent tube, cancel and Undo. On the
noisy cylinder, C defaults to Fine Height. D during the adjustment and D
from idle must produce the same Smooth preview. Cancelling the adjustment
must restore Fine Height and its coordinates. Before Apply, the normals
used for reflections must already agree with the current mesh.

For a visual check, use a densely subdivided, smooth-shaded panel in
a glossy MatCap with overlays hidden. In Form Warp, press C, then D to
select Smooth. Move right to 100%. Orbit to inspect the moving highlight,
then use B on a middle row and compare the transverse arch.

The journey also repeats a world Z lift with a reflected, nonuniform
scale baked and unapplied. All three guides must agree on world control
locations and edited vertices. Sheet also exercises Reach. Cancel must
restore local coordinates exactly. Each guide also runs under a nonuniform
parent with shear, reflection and a distant origin. Apply must preserve
the last visible preview and one native Undo must recover both local
coordinates and the world transform. Separately, flipping a triangle
diagonal mid-edit must prevent Apply despite unchanged topology counts.

### Conform through Reach and Hold Ends feedback

Run `tests/run_pure_python.sh -m tests.warp.span_probe`. Check both
profiles on a flared Sheet and tube, including the exact Reach cutoff,
a vertical return and a flat cap. The cropped reflection study also
limits the change in surface normal across all four sides after a lift.

The windowed journey checks the temporary D readout for both guides
with Keys closed. A second toggle should replace the value, then the
readout and its timer should clear without changing the preview.
While adjusting E on an edited Curve, the held centerline should follow
the end weights while the handle path stays fixed. For a visual check,
lift an endpoint and increase E. Look for a cyan curve returning to the
original tip. Confirm or cancel to leave only the editable guide.
