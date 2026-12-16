# Form Warp artist guide

Use **Form Warp** to bend a path, tube or open surface. Use **Form Warp Cage**
to reshape a volume or move several parts of a mesh together. Both tools work
in Blender’s mesh Edit Mode.

## Install or update

Form Warp requires Blender 4.2 or newer.

1. Look for **form-warp-1.0.0-rc.3.zip** under
   [Releases](https://github.com/david-walsen/form-warp/releases). If the installer
   is unavailable, [build it from source](../README.md#source-and-license).
   Leave the installer zipped. The automatic source archives cannot be installed directly.
2. In Blender, open **Preferences → Get Extensions**. Choose **Install from Disk**
   from the menu and select the ZIP. If you’re updating, finish any active warp
   first and choose the same local repository as your current installation.
3. Check that **Form Warp** is enabled under **Add-ons**. Enter Edit Mode on a
   mesh, select some vertices and open the **Mesh** menu. You’ll find **Form Warp**
   and **Form Warp Cage** there.

Try [shaping a grid](../README.md#try-it-on-a-grid) for a first edit.

**Apply before saving.** Saving during a preview writes the original geometry.
Applied edits are ordinary mesh or shape-key coordinates. Anyone can open the
saved file without Form Warp.

## Preferences

Open **Edit → Preferences → Add-ons**, search for **Form Warp** and
expand the entry.

- **Shortcuts** has two fields for starting Form Warp and Form
  Warp Cage in Mesh Edit Mode. Both are empty by default. Click a field and press a shortcut.
  Blender stores these in the Mesh keymap. Check for conflicts in
  **Preferences → Keymap** if another command responds.
- Under **While Warping**, choose Shared, Curve & Sheet or Cage. Click a
  command's shortcut and press a letter with optional Ctrl, Alt or Shift.
  Esc cancels capture. The arrow restores one shortcut. Restore All Warp
  Actions leaves the launch keys alone. The strip and Keys display the
  bindings you chose. The gestures below use the defaults.
- **Colors** controls guide and handle colors, selection, hover, influence,
  protection and preview highlights. Restore Colors resets these six
  swatches. The HUD follows Blender's theme, including button roundness,
  menu highlights and text colors.

## Using the guides

Select at least three vertices in Edit Mode. Form Warp starts a Sheet on an open
patch when the surface fit is stable. It tries a Curve for edge paths,
narrow bands and tubes. Form Warp Cage can also start on disconnected
parts of the active mesh. Neither command reshapes the mesh on entry.

For a tube, select around the full circumference. A strip on one side
can fit a Sheet. Press **W** to try the other interpretation. Check
the guide name above the buttons before moving a control.

Pause over a button to see what it does. Move straight to a neighboring
button to compare tools without waiting again. Open **Keys** for the
full list and hover any row for help. Esc closes the list first.

| Gesture | Effect |
| --- | --- |
| Click, Shift-click, drag empty space | Select handles, toggle them or box select. With none selected, transforms affect all handles. |
| G, R, S | Move, rotate or scale. X, Y or Z shows the constrained world axis through the selection center. Shift plus an axis during Move or Scale shows the other two axes. Repeat the constraint to clear it. Hold Shift while moving for precision. |
| Shift+F | Refit to the visible shape. Press again before the next edit to restore the previous fit. |
| Alt+click | Select a line of controls on a Sheet or Cage. |
| Ctrl+T or Alt+S | Twist a Curve or change its thickness. |
| + or − | Insert or dissolve at the hovered span. Away from a guide, move the preview to choose a location. In Box, change all three dimensions together. |
| G G | Slide interior Curve handles, a Sheet point or line, or a complete interior cage loop without deforming the mesh. Use K to place Sheet corners. |
| F | Adjust Reach beyond the selected region. |
| C, then D | Adjust Conform and switch the Curve profile or the Sheet surface. |
| B | Adjust Crown on a Curve or Sheet. Drag right for a fuller arch or left for a tighter peak. On a Sheet, Alt+click an interior line first to shape just one direction. |
| E | Hold the ends of a Curve or the rim of a Sheet. In Cage, adjust the protection fade. |
| L or Alt+L | Relax a Curve or Sheet with L. Use Alt+L for a Cage. |
| V | Switch between the surface guide and Cage while carrying the edit. |
| Q in Cage | Switch between fitted and box layouts. |
| Shift+Alt+Z | Toggle Blender overlays in this viewport. The guide and HUD stay visible. |
| ? or H | See the available actions for the current guide. |

In Cage, hold P over an open border or L over a quad loop. Release
to toggle protection. Ctrl+drag protects through the mesh and
Ctrl+Shift+drag erases. Alt+P clears all protection.
By default, blue fill marks visible protected areas. Thin blue lines trace their edges
and pinned loops. A dot marks a lone pin. Lines and dots dim behind other
geometry. Press E to see how far protection fades beyond the outline.

Keep a gesture with a click or Enter. Esc or right-click reverts the
gesture. Between gestures, hold Tab to compare, use Ctrl+Z or Ctrl+Shift+Z
for local history, press Enter to apply or Esc to cancel. Applying adds
one native Blender Undo step.

The overlay shortcut leaves shading, modifiers and mesh selection alone.
It also hides other Blender overlays such as the floor grid. Press it
again to switch back. Apply and Cancel restore the previous setting.
Saving mid-edit stores the original display setting and resumes the preview.

## Recovering an edit

If a transform asks you to bring the selection center back into view,
navigate back to the handles and start the gesture again. Your previous
changes and local history are still there.

If saving fails, check that the preview returns. Finish the gesture,
apply the warp, and save again to a writable location. A file saved
during a preview contains the shape from before you started the tool.

If the guide moves but the surface stays still, check the active shape key.
With **Shape Key Edit Mode** on, a relative key at zero weight contributes
nothing to the displayed blend. Turn that option off to see the active
key directly. Form Warp flags this combination without changing the key
weight or the display setting.

If Blender reports **Applied Form Warp** followed by a cleanup warning,
the edit has already been applied. Use one Blender Undo if you want to
revert it. Starting the tool again retries outstanding cleanup.

Finish or cancel an edit before changing shape keys, switching modes
or replacing the viewport. If something goes wrong, record the Blender
version, operating system, guide name, selection and steps to reproduce
it. Include any console error when reporting the problem.

## Scope and limitations

- The active edit mesh is the target. Linked users of that mesh see the
  change. Other meshes in multi-object Edit Mode stay unchanged.
- Fitting is inferred. Branches, incomplete selections and irregular
  surfaces can yield a simpler guide than expected. Cage lining (**T**)
  is experimental. Check inner layers with Tab before applying.
- Dense or irregular selections can take longer to fit and redraw.
  Existing modifiers and shading stay in the live viewport.
- The guides do not edit closed paths, resample mesh topology or move
  separate objects.
