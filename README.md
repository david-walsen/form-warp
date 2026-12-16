# Form Warp

Shape a mesh in Blender Edit Mode with a temporary curve, sheet or cage. Move
a few controls to change the overall shape, then add controls where you need
a finer adjustment. Applying the warp leaves ordinary mesh or shape-key
coordinates. Anyone can open the result without the extension.

**Blender 4.2 or newer** · [Install or update](docs/guide.md#install-or-update) · [Controls](docs/guide.md#using-the-guides) · [Report a bug](https://github.com/david-walsen/form-warp/issues/new?template=bug.yml)

## Try it on a grid

1. Add a **Grid** mesh, enter Edit Mode and select all its vertices.
2. Choose **Mesh → Form Warp**. A flat grid starts with a Sheet.
3. Select the center control. Press **G**, then **Z**, move it up and click.
4. Press **B** for Crown. Move left for a tighter peak or right for a fuller arch. Click to keep it.
5. Hold **Tab** to compare. Between gestures, **Enter** applies the warp and **Esc** discards it. One Blender Undo reverses the applied edit.

**Apply before saving.** If Blender saves during a preview, the file contains
the original geometry. The live preview resumes when the save finishes.

## Choose a guide

| Selection | Mesh menu | Try this |
| --- | --- | --- |
| Path or tube | **Form Warp** | Select all the way around a hose to bend it with a Curve. Use **Ctrl+T** to twist or **Alt+S** to adjust thickness. |
| Open surface | **Form Warp** | On a Sheet, **Alt+click** a row and press **B** to change the arch in one direction. |
| Volume or separate parts of one mesh | **Form Warp Cage** | Reshape the cuff of a boot, press **Q** to change proportions with a box, then switch back to the fitted cage. Both edits stay in place. |

Press **?** for the commands available on the current guide. The tool works
offline. Set optional launch shortcuts and colors in
**Preferences → Add-ons → Form Warp**.

## Help and feedback

Read the [artist guide](docs/guide.md) for selection tips, [recovery](docs/guide.md#recovering-an-edit)
and [limitations](docs/guide.md#scope-and-limitations). Search [existing issues](https://github.com/david-walsen/form-warp/issues)
or [suggest a feature](https://github.com/david-walsen/form-warp/issues/new?template=feature.yml).
Share only files and images you have permission to publish.

## Source and license

The [extension source](form_warp/) is licensed under [GPL-3.0-or-later](LICENSE).
See the [release notes](CHANGELOG.md).

To build from source, open a terminal in the extension source directory
containing `blender_manifest.toml`. With Blender on your PATH, run

```sh
mkdir -p ../dist
blender --factory-startup --command extension build --output-filepath ../dist/form-warp-1.0.0-rc.3.zip
blender --factory-startup --command extension validate ../dist/form-warp-1.0.0-rc.3.zip
```
