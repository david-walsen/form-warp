# Form Warp verification map

Read the [skill](../SKILL.md) and the [Form Warp recipe](form-warp.md).
Run `tests/gate.sh` on each commit. Use the packaged journey for changes to

- `form_warp/adapters/`, registration, reload or the manifest
- `form_warp/core/` when the change reaches Blender behavior
- the installed journey, its native fixtures, bootstrap or launcher.

The recipe separates automated coverage from optional visual, artist-file
and performance checks. Verify an upgrade separately when changing settings
migration or qualifying a release. For timing, follow the
[performance instructions](../../../../tests/README.md#performance-measurement).
