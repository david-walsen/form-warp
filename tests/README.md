# Testing Form Warp

## Rules for tests

1. Test what a user of the code can observe: fail when that behavior breaks, keep passing when only internals
   change. Do not mirror internal calls or wiring, or restate guarantees from types, lint or structural checks in
   `tests/check.py`.
2. Use the lowest layer that can show the behavior: pure checks for pure geometry, policy or ownership; native
   journeys only for behavior needing Blender's window, modal input, viewport, Apply/Cancel or Undo. Do not repeat
   one case at two layers. Windowed Reload and file-load recovery use native journeys.
3. Extend an existing test or journey covering the area before adding another.
4. A bug fix gets one test that fails without the fix at that lowest layer, unless an existing test already fails
   without it. Show that a new check fails once, at the layer the check lives in. Run a journey against broken code
   only when the journey is the only check that covers the fix.
5. When new or changed behavior is reachable in Blender, extend the nearest existing journey in the same change and
   update its feature file under `.agents/skills/verify-form-warp/features/`. A hand-run proof at PR time protects
   nothing afterwards.
6. Use literal expectations or compute them independently of the code under test.
7. Never delete, skip or loosen an assertion to get a pass. For a journey that fails after a change, follow [When a
   journey fails](../.agents/skills/verify-form-warp/SKILL.md#when-a-journey-fails).
8. Fix intermittent failures; do not retry them into a pass or tolerate them.
9. When the same mistake has been caught twice, make it a structural check or lint rule in `tests/check.py`, not
   another paragraph of guidance.

## Local checks

Run `tests/gate.sh` on each commit you write and after a rebase on the new head.
It needs [uv](https://docs.astral.sh/uv/) and uses Python 3.13 with the pinned
[requirements](requirements-check.txt). From the repository root, run

```sh
git config core.hooksPath .githooks   # once per clone
tests/gate.sh
tests/gate.sh --types
```

The gate checks tracked paths and file contents for retired names. It also
checks the manifest identity and installer filenames in current Markdown
documentation. The pre-push hook checks an export of the pushed tree.

The gate runs unittest discovery in `tests/`, then five deterministic
[geometry probes](warp/) with one OpenBLAS thread each. To run a single
probe, use `OPENBLAS_NUM_THREADS=1 tests/run_pure_python.sh -m tests.warp.span_probe`.
The others are `attachment_probe`, `cage_probe`, `cage_candidate_probe` and
`symmetry_probe`. Ruff checks the extension and tests. Structural checks
enforce the adapters-only Blender import boundary, provider-first module
reloads and literal event names against [Blender's event list](blender_event_types.txt).

`--types` adds Pyright for `form_warp/core`. The [baseline](typecheck-baseline.json)
is empty, so every Pyright error fails the gate. Keep it empty. The pre-push
hook runs the gate with `--types` on each pushed head's own tree. Do not bypass it.

## Form Warp

Follow the [verification skill](../.agents/skills/verify-form-warp/SKILL.md)
and [packaged journey](../.agents/skills/verify-form-warp/features/form-warp.md)
to build, validate and test the ZIP from the repository root. The journey installs
the extension in a disposable profile, drives real modal input and checks edits,
Save, Apply, Cancel, native Undo, cleanup and Reload Scripts. A run without
`FORM_WARP_ZIP` exercises only the source route. Test upgrades separately.

Start the run in the background and wait for it. The wrapper holds a machine-wide
FIFO lease across worktrees. `./tests/run_blender_runner.sh --status` reports
the holder and queue, exiting 0 when idle or 75 when busy. Never remove the lock.
The wrapper uses a private headless Weston display on Linux. Install Weston 13
or newer on PATH or point `FORM_WARP_WESTON_ROOT` to an extracted package with
`usr/bin/weston` and `usr/lib/libweston-*/`. On macOS use escalated GUI access.
Do not substitute background Blender.

Use the same lock directory for every worktree on a machine. The verification helper clears inherited options
except display settings and the lock directory. It writes the command, revision, worktree state, exit
code, receipt and logs into a new evidence directory. Put overrides in the quoted
journey command. Check the receipt and log as described in the recipe.

| Variable | Meaning |
| --- | --- |
| `BLENDER` | Executable path/name, default `blender` on PATH. |
| `FORM_WARP_ZIP` | Absolute path to the candidate archive. |
| `FORM_WARP_UPGRADE_FROM` | Optional previous ZIP to install first. |
| `FORM_WARP_SHOTS` | Optional existing directory for screenshots. |
| `FORM_WARP_EXAMPLE` | Optional path for a copy of the toe example. |
| `FORM_WARP_GPU_BACKEND` | Blender graphics backend, default `opengl`. |
| `FORM_WARP_PRIVATE_DISPLAY` | `1` requests Weston on PATH, automatic on Linux. |
| `FORM_WARP_WESTON_ROOT` | Extracted Weston root, takes precedence over PATH. |
| `FORM_WARP_NATIVE_OWNER` | Session label in lease status. |
| `FORM_WARP_NATIVE_WAIT` | Queue timeout in seconds. The wrapper waits indefinitely by default. The helper sets 900. Expiry exits 75. |
| `FORM_WARP_NATIVE_TIMEOUT` | Seconds after Blender starts, default 600. |
| `FORM_WARP_NATIVE_LOCK_DIR` | Private lease directory, default `/tmp/form-warp-native-<uid>`. |
| `FORM_WARP_RESULT` | JSON receipt path. The wrapper defaults to `/tmp/form-warp-result.json`. The helper sets a unique path. |

## Performance measurement

The opt-in workload has no pass threshold for latency. Report commit, hardware,
Blender build and fixture, with before and after numbers for performance changes.

`warp_scale.py` installs the standalone Form Warp ZIP into the runner's isolated profile.
Run one workload per fresh window from the repository root. Use an absolute path for the ZIP.

```sh
FORM_WARP_ZIP="$PWD/dist/form-warp-1.0.0-rc.3.zip" WARP_GUIDE=Sheet WARP_SIZE=250000 \
  OPENBLAS_NUM_THREADS=1 FORM_WARP_NATIVE_TIMEOUT=900 FORM_WARP_RESULT=/tmp/warp-sheet-250k.json \
  ./tests/run_blender_runner.sh tests/perf/warp_scale.py
```

Choose `100000`, `250000`, `500000` or `1000000` vertices. `Curve` and fitted `Cage`
use the same bent tube. `Sheet` uses a saddle. `Small` selects its central 22% along
each axis with zero Reach. `Partial` selects the central 68% along each axis and
`Tube` the central 42% of the tube length, both with a 65-pixel Reach adjustment.
Check `selected` and `live` for actual counts.

`invoke_ms` covers the operator call through modal startup, excluding the first redraw.
Each simulated single-handle move waits for its viewport HUD draw. `median_ms.event_to_draw`
uses eight moves after one warm-up, from event routing to that draw, excluding input queue
and display latency. Timings nest (`setup.capture` includes `session`, `route` includes
`deform`, `write` and `update`). On Linux, `before`, `opened` and `drag` include whole-process
resident memory and its lifetime high-water mark in MiB. Check `passed` before using a result.
The run verifies a neutral start, movement, unchanged zero-weight vertices and exact Cancel.

Set `WARP_NATIVE=1` to follow Cancel with Blender's own G on the same selection and
mouse path. Compare `median_ms.native_send_to_draw` with `median_ms.send_to_draw`.
Both include event delivery and wait for the changed frame. Native G translates the
selection rigidly without Reach. It provides a viewport reference for the fixture,
while Form Warp moves one handle and deforms the surface.

## One-line native run report and evidence limits

Report the journey and options, exact revision with any uncommitted changes,
platform, display, actual GPU backend and count passed. Name failures and
unrun journeys. For example, `Form Warp packaged fresh install at <full SHA>,
Linux/Weston/OpenGL: 1/1 passed`. Record Blender build and renderer alongside it.

A passing journey proves the driven paths on that tree and synthetic fixture.
It cannot establish arbitrary artist-file compatibility, general pixel parity,
latency or support for untested Blender versions and platforms.
