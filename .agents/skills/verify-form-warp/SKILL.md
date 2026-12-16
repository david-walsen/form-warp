---
name: verify-form-warp
description: Verify Form Warp geometry and drive the installed Blender ZIP in a private viewport, including modal edits, Save, Apply, Cancel, Undo and Reload Scripts.
---

# Verify Form Warp

Read `AGENTS.md`, [the map](features/README.md) and `tests/README.md`.
Use Bash from the repository root. Run `tests/gate.sh` on each commit and
after rebasing on the new head. The pre-push hook also runs `--types`.
For pure changes with no effect on Blender behavior, name the assertion
that proves the change. For runtime changes use the installed ZIP.

## Drive

Follow the [Form Warp recipe](features/form-warp.md) to build, validate
and run one journey with [drive.sh](drive.sh). Pass one quoted command.
The helper clears inherited `FORM_WARP_*` options except
display settings and the shared lock directory. It records the tree, checks the executable, display and
queue, runs the wrapper and records the lease status afterwards. Keep the
printed absolute evidence path.

Use a background-capable terminal and wait for completion. Allow up to
900 seconds in the FIFO queue and 600 seconds after Blender starts. Record
actual elapsed time. Never bypass the lease or substitute background Blender.
On Linux use private Weston. On macOS use escalated GUI access. The wrapper
creates disposable user directories and `tests/bootstrap.py` waits for a
window with a 3D Viewport before running the script.

## Evidence

Require exit 0, a fresh `result.json` with `passed: true`, no error,
nonempty passing checks including installation, and a clean Blender log
apart from the deliberate reports described in the recipe. Inspect failures
in `error`, the last check, and launcher, Blender and Weston logs. A queue
timeout (exit 75) means the journey did not run. Report startup failures
separately. Keep the evidence directory, including logs, command, revision,
tree state and exit code.

Use the one-line report in `tests/README.md`. Report build, backend and
renderer from the receipt. State which optional checks ran. Synthetic
fixtures and simulated input do not establish general pixel fidelity,
artist-file compatibility or performance. Historical receipts cannot
certify a changed tree.

## When a journey fails

Decide the cause from the last entry in `checks`, the exception in `error`,
the logs and your diff. Extra runs help only when you cannot decide.

- Your change can cause or worsen this failure, directly or through code it
  calls: it is a regression. Fix the code and leave the journey alone.
- Your diff cannot affect the code that check exercises, for example because it
  changes only documentation: the failure is not yours. Change neither the code
  nor the journey for it. Run nothing more.
- You cannot decide from the diff: run the same journey once on the base commit
  in a separate worktree, and if the base passes, once more on your tree. Use
  what they show, then decide again from the diff. A failure on the base, or a
  rerun that passes, does not by itself clear your change: your change may make
  an existing failure worse, or the failure may be intermittent. Paths and line
  numbers inside a traceback differ between runs and are not a difference in
  the failure. If you still cannot decide, say so, and do not change production
  code on a guess.

Whatever the cause, never delete, skip or loosen an assertion to get a pass, and
do not count a journey as passed unless it passes on your final tree. Report a
failure you did not fix in the PR, with the receipts and what you concluded
about its cause. Such a failure still needs a diagnosis: link the open issue
that reports it, or when there is none, open one labelled `needs-triage` that
gives the journey command, the commit, the failing check and the exception.

The one exception to leaving the journey alone is behavior the request itself
asks to change. Then replace the failing expectation with one that checks the
new behavior as exactly as the old one checked the old, update the feature file,
and say in the PR which expectation changed, from what to what, and which words
of the request call for it. If the request does not clearly ask for the new
behavior, the failure is a regression.

## Cleanup

Wait for the wrapper even on failure. It quits Blender, terminates its own
Weston, removes disposable settings/installation/fixtures and releases its
lease. Retained logs and
JSON live outside its temporary directory. Do not delete `$PROOF_DIR`.
After completion run `./tests/run_blender_runner.sh --status`; another queued run
may now own the lease. Never kill by process name or kill that next run.
If interrupted, inspect the saved launcher PID and its children before acting;
stop only processes this run created, wait for them, and check status again.
An orphaned Blender retains the lease until it exits. Never remove the lock to
force access. Confirm `$PROOF_DIR/result.json` and logs still exist after cleanup;
a missing receipt cannot prove behavior. For queue timeout use the not-run
classification above; for other failures retain whatever logs were created.
