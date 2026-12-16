# Working on Form Warp

Follow [CONTRIBUTING.md](CONTRIBUTING.md) and [tests/README.md](tests/README.md).
Validate locally. Run `tests/gate.sh` on every commit and on the new head
after a rebase. Keep the pre-push hook enabled. Run `tests/gate.sh --types`
on main after a merge.

Read the [product contracts](PRODUCT.md), [glossary](GLOSSARY.md),
[architecture](docs/architecture.md) and relevant [decisions](docs/adr/)
when changing their contracts. Keep Blender access in [adapters](form_warp/adapters/).

For live edits, read the [session](form_warp/core/session.py),
[mesh adapter](form_warp/adapters/edit_mesh.py) and [host](form_warp/adapters/host.py).
Preserve synchronous Apply, one native Undo step and original coordinates
on Save and Cancel. Check the production caller, the owner retained after
failed cleanup and the public retry path. Preserve primary errors.
[Reload](form_warp/_reload.py) providers before consumers and finish
teardown before replacing registered owners.

Use [verify-form-warp](.agents/skills/verify-form-warp/SKILL.md) to test the
installed ZIP before merging runtime changes and again on the merged tree.
Use the native runner from the repository root and wait for its lease.
Window, modal, viewport and Undo checks need a real Blender window.
Record evidence on the exact tested revision. Follow the skill's failure
instructions when a check fails.
