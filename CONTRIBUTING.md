# Contributing to Form Warp

For a bug or feature request, start with the [issue forms](https://github.com/david-walsen/form-warp/issues/new/choose).
A small reproducible example is especially useful for geometry problems.
Remove private content before attaching files.

## Make a change

Start a branch from `main`. Keep the change focused and open a pull request
describing what artists will notice, how to reproduce it and what you tested.
See the [product contracts](PRODUCT.md), [glossary](GLOSSARY.md) and
[architecture](docs/architecture.md) for the editing model.

Use a POSIX shell and [uv](https://docs.astral.sh/uv/) for the local checks.
From the repository root, run

```sh
git config core.hooksPath .githooks
tests/gate.sh --types
```

The hook checks the commit being pushed. The pull request workflow runs
the same checks on Linux. Stage new files before running the package checks.

## Test in Blender

With Python 3.11 or newer and Blender on your PATH, run
`python3 tests/build.py`. Set `BLENDER` to choose another executable.
The script validates the installer and checks every entry against the
extension source. Only files under `form_warp/` belong in the ZIP.

For changes that affect Blender, follow the [installed ZIP instructions](.agents/skills/verify-form-warp/features/form-warp.md).
Include the tested revision, Blender build, platform, display, GPU backend,
renderer and results in your pull request. See [testing](tests/README.md)
for individual geometry checks, the native runner and performance measurements.
