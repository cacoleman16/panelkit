# Publishing panelkit to PyPI

## Readiness check (verified locally)

| check | status | notes |
|---|---|---|
| `panelkit` project live on PyPI | ✅ | published since v0.1.0 — see https://pypi.org/project/panelkit/ |
| sdist builds | ✅ | `maturin build --sdist` |
| wheel builds (abi3, py311+) | ✅ | one abi3 wheel per platform covers CPython 3.11+, plus a cp314t wheel for free-threaded 3.14 |
| sdist is self-contained | ✅ | bundles all crates/*.rs, Cargo manifests, README, LICENSEs, GUIDE |
| `twine check` (sdist + wheel) | ✅ | both PASS |
| clean-room install + import + fit | ✅ | fresh venv, numpy-only runtime dep |
| metadata: name/version/requires-python | ✅ | `>=3.11`, `numpy>=1.23.2` |
| metadata: license | ✅ | PEP 639 `License-Expression: MIT OR Apache-2.0` + `license-files` (LICENSE-MIT / LICENSE-APACHE) |
| metadata: project URLs | ✅ | Homepage / Repository / Documentation / Issues |
| long_description (README) renders | ✅ | `twine check` validates the Markdown |
| determinism / tests green | ✅ | 39 Rust + 25 pytest; clippy + fmt clean |

## What's left to actually publish (manual / one-time)

The single source of truth for the version is `Cargo.toml [workspace.package]`
(mirrored in `pyproject.toml`). Use that value wherever `<VERSION>` appears below.

1. Repo + metadata URLs are set to `github.com/cacoleman16/panelkit`.
2. **Bump the version** in `Cargo.toml` + `pyproject.toml` before each release —
   PyPI versions are immutable; you cannot overwrite a version once uploaded.
3. **Set up Trusted Publishing on PyPI** (recommended, no tokens):
   - Create the project on PyPI (or use "pending publisher" before first upload).
   - Add a trusted publisher: this GitHub repo, workflow `release.yml`,
     environment `pypi`.
4. **Tag and push:** `git tag v<VERSION> && git push origin v<VERSION>`. The
   `release.yml` workflow builds wheels (linux/macos/windows, manylinux) + sdist
   and publishes via OIDC. (Note: `main` is branch-protected — land changes via PR
   first, then tag the merged commit.)
5. **Smoke-test from TestPyPI first** (optional but advised):
   `maturin publish --repository testpypi ...`, then
   `pip install -i https://test.pypi.org/simple panelkit`.

## Manual publish (alternative to CI)

```bash
# Build everything, then upload with an API token.
maturin build --release --manifest-path crates/pypanelkit/Cargo.toml --sdist --out dist
twine check dist/*
twine upload dist/*        # prompts for token, or use ~/.pypirc / TWINE_* env
```

## Notes / caveats

- **Linux wheels** must be built in a manylinux container (the `release.yml`
  job uses `maturin-action` with `manylinux: auto`); a bare `maturin build` on a
  dev box produces a non-portable linux tag.
- **abi3**: we build against the stable ABI (`abi3-py311`), so a single wheel per
  platform serves all CPython ≥ 3.11 — no per-minor-version matrix needed.
- **Free-threaded CPython**: the stable ABI has no free-threaded variant before
  3.15, so CI and `release.yml` build one extra version-specific `cp314t` wheel
  per platform (`maturin build -i python3.14t`).
- **`twine check` & `packaging`**: maturin emits Metadata-Version 2.4 (with
  `License-File`). `twine check` only accepts those fields with `packaging >=
  24.2`; an older `packaging` (e.g. a distro-pinned 24.0) fails with
  `unrecognized or malformed field 'license-file'`. Run the check in a fresh
  venv with an up-to-date `packaging` — the metadata itself is valid and PyPI
  accepts it.
