# Changelog

Two places say what changed:

- [`CHANGELOG.md`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/CHANGELOG.md)
  in the repo root: every version, in detail.
- The [GitHub Releases page](https://github.com/cryptopoly/ChaosEngineAI/releases):
  the release notes in short, with the downloads.

## Version numbers

- **MAJOR**: changes that older data cannot follow: the model folders, the
  settings or the saved chats.
- **MINOR**: new features, engines, cache strategies and models.
- **PATCH**: bug fixes, small polish and updated dependencies.

Before 1.0 a minor version may still break something.

## How a release is made

A tag `vX.Y.Z` starts the GitHub Actions release workflow. It builds the signed
packages for macOS, Linux and Windows, makes the `latest.json` file for in-app
updates, and leaves a draft release to check.

## See also

- [Pre-build check](../testing/pre-build-check.md): the gate every
  release runs.
- [Adding a feature](../contributing/adding-a-feature.md).
