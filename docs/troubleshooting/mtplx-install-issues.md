# MTPLX install issues

[MTPLX](../features/mtplx.md) runs on Macs with Apple silicon only. **Install MTPLX** is in the launch settings of a
model that can use it. The same install from a terminal:

```bash
./scripts/chaosengine-cli mtplx-install --wait
```

It goes through the steps below and says which one failed.

## 1. Check (`preflight`)

Needs a native Apple silicon Python, 3.11 or newer. Two messages are possible:

- `MTPLX requires native arm64 Python (got: x86_64)`: the terminal runs under Rosetta. In Finder, open **Get Info** on
  your terminal program, untick **Open using Rosetta** and open it again.
- `MTPLX requires Python 3.11+`: install a newer Python and name it:

```bash
brew install python@3.12
PYTHON=/opt/homebrew/bin/python3.12 ./scripts/install-mtplx.sh
```

## 2. Create its folder (`creating-venv`)

MTPLX goes into `~/.chaosengine/mtplx-venv/`, apart from the rest of the app. An older copy there is replaced. If this
step fails, check that you can write to `~/.chaosengine/` and that the disk has space.

## 3. Download (`installing`)

Installs `mtplx` 3.1.0 or newer, below 4. Most failures are network errors: start the install again.

## 4. Test (`verifying`)

Starts the new copy once and writes its version to `~/.chaosengine/bin/mtplx.version`. If this fails, remove the folder
and install again:

```bash
rm -rf ~/.chaosengine/mtplx-venv
./scripts/install-mtplx.sh
```

## Installed, but the app does not see it

The app looks for engines at its start and after its own installs. After an install from a terminal:

```bash
./scripts/chaosengine-cli setup-refresh
./scripts/chaosengine-cli mtplx-status | jq '.installed, .version'
```

## Installed, but replies still come from MLX

Look at **Model details** under a reply: **Note** says why MTPLX was not used. The usual reasons:

- speculative decoding is off in the launch settings;
- the model has no MTP heads. See the list in [MTPLX](../features/mtplx.md#supported-model-registry);
- TensorFold serves the same model and comes first.

To try it from a terminal:

```bash
./scripts/chaosengine-cli load <repo> --spec
```

## Remove MTPLX

```bash
rm -rf ~/.chaosengine/mtplx-venv
rm -f  ~/.chaosengine/bin/mtplx.version
./scripts/chaosengine-cli setup-refresh
```

## See also

- [MTPLX](../features/mtplx.md)
- [Engine routing](../architecture/routing.md)
