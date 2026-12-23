# CLI recipes

Whole workflows to copy. Each one needs a running backend on `127.0.0.1:8876`: the open app, or `serve` from a
[headless install](../getting-started/headless-install.md).

The examples with `Qwen/Qwen3-4B` and `Qwen/Qwen3-8B` are written for a Mac (MLX). On Linux with an NVIDIA card and
vLLM, add `--backend vllm` to `load`. Elsewhere, and for `bench` on Linux and Windows, use a GGUF repository.

## Check a new install

```bash
./scripts/chaosengine-cli health
./scripts/chaosengine-cli status | jq '.runtime.state'
./scripts/chaosengine-cli routes | jq '.count'
./scripts/chaosengine-cli gpu-status
```

## Find and download a model

```bash
# In the app's catalogue
./scripts/chaosengine-cli search "qwen3" | jq -r '.results[].variants[].repo'

# On Hugging Face
./scripts/chaosengine-cli hub-search "qwen3 8b" | jq -r '.results[].repo'

# The files of a model
./scripts/chaosengine-cli hub-files "Qwen/Qwen3-8B"

# Download, and wait for the end
./scripts/chaosengine-cli download "Qwen/Qwen3-8B" --wait

# Or look at the progress from another terminal
./scripts/chaosengine-cli download-status | jq '.downloads[] | {repo, state, progress}'
```

For a GGUF model, `--file` picks one quantisation:

```bash
./scripts/chaosengine-cli download LiquidAI/LFM3-1.7B-GGUF --file LFM3-1.7B-Q4_K_M.gguf --wait
```

## Load and chat

```bash
./scripts/chaosengine-cli load "Qwen/Qwen3-8B" --context 32768 --spec

./scripts/chaosengine-cli prompt "Write a haiku about a chaotic engine" \
    --max-tokens 128 --stream --metrics
```

`chat` opens a conversation in the terminal.

## Many prompts from a file

```bash
# prompts.txt: one prompt per line
mkdir -p out
n=0
while IFS= read -r line; do
    n=$((n + 1))
    ./scripts/chaosengine-cli prompt "$line" --max-tokens 256 > "out/$n.txt" < /dev/null
done < prompts.txt
```

## Measure a model

```bash
# Three runs of one prompt, with the mean speed
./scripts/chaosengine-cli bench "Qwen/Qwen3-4B" --context 8192 --runs 3

# How well it predicts text
./scripts/chaosengine-cli benchmark-run --body '{
    "modelRef": "Qwen/Qwen3-4B",
    "mode": "perplexity",
    "perplexityDataset": "wikitext-2"
}'
```

## Compare two models on one prompt

```bash
./scripts/chaosengine-cli compare --body '{
    "prompt": "Explain speculative decoding in one paragraph.",
    "models": [
        {"modelRef": "Qwen/Qwen3-4B", "launch": {"speculativeDecoding": true}},
        {"modelRef": "Qwen/Qwen3-8B", "launch": {"speculativeDecoding": true}}
    ]
}'
```

## Make a picture

The command waits until the picture is ready. `image-progress` in another terminal shows how far it is.

```bash
./scripts/chaosengine-cli image-generate "a desert sunset, photoreal, 35mm" \
    --model "black-forest-labs/FLUX.1-schnell" --steps 4 \
    --width 1024 --height 1024 --seed 42 | jq -r '.artifacts[].imagePath'
```

The model has to be downloaded first: `image-download "black-forest-labs/FLUX.1-schnell"`. `image-catalog` lists the
ids, and `image-outputs` what was made.

## Make a clip

```bash
./scripts/chaosengine-cli video-download "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

./scripts/chaosengine-cli video-generate \
    "a fox running through a forest at dawn" \
    --model "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" \
    --frames 33 --fps 16 --seed 42 | jq -r '.artifact.videoPath'
```

## Find out why a model does not load

```bash
./scripts/chaosengine-cli load "<repo>" --context 4096
./scripts/chaosengine-cli diagnostics-log-tail --lines 200
./scripts/chaosengine-cli diagnostics-snapshot > snapshot.json
```

See [Model load failures](../troubleshooting/model-load-failures.md).

## Install an engine

```bash
./scripts/chaosengine-cli mtplx-install --wait
./scripts/chaosengine-cli mtplx-status | jq '.installed, .version'
```

`--wait` prints each step. If it fails, see
[MTPLX install issues](../troubleshooting/mtplx-install-issues.md).

## Run the E2E suite

```bash
# Quick
./scripts/e2e_test_suite.py --smoke

# Everything
./scripts/e2e_test_suite.py

# Some phases
./scripts/e2e_test_suite.py --phases 0,1,7
```

Reports land in `~/.chaosengine/test-results/`.

## See also

- [CLI overview](overview.md)
- [CLI reference](reference.md)
- [Automation](automation.md)
