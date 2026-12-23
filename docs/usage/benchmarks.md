# Benchmarks

**Benchmarks > Run** measures a chat model and saves the result. **Benchmarks > History** compares saved runs.

## Benchmark modes

| Mode | What it measures | Typical use |
|---|---|---|
| **Throughput (tok/s)** | Speed and time to the first token on a fixed prompt. | Comparing engines, sizes, cache strategies. |
| **Perplexity (quality)** | How well the model predicts a known text. Lower is better. | Checking that a smaller build did not lose quality. |
| **Task accuracy (MMLU / HellaSwag)** | Right answers on multiple-choice questions. | Comparing models. |

## Running a benchmark

1. Pick the model with **Change**.
2. Choose the mode. For throughput pick a **Prompt preset** (**Balanced summary**, **Reasoning check** or **Coding
   reply**) or write your own prompt.
3. Choose the cache strategy or one of the four presets. **Expert** holds the context, max tokens and temperature.
4. Press **Run benchmark**. The line above the button shows the expected speed, memory and fit. **Cancel** stops it.

The model is loaded first; its load time is not part of the speed.

## History

Every run is kept with its settings. Pick runs to see the difference in speed, memory and quality. **Copy CSV** takes
the figures out of the app and **Delete run** removes one. Runs that were scored in different ways show no difference.

## Cross-strategy matrix

For developers: a sweep across the cache strategies and speculative-decoding methods of a few models.

```bash
.venv/bin/python scripts/cache-strategy-matrix.py --quick
.venv/bin/python scripts/cache-strategy-matrix.py
```

It writes a CSV and a Markdown report to `~/.chaosengine/test-results/`.

## Programmatic alternative

```bash
# Speed: load the model and send the prompt three times
./scripts/chaosengine-cli bench "Qwen/Qwen3-4B" --runs 3

# Any mode, with the full payload
./scripts/chaosengine-cli benchmark-run --body '{
  "modelRef": "Qwen/Qwen3-4B",
  "mode": "perplexity",
  "perplexityDataset": "wikitext-2"
}'
```

## What benchmarks don't tell you

- **How a model feels.** Perplexity and accuracy are stand-ins. Read a few replies in [Compare](compare.md).
- **Other people's figures.** Speed depends on your computer, what else is running and the length of the prompt.
