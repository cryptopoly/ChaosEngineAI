# Compare

**Chat > Compare** sends one prompt to two, three or four models and shows the replies side by side with their
figures. It answers questions like:

- "Is the 27B worth its memory over the 14B?"
- "Is this model faster with speculative decoding on?"
- "Does the smaller build of the same model still write well?"

## Setup

Press **Select** on a slot and pick a model. Nothing loads yet. Each slot has its own launch settings: cache strategy,
context, max tokens, temperature and speculative decoding. **Add model** adds a third and a fourth slot. The same
model in two slots compares two settings.

Write the prompt and press **Compare** or Enter. Shift+Enter starts a new line, so code and lists keep their form.

## Running

The models run **one after another**. Each one loads, answers and unloads before the next one starts, so each gets
the whole computer and the figures are fair. The model loaded in Chat is unloaded first. While one model writes, the
others show **Waiting…**. **Cancel** stops the run.

You can open another page meanwhile. The run goes on, and the models, the prompt and the replies are still there when
you come back, until the app is closed or the page is reloaded.

Each slot shows its reply as it arrives, then its speed and a note of what really ran, such as which speculative
decoding method. When a draft model is missing and the app falls back to normal generation, the note says so.

## CLI equivalent

```bash
./scripts/chaosengine-cli compare --body '{
  "prompt": "Explain speculative decoding in one paragraph.",
  "models": [
    {"modelRef": "Qwen/Qwen3-4B", "launch": {"speculativeDecoding": false}},
    {"modelRef": "Qwen/Qwen3-4B", "launch": {"speculativeDecoding": true}}
  ]
}'
```

The answer is a stream of events, each marked with its slot (`a` to `d`). See `POST /api/chat/compare` in the
[API reference](../reference/api.md).

## Good to know

- To compare pictures instead, make them in Image Studio with the same seed and look at them in the Image Gallery.
- For figures you want to keep, use [Benchmarks](benchmarks.md): Compare does not save its runs.
