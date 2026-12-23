# HTML Challenge

**Chat > HTML Challenge** gives two to four models the same task, "build this web page", and shows what each one made
in a live preview.

## Setup

Press **Select** on a slot and pick a model. For each slot you can set:

- **Thinking**: Off, Low, Med or High
- **Temp** (temperature)
- **Seed**, with **Randomize**. The same seed makes a run repeatable.

**Add model** adds a third and a fourth slot. Give the challenge a title and write the prompt, or pick one from the
**Prompt library** (games, simulations, tech demos, creative tools). **Layout** puts the slots in a row or in a grid.

Press **Run challenge**. The models run **one after another**: your chat model is unloaded first, then each model
loads, writes its page and unloads.

## Live preview

Each slot shows the page as it is written, in a closed-off frame that cannot reach your files. **View HTML code** and
**View render** switch between the two. **Open in default browser** shows the page full size.

When a model is done, the page is checked: whether it is complete, throws a script error, renders empty, or holds no
HTML at all.

## Retry and repair

- **Retry** runs the slot again.
- **Continue HTML** asks the model to go on where it stopped.
- **Repair HTML** sends the page back and asks the model to fix it.
- **Change model** puts another model in the slot.

## History

Every challenge is saved with its title, prompt and pages. Search the list, open an earlier one, or use **Use prompt in
new challenge**. **Open folder** shows the files. **Move to trash** moves a challenge to a `.trash` folder, where you
can still get it back.

## CLI

```bash
# List existing runs
./scripts/chaosengine-cli challenges-list

# Inspect a specific run
./scripts/chaosengine-cli challenges-get <challenge_id>

# Save a slot's page
./scripts/chaosengine-cli challenges-file <challenge_id> <slot_id> --out page.html

# Retry a slot
./scripts/chaosengine-cli challenges-retry <challenge_id> <slot_id>
```

The routes start with `/api/chat/html-challenges`; see the [API reference](../reference/api.md).
