# Chat

**Chat** is a conversation with the model that is loaded on your computer. The left side lists your threads, the
right side holds the conversation.

## Download a model

Type a name in the search field of **Chat > Models**; results from Hugging Face join the list, and half a word is enough.
Pasting a huggingface.co link opens that model. A size that will not run on your computer asks before it downloads, with
its size and the free disk space.

Downloads work the same on every **Models** page:

- A model that does not fit on the disk is refused at once, with the space it needs and the space that is free. The app
  always leaves 1 GB free.
- When the connection drops, the download says so and tries again by itself for some minutes. **Pause** keeps what is
  there, also over a restart, and **Resume** goes on from it. On **Voice > Models**, **Cancel download** does the same.
- **Delete download** under the three dots removes a download that is not finished. Above 1 GB it asks first.
- A model marked as broken has **Delete model** instead. In **Chat > Models** both ask when they remove a folder from your
  model folders. They remove the folder they name and nothing else, so a complete copy in another model folder stays.

## Load a model

Click the model name under the message box. **Select model** opens: pick a model and press **Load for Chat**. Models
you do not have yet come from **Chat > Models**.

**Launch settings** in the same window are optional. Four presets (**Max quality**, **Balanced**, **Max speed**, **Min
memory**) set most of it; below them are the KV cache type, **Context**, **Max tokens**, **Temperature**, **Fit in
memory**, **Fused attention** and **Speculative decoding**. **Performance preview** shows whether it fits. **Cancel load**
ends a load at once.

## Threads

Search the list, pin the threads you come back to, and click the name at the top of a thread to rename it. Every
thread is kept across restarts and remembers the model and settings that wrote it. **Reload these settings**, under **Model
details** of a reply, brings those back. **Export** saves the thread as Markdown, JSON or text.

## Composing

Enter sends, Shift+Enter starts a new line, `/` lists the slash commands. Below the box:

- **The paperclip** adds documents (PDF, text, Markdown, CSV, JSON, HTML and code files, up to 50 MB) and, when the model can
  see, pictures (up to 10 MB). You can also drop files on the window. Citations show in the reply.
- **The microphone** dictates into the box. See [Voice](voice.md).
- **Thinking**: Off, Low, Med or High, for models that can reason before they answer. The reasoning is a fold above
  the reply.
- **Settings** opens a small window with **Tools**, **Skills** (once you have a skill), **Temperature**, **Samplers** and
  **KV cache**. None of them needs a reload.
- **Send**, or **Stop** (Esc) while a reply is being written.

**Voice** at the top chooses the voices and dictation, and **Call** starts a hands-free conversation.

## Turn-level actions

Every reply has:

- **Copy** and **Read aloud**.
- **Retry.** Asks the same question again. When later messages would go, the app asks first and says how many.
- **Fork.** Starts a new thread from that message.
- **Compare with another warm model.** When a second model is still loaded (warm), the same question goes to it and
  both replies show side by side.
- **Delve.** The model reads its own reply with a critic's eye and proposes a better one.
- **Delete.**

To answer one turn with another loaded model, use **Send next via** beside the model name. It counts for one turn.

## Tool calls

Switch on **Tools** under **Settings** and a model that can use tools gets `web_search`, `calculator`,
`code_executor` and `file_reader`. Results show as cards above the reply: tables, code or pictures.

### Skills

[Skills](../features/skills.md) are instructions you import under Settings > Skills. Switch them on per chat under
**Settings**.

### Times on messages and tools

Every message shows when it was sent (hover for the full date and time). Every tool card shows when the call started
and how long it has run. Chats saved before these times existed show no time on their old messages.

### Making pictures, clips and films

Chat does not make pictures or films. Use the Studios, or a [film project](storyboard.md), where the chat model writes
the brief, the shots and the lines. A chat that used the Studio tools in a test version still opens and links to its
project.

## Metrics

**Model details** under a reply shows the engine, cache, context, tokens, response time and decode speed, whether
speculative decoding ran, and a note when the app had to fall back to another engine.

## Programmatic alternative

The same is reachable from the terminal:

```bash
# one question
./scripts/chaosengine-cli prompt "Explain how a KV cache works" \
    --max-tokens 512 --stream --metrics

# a conversation
./scripts/chaosengine-cli chat
```

See [CLI recipes](../cli/recipes.md) for batch and scripted chat.
