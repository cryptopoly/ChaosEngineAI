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

When a load went through, its launch settings are kept: the next model you load starts with them, also after a restart.

## Threads

Search the list, pin the threads you come back to, and click the name at the top of a thread to rename it. Every
thread is kept across restarts and remembers the model and settings that wrote it. **Reload these settings**, under **Model
details** of a reply, brings those back. **Export** saves the thread as Markdown, JSON or text in your Downloads folder; the app
names the file, or says that it could not be saved.

When chats cannot be saved, for example because the disk is full, every page says so until a save works again. Free some
space before you close the app.

## Composing

Enter sends, Shift+Enter starts a new line, `/` lists the slash commands. Each thread keeps what you typed and did not
send yet, also after a restart. Below the box:

- **The paperclip** adds documents (PDF, text, Markdown, CSV, JSON, HTML and code files, up to 50 MB) and, when the model can
  see, pictures (up to 10 MB). You can also drop files on the window or paste a picture. Citations show in the reply.
- **The microphone** dictates into the box. See [Voice](voice.md).
- **Thinking**: Off, Low, Med or High, for models that can reason before they answer. The reasoning is a fold above
  the reply.
- **Settings** opens a small window with **Tools**, **Skills** (once you have a skill), **Temperature**, **Samplers** and
  **KV cache**. None of them needs a reload.
- **Send**, or **Stop** (Esc) while a reply is being written.

**Voice** at the top chooses the voices and dictation, and **Call** starts a hands-free conversation.

## Links, pictures and maths in a reply

A link opens in your browser. A picture from the web is not fetched by itself, because its address can tell the site
behind it something about your chat: **Load picture** fetches it. Formulas between `$$`, `\(` `\)` or `\[` `\]` are drawn.

## Turn-level actions

Every reply has:

- **Copy** and **Read aloud**.
- **Retry.** Asks the same question again, with its pictures. When later messages would go, the app asks first and says how many.
- **Fork.** Starts a new thread from that message.
- **Compare with another warm model.** When a second model is still loaded (warm), the same question goes to it and
  both replies show side by side.
- **Delve.** The model reads its own reply with a critic's eye and proposes a better one.
- **Delete.**

To answer one turn with another loaded model, use **Send next via** beside the model name. It counts for one turn.

## Documents and pictures

The model knows which documents are attached to the chat, so you can ask for a summary without naming one. Documents
that take up to two thirds of the context go along whole. Of longer ones the model gets the beginning and the passages
that fit your question, as much as that holds, and the reply says so. Load the model with a larger **Context** to give it
more. A document without text, such as a scan, is refused: there is nothing in it to read.

A picture shows small in its message. Click it to see it large. Your next questions go with the pictures you sent last, so
you can keep asking about them: as copies of at most 1,024 pixels a side, so that they do not take long to read each
time. Attach a picture again to ask about something small in it. When the pictures do not fit the context, or the model
loaded by then cannot see pictures, the reply says that it did not get them. Older pictures say that the model no longer
sees them: attach one again to ask about it. **Retry** sends the picture of a message again, in full size.

Both are kept with the chat: a fork gets its own copies, and deleting the chat deletes them.

## When a chat gets long

The context holds only so much. When a chat no longer fits, the oldest messages stay on screen but no longer go to the
model, and the reply says how many. Load the model with a larger **Context**, or start a new chat.

A reply that reached **Max tokens** says that it was cut off, or that the thinking used up the limit before the answer.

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
