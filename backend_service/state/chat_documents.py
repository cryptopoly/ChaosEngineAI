"""What the documents attached to a chat give the model with a message: always their names, and all of their text when it
fits. Of more than that their beginning and the passages that share words with the message."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from backend_service.state._helpers import _MIN_PART_TOKENS, _estimate_tokens

_BEGIN, _END = "\n--- DOCUMENT CONTEXT ---\n", "\n--- END CONTEXT ---"
_CUT = "\n[…]\n[The rest did not fit.]"
_PART = ", only its beginning, the rest does not fit"
_ABOUT = ("Below is what you can read of them. Use it to answer when it is relevant. Where only the beginning of a file is given "
          "and the question is about all of it, say so in your answer.")
_LEFT_OUT = "Files whose text is not given to you do not fit, so you cannot read them: say so when the question is about them."


@dataclass
class AttachedDocument:
    id: str
    name: str
    text: str  # empty for one from before such files were refused


def attached_documents(state: Any, session_id: str) -> list[AttachedDocument]:
    """The documents of a chat and of its workspace, as the chat lists them (without the state lock: it reads files)."""
    from backend_service.state import documents as _docs

    with state._lock:  # noqa: SLF001
        session = next((s for s in state.chat_sessions if s.get("id") == session_id), None) or {}
        listed = [(doc, _docs.session_docs_dir(state, session_id)) for doc in session.get("documents") or []]
        workspace_id = session.get("workspaceId")
    if workspace_id:
        from backend_service.app import WORKSPACES_DIR, WORKSPACES_PATH
        from backend_service.helpers.workspaces import WorkspaceRegistry

        workspace = WorkspaceRegistry(WORKSPACES_PATH, WORKSPACES_DIR).get(workspace_id) or {}
        folder = _docs.workspace_docs_dir(state, workspace_id)
        listed += [(doc, folder) for doc in workspace.get("documents") or []]
    found = []
    for doc, folder in listed:
        try:
            chunks = json.loads((folder / f"{doc['id']}.chunks.json").read_text(encoding="utf-8"))
        except (KeyError, OSError, ValueError):
            continue
        found.append(AttachedDocument(str(doc["id"]), str(doc.get("originalName") or doc["id"]),
                                      _joined([str(chunk.get("text") or "") for chunk in chunks])))
    return found


def _joined(chunks: list[str]) -> str:
    """The text a document's pieces were cut from. Each piece begins with the end of the one before it."""
    from backend_service.helpers.document_text import CHUNK_OVERLAP_CHARS

    text = "".join(chunks[:1])
    for before, chunk in zip(chunks, chunks[1:]):
        again = next((n for n in range(min(len(chunk), CHUNK_OVERLAP_CHARS), 0, -1) if before.endswith(chunk[:n])), 0)
        text += chunk[again:] if again else f"\n\n{chunk}"
    return text


def _beginning(text: str, tokens: int) -> str:
    end = max(0, tokens - 1) * 3  # the most characters that many tokens are taken for
    while end and _estimate_tokens(text[:end]) > tokens:
        end = end * 9 // 10
    return text[:end]


def _beginnings(documents: list[AttachedDocument], tokens: int) -> dict[str, str]:
    """The text of each document as far as ``tokens`` hold it, in equal shares; what a short one leaves goes to the
    others. One whose share would say nothing is left out."""
    parts = {}
    for n, doc in enumerate(sorted(documents, key=lambda doc: len(doc.text))):
        share = tokens // (len(documents) - n)
        if share < _MIN_PART_TOKENS:
            break
        part = _beginning(doc.text, share)
        tokens -= _estimate_tokens(part)
        parts[doc.id] = part
    return parts


def _names(documents: list[AttachedDocument], tokens: int) -> str:
    names = [f'"{doc.name}"' + ("" if doc.text else " (no text could be read from it)") for doc in documents]
    shown = list(names)
    while len(shown) > 1 and _estimate_tokens(", ".join(shown)) > tokens:
        shown.pop()
    more = f" and {len(names) - len(shown)} more" if len(shown) < len(names) else ""
    return f"The user has attached these files to this chat: {', '.join(shown)}{more}."


def documents_for(state: Any, session_id: str, prompt: str, context_tokens: int) -> tuple[str, list[dict[str, Any]]]:
    """What goes before the system prompt, and where it stands in the documents. It takes at most two thirds of the
    context, and documents that fit in that go along whole. The search finds only passages that share a word with the
    message, so a general question ("Summarise this", or one in another language) finds nothing, or a passage that has
    just the word "document". So of longer documents the beginning always goes along, as far as the passages leave room,
    which is a quarter of it or more; it stands first, because the engine reads the same text at the same place of the
    next request only once."""
    documents = attached_documents(state, session_id)
    readable = [doc for doc in documents if doc.text]
    named = _names(documents, context_tokens // 8) if documents else ""
    room = context_tokens * 2 // 3 - _estimate_tokens(named)
    total = sum(_estimate_tokens(doc.text) for doc in readable)
    whole = 0 < total <= room
    found, citations = state._retrieve_session_context(  # noqa: SLF001
        session_id, prompt, 5, None if whole else room - min(total, room // 4))
    if whole:
        given, found = {doc.id: doc.text for doc in readable}, ""
    else:
        given = _beginnings(readable, max(0, room - _estimate_tokens(found)))
    parts = [f'File "{doc.name}"{"" if given[doc.id] == doc.text else _PART}:\n{given[doc.id]}'
             for doc in readable if doc.id in given]
    if found:
        parts.append(f"Passages of the user's files that have words of the message:\n{found}" if parts else found)
    cited = {citation.get("docId") for citation in citations}
    citations = [*citations, *({"docId": doc.id, "docName": doc.name, "chunkIndex": 0, "page": None,
                                "preview": doc.text[:200]} for doc in readable if doc.id in given and doc.id not in cited)]
    if len(given) < len(readable):
        named = f"{named} {_LEFT_OUT}"
    if not parts:
        return named, citations
    return f"{named} {_ABOUT}\n".lstrip() + _BEGIN + "\n\n---\n\n".join(parts) + _END, citations


def documents_cut(system_prompt: str | None) -> bool | str:
    """Whether the model gets only a part of the documents in ``system_prompt``; ``"all"`` when it gets their names only."""
    named, begin, text = (system_prompt or "").partition(_BEGIN)
    if not begin:
        return "all" if _LEFT_OUT in named else False
    return _LEFT_OUT in named or f"{_PART}:\n" in text or f"{_CUT}{_END}" in text


def _taken_apart(system_prompt: str | None) -> tuple[str, str, str]:
    """What stands before the text of the documents, that text, and what stands after it."""
    before, _begin, rest = (system_prompt or "").partition(_BEGIN)
    text, _end, after = rest.rpartition(_END)
    return before, text.removesuffix(_CUT), after


def document_tokens(system_prompt: str | None) -> int:
    text = _taken_apart(system_prompt)[1]
    return _estimate_tokens(text) if text else 0


def with_less_of_the_documents(system_prompt: str | None, tokens: int) -> str | None:
    """``system_prompt`` with no more than ``tokens`` of the documents that ``documents_for`` put into it, for an engine
    that counts more in them than the estimate does. None when there is nothing to leave out."""
    before, text, after = _taken_apart(system_prompt)
    if not text or _estimate_tokens(text) <= tokens:
        return None
    if tokens < _MIN_PART_TOKENS:  # it would say nothing
        return before.replace(f" {_ABOUT}", "" if _LEFT_OUT in before else f" {_LEFT_OUT}") + after.lstrip("\n")
    return f"{before}{_BEGIN}{_beginning(text, tokens)}{_CUT}{_END}{after}"
