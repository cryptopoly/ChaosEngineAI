"""One way to send an English sentence and what the page needs to say it in its own language.

A module keeps its sentences in a table (key to English, in ``str.format`` syntax). ``said(TABLE, key, **values)`` gives the
English sentence, an ordinary string for the agents, the command line and the logs. The string also carries ``say``:
``{"key": key}`` and the values as the sentence shows them. A payload sends it beside the sentence (``**beside(reason)``),
and ``src/utils/saidText.ts`` words it. A value that is itself such a sentence is sent as its own ``say``.
``tests/test_said.py`` checks that the page's catalogue has every sentence of every table in the same words.
"""

from __future__ import annotations

from string import Formatter
from typing import Any, Mapping


class Said(str):
    """A sentence with its ``say``. Adding to it gives a plain string, which the page then shows in English."""

    say: dict[str, Any] | None

    def __new__(cls, text: str, say: dict[str, Any] | None = None) -> "Said":
        self = super().__new__(cls, text)
        self.say = say
        return self


def said(table: Mapping[str, str], key: str, **values: Any) -> Said:
    say: dict[str, Any] = {"key": key}
    for _text, name, spec, _conversion in Formatter().parse(table[key]):
        if name is None:
            continue
        value = values[name]
        if spec:
            value = float(format(value, spec))  # the figure the sentence shows, not the one it was rounded from
        say[name] = say_of(value) or value
    return Said(table[key].format(**values), say)


def say_of(text: Any) -> dict[str, Any] | None:
    return getattr(text, "say", None)


def beside(text: Any, field: str = "say") -> dict[str, Any]:
    """The field to send beside a sentence; nothing for one without a ``say``."""
    say = say_of(text)
    return {field: say} if say else {}
