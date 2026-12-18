"""What kind of being a character is (B1567), read from its own words: a person, a creature, a robot, an animal or an
object. The first kind word in the description wins ("a man walking his dog" is a person, "a green velociraptor
rapper in a hoodie" a creature); a word after "not a" does not count ("not a human"), and a role ("rapper", "pilot")
says nothing about the kind. The name is read only when the
description names no kind, and there a kind word inside the name counts too ("CryptoRaptor"). No kind word: a person.

The cast picture is worded by the kind (``candidate_make``), and the words a shot may call the character by include
the kind word found (``character_words``: "the raptor"), so a shot that says "the raptor" has him in it (B1570).
"""

from __future__ import annotations

import re

Kind = str  # "person", "creature", "robot", "animal" or "object"

_WORDS: dict[str, tuple[str, ...]] = {
    "person": ("man", "woman", "boy", "girl", "person", "human", "child", "kid", "lady", "gentleman", "teenager",
               "teen", "baby", "toddler", "guy", "people", "mother", "father", "grandmother", "grandfather",
               "queen", "princess", "prince"),
    "creature": ("velociraptor", "raptor", "dinosaur", "dino", "t-rex", "trex", "tyrannosaurus", "dragon", "monster",
                 "alien", "creature", "goblin", "orc", "troll", "ogre", "demon", "yeti", "beast", "gremlin",
                 "kaiju", "unicorn", "griffin", "phoenix", "werewolf", "mermaid", "fairy", "imp", "sprite"),
    "robot": ("robot", "android", "droid", "cyborg", "mech", "automaton", "bot"),
    "animal": ("dog", "puppy", "cat", "kitten", "horse", "pony", "bird", "owl", "fox", "wolf", "bear", "lion",
               "tiger", "rabbit", "bunny", "mouse", "rat", "frog", "toad", "fish", "shark", "whale", "dolphin",
               "monkey", "ape", "gorilla", "chimpanzee", "elephant", "cow", "bull", "pig", "sheep", "lamb", "goat",
               "duck", "chicken", "hen", "rooster", "penguin", "deer", "snake", "lizard", "turtle", "tortoise",
               "crab", "octopus", "bee", "spider", "parrot", "eagle", "hawk", "crow", "raven", "squirrel",
               "hamster", "panda", "koala", "kangaroo", "giraffe", "zebra", "camel", "hedgehog", "otter", "badger",
               "raccoon", "bat", "butterfly", "insect", "crocodile", "alligator", "seal", "llama", "sloth"),
    "object": ("car", "truck", "van", "bus", "train", "boat", "ship", "spaceship", "rocket", "plane", "airplane",
               "bicycle", "bike", "motorbike", "motorcycle", "teddy", "toy", "lamp", "coin", "book", "phone",
               "sword", "balloon", "kite", "umbrella", "chair", "clock", "guitar", "piano"),
}
_PLURAL = r"(?:s|es)?"
_ANY = re.compile(r"\b(" + "|".join(sorted({re.escape(w) for ws in _WORDS.values() for w in ws}, key=len, reverse=True))
                  + rf"){_PLURAL}\b", re.I)
_KIND_OF = {w: kind for kind, ws in _WORDS.items() for w in ws}
_NOT = re.compile(r"\bnot\s+(?:an?\s+|the\s+)?$", re.I)


def _found(text: str) -> tuple[Kind, str] | None:
    for match in _ANY.finditer(text):
        if _NOT.search(text[:match.start()][-12:]):
            continue
        word = match.group(1).lower()
        return _KIND_OF[word], word
    return None


def _in_name(name: str) -> tuple[Kind, str] | None:
    """A kind word inside a name ("CryptoRaptor", "RoboCop"): the longest one, not a person word (a name is a person's
    by default anyway)."""
    low = name.lower()
    hits = [(len(w), _KIND_OF[w], w) for w in _KIND_OF if len(w) >= 3 and w in low and _KIND_OF[w] != "person"]
    if not hits:
        return None
    _, kind, word = max(hits)
    return kind, word


def kind_of(name: str, words: str) -> Kind:
    """The character's kind: from its words, else from its name, else a person."""
    found = _found(words or "") or _found(name or "") or _in_name(name or "")
    return found[0] if found else "person"


def kind_word(name: str, words: str) -> str | None:
    """The kind word the character's own words use ("velociraptor"), None when they use none."""
    found = _found(words or "") or _found(name or "") or _in_name(name or "")
    return found[1] if found and found[0] != "person" else None


def character_words(name: str, words: str) -> list[str]:
    """The words a shot may call this character by besides its name: the kind word of a non-human ("velociraptor"),
    the shorter kind words inside it ("raptor"), and the kind word inside the name ("CryptoRaptor": raptor)."""
    out: list[str] = []
    for found in (_found(words or ""), _found(name or ""), _in_name(name or "")):
        if found and found[0] != "person" and found[1] not in out:
            out.append(found[1])
    for word in list(out):
        out.extend(w for w in _KIND_OF if len(w) >= 4 and w != word and word.endswith(w) and w not in out)
    return out
