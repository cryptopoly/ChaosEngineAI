"""Whether a module is installed, answered from its package's folder.

``importlib.util.find_spec("mlx_lm.models.qwen3")`` imports ``mlx_lm`` to answer, and with it transformers and PyTorch:
about 4 s and 430 MB, which the backend then kept for as long as it ran.
"""

from __future__ import annotations

import importlib.util
from importlib.machinery import ModuleSpec, PathFinder


def module_spec(name: str) -> ModuleSpec | None:
    """The answer of ``importlib.util.find_spec``, without running the packages on the way to the module.

    ``name`` may end in what a downloaded ``config.json`` says. Python's finder compares each part with the names of the
    files in the folder and never makes a path of it, so a slash or ``..`` finds nothing.
    """
    top, *parts = name.split(".")
    try:
        spec = importlib.util.find_spec(top)
    except ValueError:  # imported, but not from a file
        return None
    for part in parts:
        if spec is None or spec.submodule_search_locations is None:
            return None
        spec = PathFinder.find_spec(part, list(spec.submodule_search_locations))
    return spec
