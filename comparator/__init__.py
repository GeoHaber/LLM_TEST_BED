"""Modular backend components for the LLM Model Comparator."""

from __future__ import annotations

import sys
from typing import Any

_SENTINEL = object()


def resolve_cb(name: str, local_val: Any, orig_val: Any = _SENTINEL) -> Any:
    """Resolve a symbol while honoring monkeypatches on ``comparator_backend`` or its submodule."""
    if orig_val is not _SENTINEL and local_val is not orig_val:
        return local_val
    cb = sys.modules.get("comparator_backend")
    if cb is not None and hasattr(cb, name):
        return getattr(cb, name)
    return local_val


__all__ = ["resolve_cb"]
