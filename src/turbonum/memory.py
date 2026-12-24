"""Keeps the memory of freed large arrays for the next ones, on behalf of all
libraries of the family that are installed: the largest wish counts, and the
last one to leave gives everything back."""
from __future__ import annotations

import threading

from . import _core

KEEP = 256 << 20  # bytes

_lock = threading.Lock()
_wishes: list[int] = []


def keep(limit: int = KEEP):
    """Starts keeping up to `limit` bytes. Returns the function that ends it."""
    with _lock:
        if limit <= 0 or not _core.keep_memory(max([limit, *_wishes])):
            return lambda: None
        _wishes.append(limit)
    ended = []

    def end():
        with _lock:
            if ended:
                return
            ended.append(True)
            _wishes.remove(limit)
            if _wishes:
                _core.keep_memory(max(_wishes))
            else:
                _core.release_memory()

    return end
