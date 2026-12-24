"""Splitting a call along one axis over threads.

For library functions that treat the rows of an array one by one. Each thread
calls the original function on its rows, so the values are the same. Whenever a
piece raises or warns, the original runs once more on the whole input: errors
and warnings are then exactly its own.
"""
from __future__ import annotations

import contextvars
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _core

__all__ = ["bounds", "in_worker", "pieces", "rows"]

# More Python threads than this wait for the interpreter's lock and for each
# other longer than they compute: on 16 cores, 16 are slower than 8.
MOST = 8

_local = threading.local()
_lock = threading.Lock()
_pool = None


def in_worker() -> bool:
    return getattr(_local, "busy", False)


def _run(job, *args):
    _local.busy = True
    _core.set_inline(True)  # ufuncs in here have one core each
    try:
        return job(*args)
    finally:
        _local.busy = False
        _core.set_inline(False)


def bounds(n: int, most: int | None = None) -> list[tuple[int, int]]:
    """n rows cut into one range per thread (at most `most`)."""
    count = max(1, min(n, _core.threads(), MOST, most or n))
    return [(n * t // count, n * (t + 1) // count) for t in range(count)]


def pieces(job, ranges):
    """[job(lo, hi) for each range] on threads, or None if one of them raised
    or warned, or if there is nothing to gain."""
    return _share(job, ranges)


def _share(job, ranges):
    global _pool
    if len(ranges) < 2 or in_worker():
        return None
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(64, thread_name_prefix="turbo")
    # numpy's error state and the like are context variables; the filters of
    # `warnings` are not, on every Python, so they are set around all threads.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            futures = [_pool.submit(contextvars.copy_context().run, _run, job, lo, hi) for lo, hi in ranges[1:]]
            failed = None
            try:
                first = _run(job, *ranges[0])
            except Exception as error:
                failed = error
            results = []
            for future in futures:  # all of them, also after a failure
                try:
                    results.append(future.result())
                except Exception as error:
                    failed = failed or error
    except RuntimeError:  # the interpreter is shutting down
        return None
    return None if failed is not None else [first, *results]


def rows(function, array, axis: int = 0, most: int | None = None):
    """function(array) computed piece by piece along `axis`, joined; or None."""
    axis %= array.ndim
    head = (slice(None),) * axis
    found = pieces(lambda lo, hi: function(array[(*head, slice(lo, hi))]), bounds(array.shape[axis], most))
    if found is None or not all(type(x) is np.ndarray for x in found):
        return None
    return _join(found, min(axis, found[0].ndim - 1))


def _join(parts, axis):
    """np.concatenate, large results on threads: most of its time goes to
    memory touched for the first time."""
    first = parts[0]
    alike = all(p.dtype == first.dtype and p.flags.c_contiguous for p in parts) and first.dtype.kind in "biuf"
    if not alike or sum(p.nbytes for p in parts) < 1 << 21:
        return np.concatenate(parts, axis=axis)
    ends = np.cumsum([p.shape[axis] for p in parts]).tolist()
    joined = np.empty((*first.shape[:axis], ends[-1], *first.shape[axis + 1 :]), dtype=first.dtype)
    places = [(slice(None),) * axis + (slice(end - p.shape[axis], end),) for p, end in zip(parts, ends)]

    def put(k, _):
        joined[places[k]] = parts[k]

    if _share(put, [(k, k + 1) for k in range(len(parts))]) is None:
        return np.concatenate(parts, axis=axis)
    return joined
