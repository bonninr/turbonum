"""Splitting a call along one axis over threads.

For library functions that treat the rows of an array one by one. Each thread
calls the original function on its rows, so the values are the same. Whenever a
piece raises or warns, the original runs once more on the whole input: errors
and warnings are then exactly its own.
"""
from __future__ import annotations

import contextvars
import functools
import os
import threading
import warnings
from collections import deque
from queue import SimpleQueue

import numpy as np

from . import _core

__all__ = ["bounds", "in_worker", "pieces", "rows"]

# More Python threads than this wait for the interpreter's lock and for each
# other longer than they compute: on 16 cores, 16 are slower than 8.
MOST = 8

_local = threading.local()


class _Threads:
    """Threads that wait for work. They are there before any of it is handed
    out, so that a system with no more threads to give leaves nothing half done."""

    def __init__(self):
        self._lock, self._work = threading.Lock(), SimpleQueue()
        self._idle = self._count = 0

    def _run(self):
        while True:
            finished = self._work.get()()
            with self._lock:
                self._idle += 1
            finished.release()

    def take(self, most) -> int:
        """Sets up to `most` threads aside, new ones if need be: how many."""
        with self._lock:
            while self._idle < most and self._count < 64:
                try:
                    threading.Thread(target=self._run, name=f"turbo_{self._count}", daemon=True).start()
                except (RuntimeError, MemoryError):
                    break
                self._count += 1
                self._idle += 1
            found = min(most, self._idle)
            self._idle -= found
            return found

    def give(self, job):
        """Work for one of the threads set aside. It returns a semaphore, which
        is released once the thread is free again."""
        self._work.put(job)


def _renew():
    global _threads
    _threads = _Threads()


_renew()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew)  # which has none of the threads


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
    if len(ranges) < 2 or in_worker():
        return None
    threads = _threads
    others = threads.take(len(ranges) - 1)
    if not others:
        return None
    todo, found, failed, finished = deque(enumerate(ranges)), [None] * len(ranges), [], threading.Semaphore(0)

    def work():
        while not failed:
            try:
                k, (lo, hi) = todo.popleft()
            except IndexError:
                return
            try:
                found[k] = _run(job, lo, hi)
            except Exception as error:
                failed.append(error)

    def help(context):
        try:
            context.run(work)
        except BaseException as error:
            failed.append(error)
        return finished

    # numpy's error state and the like are context variables; the filters of
    # `warnings` are not, on every Python, so they are set around all threads.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(others):
            threads.give(functools.partial(help, contextvars.copy_context()))
        try:
            work()
        except BaseException as error:  # Ctrl-C: nobody starts another piece
            failed.append(error)
            raise
        finally:  # no piece is still at work when this returns
            for _ in range(others):
                finished.acquire()
    if failed:
        failed.clear()  # their tracebacks hold on to the arrays
        return None
    return found


def rows(function, array, axis: int = 0, most: int | None = None, group: int = 1):
    """function(array) computed piece by piece along `axis`, joined; or None.
    Cuts lie at multiples of `group` rows."""
    axis %= array.ndim
    head = (slice(None),) * axis
    n = array.shape[axis]
    ranges = [(lo * group, min(hi * group, n)) for lo, hi in bounds(-(-n // group), most)]
    found = pieces(lambda lo, hi: function(array[(*head, slice(lo, hi))]), ranges)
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
