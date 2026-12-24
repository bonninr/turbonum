"""turbonum: numpy on all cores, with the same results.

    import turbonum
    turbonum.install()

Programs stay as they are. Small arrays, unusual types and everything not
listed in `install` go to numpy untouched.
"""
from __future__ import annotations

import functools

import numpy as np

from . import split
from ._core import parallelize, restore, set_threads, threads

__version__ = "0.1.0"
__all__ = ["install", "installed", "parallelize", "restore", "set_threads", "threads", "uninstall"]

# ufunc: the fewest elements worth a thread. The dearer an element, the fewer.
_COSTLY, _MEDIUM, _CHEAP = 1 << 14, 1 << 15, 1 << 17
UFUNCS = {
    **dict.fromkeys(
        """exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh
        arctanh cbrt power float_power arctan2 hypot logaddexp logaddexp2""".split(),
        _COSTLY,
    ),
    **dict.fromkeys("floor_divide remainder fmod sqrt divide rint floor ceil trunc".split(), _MEDIUM),
    **dict.fromkeys("add subtract multiply negative absolute square maximum minimum fmax fmin".split(), _CHEAP),
}
MIN_ITEMS = 1 << 17  # of an array, before its rows are shared out

_undo: list = []


def _plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind in "biuf" and x.dtype.isnative


def _patch(module, name, make):
    original = getattr(module, name)
    replacement = functools.wraps(original)(make(original))
    setattr(module, name, replacement)
    _undo.append(lambda: setattr(module, name, original))


def _along_rows(original):
    """median, sort and the like along the last axis of a 2-D array."""

    def wrapper(a, axis=None, **kwargs):
        if _plain(a) and a.ndim == 2 and type(axis) is int and axis in (1, -1) and a.size >= MIN_ITEMS and not kwargs:
            found = split.rows(lambda part: original(part, axis=1), a)
            if found is not None:
                return found
        return original(a, axis, **kwargs)

    return wrapper


def _sort(original):
    def wrapper(a, axis=-1, *args, **kwargs):
        if _plain(a) and a.ndim == 2 and type(axis) is int and axis in (1, -1) and a.size >= MIN_ITEMS:
            if not args and set(kwargs) <= {"kind"}:
                found = split.rows(lambda part: original(part, axis=1, **kwargs), a)
                if found is not None:
                    return found
        return original(a, axis, *args, **kwargs)

    return wrapper


def _interp(original):
    def wrapper(x, xp, fp, *args, **kwargs):
        if all(map(_plain, (x, xp, fp))) and x.ndim == 1 and x.size >= MIN_ITEMS:
            found = split.rows(lambda part: original(part, xp, fp, *args, **kwargs), x)
            if found is not None:
                return found
        return original(x, xp, fp, *args, **kwargs)

    return wrapper


def _searchsorted(original):
    def wrapper(a, v, *args, **kwargs):
        if _plain(a) and _plain(v) and a.dtype == v.dtype and v.ndim == 1 and v.size >= MIN_ITEMS:
            found = split.rows(lambda part: original(a, part, *args, **kwargs), v)
            if found is not None:
                return found
        return original(a, v, *args, **kwargs)

    return wrapper


def install() -> None:
    """Speeds up numpy in this process: the ufuncs in UFUNCS (operators such as
    a + b included) and np.median, np.sort, np.argsort, np.interp and
    np.searchsorted."""
    if _undo:
        return
    for name, grain in UFUNCS.items():
        ufunc = getattr(np, name)
        parallelize(ufunc, grain)
        _undo.append(functools.partial(restore, ufunc))
    _patch(np, "median", _along_rows)
    _patch(np, "sort", _sort)
    _patch(np, "argsort", _sort)
    _patch(np, "interp", _interp)
    _patch(np, "searchsorted", _searchsorted)


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)
