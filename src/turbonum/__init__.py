"""turbonum: numpy on all cores, with the same results.

    import turbonum
    turbonum.install()

Programs stay as they are. Small arrays, unusual types and everything not
listed in `install` go to numpy untouched.
"""
from __future__ import annotations

import functools

import numpy as np

from . import kernels, memory, split
from ._core import parallelize, restore, set_threads, threads

__version__ = "0.2.0"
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

_undo: list = []


def _patch(module, name, make):
    original = getattr(module, name)
    replacement = functools.wraps(original)(make(original))
    setattr(module, name, replacement)
    _undo.append(lambda: setattr(module, name, original))


def _routed(fast):
    """`fast` for the inputs it takes, the original for all others."""
    at = 1 if fast is kernels.searchsorted else 0  # the argument whose size counts

    def make(original):
        def wrapper(*args, **kwargs):
            if len(args) > at and type(args[at]) is np.ndarray and args[at].size < kernels.MIN_LONG:
                return original(*args, **kwargs)
            try:
                found = fast(original, *args, **kwargs)
            except Exception:  # the original reports it
                found = None
            return original(*args, **kwargs) if found is None else found

        return wrapper

    return make


FUNCTIONS = {
    "median": kernels.median,
    "nanmedian": kernels.nanmedian,
    "percentile": kernels.quantile,
    "quantile": kernels.quantile,
    "sort": kernels.sort,
    "argsort": kernels.argsort,
    "unique": kernels.unique,
    "isin": kernels.isin,
    "nonzero": kernels.nonzero,
    "where": kernels.where,
    "bincount": kernels.bincount,
    "cumsum": kernels.cumsum,
    "interp": kernels.interp,
    "searchsorted": kernels.searchsorted,
}


def install(keep: int = memory.KEEP) -> None:
    """Speeds up numpy in this process: the ufuncs in UFUNCS (operators such as
    a + b included) and the functions in FUNCTIONS. Up to `keep` bytes of freed
    large arrays stay with the process, so that new ones need no fresh pages."""
    if _undo:
        return
    _undo.append(memory.keep(keep))
    for name, grain in UFUNCS.items():
        ufunc = getattr(np, name)
        parallelize(ufunc, grain)
        _undo.append(functools.partial(restore, ufunc))
    for name, fast in FUNCTIONS.items():
        _patch(np, name, _routed(fast))


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)
