"""turbonum: numpy on all cores, with the same results.

    import turbonum
    turbonum.install()

Programs stay as they are. Small arrays, unusual types and everything not
listed in `install` go to numpy untouched.
"""
from __future__ import annotations

import functools
import opcode

import numpy as np
from numpy._core import _methods, multiarray, numeric, umath
from numpy.lib import _function_base_impl

from . import kernels, memory, randoms, split
from . import _core
from ._core import Routed, give_back, parallelize, restore, set_threads, take_over, threads

__version__ = "0.1.0"
__all__ = ["install", "installed", "parallelize", "restore", "set_threads", "threads", "uninstall"]

# ufunc: the fewest elements worth a thread. The dearer an element, the fewer.
_COSTLY, _CHEAP = 1 << 14, 1 << 15
# These do little more than read and write, so what counts are the bytes.
_LIGHT = frozenset(
    """add subtract multiply negative absolute square maximum minimum fmax fmin clip sign copysign fabs positive
    conjugate heaviside greater greater_equal less less_equal equal not_equal logical_and logical_or logical_xor
    logical_not bitwise_and bitwise_or bitwise_xor invert left_shift right_shift isnan isinf isfinite signbit
    deg2rad rad2deg rint floor ceil trunc""".split()
)
UFUNCS = {
    **dict.fromkeys(
        """exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh
        arctanh cbrt power float_power arctan2 hypot logaddexp logaddexp2""".split(),
        _COSTLY,
    ),
    **dict.fromkeys([*"floor_divide remainder fmod sqrt divide reciprocal".split(), *sorted(_LIGHT)], _CHEAP),
}

# Methods of arrays call these.
_REDUCTIONS = {
    "umr_sum": umath.add,
    "umr_prod": umath.multiply,
    "umr_maximum": umath.maximum,
    "umr_minimum": umath.minimum,
    "umr_any": umath.logical_or,
    "umr_all": umath.logical_and,
}

_undo: list = []


def _patch(module, name, fast, also=(), quick=""):
    original = getattr(module, name)
    replacement = functools.wraps(original)(_routed(original, fast, quick))
    for place in (module, *also):
        if getattr(place, name, None) is original:
            setattr(place, name, replacement)
            _undo.append(functools.partial(setattr, place, name, original))


def _routed(original, fast, quick=""):
    """`fast` for the inputs it takes, the original for all others. `quick`
    names a function in C++ that comes before both."""
    if fast is None:
        return Routed(original, original, 0, 0, False, quick)

    def large(*args, **kwargs):
        try:
            found = fast(original, *args, **kwargs)
        except Exception:  # the original reports it
            found = None
        if found is None:
            return NotImplemented  # C++ calls the original: a warning names the line that called
        return None if found is kernels.DONE else found

    at = 1 if fast in (kernels.searchsorted, kernels.einsum) else 0  # the argument whose size counts
    least = 1 << 8 if fast in (kernels.dot, kernels.einsum) else 1 << 12 if fast is kernels.histogram else kernels.MIN_LONG
    return Routed(original, large, at, least, fast is kernels.sort, quick)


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
    "histogram": kernels.histogram,
    "lexsort": kernels.lexsort,
    "concatenate": kernels.concatenate,
    "copyto": kernels.copyto,
    "correlate": kernels.correlate,
    "convolve": kernels.convolve,
    "dot": kernels.dot,
    "einsum": kernels.einsum,
    "nan_to_num": kernels.nan_to_num,
    "loadtxt": kernels.loadtxt,
    "savetxt": kernels.savetxt,
    "put_along_axis": kernels.put_along_axis,
    "take_along_axis": kernels.take_along_axis,
}
# Functions that C++ does alone, by the names it knows them by.
QUICK = {
    name: name
    for name in "sum mean max amax min amin any all std var nansum nanmean nanstd nanvar eye roll dot median unique".split()
}
QUICK_LINALG = ("inv", "solve", "norm")
# Where numpy's own functions look for these.
_ALSO = {
    "searchsorted": (numeric,),
    "concatenate": (numeric, multiarray, _function_base_impl),
    "copyto": (numeric, multiarray),
}


@functools.cache
def _turns() -> bool:
    """Whether this numpy writes a * (b + c) over the sum, as (b + c) * a. The
    NaN in the result is that of the first operand."""
    a, b = (np.full(40_000, bits, np.uint64).view(np.float64) for bits in (0x7FF8000000000001, 0x7FF8000000000002))
    found = (a * (b + 0.0)).tobytes()
    return found == umath.multiply(b, a).tobytes() != umath.multiply(a, b).tobytes()


def install(keep: int = memory.KEEP) -> None:
    """Speeds up numpy in this process: the ufuncs in UFUNCS (operators such as
    a + b included) and the functions in FUNCTIONS. Up to `keep` bytes of freed
    large arrays stay with the process, so that new ones need no fresh pages."""
    if _undo:
        return
    _core.set_turns(_turns())
    _undo.append(memory.keep(keep))
    chains = True
    for name, grain in UFUNCS.items():
        if name == "reciprocal" and not kernels.X86:
            continue  # of the integer 0: numpy's own loops give this and that, by length and stride
        ufunc = getattr(umath, name)
        parallelize(ufunc, grain, name in _LIGHT)
        _undo.append(functools.partial(restore, ufunc))
        chains = take_over(ufunc, grain) and chains
        _undo.append(functools.partial(give_back, ufunc))
    _core.take_reductions()
    _undo.append(_core.give_back_reductions)
    for name, ufunc in _REDUCTIONS.items():
        _undo.append(functools.partial(setattr, _methods, name, getattr(_methods, name)))
        setattr(_methods, name, ufunc.reduce)
    _core.take_places()
    _undo.append(_core.give_back_places)
    _core.take_indexing()
    _undo.append(_core.give_back_indexing)
    _core.take_methods()
    _undo.append(_core.give_back_methods)
    _core.take_products(umath.matmul, True)
    _undo.append(functools.partial(_core.take_products, umath.matmul, False))
    _core.take_copy()
    _undo.append(_core.give_back_copy)
    _undo.append(randoms.take())
    for name, fast in FUNCTIONS.items():
        _patch(np, name, fast, _ALSO.get(name, ()), QUICK.get(name, ""))
    for name, quick in QUICK.items():
        if name not in FUNCTIONS:
            _patch(np, name, None, (), quick)
    for name, fast in kernels.TRANSFORMS.items():
        _patch(np.fft, name, fast, (np.fft._pocketfft,))
    for name in QUICK_LINALG:
        _patch(np.linalg, name, None, (), name)
    if chains:  # results may be held back only if every operator is taken over
        caches = getattr(opcode, "_inline_cache_entries", {})  # a list before 3.13, which is the one version that needs it
        _core.set_instructions(dict(opcode.opmap), caches if type(caches) is dict else {})
        _undo.append(functools.partial(_core.set_instructions, {}, {}))


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)
