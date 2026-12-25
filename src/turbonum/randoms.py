"""Methods of numpy.random.Generator for many numbers at once.

Each gives None for what is left to numpy.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.random import PCG64

from . import _core

_LOW = (1 << 64) - 1


def _draw(generator, what, size, low, spread):
    bits = generator.bit_generator
    if type(bits) is not PCG64:
        return None
    with bits.lock:  # the same thread may take it again
        now = bits.state
        state, step = now["state"]["state"], now["state"]["inc"]
        found = _core.draw(what, state >> 64, state & _LOW, step >> 64, step & _LOW, bool(now["has_uint32"]), now["uinteger"], [size] if type(size) is int else size, low, spread)
        if found is None:
            return None
        values, high, rest, has, kept = found
        bits.state = {
            "bit_generator": "PCG64",
            "state": {"state": high << 64 | rest, "inc": step},
            "has_uint32": int(has),
            "uinteger": kept,
        }
    return values


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and abs(x) < 1e300


def random(generator, size=None, dtype=np.float64, out=None):
    return _draw(generator, 0, size, 0.0, 1.0) if out is None and dtype in (np.float64, float) else None


def uniform(generator, low=0.0, high=1.0, size=None):
    if not (_number(low) and _number(high)) or high < low:
        return None
    return _draw(generator, 0, size, float(low), float(high) - float(low))


def standard_normal(generator, size=None, dtype=np.float64, out=None):
    # -0.0 + x is x for every x: only then nothing is added.
    return _draw(generator, 1, size, -0.0, 1.0) if out is None and dtype in (np.float64, float) else None


def normal(generator, loc=0.0, scale=1.0, size=None):
    if not (_number(loc) and _number(scale)) or scale < 0 or math.copysign(1, scale) < 0:
        return None
    return _draw(generator, 1, size, float(loc) + 0.0, float(scale))


def integers(generator, low, high=None, size=None, dtype=np.int64, endpoint=False):
    if high is None:
        low, high = 0, low
    if type(low) is not int or type(high) is not int or type(endpoint) is not bool:
        return None
    kinds = {np.int64: 2, int: 2, np.int32: 3}
    if not isinstance(dtype, type) or dtype not in kinds:
        return None
    spread = high - low - (not endpoint)
    info = np.iinfo(np.int64 if kinds[dtype] == 2 else np.int32)
    if not 0 < spread < (1 << 32) - 1 or low < info.min or low + spread > info.max:
        return None
    return _draw(generator, kinds[dtype], size, low, spread)


METHODS = {f.__name__: f for f in (random, uniform, standard_normal, normal, integers)}
