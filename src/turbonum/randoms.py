"""Methods of numpy.random.Generator and RandomState for many numbers at once.

Each gives None for what is left to numpy.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.random import MT19937, PCG64, RandomState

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


def exponential(generator, scale=1.0, size=None):
    return _draw(generator, 4, size, 0.0, float(scale)) if _number(scale) and math.copysign(1, scale) > 0 else None


def standard_exponential(generator, size=None, dtype=np.float64, method="zig", out=None):
    return _draw(generator, 4, size, 0.0, 1.0) if out is None and dtype in (np.float64, float) and method == "zig" else None


METHODS = {f.__name__: f for f in (random, uniform, standard_normal, normal, integers, exponential, standard_exponential)}


def _draw_old(generator, what, size, low, spread):
    bits = generator._bit_generator
    if type(bits) is not MT19937:
        return None
    with bits.lock:
        now = generator.get_state(legacy=False)
        words = now["state"]
        found = _core.draw_old(what, words["key"], int(words["pos"]), bool(now["has_gauss"]), now["gauss"], [size] if type(size) is int else size, low, spread)
        if found is None:
            return None
        values, key, pos, has, kept = found
        generator.set_state({"bit_generator": "MT19937", "state": {"key": key, "pos": pos}, "has_gauss": int(has), "gauss": kept})
    return values


def _random_sample(generator, size=None):
    return _draw_old(generator, 0, size, -0.0, 1.0)


def _rand(generator, *size):
    return _draw_old(generator, 0, size, -0.0, 1.0)


def _uniform(generator, low=0.0, high=1.0, size=None):
    if not (_number(low) and _number(high)) or high < low:
        return None
    return _draw_old(generator, 0, size, float(low) + 0.0, float(high) - float(low))


def _standard_normal(generator, size=None):
    return _draw_old(generator, 1, size, -0.0, 1.0)


def _randn(generator, *size):
    return _draw_old(generator, 1, size, -0.0, 1.0)


def _normal(generator, loc=0.0, scale=1.0, size=None):
    if not (_number(loc) and _number(scale)) or scale < 0 or math.copysign(1, scale) < 0:
        return None
    return _draw_old(generator, 1, size, float(loc) + 0.0, float(scale))


def _randint(generator, low, high=None, size=None, dtype=int):
    if high is None:
        low, high = 0, low
    if type(low) is not int or type(high) is not int or not isinstance(dtype, type) or dtype not in (int, np.int64, np.int32):
        return None
    info = np.iinfo(np.dtype("long") if dtype is int else dtype)
    spread = high - low - 1
    if not 0 < spread < (1 << 32) - 1 or low < info.min or low + spread > info.max:
        return None
    return _draw_old(generator, 2 if info.bits == 64 else 3, size, low, spread)


def _exponential(generator, scale=1.0, size=None):
    return _draw_old(generator, 4, size, 0.0, float(scale)) if _number(scale) and math.copysign(1, scale) > 0 else None


def _standard_exponential(generator, size=None):
    return _draw_old(generator, 4, size, 0.0, 1.0)


OLD_METHODS = {f.__name__[1:]: f for f in (_random_sample, _rand, _uniform, _standard_normal, _randn, _normal, _randint, _exponential, _standard_exponential)}


def take():
    """Puts the methods in place, also where numpy.random has them as functions. Returns what undoes it."""
    _core.take_generators(np.random.Generator, METHODS, RandomState, OLD_METHODS)
    shared, undo = np.random.mtrand._rand, []
    for module in (np.random, np.random.mtrand):
        for name in OLD_METHODS:
            original = getattr(module, name)
            if getattr(original, "__self__", None) is shared:
                setattr(module, name, getattr(shared, name))
                undo.append((module, name, original))

    def give_back():
        for place in undo:
            setattr(*place)
        _core.give_back_generators(np.random.Generator, RandomState)

    return give_back
