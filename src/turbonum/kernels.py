"""The functions that numpy runs on one core: long 1-D arrays on turbonum's own
kernels, rows and lookups shared out over threads.

Each function here takes the original and its arguments, and returns the
result, or None for an input that is numpy's. An exception means the same: the
original then runs and reports what is wrong itself.
"""
from __future__ import annotations

import contextlib
import functools
import os
import platform
import re

import numpy as np
from numpy.lib import _histograms_impl, _npyio_impl

from . import _core, split

X86 = platform.machine().lower() in ("x86_64", "amd64")
MIN_LONG = 1 << 16    # items of a line for a kernel
MIN_BYTES = 1 << 20   # of a line, where numpy has a fast loop too
MIN_PLACES = 1 << 19  # items to look through for those that are not zero
MIN_WORK = 1 << 21    # products of a sliding sum
MOST_SLID = 8192      # items that slide along; longer sums are cut by BLAS itself
MIN_DOT = 1 << 12     # products of whole numbers
MIN_TEXT = 1 << 14    # bytes of a file
MIN_ITEMS = 1 << 17   # of an array, before its rows are shared out
_TYPES = {np.dtype(c).num for c in "dfilqILQ"}  # C types: 'l' and 'q' may be the same size
_BOOL = np.dtype(bool).num
_COUNT = np.dtype(np.intp).num
MOST_POINTS = 4       # to look among, for each item looked up: they are read once first


DONE = object()  # what a kernel gives for a function that returns nothing


def _solid(x) -> bool:
    return type(x) is np.ndarray and x.size >= MIN_LONG and x.flags.c_contiguous and x.flags.aligned


def _long(x) -> bool:
    """Whether the kernels can read x, and it pays."""
    if not _solid(x) or x.dtype.num not in _TYPES or not x.dtype.isnative or x.dtype.metadata is not None:
        return False
    return _core.threads() > 1 and not split.in_worker()


def _large(x) -> bool:
    return _long(x) and x.nbytes >= MIN_BYTES


def _whole(x, axis) -> bool:
    """Whether `axis` stands for all of x in one line."""
    return axis is None or (x.ndim == 1 and type(axis) is int and axis in (0, -1))


def _plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind in "biuf" and x.dtype.isnative


def _has_rows(x, axis) -> bool:
    return _plain(x) and x.ndim == 2 and type(axis) is int and axis in (1, -1) and x.size >= MIN_ITEMS


def _stable(kind, stable):
    """True or False for a kind of sort; anything else is numpy's."""
    if stable is not None:
        return True if stable is True and kind is None else None
    return {None: False, "quicksort": False, "stable": True, "mergesort": True}.get(kind)


def _has_columns(x, axis) -> bool:
    return _plain(x) and x.ndim == 2 and type(axis) is int and axis in (0, -2) and x.size >= MIN_ITEMS and x.shape[1] > 1 and x.flags.c_contiguous


def _by_columns(function, a):
    """function(rows) for the columns of a as rows, turned back."""
    turned = a.T.copy()
    count = min(a.shape[1], _core.threads(), a.size >> 15)
    found = split.pieces(lambda lo, hi: function(turned[lo:hi]), [(a.shape[1] * t // count, a.shape[1] * (t + 1) // count) for t in range(count)])
    return None if found is None else np.concatenate(found).T.copy()


def sort(original, a, axis=-1, kind=None, *, stable=None):
    if _has_columns(a, axis):
        return _by_columns(lambda part: original(part, 1, kind, stable=stable), a)
    if _has_rows(a, axis):
        if _long(a) and _stable(kind, stable) is False:
            return _core.sort_rows(a)
        return split.rows(lambda part: original(part, 1, kind, stable=stable), a)
    if not _large(a) or not _whole(a, axis):
        return None
    keep = _stable(kind, stable)
    return None if keep is None else _core.sort(a, keep)


def argsort(original, a, axis=-1, kind=None, *, stable=None):
    if _has_columns(a, axis):
        return _by_columns(lambda part: original(part, 1, kind, stable=stable), a)
    if _has_rows(a, axis):
        keep = _stable(kind, stable)
        found = _core.argsort_rows(a, keep) if _long(a) and keep is not None else None
        if found is not None:
            return found
        return split.rows(lambda part: original(part, 1, kind, stable=stable), a)
    if not _long(a) or not _whole(a, axis):
        return None
    keep = _stable(kind, stable)
    return None if keep is None else _core.argsort(a, not keep)


def unique(original, ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True):
    if type(ar) is np.ndarray and ar.dtype.kind in "US" and axis is None and ar.dtype.isnative and ar.dtype.metadata is None:
        found = _core.unique_words(ar, bool(return_index), bool(return_inverse), bool(return_counts))
    elif not _long(ar) or not _whole(ar, axis):
        return None
    else:
        found = _core.unique(ar, bool(return_index), bool(return_inverse), bool(return_counts), bool(equal_nan))
    if found is None:
        return None
    if return_inverse:
        at = 2 if return_index else 1
        found = (*found[:at], found[at].reshape(ar.shape), *found[at + 1 :])
    return found if len(found) > 1 else found[0]


def isin(original, element, test_elements, assume_unique=False, invert=False, *, kind=None):
    if not _long(element) or assume_unique or kind not in (None, "sort"):
        return None
    if type(test_elements) in (list, tuple):
        test_elements = np.asarray(test_elements)
    if type(test_elements) is not np.ndarray or test_elements.dtype != element.dtype or not test_elements.size:
        return None
    found = _core.isin(element, np.require(test_elements, requirements="CA"), bool(invert))
    return None if found is None else found.reshape(element.shape)


def bincount(original, x, /, weights=None, minlength=0):
    if weights is not None or type(minlength) is not int or minlength < 0:
        return None
    if not _solid(x) or x.ndim != 1 or x.dtype.kind not in "iu" or x.dtype.str == "<u8" or not x.dtype.isnative:
        return None
    found = _core.count_small(x, minlength)
    return found if found is not None or not _long(x) or x.dtype.kind != "i" else _core.bincount(x, minlength)


def _exact(dtype, range) -> bool:
    """Whether numbers of this type compare with the ends of a range as float64."""
    if dtype != np.float64 and (dtype.kind == "f" or dtype.itemsize > 4):
        return False
    return type(range) in (tuple, list) and all(type(x) is float or (type(x) is int and abs(x) < 1 << 53) for x in range)


def histogram(original, a, bins=10, range=None, density=None, weights=None):
    if not _solid(a) or a.dtype.kind not in "fiu" or a.itemsize > 8 or not a.dtype.isnative or type(bins) is not int or not 0 < bins <= 1 << 16:
        return None
    if density or weights is not None or (range is not None and not _exact(a.dtype, range)) or (a.dtype.kind == "f" and a.itemsize < 4):
        return None
    a = a.reshape(-1)
    edges, uniform = _histograms_impl._get_bin_edges(a, bins, range, None)
    first, last, _ = uniform
    found = _core.histogram(a, float(first), float(_histograms_impl._unsigned_subtract(last, first)), edges)
    return None if found is None else (found, edges)


def lexsort(original, keys, axis=-1):
    if type(keys) not in (tuple, list) or not 1 < len(keys) <= 8 or type(axis) is not int or axis not in (0, -1):
        return None
    if not all(_solid(k) and k.ndim == 1 and k.dtype.kind in "iu" and k.dtype.isnative and k.size == keys[0].size for k in keys):
        return None
    packed = _core.pack(list(keys))
    if packed is not None:
        return np.argsort(packed, kind="stable")
    order = None
    for key in keys:
        found = np.argsort(key if order is None else key[order], kind="stable")
        order = found if order is None else order[found]
    return order


def nonzero(original, a):
    if type(a) is np.ndarray and a.dtype.num == _BOOL:
        fits = _solid(a) and _core.threads() > 1 and not split.in_worker()
    else:
        fits = _long(a)
    return (_core.nonzero(a),) if fits and a.ndim == 1 and a.size >= MIN_PLACES else None


def where(original, condition, *choices):
    if not choices:
        return nonzero(original, condition)
    if len(choices) != 2 or not _solid(condition) or condition.dtype.num != _BOOL or _core.threads() < 2 or split.in_worker():
        return None
    shape = next((v.shape for v in choices if type(v) is np.ndarray), condition.shape)
    if shape[len(shape) - condition.ndim :] != condition.shape:
        return None
    for v in choices:
        if type(v) is np.ndarray:
            if v.shape != shape or v.dtype.kind not in "biufc" or v.dtype.metadata is not None:
                return None
        elif type(v) not in (int, float, bool):
            return None
    dtype = np.result_type(*choices)
    if dtype.kind not in "biufc" or dtype.itemsize > 16 or condition.size * dtype.itemsize < MIN_BYTES // 4:
        return None
    if dtype.char in "fF" and any(type(v) is float and v - v == 0 and abs(v) > 3.4e38 for v in choices):
        return None  # does not fit, and numpy says so
    x, y = (np.asarray(v, dtype) for v in choices)
    return _core.choose_any(condition, x, y)


def put_along_axis(original, arr, indices, values, axis):
    if type(arr) is not np.ndarray or type(indices) is not np.ndarray or type(axis) is not int:
        return None
    if type(values) in (float, int) and (arr.dtype.kind == "f" or type(values) is int and arr.dtype.kind in "iu"):
        values = np.asarray(values, arr.dtype)
    if type(values) is not np.ndarray:
        return None
    return DONE if _core.along(arr, indices, values, axis % arr.ndim if -arr.ndim <= axis else axis) else None


def take_along_axis(original, arr, indices, axis=-1):
    if type(arr) is not np.ndarray or type(indices) is not np.ndarray or type(axis) is not int:
        return None
    return _core.along(arr, indices, None, axis % arr.ndim if -arr.ndim <= axis < arr.ndim else -1)


# numpy transforms 2 or 4 lines at once and the last ones singly. Compilers for
# ARM round a * b + c once in the one loop and twice in the other: there the
# lines that go together must stay together.
_LINES = 1 if X86 else 4


def _transform(original, a, n=None, axis=-1, norm=None, out=None):
    """A Fourier transform of many lines: each on its own."""
    if type(a) is not np.ndarray or a.ndim < 2 or type(axis) is not int or not -a.ndim <= axis < a.ndim or out is not None or a.size < MIN_ITEMS or a.dtype.kind not in "biufc":
        return None
    axis %= a.ndim
    across = max((k for k in range(a.ndim) if k != axis), key=lambda k: a.shape[k])
    if not a.flags.c_contiguous or (across and any(m > 1 for m in a.shape[:across])):
        return None
    return split.rows(lambda part: original(part, n, axis, norm), a, across, group=_LINES)


TRANSFORMS = {name: _transform for name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft")}


def concatenate(original, arrays, axis=0, out=None, *, dtype=None, casting="same_kind"):
    if type(arrays) not in (list, tuple) or type(axis) is not int or out is not None or dtype is not None or casting != "same_kind":
        return None
    return _core.concatenate(arrays, axis)


def copyto(original, dst, src, casting="same_kind", where=True):
    # numpy's own functions for new arrays full of one number call it like this
    return DONE if casting == "unsafe" and where is True and type(dst) is np.ndarray and _core.fill_with(dst, src) else None


def cumsum(original, a, axis=None):
    if not _long(a) or not _whole(a, axis) or a.dtype.num != _COUNT:
        return None
    return _core.cumsum(a)


class _Numpys(Exception):
    """This input is numpy's."""


class _Partitioned(np.ndarray):
    """Stands in for the copy that numpy partitions to find order statistics.

    `partition` has a kernel look up the values at the places asked for, and
    reading those places gives them. The formula around it, its types and its
    warnings stay numpy's own code. Any other use raises.

    For a matrix it stands for the matrix turned round: the rows of the source
    are partitioned, and the places come first.
    """

    @classmethod
    def of(cls, source, shape, skip_nan=False):
        self = np.ndarray.__new__(cls, shape, source.dtype, bytes(source.itemsize), 0, (0,) * len(shape))
        self._source, self._skip_nan = source, skip_nan
        return self

    def flatten(self, order="C"):
        return self.of(self._source, (self.size,), self._skip_nan)

    def copy(self, order="C"):
        return self

    def partition(self, kth, axis=-1, kind="introselect", order=None):
        kth = np.asarray(kth)
        if self.ndim > 2 or axis not in ((0,) if self.ndim == 2 else (0, -1)) or kth.dtype.kind != "i" or order is not None:
            raise _Numpys
        self._places = np.array(sorted({int(k) + len(self) * (k < 0) for k in kth.ravel()}), dtype=np.intp)
        if self.ndim == 2:
            self._values = _core.select_rows(self._source, self._places.tolist())
        else:
            self._values = _core.select(self._source, self._places.tolist(), self._skip_nan)
        if self._values is None:
            raise _Numpys

    def _find(self, index):
        index = np.asarray(index)
        if index.dtype.kind != "i":
            raise _Numpys
        index = np.where(index < 0, index + len(self), index)
        at = np.minimum(self._places.searchsorted(index), len(self._places) - 1)
        if (self._places[at] != index).any():
            raise _Numpys
        return at

    def __getitem__(self, key):
        first, *rest = key if type(key) is tuple else (key,)
        if self.ndim == 2 and rest in ([Ellipsis], [slice(None)]):  # all rows
            rest = []
        if type(first) is slice:
            if rest or first.step is not None:
                raise _Numpys
            return self._values[self._find(np.arange(first.start, first.stop))]
        return self._values[(self._find(first), *rest)]

    def take(self, indices, axis=None, out=None, mode="raise"):
        if out is not None or mode != "raise" or (self.ndim == 2 and axis != 0):
            raise _Numpys
        return self._values.take(self._find(indices), axis=axis)


def median(original, a, axis=None, *, keepdims=False):
    if _has_rows(a, axis) and keepdims is False:
        if _long(a):
            try:
                return original(_Partitioned.of(a, a.shape[::-1]), axis=0)
            except _Numpys:
                pass
        return split.rows(lambda part: original(part, axis=1), a)
    if not _large(a) or not _whole(a, axis):
        return None
    return original(_Partitioned.of(a, a.shape), axis=axis, keepdims=keepdims)


def quantile(original, a, q, axis=None, *, method="linear", keepdims=False):
    """np.quantile and np.percentile."""
    if _has_rows(a, axis) and keepdims is False:
        if _long(a):
            try:
                return original(_Partitioned.of(a, a.shape[::-1]), q, axis=0, method=method)
            except _Numpys:
                pass
        parts = split.pieces(lambda lo, hi: original(a[lo:hi], q, axis=1, method=method), split.bounds(len(a)))
        # The quantiles come first in the shape, the rows last.
        return None if parts is None else np.concatenate(parts, axis=-1)
    if not _large(a) or not _whole(a, axis):
        return None
    return original(_Partitioned.of(a, a.shape), q, axis=axis, method=method, keepdims=keepdims)


def nanmedian(original, a, axis=None):
    if not _large(a) or not _whole(a, axis):
        return None
    valid = a.size - _core.count_nan(a)
    return _median(_Partitioned.of(a, (valid,), skip_nan=True)) if valid else None


_median = np.median


@functools.cache
def _rounds_once(original):
    """Whether numpy's interp rounds a * b + c once, which is up to its compiler; None if the kernel gives neither."""
    x, xp = np.linspace(0, 1, 2003), np.linspace(0, 1, 98)
    fp = np.sin(xp * 9)
    expected = original(x, xp, fp).tobytes()
    for once in (False, True):
        found = _core.interp(x, xp, fp, float(fp[0]), float(fp[-1]), once)
        if found is not None and found.tobytes() == expected:
            return once
    return None


def interp(original, x, xp, fp, left=None, right=None, period=None):
    if not all(map(_plain, (x, xp, fp))) or x.size < MIN_ITEMS or not xp.ndim == fp.ndim == 1 or period is not None:
        return None
    if not 1 < len(xp) == len(fp) <= MOST_POINTS * x.size or _core.threads() < 2 or split.in_worker():
        return None
    once = _rounds_once(original)
    if once is None:
        return None
    at, xp, fp = (np.require(a, np.float64, "CA") for a in (x, xp, fp))
    ends = (float(fp[0] if left is None else left), float(fp[-1] if right is None else right))
    found = _core.interp(at, xp, fp, *ends, once)  # None if xp is not in order: numpy's search then depends on the item before
    return None if found is None else found.reshape(x.shape)


def dot(original, a, b, out=None):
    """Whole numbers: np.dot and np.matmul are the same sums."""
    if out is not None or type(a) is not np.ndarray or type(b) is not np.ndarray or not a.ndim == b.ndim == 2:
        return None
    if a.dtype.kind not in "biu" or a.dtype != b.dtype or a.shape[1] != b.shape[0] or a.size * b.shape[1] < MIN_DOT:
        return None
    return np.matmul(a, b)


@functools.cache
def steady_products() -> bool:
    """Whether a dot product has the same bits wherever its numbers lie in
    memory. Not in Apple's BLAS: there the parts of a sliding sum round in
    another way than the whole does."""
    r = np.random.default_rng(0)
    for kind in ("f", "d"):
        x, y = r.normal(size=(2, 67)).astype(kind)
        for n in (7, 18, 33, 67):
            seen = set()
            for places in range(64):
                at = places % 8, places // 8
                held = [np.empty(n + 24, kind) for _ in at]
                parts = [h[-(h.ctypes.data // h.itemsize) % 8 + k :][:n] for h, k in zip(held, at)]
                for part, whole in zip(parts, (x, y)):
                    part[:] = whole[:n]
                seen.add(np.dot(*parts).tobytes())
            if len(seen) > 1:
                return False
    return True


def _slid(a, v, mode):
    """np.correlate of a long `a` and a short real `v`: each value is a dot
    product of its own, so stretches of the result are made side by side."""
    n, m = len(a), len(v)
    if not a.ndim == v.ndim == 1 or a.dtype != v.dtype or a.dtype.char not in "fd" or mode not in ("valid", "same", "full"):
        return None
    if not 1 < m <= MOST_SLID or n < 4 * m or n * (m + 4) < MIN_WORK or _core.threads() < 2 or split.in_worker() or not steady_products():
        return None
    slide = np.correlate if type(np.correlate) is not _core.Routed else np.correlate.__wrapped__
    left, right = {"valid": (0, 0), "same": (m // 2, m - m // 2 - 1), "full": (m - 1, m - 1)}[mode]
    out = np.empty(left + n - m + 1 + right, a.dtype)
    middle = out[left : left + n - m + 1]

    def part(lo, hi):
        middle[lo:hi] = slide(a[lo : hi + m - 1], v, "valid")

    if split.pieces(part, split.bounds(len(middle), n * (m + 4) // (MIN_WORK // 4))) is None:
        return None
    if left:
        out[:left] = slide(a[: 2 * m], v, mode)[:left]
    if right:
        out[-right:] = slide(a[-2 * m :], v, mode)[-right:]
    return out


def correlate(original, a, v, mode="valid"):
    return _slid(a, v, mode) if _plain(a) and _plain(v) and len(v) <= len(a) else None


def convolve(original, a, v, mode="full"):
    if not (_plain(a) and _plain(v) and a.ndim == v.ndim == 1):
        return None
    if len(v) > len(a):
        a, v = v, a
    return _slid(a, v[::-1], mode)


def _few_edges(a, v, side, sorter):
    if sorter is not None or side not in ("left", "right") or v.dtype.kind not in "fiu" or a.dtype.kind not in "fiu":
        return None
    kind = np.result_type(a, v)
    whole = kind.kind != "f"
    if not v.dtype.isnative or v.itemsize > 8 or a.itemsize > 8 or (whole and v.itemsize == 8) or (kind.itemsize < 8 and not whole):
        if not (kind == v.dtype == np.float32):
            return None
    edges = a.astype(kind).astype(np.float64).tolist()
    # In order, without NaN, and small enough to be exact as float64.
    if any(not x <= y for x, y in zip(edges, edges[1:])) or edges[-1] != edges[-1] or (whole and max(-edges[0], edges[-1]) > 1 << 53):
        return None
    return _core.below(edges, v, side == "right")


def nan_to_num(original, x, copy=True, nan=0.0, posinf=None, neginf=None):
    if copy is not True or type(x) is not np.ndarray or x.dtype.metadata is not None or any(type(k) not in (float, int, type(None)) for k in (nan, posinf, neginf)):
        return None
    if x.dtype == np.float32 and any(abs(k) > 1 << 24 for k in (nan, posinf, neginf) if k is not None):
        return None  # which may warn
    return _core.nan_to_num(x, nan, posinf, neginf)


MOST_EDGES = 32  # among which looking at each is faster than halving


def searchsorted(original, a, v, side="left", sorter=None):
    if type(v) is np.ndarray and type(a) is np.ndarray and a.ndim == 1 and 0 < a.size <= MOST_EDGES and v.size >= 2048:
        found = _few_edges(a, v, side, sorter)
        if found is not None:
            return found
    if not _plain(a) or not _plain(v) or a.dtype != v.dtype or a.ndim != 1 or v.size < MIN_ITEMS:
        return None
    if sorter is not None or side not in ("left", "right") or not 0 < a.size <= MOST_POINTS * v.size:
        return None
    if _long(v):
        found = _core.search(np.require(a, requirements="CA"), v, side == "right")
        return None if found is None else found.reshape(v.shape)
    if v.ndim != 1 or not (a[1:] >= a[:-1]).all() or a[-1] != a[-1]:
        return None
    return split.rows(lambda part: original(a, part, side), v)


MIN_SUMMED = 1 << 18  # products of an einsum, before it is worth threads
_BUFFER = 8192        # items that numpy's iterator reads at a time


def einsum(original, *args, **kwargs):
    """Slices of the result on threads, each from numpy's own loops.

    A sum is rounded as it is grouped, and numpy groups by the order in which
    it walks the axes and by the lines it finds in memory. Only the outermost
    axes are cut, where both stay as they are for the whole."""
    if kwargs or len(args) < 3 or type(args[0]) is not str or split.in_worker():
        return None
    text, ops = args[0].replace(" ", ""), args[1:]
    left, arrow, right = text.partition("->")
    terms = left.split(",")
    if len(terms) != len(ops) or not (left.replace(",", "") + right).isalpha() and right:
        return None
    if not arrow:
        right = "".join(sorted(c for c in set(left) - {","} if left.count(c) == 1))
    size = {}
    for term, x in zip(terms, ops):
        if type(x) is not np.ndarray or x.ndim != len(term) or len(set(term)) != len(term) or not term.isalpha():
            return None
        if x.dtype != ops[0].dtype or not x.dtype.isnative or x.dtype.kind not in "iufc" or not x.flags.aligned:
            return None
        for c, n in zip(term, x.shape):
            if size.setdefault(c, n) != n:
                return None
    if len(set(right)) != len(right) or not set(right) <= size.keys() or len(size) > 12:
        return None
    total = 1
    for n in size.values():
        total *= n
    if total < MIN_SUMMED:
        return None
    # The axes as numpy numbers them: those of the result, then the others by name.
    names = right + "".join(sorted(size.keys() - set(right)))
    walk = np.nditer(
        [*ops, None],
        flags=["multi_index", "reduce_ok"],
        op_flags=[["readonly"]] * len(ops) + [["readwrite", "allocate"]],
        op_axes=[[term.find(c) for c in names] for term in [*terms, right]],
    )
    made = walk.operands[-1]
    order, left_over, rest = [], total, [c for c in names if size[c] > 1]
    while rest:  # which axis is the outermost of the rest?
        for c in rest:
            walk.iterindex = left_over // size[c]
            if walk.multi_index[names.index(c)] == 1 and sum(walk.multi_index) == 1:
                break
        else:
            return None
        order.append(c)
        rest.remove(c)
        left_over //= size[c]
    steps = {c: [x.strides[t.index(c)] if c in t else 0 for t, x in zip([*terms, right], [*ops, made])] for c in order}

    def joined(inner, outer, n):  # are two axes one line for the iterator?
        return all(a * n == b for a, b in zip(steps[inner], steps[outer]))

    cuts, inside, want = [], total, _core.threads()
    for k, c in enumerate(order[:2]):
        inside //= size[c]
        count = min(size[c] // max(2, -(-_BUFFER // inside)), want)
        if c not in right or count < 2:
            if k == 0:
                return None
            break
        ranges = [(size[c] * t // count, size[c] * (t + 1) // count) for t in range(count)]
        if k and any(joined(c, order[0], n) for n in {size[c], *(hi - lo for lo, hi in ranges)}):
            break
        cuts.append((c, ranges))
        want = -(-want // count)
        if want < 2:
            break

    def job(*ranges):
        at = {c: slice(*r) for (c, _), r in zip(cuts, ranges)}
        found = original(text, *(x[tuple(at.get(c, slice(None)) for c in t)] for t, x in zip(terms, ops)))
        made[tuple(at.get(c, slice(None)) for c in right)] = found

    first = cuts[0][1]
    second = cuts[1][1] if len(cuts) > 1 else [None]
    if split.pieces(lambda a, b: job(a) if b is None else job(a, b), [(a, b) for a in first for b in second]) is None:
        return None
    return made


_PACKED = (".gz", ".bz2", ".xz", ".lzma")  # numpy opens these by their names
_FORM = re.compile(r"%(\d{0,2})(?:\.(\d{1,2}))?([defgi])")


def _plain_path(name):
    """The path of a file that lies there as it is, or None."""
    if type(name) is not str:
        if not isinstance(name, os.PathLike):
            return None
        name = os.fspath(name)
    if type(name) is not str or "://" in name or name.endswith(_PACKED):
        return None
    return name


def loadtxt(original, fname, dtype=float, comments="#", delimiter=None, converters=None, skiprows=0, usecols=None, unpack=False, ndmin=0,
            encoding=None, max_rows=None, *, quotechar=None, like=None):
    path = _plain_path(fname)
    if path is None or not os.path.isfile(path) or os.path.getsize(path) < MIN_TEXT:
        return None
    if dtype not in (float, np.float64) or any(x is not None for x in (converters, usecols, max_rows, quotechar, like)):
        return None
    if type(skiprows) is not int or skiprows < 0 or type(unpack) is not bool or type(ndmin) is not int or not 0 <= ndmin <= 2 or encoding not in (None, "utf-8", "latin1", "ascii"):
        return None
    for sign in (comments, delimiter):
        if sign is not None and (type(sign) is not str or len(sign) != 1 or not " " < sign < "\x7f" and sign != "\t" or sign.isalnum() or sign in "+-._\"'"):
            return None
    if comments == delimiter:
        return None
    with open(path, "rb") as file:
        text = file.read()
    found = _core.read_table(text, delimiter or "", comments or "", skiprows)
    if found is None:
        return None
    found = _npyio_impl._ensure_ndmin_ndarray(found, ndmin=ndmin)
    return found.T if unpack else found


def savetxt(original, fname, X, fmt="%.18e", delimiter=" ", newline="\n", header="", footer="", comments="# ", encoding=None):
    path = _plain_path(fname)
    if path is None or type(X) is not np.ndarray or X.ndim not in (1, 2) or X.size < 1024 or X.dtype.kind not in "fiu" or not X.dtype.isnative:
        return None
    if any(type(x) is not str for x in (fmt, delimiter, newline, header, footer, comments)) or not (delimiter + newline).isascii() or "%" in delimiter:
        return None
    form = _FORM.fullmatch(fmt)
    if form is None or form[1].startswith("0") or (form[3] in "di" and (form[2] or X.dtype.kind == "f")):
        return None
    rows = X.reshape(-1, 1) if X.ndim == 1 else X
    how = "d" if form[3] == "i" else form[3], int(form[1] or 0), int(form[2] or 6), delimiter, newline
    many = max(1, (1 << 20) // rows.shape[1])
    first = _core.write_table(rows[:many], *how)
    if first is None:
        return None
    open(path, "wt").close()
    with contextlib.closing(np.lib._datasource.open(path, "wt", encoding=encoding)) as file:
        if header:
            file.write(comments + header.replace("\n", "\n" + comments) + newline)
        file.write(first)
        for at in range(many, len(rows), many):
            file.write(_core.write_table(rows[at : at + many], *how))
        if footer:
            file.write(comments + footer.replace("\n", "\n" + comments) + newline)
    return DONE
