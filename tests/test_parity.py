"""Every accelerated call against numpy itself, bit for bit."""
import collections
import math
import os
import pickle
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest
from numpy._core import umath

import turbonum
from turbonum import split

N = 600_011  # odd, so that pieces end off a vector boundary
rng = np.random.default_rng(0)
SPECIAL = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e308, 5e-324, -1.5])


def _values(dtype):
    if dtype.kind == "f":
        x = (rng.random(N) * 4 - 1).astype(dtype)
        with np.errstate(all="ignore"):
            x[:: N // 50] = np.resize(SPECIAL, len(x[:: N // 50])).astype(dtype)
        return x
    return rng.integers(1, 100, N).astype(dtype)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # Kernels take shorter arrays here than they pay for, which keeps the tests short.
    monkeypatch.setattr(turbonum.kernels, "MIN_BYTES", 1)
    monkeypatch.setattr(turbonum.kernels, "MIN_PLACES", 1)
    turbonum.uninstall()
    turbonum.set_threads(4)
    yield
    turbonum.uninstall()
    turbonum.set_threads(0)


def outcome(f):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = f()
        except Exception as error:
            return type(error).__name__, str(error)
    return result, sorted({str(w.message) for w in seen})


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1"])
@pytest.mark.parametrize("name", sorted(turbonum.UFUNCS))
def test_ufunc(name, dtype):
    f = getattr(umath, name)
    args = [_values(np.dtype(dtype)) for _ in range(f.nin)]
    check(lambda: f(*args))


SHAPES = {
    "strided": lambda x: np.exp(x[::2]),
    "reversed": lambda x: np.exp(x[::-1]),
    "scalar": lambda x: x * 2.5,
    "power_scalar": lambda x: x**3,
    "in_place": lambda x: np.add(x, 1.0, out=x.copy()),
    "overlap": lambda x: (lambda y: np.add(y[:-1], y[1:], out=y[1:]))(x.copy()),
    "iadd": lambda x: x.copy().__iadd__(x),
    "sum": lambda x: np.add.reduce(np.abs(np.nan_to_num(x, posinf=1, neginf=1))),
    "max": lambda x: np.maximum.reduce(np.nan_to_num(x)),
    "accumulate": lambda x: np.add.accumulate(x),
    "maximum_accumulate": lambda x: np.maximum.accumulate(x),
    "reduceat": lambda x: np.add.reduceat(x, [0, 1000, 500_000]),
    "at": lambda x: (lambda y: (np.add.at(y, [1, 1, 2], 5.0), y)[1])(x.copy()),
    "outer": lambda x: np.multiply.outer(x[:700], x[:900]),
    "where": lambda x: np.exp(x, where=x > 0, out=np.zeros_like(x)),
    "cast": lambda x: np.add(x, 1, dtype="f4"),
    "sum_axis": lambda x: x[:600_000].reshape(3, -1).sum(axis=0),
    "sum_wide": lambda x: x[:600_000].reshape(-1, 3).sum(axis=0),
    "fortran": lambda x: np.exp(np.asfortranarray(x[:600_000].reshape(600, 1000))),
    "unaligned": lambda x: np.exp(np.frombuffer(b"\0" + x.tobytes(), dtype=np.uint8)[1:].view("f8")),
    "swapped": lambda x: np.exp(x.astype(">f8")),
    "small": lambda x: np.exp(x[:10]),
    "empty": lambda x: np.exp(x[:0]),
    "raises": lambda x: _raising(x),
    "bad_type": lambda x: np.exp("a"),
    "zero_divide": lambda x: np.arange(N) // 0,
}


def _raising(x):
    with np.errstate(all="raise"):
        return np.log(x)


@pytest.mark.parametrize("name", SHAPES)
def test_shape(name):
    x = _values(np.dtype("f8"))
    check(lambda: SHAPES[name](x))


ROWS = {
    "median": lambda x: np.median(x, axis=1),
    "median_all": lambda x: np.median(x),
    "median_keep": lambda x: np.median(x, axis=1, keepdims=True),
    "sort": lambda x: np.sort(x),
    "sort_kind": lambda x: np.sort(x, axis=1, kind="stable"),
    "sort_columns": lambda x: np.sort(x, axis=0),
    "sort_flat": lambda x: np.sort(x, axis=None),
    "argsort": lambda x: np.argsort(x, kind="stable"),
    "interp": lambda x: np.interp(x.ravel(), np.arange(50.0), np.arange(50.0) ** 2),
    "interp_ends": lambda x: np.interp(x.ravel(), np.arange(3.0), np.arange(3.0), left=-1, right=np.nan),
    "interp_bad": lambda x: np.interp(x.ravel(), np.arange(3.0), np.arange(4.0)),
    "searchsorted": lambda x: np.searchsorted(np.linspace(-1, 3, 999), x.ravel(), side="right"),
    "list": lambda x: np.sort([[3, 1], [2, 1]]),
}


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", ROWS)
def test_rows(name, missing):
    x = _values(np.dtype("f8"))[:600_000].reshape(600, 1000)
    x = x if missing else np.nan_to_num(x)
    check(lambda: ROWS[name](x))


def test_identity():
    before = np.exp
    turbonum.install()
    turbonum.install()
    assert np.exp is before and isinstance(np.exp, np.ufunc)
    assert pickle.loads(pickle.dumps(np.exp)) is before
    turbonum.uninstall()
    assert not turbonum.installed() and np.sort.__module__ == "numpy"


def test_many_callers():
    x = _values(np.dtype("f8"))
    with np.errstate(all="ignore"):
        expected = np.exp(x).tobytes()
        turbonum.install()
        found = []
        jobs = [threading.Thread(target=lambda: found.append(_quiet_exp(x))) for _ in range(12)]
        [j.start() for j in jobs]
        [j.join() for j in jobs]
    assert found == [expected] * 12


def _quiet_exp(x):
    with np.errstate(all="ignore"):
        return np.exp(x).tobytes()


def splits(monkeypatch, module, f):
    """How many calls inside f were shared out over threads."""
    done, original = [], module.split.pieces

    def pieces(job, ranges):
        found = original(job, ranges)
        done.append(found is not None and len(ranges) > 1)
        return found

    monkeypatch.setattr(module.split, "pieces", pieces)
    f()
    return sum(done)


@pytest.mark.parametrize("name", ["median", "sort_kind", "argsort", "searchsorted"])
def test_rows_are_split(name, monkeypatch):
    """Types without a kernel, and orders that numpy has to find."""
    x = np.nan_to_num(_values(np.dtype("f4"))[:600_000].reshape(600, 1000)).astype("f8" if name == "sort_kind" else "f2")
    turbonum.install()
    call = (lambda: np.searchsorted(np.linspace(-1, 3, 99, dtype="f2"), x.ravel())) if name == "searchsorted" else (lambda: ROWS[name](x))
    assert splits(monkeypatch, turbonum, call) == 1


def test_loops_are_replaced():
    for name, grain in turbonum.UFUNCS.items():
        assert turbonum.parallelize(getattr(umath, name), grain), name
        assert turbonum.restore(getattr(umath, name)), name


# Long 1-D arrays, which have kernels of their own.
LONG = 140_003


def _long_cases(dtype):
    dtype = np.dtype(dtype)
    r = np.random.default_rng(1)
    if dtype.kind == "f":
        x = r.normal(size=LONG).astype(dtype)
        some = r.integers(0, LONG, 500)
    else:
        info = np.iinfo(dtype)
        x = r.integers(info.min, info.max, LONG, dtype=dtype, endpoint=True)
    cases = {
        "random": x,
        "distinct": r.permutation(LONG).astype(dtype),
        "few": r.integers(0, 50, LONG).astype(dtype),
        "many_ties": r.integers(0, 30_000, LONG).astype(dtype),
        "one_value_often": np.where(r.random(LONG) < 0.6, dtype.type(7), x),
        "equal": np.full(LONG, 3, dtype),
        "sorted": np.sort(x),
        "reversed": np.sort(x)[::-1].copy(),
        "swapped_pair": _swapped(np.arange(LONG).astype(dtype)),
        "outlier": _outlier(r.integers(0, 90_000, LONG).astype(dtype)),
        "threshold": x[: 1 << 16].copy(),
        "below": x[: (1 << 16) - 1].copy(),
        "one": x[:1].copy(),
        "empty": x[:0].copy(),
        "view": x[::-1],
        "strided": np.repeat(x, 2)[::2],
        "big_endian": x.astype(dtype.newbyteorder(">")),
        "table": x[:140_000].reshape(350, 400).copy(),
        "fortran": np.asfortranarray(x[:140_000].reshape(350, 400)),
        "column": x[:, None].copy(),
        "unaligned": np.frombuffer(b"\0" + x.tobytes(), dtype=np.uint8)[1:].view(dtype),
    }
    if dtype.kind == "f":

        def put(*values):
            y = x.copy()
            y[some] = np.resize(np.array(values, dtype), len(some))
            return y

        limits = np.finfo(dtype)
        odd_nan = np.array([0x7FF8000000000123 if dtype.itemsize == 8 else 0x7FC00123], f"u{dtype.itemsize}").view(dtype)[0]
        few = cases["few"]
        cases |= {
            "nan": put(np.nan),
            "one_nan": np.where(np.arange(LONG) == 77, dtype.type(np.nan), cases["distinct"]),
            "minus_nan": put(-np.nan),
            "nan_payload": put(odd_nan),
            "nans": put(np.nan, -np.nan, odd_nan),
            "all_nan": np.full(LONG, np.nan, dtype),
            "few_nan": np.where(few == 9, dtype.type(-np.nan), few),
            "sorted_nan": np.sort(put(np.nan)),
            "inf": put(np.inf, -np.inf),
            "half_inf": np.where(few < 25, dtype.type(-np.inf), dtype.type(np.inf)),
            "minus_zero": put(-0.0),
            "plus_zero": put(0.0),
            "zeros": put(0.0, -0.0),
            "only_zeros": np.where(few < 25, dtype.type(0.0), dtype.type(-0.0)),
            "few_minus_zero": np.where(few == 0, dtype.type(-0.0), few),
            "limits": put(limits.max, limits.min, limits.tiny, limits.smallest_subnormal, -limits.smallest_subnormal),
            "all_special": put(np.nan, 0.0, -0.0, np.inf, -np.inf),
        }
    else:
        y = x.copy()
        y[r.integers(0, LONG, 500)] = info.max
        y[r.integers(0, LONG, 500)] = info.min
        cases["limits"] = y
    return cases


def _swapped(x):
    x[[5, 70_000]] = x[[70_000, 5]]
    return x


def _outlier(x):
    x[1234] = np.finfo(x.dtype).max if x.dtype.kind == "f" else np.iinfo(x.dtype).max
    return x


LONG_CALLS = {
    "sort": lambda x: np.sort(x),
    "sort_stable": lambda x: np.sort(x, kind="stable"),
    "sort_heap": lambda x: np.sort(x, kind="heapsort"),
    "sort_flat": lambda x: np.sort(x, axis=None),
    "sort_axis": lambda x: np.sort(x, 0),
    "argsort": lambda x: np.argsort(x),
    "argsort_stable": lambda x: np.argsort(x, kind="stable"),
    "argsort_stable_flag": lambda x: np.argsort(x, axis=None, stable=True),
    "median": lambda x: np.median(x),
    "median_axis": lambda x: np.median(x, axis=0),
    "median_keep": lambda x: np.median(x, axis=None, keepdims=True),
    "nanmedian": lambda x: np.nanmedian(x),
    "nanmedian_axis": lambda x: np.nanmedian(x, axis=-1),
    "percentile": lambda x: np.percentile(x, 37.7),
    "percentile_int": lambda x: np.percentile(x, 50),
    "percentile_list": lambda x: np.percentile(x, [0, 1, 25, 50, 99.9, 100]),
    "percentile_rows": lambda x: np.percentile(x, 30, axis=-1),
    "quantile_table": lambda x: np.quantile(x, [[0.1, 0.2], [0.9, 1.0]]),
    "quantile_f4": lambda x: np.quantile(x, np.float32(0.3)),
    "quantile_rows": lambda x: np.quantile(x, [0.1, 0.5, 1], axis=-1),
    "quantile_rows_table": lambda x: np.quantile(x, [[0.1, 0.5]], axis=-1, method="hazen"),
    "quantile_keep": lambda x: np.quantile(x, 0.3, keepdims=True),
    "quantile_empty": lambda x: np.quantile(x, []),
    "unique": lambda x: np.unique(x),
    "unique_index": lambda x: np.unique(x, return_index=True),
    "unique_inverse": lambda x: np.unique(x, return_inverse=True),
    "unique_counts": lambda x: np.unique(x, return_counts=True),
    "unique_all": lambda x: np.unique(x, True, True, True),
    "unique_nan": lambda x: np.unique(x, return_index=True, return_counts=True, equal_nan=False),
    "unique_values_nan": lambda x: np.unique(x, equal_nan=False),
    "unique_axis": lambda x: np.unique(x, axis=0, return_inverse=True) if x.ndim == 1 else None,
    "isin": lambda x: np.isin(x, x.ravel()[:3000]),
    "isin_not": lambda x: np.isin(x, x.ravel()[::3], invert=True),
    "isin_sort": lambda x: np.isin(x, x.ravel()[:500], kind="sort"),
    "isin_list": lambda x: np.isin(x, [1, 2, 7]),
    "isin_floats": lambda x: np.isin(x, [1.0, float("nan"), -0.0, float("inf")]),
    "isin_none": lambda x: np.isin(x, x.ravel()[:0]),
    "isin_table": lambda x: np.isin(x, x.ravel()[:5], kind="table"),
    "isin_assumed": lambda x: np.isin(x, x.ravel()[:5000], assume_unique=True),
    "nonzero": lambda x: np.nonzero(x),
    "nonzero_bool": lambda x: np.nonzero(x > 1),
    "flatnonzero": lambda x: np.flatnonzero(x > 1),
    "where_places": lambda x: np.where(x > 1),
    "where": lambda x: np.where(x > 1, x, x[::-1].copy()),
    "where_scalar": lambda x: np.where(x > 1, x, 0),
    "where_mixed": lambda x: np.where(x > 1, x, x.astype("f4")),
    "where_number": lambda x: np.where(x, x, x),
    "cumsum": lambda x: np.cumsum(x),
    "cumsum_axis": lambda x: np.cumsum(x, axis=0),
    "cumsum_type": lambda x: np.cumsum(x, dtype="f4"),
    "bincount": lambda x: np.bincount(x),
    "bincount_least": lambda x: np.bincount(x, minlength=500),
    "bincount_weights": lambda x: np.bincount(x, weights=x),
}
HUGE_COUNTS = {"outlier", "limits", "random", "sorted", "reversed", "threshold", "below", "one", "view", "strided",
               "one_value_often", "big_endian", "unaligned"}
METHODS = """inverted_cdf averaged_inverted_cdf closest_observation interpolated_inverted_cdf hazen weibull linear
    median_unbiased normal_unbiased lower higher midpoint nearest""".split()


def same(expected, found, where):
    assert type(expected) is type(found), where
    if isinstance(expected, tuple):
        assert len(expected) == len(found), where
        for a, b in zip(expected, found):
            same(a, b, where)
    elif isinstance(expected, (np.ndarray, np.generic)):
        assert expected.dtype == found.dtype and expected.shape == found.shape, where
        if expected.dtype.char in "gG":  # some of its bytes are never written
            assert np.array_equal(expected, found, equal_nan=True), where
        else:
            alike = expected.tobytes() == found.tobytes()  # compared here: pytest would take minutes to show how they differ
            assert alike, f"{where}: {np.sum(expected != found)} of {expected.size} values differ"
    else:
        assert expected == found, where


def varies(f):
    """Whether numpy itself gives other bytes from call to call. Its sort for ARM64 picks pivots at random and by
    their place in memory, and with them the order of zeros of both signs."""
    turbonum.uninstall()
    seen, kept = set(), collections.deque(maxlen=50)  # results that are kept make the next ones go elsewhere
    for _ in range(200):
        found = outcome(f)[0]
        kept.append(found)
        seen.add(tuple(np.asarray(part).tobytes() for part in (found if isinstance(found, tuple) else (found,))))
        if len(seen) > 1:
            return True
    return False


def compare(f, where):
    turbonum.uninstall()
    expected = outcome(f)
    turbonum.install()
    found = outcome(f)
    assert expected[1] == found[1], where
    try:
        same(expected[0], found[0], where)
    except AssertionError:
        if not varies(f):
            raise
        np.testing.assert_equal(found[0], expected[0], where)


def check(f):
    compare(f, "")


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u8", "u4"])
@pytest.mark.parametrize("name", LONG_CALLS)
def test_long(name, dtype):
    for case, x in _cases(dtype).items():
        if name.startswith("bincount") and case in HUGE_COUNTS:
            continue  # numpy would take memory for the highest number
        before = x.tobytes()
        compare(lambda: LONG_CALLS[name](x), case)
        assert x.tobytes() == before


_kept = {}


def _cases(dtype):
    if dtype not in _kept:
        _kept[dtype] = _long_cases(dtype)
    return _kept[dtype]


@pytest.mark.parametrize("method", METHODS)
def test_quantile_methods(method):
    for dtype in ("f8", "f4", "i8", "i4"):
        for case in ("random", "few", "inf" if dtype[0] == "f" else "limits", "table"):
            x = _cases(dtype)[case]
            compare(lambda: np.quantile(x, [0, 0.013, 0.5, 0.77, 1], method=method), (dtype, case))
            compare(lambda: np.percentile(x, 12.5, method=method), (dtype, case))


WRONG = {
    "sort_kind": lambda x: np.sort(x, kind="fast"),
    "sort_axis": lambda x: np.sort(x, axis=1),
    "sort_both": lambda x: np.sort(x, kind="stable", stable=True),
    "sort_order": lambda x: np.sort(x, order="a"),
    "sort_nothing": lambda x: np.sort(),
    "argsort_word": lambda x: np.argsort(x, fast=True),
    "median_axis": lambda x: np.median(x, axis=3),
    "percentile_range": lambda x: np.percentile(x, 101),
    "percentile_nan": lambda x: np.percentile(x, np.nan),
    "percentile_nothing": lambda x: np.percentile(x),
    "quantile_method": lambda x: np.quantile(x, 0.5, method="best"),
    "quantile_text": lambda x: np.quantile(x, "a"),
    "quantile_deep": lambda x: np.quantile(x, [[[0.5]]]),
    "quantile_weights": lambda x: np.quantile(x, 0.5, weights=np.abs(x), method="inverted_cdf"),
    "unique_word": lambda x: np.unique(x, return_all=True),
    "unique_axis": lambda x: np.unique(x, axis=2),
    "isin_kind": lambda x: np.isin(x, x[:9], kind="fast"),
    "isin_table": lambda x: np.isin(x, x[:9], kind="table"),
    "isin_set": lambda x: np.isin(x, {1, 2}),
    "bincount_type": lambda x: np.bincount(x),
    "bincount_minus": lambda x: np.bincount(np.arange(LONG) - 1),
    "bincount_least": lambda x: np.bincount(np.arange(LONG), minlength=-1),
    "where_two": lambda x: np.where(x > 0, x),
    "where_shape": lambda x: np.where(x > 0, x, x[:-1]),
    "nonzero_nothing": lambda x: np.nonzero(),
    "interp_nothing": lambda x: np.interp(x),
    "searchsorted_side": lambda x: np.searchsorted(np.arange(9.0), x, side="up"),
    "cumsum_axis": lambda x: np.cumsum(x.astype("i8"), axis=1),
    "median_raises": lambda x: _median_of_infinities(x),
}


def _median_of_infinities(x):
    with np.errstate(all="raise"):
        return np.median(np.where(np.arange(140_000) % 2, np.inf, -np.inf))


@pytest.mark.parametrize("name", WRONG)
def test_wrong_arguments(name):
    x = _cases("f8")["random"]
    compare(lambda: WRONG[name](x), name)


KEPT_BY_NUMPY = {
    "out": lambda x: (lambda out: (np.median(x, out=out), out)[1])(np.zeros(())),
    "out_rows": lambda x: (lambda out: (np.cumsum(x, out=out), out)[1])(np.zeros(len(x))),
    "overwrite": lambda x: np.median(x.copy(), overwrite_input=True),
    "matrix": lambda x: np.asarray(np.sort(np.asmatrix(x))),
    "masked": lambda x: np.asarray(np.unique(np.ma.masked_array(x, x > 1))),
    "record": lambda x: np.sort(np.rec.fromarrays([x[:70_000]], names="a")),
    "objects": lambda x: np.unique(x[:70_000].astype(object)).astype("f8"),
    "complex": lambda x: np.sort(x + 1j),
    "halves": lambda x: np.median(x.astype("f2")),
    "long_double": lambda x: np.sort(x.astype(np.longdouble)),
    "dates": lambda x: np.sort((x * 1000).astype("i8").view("M8[s]")),
    "bytes": lambda x: np.argsort(x.astype("i1"), kind="stable"),
    "descending": lambda x: np.sort(x, descending=True),
    "unsorted": lambda x: np.sort(np.unique(x, sorted=False)),
}


@pytest.mark.parametrize("name", KEPT_BY_NUMPY)
def test_kept_by_numpy(name):
    x = _cases("f8")["random"]
    compare(lambda: KEPT_BY_NUMPY[name](x), name)


class Watched:
    """turbonum._core that notes which kernels gave a result."""

    def __init__(self, core):
        self.core, self.used = core, []

    def __getattr__(self, name):
        found = getattr(self.core, name)
        if name == "threads":
            return found

        def call(*args):
            result = found(*args)
            if result is not None:
                self.used.append(name)
            return result

        return call


KERNELS = {
    **dict.fromkeys("sort sort_stable sort_flat sort_axis".split(), "sort"),
    **dict.fromkeys("argsort argsort_stable argsort_stable_flag".split(), "argsort"),
    **dict.fromkeys("""median median_axis median_keep nanmedian percentile percentile_int percentile_list
        quantile_table quantile_f4 quantile_keep""".split(), "select"),
    **dict.fromkeys("unique unique_index unique_inverse unique_counts unique_all unique_nan".split(), "unique"),
    **dict.fromkeys("isin isin_not isin_sort isin_list".split(), "isin"),
    **dict.fromkeys("nonzero nonzero_bool flatnonzero where_places".split(), "nonzero"),
    "where": "choose_any",
    "cumsum": "cumsum",
    "bincount": "count_small",
}


@pytest.mark.parametrize("name", KERNELS)
def test_kernels_run(name, monkeypatch):
    for dtype in ("i8",) if name in ("cumsum", "bincount") else ("f8", "f4", "i8", "i4", "u8", "u4"):
        if (name, dtype[0]) in {("isin_list", "f"), ("isin_list", "u")} or (name, dtype) == ("isin_list", "i4"):
            continue  # a list of integers is int64
        for case in ("few",) if name == "bincount" else ("distinct", "threshold", "below"):
            x = _cases(dtype)[case]
            if name == "argsort" and case == "threshold":
                x = _cases(dtype)["distinct"][: len(x)].copy()
            watched = Watched(turbonum._core)
            turbonum.install()
            with monkeypatch.context() as patch:
                patch.setattr(turbonum.kernels, "_core", watched)
                LONG_CALLS[name](x)
            assert (KERNELS[name] in watched.used) == (case != "below"), (dtype, case)


def test_rows_kernel_runs(monkeypatch):
    watched = Watched(turbonum._core)
    turbonum.install()
    monkeypatch.setattr(turbonum.kernels, "_core", watched)
    np.sort(_values(np.dtype("f8"))[:600_000].reshape(600, 1000))
    assert "sort_rows" in watched.used


def test_quantiles_of_rows_are_split(monkeypatch):
    x = _cases("f8")["table"].astype("f2")
    turbonum.install()
    assert splits(monkeypatch, turbonum, lambda: np.quantile(x, [0.1, 0.5], axis=1)) == 1


@pytest.mark.parametrize("threads", [1, 2, 3, 4])
def test_thread_counts(threads):
    x = np.random.default_rng(2).integers(0, 200_000, 300_007)
    turbonum.set_threads(threads)
    for name in ("sort", "argsort_stable", "percentile_list", "unique_all", "isin", "nonzero", "cumsum", "bincount"):
        compare(lambda: LONG_CALLS[name](x), name)


def test_kernels_from_many_callers():
    x = _cases("f8")["random"]
    expected = np.argsort(x, kind="stable").tobytes()
    turbonum.install()
    found = []
    jobs = [threading.Thread(target=lambda: found.append(np.argsort(x, kind="stable").tobytes())) for _ in range(12)]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    assert found == [expected] * 12


def test_long_identity():
    before = {name: getattr(np, name) for name in turbonum.FUNCTIONS}
    turbonum.install()
    for name, original in before.items():
        replaced = getattr(np, name)
        assert replaced is not original and replaced.__wrapped__ is original
        assert replaced.__name__ == original.__name__ and replaced.__doc__ == original.__doc__
        assert pickle.loads(pickle.dumps(replaced)) is replaced
    turbonum.uninstall()
    assert all(getattr(np, name) is original for name, original in before.items())


@pytest.mark.parametrize("dtype", ["i8", "i4"])
@pytest.mark.parametrize("value", ["min", "quarter", "below"])
def test_bincount_limits(dtype, value):
    x = rng.integers(0, 99, 200_000).astype(dtype)
    x[7] = {"min": np.iinfo(dtype).min, "quarter": len(x) // 4, "below": len(x) // 4 - 1}[value]
    check(lambda: np.bincount(x))


@pytest.mark.parametrize("dtype", ["i8", "i4"])
def test_bincount_largest(dtype):
    # numpy 2.5.5 writes outside its memory for the largest int64, so only the
    # kernel is asked: it must leave such an array alone.
    x = np.zeros(200_000, dtype=dtype)
    x[7] = np.iinfo(dtype).max
    assert turbonum._core.bincount(x, 0) is None
    assert turbonum._core.bincount(np.zeros(200_000, dtype=dtype), 0) is not None


def test_memory_is_reused():
    """Kept blocks: contents, zeros, growth, and arrays that outlive uninstall."""
    kept = turbonum._core.kept_memory
    turbonum.install()
    a = np.full(500_000, 7.0)
    place = a.ctypes.data
    del a
    assert kept() >= 4_000_000
    b = np.zeros(500_000)
    assert b.ctypes.data == place and not b.any()
    assert np.empty(300_001).ctypes.data % 64 == 0
    c = np.arange(500_000.0)
    c.resize(700_000, refcheck=False)
    assert np.array_equal(c[:500_000], np.arange(500_000.0)) and not c[500_000:].any()
    c.resize(1000, refcheck=False)
    assert np.array_equal(c, np.arange(1000.0))
    d = np.arange(1000.0)
    d.resize(200_000, refcheck=False)
    assert np.array_equal(d[:1000], np.arange(1000.0)) and not d[1000:].any()
    view = b[10:20]
    del b
    turbonum.uninstall()
    assert kept() == 0 and not view.any()
    e = np.ones(500_000)  # numpy's own memory again
    turbonum.install()
    del e, view, c, d
    turbonum.uninstall()
    assert kept() == 0


def test_memory_limit():
    turbonum.install(keep=10_000_000)
    for _ in range(3):
        arrays = [np.ones(400_000 + i * 1000) for i in range(6)]
        del arrays
        assert 0 < turbonum._core.kept_memory() <= 10_000_000
    np.ones(4_000_000)  # larger than all that may be kept
    assert turbonum._core.kept_memory() <= 10_000_000
    turbonum.uninstall()
    turbonum.install(keep=0)
    np.ones(400_000)
    assert turbonum._core.kept_memory() == 0


def test_memory_from_many_threads():
    turbonum.install()
    bad = []

    def work(k):
        for i in range(150):
            a = np.full(40_000 + 5_000 * (i % 7), k, dtype=float)
            b = a + 1
            if a.min() != k or a.max() != k or b.min() != k + 1 or b.max() != k + 1:
                bad.append((k, i))

    jobs = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    assert not bad


def test_memory_is_shared():
    kept, first, second = turbonum._core.kept_memory, turbonum.memory.keep(8 << 20), turbonum.memory.keep(64 << 20)
    np.ones(4 << 20)
    assert kept() == 32 << 20
    second()
    second()
    np.ones(1 << 19)
    assert 0 < kept() <= 8 << 20
    first()
    assert kept() == 0


def test_zeros_from_many_threads():
    """Zeroing shares the pool with ufuncs that run in other threads."""
    turbonum.install()
    bad = []

    def work(k):
        for i in range(60):
            a = np.zeros(400_000 + 1000 * (i % 3))
            if a.any():
                bad.append((k, i))
            a += k + 1
            if (np.exp(a[:200_000]) != np.exp(a[0])).any():
                bad.append((k, -i))

    jobs = [threading.Thread(target=work, args=(k,)) for k in range(5)]
    [j.start() for j in jobs]
    [j.join(60) for j in jobs]
    assert not bad and not any(j.is_alive() for j in jobs)


def _short_cases(dtype, n):
    r = rng.random(n)
    info = np.finfo(dtype) if dtype[0] == "f" else np.iinfo(dtype)
    low, high = np.array(info.min, dtype), np.array(info.max, dtype)
    yield "even", (r * 1e6).astype(dtype)
    yield "crowded", np.exp(r * 13).astype(dtype)
    yield "few", (r * 5).astype(dtype)
    yield "rising", np.arange(n).astype(dtype)
    yield "falling", np.arange(n)[::-1].astype(dtype)
    yield "equal", np.full(n, 3, dtype)
    yield "ends", np.where(r < 0.5, low, high)
    yield "outlier", np.where(np.arange(n) == n // 2, high, (r * 1e3).astype(dtype))
    if dtype[0] == "f":
        yield "normal", rng.standard_normal(n).astype(dtype)
        yield "tiny", (r * 1e3).astype(dtype) * info.smallest_subnormal
        yield "missing", np.where(r < 0.1, np.nan, r).astype(dtype)
        yield "zeros", np.where(r < 0.3, -0.0, np.where(r < 0.6, 0.0, r - 0.8)).astype(dtype)
        yield "minus_zeros", np.where(r < 0.3, -0.0, r - 0.8).astype(dtype)
        yield "infinite", np.where(r < 0.1, np.inf, np.where(r < 0.2, -np.inf, r)).astype(dtype)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u8", "u4", "f2", "u1"])
def test_short_sorts(dtype):
    for n in [*range(70), 100, 255, 256, 257, 1000, 2047, 2048, 2049, 4096, 4097, 9000]:
        for name, x in _short_cases(dtype, n) if dtype not in ("f2", "u1") else [("even", (rng.random(n) * 99).astype(dtype))]:
            compare(lambda: np.sort(x), f"{name} {n}")
    turbonum.install()
    x = rng.random(1000).astype(dtype)
    before = x.copy()
    found = np.sort(x)
    assert found.flags.owndata and found.flags.writeable and x.tobytes() == before.tobytes()


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u4"])
def test_sorted_rows(dtype):
    for length in (10, 1000, 5000):
        for name, x in _short_cases(dtype, 200_000):
            rows = x[: len(x) // length * length].reshape(-1, length)
            for kind in (None, "stable"):
                compare(lambda: np.sort(rows, kind=kind), f"{name} {length} {kind}")
                compare(lambda: np.sort(np.asfortranarray(rows), axis=1, kind=kind), f"{name} {length} {kind}")


def test_short_calls():
    """Whatever the callable passes on: names, positions, methods."""
    x = rng.random(1000)
    calls = {
        "word": lambda: np.sort(a=x),
        "axis": lambda: np.sort(x, axis=0),
        "strided": lambda: np.sort(x[::-3]),
        "swapped": lambda: np.sort(x.astype(">f8")),
        "unaligned": lambda: np.sort(np.frombuffer(b"\0" + x.tobytes(), np.uint8)[1:].view("f8")),
        "read_only": lambda: np.sort(np.broadcast_to(x, (1, 1000))[0]),
        "matrix": lambda: np.sort(x.reshape(10, 100)),
        "scalar": lambda: np.sort(np.array(1.0)),
        "nothing": lambda: np.sort(),
        "too_many": lambda: np.sort(x, 0, None, None, 1),
        "unknown": lambda: np.sort(x, wrong=1),
        "lookup": lambda: np.searchsorted(np.arange(9.0), x),
        "lookup_word": lambda: np.searchsorted(np.arange(9.0), v=x),
        "bool": lambda: np.sort(x > 0.5),
        "text": lambda: np.sort(np.array(["b", "a"])),
    }
    for name, f in calls.items():
        compare(f, name)
    turbonum.install()

    class Holder:
        order = np.sort

    with pytest.raises(np.exceptions.AxisError):
        Holder().order()  # bound, as a function would be
    assert Holder.order is np.sort and "sort" in repr(np.sort)


def _exp_cases(n):
    r = rng.random(n)
    yield "wide", r * 1500 - 750
    yield "near", r * 2 - 1
    yield "tiny", (r - 0.5) * 10.0 ** rng.integers(-320, 0, n)
    # Next to the places where the reduced argument changes sides.
    yield "sides", rng.integers(-8000, 8000, n) * np.log(2) / 8 * (1 + rng.integers(-3, 4, n) * 2.0**-52)
    yield "round", rng.integers(-5600, 5600, n) / 8
    yield "mixed", np.where(r < 0.1, np.nan, np.where(r < 0.2, np.inf, np.where(r < 0.3, 0.0, np.where(r < 0.4, -1e9, r))))
    yield "zeros", np.zeros(n)
    yield "missing", np.full(n, np.nan)


@pytest.mark.parametrize("n", [1, 7, 8, 9, 255, 256, 257, 1000, 100_003, 1_500_001])
def test_exp(n):
    for name, x in _exp_cases(n):
        compare(lambda: np.exp(x), name)
        compare(lambda: (lambda y: np.exp(y, out=y))(x.copy()), f"{name} in place")
        compare(lambda: np.exp(x[::2]), f"{name} strided")
        compare(lambda: (lambda y: np.exp(y[:-1], out=y[1:]))(x.copy()), f"{name} overlap")


@pytest.mark.parametrize("raising", ["under", "over", "invalid"])
def test_exp_flags(raising):
    for n in (300, 200_000):
        for name, x in _exp_cases(n):
            def f():
                with np.errstate(all="ignore", **{raising: "raise"}):
                    return np.exp(x)
            compare(f, name)


HUGE = {
    "add": lambda x, y: x + y,
    "scale_and_add": lambda x, y: x * 2.5 + y,
    "sqrt": lambda x, y: np.sqrt(x),
    "exp": lambda x, y: np.exp(x),
    "less": lambda x, y: np.maximum(x, y),
    "to_wide": lambda x, y: np.add(x.view("i8"), 1.5),
    "offset": lambda x, y: np.add(x[1:], y[:-1], out=np.zeros(len(x) + 6)[3 : len(x) + 2]),
    "unaligned": lambda x, y: np.add(x, y, out=np.zeros(8 * len(x) + 8, np.uint8)[1:-7].view("f8")),
    "in_place": lambda x, y: np.add(x, y, out=x.copy()),
    "where": lambda x, y: np.where(x > 0.5, x, y),
    "cumsum": lambda x, y: np.cumsum(x.view("i8")),
}


@pytest.mark.parametrize("name", HUGE)
def test_past_the_cache(name):
    """Longer than the last-level cache of most processors."""
    x, y = rng.random(6_000_011), rng.random(6_000_011)
    compare(lambda: HUGE[name](x, y), name)


@pytest.mark.parametrize("n", [65_536, 65_537, 131_071, 1_000_003])
def test_cumsum_wraps(n):
    x = rng.integers(-(2**63), 2**63 - 1, n)
    compare(lambda: np.cumsum(x), n)


@pytest.mark.parametrize("values", [1, 5000, 10**6, 2**60])
def test_unique_numbers(values):
    for dtype in ("i8", "f8", "u4"):
        x = rng.integers(0, values, 700_001, endpoint=True).astype(dtype)
        for counts in (False, True):
            compare(lambda: np.unique(x, return_counts=counts), f"{dtype} {counts}")
    turbonum.install()
    assert np.unique(rng.random(300_000)).flags.writeable


def _grids(dtype, m):
    dtype = np.dtype(dtype)
    r = rng.random(m)
    if dtype.kind == "f":
        yield "even", np.sort(r).astype(dtype)
        yield "normal", np.sort(rng.standard_normal(m)).astype(dtype)
        yield "crowded", np.sort(np.exp(r * 60 - 40)).astype(dtype)
        yield "infinite", np.sort(np.concatenate([r[2:], [-np.inf, np.inf]])).astype(dtype)
        yield "missing", np.sort(np.where(r < 0.1, np.nan, r)).astype(dtype)
        yield "zeros", np.sort(np.round(r * 8 - 4)).astype(dtype)
        yield "limits", np.sort(np.concatenate([r[2:], [-np.finfo(dtype).max, np.finfo(dtype).max]])).astype(dtype)
    else:
        info = np.iinfo(dtype)
        yield "limits", np.sort(rng.integers(info.min, info.max, m, dtype=dtype, endpoint=True))
        yield "outlier", np.sort(np.where(np.arange(m) == 0, info.max, (r * 1000).astype(dtype)))
    yield "steps", np.arange(m).astype(dtype)
    yield "ties", np.sort((r * m / 9).astype(dtype))
    yield "equal", np.full(m, 3, dtype)
    yield "no_order", (r * m).astype(dtype)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u8", "u4"])
def test_lookups(dtype):
    for m in (1, 2, 3, 7, 60, 5000, 70_001):
        for name, grid in _grids(dtype, m):
            r = rng.random(LONG)
            keys = np.where(r < 0.3, grid[rng.integers(0, m, LONG)], (r * (m + 2)).astype(dtype) - np.dtype(dtype).type(1))
            if dtype[0] == "f":
                keys = np.where(r < 0.6, r, keys).astype(dtype)
                keys[::97] = np.resize(np.array([np.nan, np.inf, -np.inf, 0.0, -0.0]), len(keys[::97]))
            for side in ("left", "right"):
                compare(lambda: np.searchsorted(grid, keys, side), f"{name} {m} {side}")
            if dtype == "f8":
                height = np.where(rng.random(m) < 0.05, np.nan, np.where(rng.random(m) < 0.1, -0.0, rng.random(m)))
                compare(lambda: np.interp(keys, grid, height), f"{name} {m}")
                compare(lambda: np.interp(keys, grid, np.nan_to_num(height), left=-7, right=np.inf), f"{name} {m} ends")


def test_lookup_arguments():
    x, grid = rng.random(LONG), np.linspace(0, 1, 999)
    holes = np.where(np.arange(999) % 100 == 7, np.nan, grid)
    table = x[:140_000].reshape(350, 400)
    calls = {
        "table": lambda: np.searchsorted(grid, table),
        "sorter": lambda: np.searchsorted(grid[::-1], x, sorter=np.arange(999)[::-1]),
        "side": lambda: np.searchsorted(grid, x, "middle"),
        "mixed": lambda: np.searchsorted(np.arange(5), x),
        "half": lambda: np.searchsorted(grid.astype("f2"), x.astype("f2"), "right"),
        "half_holes": lambda: np.searchsorted(holes.astype("f2"), x.astype("f2")),
        "holes": lambda: np.searchsorted(holes, x),
        "interp_holes": lambda: np.interp(x, holes, grid),
        "interp_single": lambda: np.interp(x.astype("f4"), grid, grid[::-1]),
        "interp_whole_x": lambda: np.interp((x * 5).astype("i4"), np.arange(9), np.arange(9) * 0.3),
        "strided": lambda: np.searchsorted(np.repeat(grid, 2)[::2], x),
        "empty": lambda: np.searchsorted(grid[:0], x),
        "deep": lambda: np.searchsorted(grid.reshape(27, 37), x),
        "interp_table": lambda: np.interp(table, grid, grid**2),
        "interp_whole": lambda: np.interp(x, np.arange(5), np.arange(5)),
        "interp_strided": lambda: np.interp(x, np.repeat(grid, 2)[::2], grid[::-1]),
        "interp_period": lambda: np.interp(x, grid, grid**2, period=0.7),
        "interp_complex": lambda: np.interp(x, grid, grid * 1j),
        "interp_lengths": lambda: np.interp(x, grid, grid[1:]),
        "interp_empty": lambda: np.interp(x, grid[:0], grid[:0]),
        "interp_left": lambda: np.interp(x * 3 - 1, grid, grid, "a"),
    }
    for name, f in calls.items():
        compare(f, name)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u8", "u4"])
def test_places_in_rows(dtype):
    """Orders and order statistics of every row."""
    for length in (2, 9, 100, 1000, 4097):
        for name, x in _short_cases(dtype, 140_000):
            rows = x[: len(x) // length * length].reshape(-1, length)
            for f in (
                lambda: np.argsort(rows),
                lambda: np.argsort(rows, axis=1, kind="stable"),
                lambda: np.median(rows, axis=1),
                lambda: np.percentile(rows, 95, axis=1),
                lambda: np.quantile(rows, [0, 0.31, 0.5, 1], axis=1),
                lambda: np.quantile(rows, 0.2, axis=1, method="nearest"),
            ):
                compare(f, f"{name} {length}")


def test_row_kernels_run(monkeypatch):
    turbonum.kernels._rounds_once(np.interp)  # tries the kernel itself
    watched = Watched(turbonum._core)
    turbonum.install()
    monkeypatch.setattr(turbonum.kernels, "_core", watched)
    x = rng.random((600, 1000))
    np.argsort(x, axis=1), np.median(x, axis=1)
    assert watched.used == ["argsort_rows", "select_rows"]
    np.searchsorted(x[0], x[1:].ravel()), np.searchsorted(np.sort(x[0]), x.ravel()), np.interp(x.ravel(), np.sort(x[0]), x[0])
    assert watched.used[2:] == ["search", "interp"]


def test_plain_loops():
    """The loops for processors without AVX2 give the same."""
    code = """if True:
        import sys, numpy as np, turbonum
        from turbonum import _core
        r = np.random.default_rng(3)
        for x in (r.random(70_001), r.normal(size=70_001).astype("f4"), r.integers(-10**17, 10**17, 70_001), r.integers(0, 300, 70_001, dtype="u4")):
            rows = x[:70_000].reshape(70, 1000)
            e = np.sort(rows, axis=1)
            assert (_core.sort(x, False) == np.sort(x)).all() and (_core.argsort(x, False) == np.argsort(x, kind="stable")).all()
            assert (_core.select_rows(rows, [0, 499, 999]) == e.T[[0, 499, 999]]).all()
            assert (_core.argsort_rows(rows, True) == np.argsort(rows, axis=1, kind="stable")).all()
            assert (_core.unique(x, False, True, True, True)[1] == np.unique(x, return_inverse=True)[1]).all()
        print("same")"""
    found = subprocess.run([sys.executable, "-c", code], env={**os.environ, "TURBONUM_SIMD": "basic"}, capture_output=True, text=True)
    assert found.stdout.strip() == "same", found.stderr


MATH = {"exp": 1, "log": 1, "sin": 1, "cos": 1, "arctan": 1, "power": 2, "float_power": 2, "arctan2": 2, "fmod": 2, "remainder": 2, "floor_divide": 2}


def _spread(seed, n=120_011):
    """Numbers of every size and kind, those next to a multiple of pi / 2 and halfway cases included."""
    r = np.random.default_rng(seed)
    plain, sign = r.random(n), r.choice([-1.0, 1.0], n)
    kinds = [
        plain + 0.1,
        sign * plain * 60,
        sign * np.exp2(r.integers(-1074, 1024, n)) * (1 + plain),
        np.nextafter(np.rint(plain * 9000) * (np.pi / 2), sign * np.inf),
        np.rint(sign * plain * 40) / 4,
        1 + sign * np.exp2(-r.integers(1, 53, n).astype("f8")),
        np.resize(SPECIAL, n),
    ]
    return kinds, np.choose(r.integers(0, len(kinds), n), kinds)


@pytest.mark.parametrize("name", MATH)
def test_math(name):
    f = getattr(np, name)
    with np.errstate(all="ignore"):
        (xs, x), (ys, y) = _spread(1), _spread(2)
    if MATH[name] == 1:
        for v in [*xs, x]:
            check(lambda: f(v))
        check(lambda: f(x[::3]))
        check(lambda: f(x, out=x.copy()))
        return
    for a in [*xs, x]:
        for b in (ys[0], ys[1], ys[4], y):
            check(lambda: f(a, b))
    for scalar in (0.5, 2.0, 3.0, -1.0, -1.5, 0.1, 0.0, -0.0, 1.0, 1e300, np.inf, np.nan):
        check(lambda: f(x, scalar))
        check(lambda: f(scalar, x))
        check(lambda: f(xs[0], scalar))

    def onto(which):
        a, b = x.copy(), y.copy()
        return f(a, b, out=(a, b)[which])

    check(lambda: onto(0))
    check(lambda: onto(1))
    check(lambda: f(x, x))
    check(lambda: f(x[:-1], x[1:]))
    check(lambda: f(x[1:], x[:-1], out=x[1:].copy()))
    check(lambda: f(x[::2], y[::2]))


@pytest.mark.skipif(sys.platform == "win32", reason="its compiler has none of the kernels")
def test_math_kernels_run():
    features = np._core._multiarray_umath.__cpu_features__
    if os.environ.get("TURBONUM_SIMD") == "basic" or not features.get("SSE42"):
        pytest.skip("for SSE4 and AVX2")
    turbonum.install()
    assert {"fmod", "remainder", "floor_divide"} <= set(turbonum._core.math_kernels())


@pytest.mark.skipif(not hasattr(math, "fma"), reason="needs Python 3.13")
def test_interp_rounds_once():
    """The way of compilers that make one operation of a product and a sum."""
    x, grid = rng.random(5000), np.linspace(0, 1, 98)
    value = np.sin(grid * 9)
    j = np.searchsorted(grid, x, "right") - 1
    slope = (value[j + 1] - value[j]) / (grid[j + 1] - grid[j])
    expected = [math.fma(s, a, b) for s, a, b in zip(slope.tolist(), (x - grid[j]).tolist(), value[j].tolist())]
    assert turbonum._core.interp(x, grid, value, 0.0, 0.0, True).tolist() == expected


@pytest.mark.parametrize("given", [0, 2])
def test_pieces_with_few_threads(given, monkeypatch):
    """A system may refuse a new thread at any point: no piece runs twice, and
    none is still at work after the call."""
    start, left = threading.Thread.start, [given]

    def refuse(self):
        if not left[0]:
            raise RuntimeError("can't start new thread")
        left[0] -= 1
        start(self)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    monkeypatch.setattr(split, "_threads", split._Threads())
    x = np.zeros(80)

    def job(lo, hi):
        x[lo:hi] += 1
        return lo

    ranges = [(k, k + 10) for k in range(0, 80, 10)]
    for calls in (1, 2):
        found = split.pieces(job, ranges)
        assert found == ([lo for lo, _ in ranges] if given else None)
        assert (x == (calls if given else 0)).all()


def test_failed_pieces(monkeypatch):
    monkeypatch.setattr(split, "_threads", split._Threads())

    def job(lo, hi):
        if lo == 1:
            raise ValueError

    for _ in range(50):
        assert split.pieces(job, [(k, k + 1) for k in range(4)]) is None
    assert split.pieces(lambda lo, hi: lo, [(0, 1), (1, 2)]) == [0, 1]
    assert split._threads._count == split._threads._idle == 3  # free again before a call returns


FEW_THREADS = """
import sys, threading
import numpy as np, turbonum
turbonum.set_threads(8)
def results():
    x = np.random.default_rng(0).normal(size=(1000, 700))
    return [x * 2 + 1, np.sort(x, axis=1), np.sort(x.ravel()), np.exp(x), np.median(x, axis=1), np.asarray(x.sum()), np.argsort(x, axis=1)]
expected = results()
turbonum.install()
if sys.argv[1] == "fork":
    import os
    y = np.random.default_rng(1).normal(size=400_000)
    want = (y * 2 + 1).tobytes()
    for _ in range(30):  # a worker may hold a lock just when the process divides
        (y * 2 + 1).tobytes()
        child = os.fork()
        if not child:
            os._exit(((y * 2 + 1).tobytes() != want))
        if os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]):
            sys.exit("wrong after fork")
    results()
    child = os.fork()
    if child:
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
else:
    try:
        threading.Thread(target=int).start()
        sys.exit(77)
    except RuntimeError:
        pass
same = all(a.tobytes() == b.tobytes() for a, b in zip(expected, results()))
sys.stdout.flush()
os._exit(not same) if sys.argv[1] == "fork" else sys.exit(not same)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs its limits")
@pytest.mark.parametrize("way", ["fork", "none"])
def test_without_threads(way):
    """In a process made by fork, and where the system gives no threads at all:
    none has room for a stack of 2^47 bytes."""
    import resource

    def limit():
        if way == "none":
            resource.setrlimit(resource.RLIMIT_STACK, (1 << 47, resource.getrlimit(resource.RLIMIT_STACK)[1]))

    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}
    done = subprocess.run([sys.executable, "-c", FEW_THREADS, way], env=environment, preexec_fn=limit, capture_output=True, text=True, timeout=120)
    if done.returncode == 77:
        pytest.skip("this system gives threads all the same")
    assert done.returncode == 0, done.stderr[-2000:]
