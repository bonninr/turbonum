"""Every accelerated call against numpy itself, bit for bit."""
import pickle
import threading
import warnings

import numpy as np
import pytest

import turbonum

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
def _clean():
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


def check(f):
    turbonum.uninstall()
    expected = outcome(f)
    turbonum.install()
    found = outcome(f)
    assert expected[1] == found[1]
    if isinstance(expected[0], np.ndarray):
        assert expected[0].dtype == found[0].dtype and expected[0].shape == found[0].shape
        assert expected[0].tobytes() == found[0].tobytes()
    else:
        assert repr(expected[0]) == repr(found[0])


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1"])
@pytest.mark.parametrize("name", sorted(turbonum.UFUNCS))
def test_ufunc(name, dtype):
    f = getattr(np, name)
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


@pytest.mark.parametrize("name", ["median", "sort", "sort_kind", "argsort", "interp", "searchsorted"])
def test_rows_are_split(name, monkeypatch):
    x = np.nan_to_num(_values(np.dtype("f8"))[:600_000].reshape(600, 1000))
    turbonum.install()
    assert splits(monkeypatch, turbonum, lambda: ROWS[name](x)) == 1


def test_loops_are_replaced():
    for name, grain in turbonum.UFUNCS.items():
        assert turbonum.parallelize(getattr(np, name), grain), name
        assert turbonum.restore(getattr(np, name)), name
