"""Calls on a few numbers take a short way: the same as numpy, to the bit, with
the same types, orders, warnings and errors."""
import itertools
import warnings

import numpy as np
import pytest
from test_whole import lost

import turbonum


@pytest.fixture(autouse=True)
def _installed():
    yield
    turbonum.uninstall()


def _same(a, b):
    assert type(a) is type(b), (a, b)
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, Exception):
        assert str(a) == str(b)
    elif isinstance(a, (np.ndarray, np.generic)):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides and a.flags.writeable == b.flags.writeable
        assert str(a.tolist()) == str(b.tolist()) if a.dtype == object else a.tobytes() == b.tobytes(), (a, b)
    else:
        assert a == b


def _run(job):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            found = job()
        except Exception as error:
            found = error
    return found, [(w.category.__name__, str(w.message)) for w in seen if not lost(w)]


def _both(job):
    want, warned = _run(job)
    turbonum.install()
    got, said = _run(job)
    turbonum.uninstall()
    _same(got, want)
    assert said == warned


ODD = [0.0, -0.0, np.nan, np.inf, -np.inf, 1e308, -1e308, 5e-324, 1.0, 2.5, -3.0]


def _some(shape, dtype, seed=0, odd=False):
    r = np.random.default_rng(seed)
    x = (r.normal(size=shape) * 7).astype(dtype)
    if odd and np.dtype(dtype).kind in "fc" and x.size:
        with np.errstate(all="ignore"):
            x.flat[r.integers(0, x.size, 3)] = np.array(ODD)[r.integers(0, len(ODD), 3)].astype(dtype)
    return x


SHAPES = [(1,), (2,), (3,), (7,), (33,), (150,), (1, 1), (2, 2), (4, 4), (3, 5), (5, 1), (1, 6), (2, 3, 4), (0,), (0, 3), ()]
DTYPES = ["f8", "f4", "i8", "i4", "u1", "?", "c16", "f2"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_ufuncs(dtype):
    for odd in (False, True):
        for shape in SHAPES[3::3] if odd else SHAPES[::2] + [(3, 5), ()]:
            x, y = _some(shape, dtype, 1, odd), _some(shape, dtype, 2, odd)
            others = [y, y.T, y[::-1] if y.ndim else y, y[..., :1] if y.ndim else y, 2, 2.5, True, np.float32(3), np.int64(3), y.astype("f8"), np.ones(4), [1.0], None]
            for name in ("add", "subtract", "multiply", "divide", "maximum", "less", "equal", "power", "floor_divide", "remainder", "hypot", "bitwise_and", "logical_or"):
                f = getattr(np, name)
                for o in others:
                    _both(lambda: f(x, o))
                    _both(lambda: f(o, x))
            for name in ("negative", "absolute", "sqrt", "exp", "log", "sin", "isfinite", "square", "invert", "sign", "reciprocal"):
                f = getattr(np, name)
                _both(lambda: f(x))
                _both(lambda: f(x.T))
                _both(lambda: f(x[..., ::2] if x.ndim else x))
    x = _some((3, 4), dtype)
    fortran = np.asfortranarray(x)
    for job in (lambda: fortran + fortran, lambda: fortran * 2, lambda: fortran + x, lambda: x.T - 1, lambda: x.astype(x.dtype.newbyteorder()) * 2, lambda: x + np.ones(5), lambda: x[None] * x[:, None]):
        _both(job)


def test_exponents_for_many():
    r = np.random.default_rng(3)
    for dtype in ("f8", "f4"):
        x, powers = (r.normal(size=(5, 131)) + 0.1).astype(dtype), np.array([1, 2, 0.5, 4, 2], dtype)
        for f in (np.power, np.float_power):
            for y in (x, np.abs(x), x[0], x[:, :5]):
                for e in (powers[:, None], powers[1:2], powers[1], powers[:, None, None], 2, 3.0):
                    _both(lambda: f(y, e))
            _both(lambda: f(x[:, :5], powers))
            _both(lambda: f(np.tile(x, (20, 30)), np.tile(powers, 20)[:, None]))
        _both(lambda: np.power(x, powers[:, None], out=np.zeros_like(x), where=x < 1))


def test_errors_as_set():
    x = np.array([0.0, 1.0, -1.0])
    for how in ("ignore", "warn", "raise"):
        def job():
            with np.errstate(all=how):
                return 1 / x, np.log(x), np.sqrt(x), np.array([1e308]) * 10, x / 0, np.linalg.norm(np.array([1e200, 1e200])), np.array([[1e200, 1.0]]) @ np.array([1e200, 1.0])
        _both(job)


@pytest.mark.parametrize("dtype", DTYPES)
def test_reductions(dtype):
    for shape, odd in [(s, False) for s in SHAPES[::2]] + [(s, True) for s in SHAPES[1::2]]:
        x = _some(shape, dtype, 3, odd)
        axes = [None, 0, -1, 1, (0, 1), 5] if x.ndim > 1 else [None, 0, -1, 1]
        for name in ("sum", "mean", "max", "min", "any", "all", "std", "var", "nansum", "nanmean", "nanstd", "nanvar", "median", "prod", "argmax", "cumsum"):
            f = getattr(np, name)
            for v in (x, x.T, x[::-1] if x.ndim else x):
                for axis in axes:
                    _both(lambda: f(v, axis=axis))
                    if name not in ("argmax", "cumsum"):
                        _both(lambda: f(v, axis=axis, keepdims=True))
                if hasattr(v, name):
                    _both(lambda: getattr(v, name)())
                    _both(lambda: getattr(v, name)(0))
                if name in ("std", "var", "nanstd", "nanvar"):
                    for ddof in (1, 2, 0.5, 200):
                        _both(lambda: f(v, ddof=ddof))
                        _both(lambda: f(v, axis=0, ddof=ddof))
                if name in ("sum", "mean", "std", "var"):
                    _both(lambda: f(v, dtype="f4"))
                    _both(lambda: f(v, 0, "f8"))


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "c16", "?"])
def test_products(dtype):
    for odd in (False, True):
        for one, two in (((3, 3), (3, 3)), ((3, 4), (4, 2)), ((3, 4), (4,)), ((4,), (4, 2)), ((4,), (4,)), ((1, 1), (1, 1)), ((3, 4), (3, 4)), ((0, 3), (3, 2)), ((2, 0), (0, 2)), ((2, 3, 4), (4, 3)), ((), (3,)), ((40, 60), (60, 30)), ((300,), (300,)), ((5, 1), (1, 5)), ((1, 5), (5, 1))):
            a, b = _some(one, dtype, 4, odd), _some(two, dtype, 5, odd)
            both = [(a, b), (np.asfortranarray(a), b), (a, np.asfortranarray(b)), (a[::-1] if a.ndim else a, b), (a, b.astype("f8")), (a.tolist(), b)]
            if a.ndim == 2:
                both += [(a, a.T), (a.T, a), (a.T.copy().T, b), (a[:, ::2], b[::2] if b.ndim else b)]
            for p, q in both:
                _both(lambda: p @ q)
                _both(lambda: np.dot(p, q))
                _both(lambda: np.matmul(p, q))
        x = _some((3, 3), dtype)
        y = _some((3,), dtype)

        def onto():
            z, w = x.copy(), y.copy()
            np.matmul(z, z, out=z)
            z @= x
            return z, x @ w, w @ w
        _both(onto)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "c16"])
def test_linear_algebra(dtype):
    for n in (1, 2, 3, 4, 6, 30, 90):
        a = _some((n, n), dtype, n) + np.eye(n, dtype=dtype) * 9
        flat = a.copy()
        flat[-1] = flat[0] * (n > 1)
        for m in (a, a.T, np.asfortranarray(a), a[::-1], flat, np.zeros_like(a), a[None], a[:, :-1], a * np.nan if np.dtype(dtype).kind != "i" else a):
            _both(lambda: np.linalg.inv(m))
            for b in (_some((n,), dtype), _some((n, 2), dtype), _some((n, n), dtype).T, _some((n + 1,), dtype), 1.0):
                _both(lambda: np.linalg.solve(m, b))
            _both(lambda: np.linalg.norm(m))
            _both(lambda: np.linalg.norm(m, axis=0))
            _both(lambda: np.linalg.norm(m, 2 if m.ndim == 2 else None))
    for shape in SHAPES:
        for odd in (False, True):
            v = _some(shape, dtype, 6, odd)
            _both(lambda: np.linalg.norm(v))
            _both(lambda: np.linalg.norm(v[::2] if v.ndim else v))
            _both(lambda: np.linalg.norm(v, 1))
            _both(lambda: np.linalg.norm(v, axis=-1))


def test_eye_and_roll():
    for args in ((0,), (1,), (3,), (3, 5), (5, 3), (3, None), (3, 3, 1), (-1,), (2.0,), (np.int64(4),), ("3",)):
        _both(lambda: np.eye(*args))
    _both(lambda: np.eye(3, k=1))
    _both(lambda: np.eye(3, dtype="i4"))
    for shape in SHAPES:
        for dtype in ("f8", "u1", "c16", "U3"):
            x = np.arange(int(np.prod(shape))).reshape(shape).astype(dtype)
            for v in (x, x.T, x[::-1] if x.ndim else x, x[..., ::2] if x.ndim else x):
                for shift, axis in ((1, None), (-1, None), (0, None), (100, None), (1, 0), (-2, -1), ((1, -1), (0, 1)), ((1, 1), 0), (1, (0, 1)), (1.0, 0), (1, 7), (np.int64(1), 0)):
                    _both(lambda: np.roll(v, shift, axis))
                    _both(lambda: np.roll(v, shift, axis=axis))


def test_random_numbers():
    for seed in range(5):
        def job():
            r = np.random.default_rng(seed)
            found = [r.random(), r.random(3), r.random((2, 2)), r.integers(10), r.integers(0, 5), r.integers(3, 9, 4), r.integers(0, 2**40), r.integers(0, 2**32), r.integers(0, 2**32 - 1, 3), r.integers(0, 2**32 + 1, 3)]
            found += [r.integers(5, 6), r.integers(0, 7, dtype="i4"), r.integers(0, 7, endpoint=True), r.random(dtype="f4"), r.integers(0, 3), r.normal(), r.integers(-5, 5), r.random(0), r.integers(0, 5, 0), r.random(None), r.integers(0, 9, ())]
            return *found, r.random(2), str(r.bit_generator.state)
        _both(job)

        def wrong():
            return np.random.default_rng(seed).integers(5, 5)
        _both(wrong)

        def few():
            r = np.random.default_rng(seed)
            return r.integers(-3), r.random(-1)
        _both(few)


@pytest.mark.parametrize("dtype", ["f8", "i8", "u1", "c16"])
def test_pairs_of_places(dtype):
    x = _some((9, 7), dtype)
    for i, j in (([1, 2, 3], [0, 6, 2]), ([-1, -9], [-7, 0]), ([9], [0]), ([0], [7]), ([-10], [0]), ([1, 1, 1], [2, 2, 2]), ([], []), ([[1, 2], [3, 4]], [[0, 1], [2, 3]]), ([1, 2], [3])):
        i, j = np.array(i, int), np.array(j, int)
        for v in (x, x.T.copy().T, x[::-1]):
            _both(lambda: v[i, j])

            def put(value):
                def job():
                    w = v.copy()
                    w[i, j] = value
                    w[i, j] += 1
                    return w
                return job
            for value in (1, np.arange(i.size).reshape(i.shape).astype(dtype), np.arange(i.size, dtype="i4").reshape(i.shape), np.ones(9)):
                _both(put(value))
        _both(lambda: x[i.astype("i4"), j])
        _both(lambda: x[i, 0])
        _both(lambda: x[i.tolist(), j])


class _Own(np.ndarray):
    pass


def test_other_kinds_go_to_numpy():
    x = np.arange(9.0).reshape(3, 3) + np.eye(3)
    for v in (x.view(_Own), np.ma.masked_array(x, x > 5), np.matrix(x)):
        for job in (lambda: v + 1, lambda: v @ v, lambda: np.roll(v, 1, 0), lambda: np.linalg.inv(v), lambda: np.sqrt(v)):
            want, got = _run(job)[0], None
            turbonum.install()
            got = _run(job)[0]
            turbonum.uninstall()
            assert type(want) is type(got) and np.array_equal(np.asarray(want), np.asarray(got))
