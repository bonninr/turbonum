"""Sums without NaN, a few edges, histograms with a range, parts written with a
result that is still to be computed: the same as numpy."""
import itertools
import warnings

import numpy as np
import pytest

import turbonum


@pytest.fixture(autouse=True)
def _installed():
    yield
    turbonum.uninstall()


def _same(a, b):
    assert type(a) is type(b)
    if isinstance(a, tuple):
        assert len(a) == len(b)
        return [_same(x, y) for x, y in zip(a, b)]
    if isinstance(a, Exception):
        assert str(a) == str(b)
        return None
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides and a.tobytes() == b.tobytes()


def _run(job):
    """What a call gives, raises and warns."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            found = job()
        except Exception as error:
            found = error
    return found, sorted((w.category.__name__, str(w.message)) for w in seen)


def _both(job):
    want, warned = _run(job)
    turbonum.install()
    got, said = _run(job)
    turbonum.uninstall()
    _same(got, want)
    assert said == warned


def _with_gaps(shape, dtype, share=0.1, seed=1):
    r = np.random.default_rng(seed)
    x = (r.normal(size=shape) * 10).astype(dtype)
    x[r.random(shape) < share] = np.nan
    return x


SHAPES = [(1,), (7,), (129,), (5000,), (300_000,), (3, 90_000), (500, 700), (40, 50, 60), (90_000, 3), (1, 1), (0,), (0, 3), (3, 0)]


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("name", ["nansum", "nanmean", "nanstd", "nanvar"])
def test_without_nan(name, dtype):
    for shape in SHAPES:
        for share in (0, 0.1, 1):
            x = _with_gaps(shape, dtype, share)
            for axis, keep in itertools.product([None, *range(-1, len(shape))], (False, True)):
                _both(lambda: getattr(np, name)(x, axis=axis, keepdims=keep))
    x = _with_gaps((400, 300), dtype)
    if name in ("nanstd", "nanvar"):
        for ddof in (1, 2, 299, 300, 10**6):
            _both(lambda: getattr(np, name)(x, ddof=ddof))
            _both(lambda: getattr(np, name)(x, 1, ddof=ddof))
    for y in (x.T, x[::2], x[:, ::-1], np.asfortranarray(x)):
        _both(lambda: getattr(np, name)(y))
        _both(lambda: getattr(np, name)(y, axis=0))
    x[3, 4], x[5, 6] = np.inf, -np.inf
    _both(lambda: getattr(np, name)(x))
    _both(lambda: getattr(np, name)(x, axis=0))
    _both(lambda: getattr(np, name)(np.full((300, 300), -0.0, dtype), axis=0))
    _both(lambda: getattr(np, name)(np.full(3000, -0.0, dtype)))
    _both(lambda: getattr(np, name)(np.arange(5000)))
    _both(lambda: getattr(np, name)([1.0, np.nan]))


@pytest.mark.parametrize("dtype", ["f4", "f8", "f2", "i1", "u2", "i4", "i8", "u8", "?"])
def test_few_edges(dtype):
    r = np.random.default_rng(2)
    x = (r.normal(size=(300, 50)) * 3).astype(dtype)
    if np.dtype(dtype).kind == "f":
        x[r.random(x.shape) < 0.1] = np.nan
        x[0, :4] = np.inf, -np.inf, 0.0, -0.0
    for edges in ([0, 0.2, 0.5], [0.5], [3, 1, -1], [1, 1, 1], [0, 1, 2], [-np.inf, 0, np.inf], [0, np.nan], [1, 3, 2], [], list(range(40)), [-0.0, 0.0]):
        for right in (False, True):
            _both(lambda: np.digitize(x, edges, right))
        for kind in ("f8", "f4", "i8", "i2"):
            with np.errstate(all="ignore"):
                e = np.array(edges).astype(kind)
            for side in ("left", "right"):
                _both(lambda: np.searchsorted(e, x, side))
                _both(lambda: np.searchsorted(e, x[:, ::2], side))
    _both(lambda: np.searchsorted(np.array([2**53, 2**53 + 1]), np.arange(2**53 - 2000, 2**53 + 2000)))
    _both(lambda: np.searchsorted(np.array([1.0, 0.0]), x))


@pytest.mark.parametrize("dtype", ["f4", "f8", "i4", "c16"])
def test_nan_to_num(dtype):
    for shape in ((3,), (70_000,), (300, 400)):
        x = (np.random.default_rng(3).normal(size=shape) * 100).astype(dtype)
        if np.dtype(dtype).kind != "i":
            x.flat[:3] = np.nan, np.inf, -np.inf
        for y in (x, x[::-1], x.T):
            _both(lambda: np.nan_to_num(y))
            _both(lambda: np.nan_to_num(y, nan=3, posinf=1.5))
            _both(lambda: np.nan_to_num(y, True, 1.0, 2, -2.5))
            _both(lambda: np.nan_to_num(y, nan=1e300))
        z = x.copy()
        turbonum.install()
        assert np.nan_to_num(z, copy=False) is z
        turbonum.uninstall()


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i4", "i8", "f4", "f8"])
def test_histogram_with_range(dtype):
    x = (np.random.default_rng(4).normal(size=200_000) * 60).astype("i8").astype(dtype)
    for bins, span in itertools.product((1, 10, 256, 257), ((0, 256), (0.0, 255.0), (-5, 7.3), (10, 10), (0.5, 1e9), (5, 1), (0, np.nan), (np.float32(0), 3), None)):
        _both(lambda: np.histogram(x, bins, span))
        _both(lambda: np.histogram(x[:5000], bins, span))
        _both(lambda: np.histogram(np.zeros(5000, dtype), bins, span))
    if np.dtype(dtype).kind == "f":
        for odd in (np.nan, np.inf, -np.inf, 1e300):
            y = x[:9000] / 7
            with np.errstate(over="ignore"):
                y[[0, 77, 8999]] = odd
            for span in (None, (-3, 3), (0, 1e-300)):
                _both(lambda: np.histogram(y, 40, span))


def test_parts_written_with_a_result():
    r = np.random.default_rng(5)
    x, y = r.normal(size=(200, 300)), r.normal(size=(200, 300))

    def one():
        out = np.zeros((200, 300, 4))
        for i in range(4):
            out[:, :, i] = x * i + y / 3
        out[:, :, 1] = x > y  # another type
        out[..., 2] = x + y * 2
        return out

    def own():
        a = x.copy()
        a[:] = a * 2 + 1
        a[1:] = a[:-1] * 2 + a[1:]
        a[:, ::-1] = a * 0.5 + 1
        a[5:9, :] = x[5:9] * 3 + y[5:9]
        return a

    def spread():
        a = np.zeros((3, 200, 300))
        a[:] = x * 2 + y
        a[1] = x[0] * 2
        a[2] = x[:, :1] + y[:, :1] * 3
        return a

    def wrong():
        a = np.zeros((200, 299))
        a[:] = x * 2 + y

    def locked():
        a = np.zeros((200, 300))
        a.flags.writeable = False
        a[:] = x * 2 + y

    def warns():
        a = np.ones((200, 300))
        try:
            with np.errstate(divide="raise"):
                a[:] = x / (y * 0) + 1
        except FloatingPointError as error:
            return a, str(error)

    def whole():
        a = np.zeros((200, 300), int)
        a[:] = x * 2 + y
        return a

    for job in (one, own, spread, wrong, locked, warns, whole):
        _both(job)


@pytest.mark.parametrize("dtype", ["?", "u1", "i4", "f4", "f8", "c16", "M8[s]"])
def test_parts_filled(dtype):
    for value in (False, True, 3, 0, -1, 300, 2.5, np.nan, 1e300, 2**70, None, np.float64(2)):
        def job():
            x = np.zeros((1200, 700), dtype)
            x[::2, 1::3] = value
            x[5] = value
            x[:, 7] = value
            x[600:, ...] = value
            y = np.zeros(3_000_000, dtype)
            y[7::13] = value
            y[::-2] = value
            y[9:9] = value
            return x, y
        _both(job)


@pytest.mark.parametrize("dtype", ["f4", "f8", "i8", "c16", "?"])
def test_where_and_out(dtype):
    r = np.random.default_rng(6)
    for shape in ((400,), (300, 40), (90, 80, 2), (70, 1, 60), (400_000,), (700, 600), (5, 3), (300, 90, 3), (3, 900, 2)):
        x, y = ((r.normal(size=shape) * 5).round().astype(dtype) for _ in range(2))
        mask = r.random(shape) < 0.5
        masks = [mask, mask[..., :1], mask[:1], np.zeros(shape, bool), np.ones(shape, bool), mask.astype("i8"), True, mask.tolist() if mask.size < 1000 else True]
        for name in ("divide", "add", "multiply", "power", "maximum", "less"):
            f = getattr(np, name)
            for m in masks:
                def job():
                    out = np.full(shape, 7, bool if name == "less" else dtype)
                    a = f(x, y, out=out, where=m)
                    assert a is out
                    b = f(x, 2, where=m, out=(np.ones_like(out),))
                    c = f(x[..., :1], y, out=np.ones_like(out), where=m)
                    d = np.asfortranarray(out)
                    return out, b, c, f(x, y, out=d, where=m)
                _both(job)
        def own():
            z = x.copy()
            np.add(z, z, out=z, where=mask)
            np.add(z[::-1], z, out=z, where=mask)
            return z, np.sqrt(np.abs(x), out=np.zeros(shape), where=mask), np.log(np.abs(x) * 0.0, out=np.zeros(shape), where=mask)
        _both(own)
        def raises():
            with np.errstate(divide="raise"):
                return np.divide(x, x * 0, out=np.zeros(shape), where=mask)
        _both(raises)


def test_spread_over_a_part():
    def job():
        x = np.zeros((3, 500, 400))
        x[0] = np.arange(400.0)
        x[1] = np.arange(500.0)[:, None]
        x[:, :, 5] = np.arange(500.0)
        x[2] = np.arange(400)
        x[..., ::-1] = x[0] + 1
        return x
    _both(job)
