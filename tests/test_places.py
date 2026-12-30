"""Writes and reads at places, ufunc.at and outer, columns sorted, texts told
apart, arrays woven together, transforms of many lines: the same as numpy."""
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
    assert type(a) is type(b), (a, b)
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    elif isinstance(a, Exception):
        assert str(a) == str(b)
    elif a is not None:
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides and a.tobytes() == b.tobytes()


def _run(job):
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


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "i4", "u1", "c16"])
def test_at(dtype):
    r = np.random.default_rng(1)
    i, j = r.integers(-50, 50, 3000), r.integers(0, 70, 3000)
    v = (r.normal(size=3000) * 50).astype(dtype)
    for name, value in itertools.product(("add", "subtract", "maximum"), (1, 1.5, True, v, v[:1], v.astype("f8"), np.float32(2), 2**60)):
        f = getattr(np, name)

        def one():
            x = np.zeros((50, 70), dtype)
            f.at(x, (i, j), value)
            y = np.zeros(50, dtype)
            f.at(y, i, value)
            f.at(y, (i.reshape(50, 60),), value if np.ndim(value) == 0 else v.reshape(50, 60))
            z = np.zeros((70, 50), dtype).T[:, ::-1]
            f.at(z, (i, j), value)
            f.at(x, i[:50], 1)
            f.at(x, (i, j.astype("i4")), value)
            return x, y, z

        _both(one)

    def own():
        x = np.arange(200, dtype="i8")
        np.add.at(x, x[::-1].copy(), x)
        np.add.at(x[:100], x[:100] % 100, 1)
        return x

    def wrong(k):
        def job():
            x = np.zeros((50, 70), dtype)
            try:
                np.add.at(x, (np.r_[i, k], np.r_[j, 0]), 1)
            except IndexError as error:
                return x, str(error)
            return x
        return job

    def huge():
        x = np.full(100, 1e308)
        np.add.at(x, i % 100, 1e308)
        return x

    def quiet():
        x = np.zeros(100)
        with np.errstate(all="raise"):
            np.add.at(x, i % 100, np.where(i > 40, np.inf, -np.inf))

    for job in (own, wrong(50), wrong(-51), wrong(-50), huge, quiet):
        _both(job)


def test_outer():
    r = np.random.default_rng(2)
    for a, b in itertools.product((r.normal(size=600), r.normal(size=(30, 40)), np.asfortranarray(r.normal(size=(30, 40))), r.integers(0, 9, 500), np.arange(3.0), 2.5), repeat=2):
        for name in ("subtract", "add", "multiply", "less", "hypot", "divide"):
            _both(lambda: getattr(np, name).outer(a, b))
    _both(lambda: np.add.outer(np.arange(600), np.arange(600), dtype="f4"))
    _both(lambda: np.divide.outer(np.arange(600), np.arange(600)))
    _both(lambda: np.sqrt.outer(np.arange(600), np.arange(600)))
    _both(lambda: np.add.outer(np.arange(600)))


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u2", "?", "c16"])
def test_along(dtype):
    r = np.random.default_rng(3)
    for shape in ((5000, 40), (40, 5000), (300_000,), (30, 40, 50), (3, 4), (1, 7), (0, 3)):
        x = (r.normal(size=shape) * 100).astype(dtype)
        for axis in range(-len(shape), len(shape)):
            many = list(shape)
            many[axis] = 9
            for n in (tuple(many), shape):
                i = r.integers(-shape[axis], shape[axis], n) if shape[axis] else np.zeros(n, int)
                thin = [1 if k > axis % len(shape) else m for k, m in enumerate(n)]
                ends = [m if k > axis % len(shape) else 1 for k, m in enumerate(n)]
                _both(lambda: np.take_along_axis(x, i, axis))
                _both(lambda: np.take_along_axis(x.T, i.T, axis))
                for v in (3, 2.5, r.normal(size=n).astype(dtype), r.normal(size=thin).astype(dtype), r.normal(size=ends).astype(dtype), r.normal(size=n)):
                    def put():
                        y = x.copy()
                        np.put_along_axis(y, i, v, axis)
                        return y
                    _both(put)
        bad = np.full(many, shape[-1])
        _both(lambda: np.take_along_axis(x, bad, -1))
        _both(lambda: np.put_along_axis(x.copy(), bad, 1, -1))
    y = np.arange(12).reshape(3, 4)
    _both(lambda: np.take_along_axis(y, np.zeros((3, 1), int), 5))
    _both(lambda: np.take_along_axis(y, np.zeros((1, 4), int), 1))
    _both(lambda: np.take_along_axis(y, np.arange(12), None))
    y.flags.writeable = False
    _both(lambda: np.put_along_axis(y, np.zeros((3, 4), int), 1, 1))


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u1", "?"])
def test_columns_in_order(dtype):
    r = np.random.default_rng(4)
    x = (r.normal(size=(9000, 30)) * 20).astype("i8").astype(dtype)
    if np.dtype(dtype).kind == "f":
        x[r.random(x.shape) < 0.05] = np.nan
        x[r.random(x.shape) < 0.05] = -0.0
    for kind, y in itertools.product((None, "stable", "heapsort", "mergesort"), (x, x.T, x[:, :1], x[::2], np.asfortranarray(x), x.reshape(30, 9000))):
        for axis in (0, 1, -2):
            # On ARM numpy's default sort and heapsort leave zeros of both signs in an order that varies.
            zeros = np.dtype(dtype).kind == "f" and kind in (None, "heapsort") and not turbonum.kernels.X86
            _both(lambda: np.sort(y, axis, kind) + 0.0 if zeros else np.sort(y, axis, kind))
            _both(lambda: np.argsort(y, axis=axis, kind=kind))


@pytest.mark.parametrize("dtype", ["U5", "S5", "U1", "S16", "U7"])
def test_texts(dtype):
    r = np.random.default_rng(5)
    kinds = np.array(["", "a", "b", "ab", "abc", "\xe4", "\u20ac", "\U0001f600", "Z", "zz", "a\x00b", "abcde", "abcdf"])
    if dtype[0] == "S":
        kinds = np.array([k.encode("utf-8") for k in kinds.tolist()])
    few = kinds.astype(dtype)[r.integers(0, len(kinds), 90_000)]
    many = r.integers(0, 60_000, 90_000).astype("U7").astype(dtype)
    for x in (few, many, few.reshape(300, 300), few[::2], many.reshape(300, 300).T, few[:70_000].astype(few.dtype.newbyteorder()), np.repeat(few[:1], 70_000)):
        for flags in itertools.product((False, True), repeat=3):
            _both(lambda: np.unique(x, *flags))
        _both(lambda: np.unique(x[:3000], return_counts=True))
    _both(lambda: np.unique(few.reshape(300, 300), axis=0, return_counts=True))


def test_chosen_again_and_again():
    r = np.random.default_rng(8)
    pick = r.random((256, 300)) < 0.5
    for shape in ((256, 300), (3, 256, 300), (2, 5, 256, 300), (300, 256, 300), (256, 1), (300,), (2, 1, 300), (1, 256, 300)):
        for dtype in ("f8", "f4", "i2", "c16"):
            x, y = ((r.normal(size=shape) * 99).astype(dtype) for _ in range(2))
            for a, b in ((x, y), (x, 1), (-2, y), (x, y[..., :1]), (x.astype("f4"), y), (x, y[0]), (x[::-1], y)):
                _both(lambda: np.where(pick, a, b))
                _both(lambda: np.where(pick[::-1], a, b))


def test_pairs_written():
    r = np.random.default_rng(9)
    x = r.normal(size=(20_000, 10))
    rows, y = np.arange(20_000), r.integers(0, 10, 20_000)

    def job(i, j):
        def run():
            a = x.copy()
            b = a[i, j]
            a[i, j] -= 1
            a[i, j] = b * 2 + np.arange(len(i))
            a.T[j, i] = b
            return a, b
        return run

    late = rows.copy()
    late[-1] = 20_000
    for i, j in ((rows, y), (rows[::-1].copy(), y), (r.integers(0, 50, 20_000), y), (rows, y - 10), (late, y), (rows, y + 1), (rows - 1, y), (np.arange(100, 5000), y[:4900])):
        _both(job(i, j))


def test_woven():
    r = np.random.default_rng(6)
    for dtype in ("u1", "f4", "f8", "c16"):
        for shape in ((90_000,), (300, 400), (300, 400, 3), (70, 1)):
            a, b, c = ((r.normal(size=shape) * 99).astype(dtype) for _ in range(3))
            for f in (np.dstack, np.column_stack, np.hstack, np.vstack, lambda v: np.stack(v, -1), lambda v: np.stack(v, 1), lambda v: np.concatenate(v, -1)):
                _both(lambda: f((a, b)))
                _both(lambda: f((a, b, c, a)))
                _both(lambda: f((a[::-1], b)))
                _both(lambda: f((a, b.astype("f8"))))


@pytest.mark.parametrize("dtype", ["f8", "f4", "c16", "c8", "i4"])
def test_transforms(dtype):
    r = np.random.default_rng(7)
    for shape in ((400, 512), (513, 401), (7, 30_000), (20, 30, 256), (3, 256, 300)):
        x = (r.normal(size=shape) * 100).astype(dtype)
        for name in ("fft", "ifft", "rfft", "irfft", "hfft", "ihfft"):
            f = getattr(np.fft, name)
            for axis in range(-len(shape), len(shape)):
                _both(lambda: f(x, axis=axis))
                _both(lambda: f(x, 100, axis, "ortho"))
            _both(lambda: f(x, 1000, norm="forward"))
            _both(lambda: f(x.T))
            _both(lambda: f(x, 0))
        for name in ("fft2", "ifft2", "rfft2", "fftn"):
            _both(lambda: getattr(np.fft, name)(x))


def test_days_to_months_and_years():
    r = np.random.default_rng(10)
    days = np.arange(-800_000, 800_000)
    some = r.integers(-900_000_000, 900_000_000, 50_000)
    gaps = r.integers(-50_000, 50_000, 50_000)
    gaps[r.random(50_000) < 0.1] = np.iinfo("i8").min
    far = gaps.copy()
    far[-1] = 5_000_000_000
    for x in (days, days[::-1].copy(), some, np.sort(some), gaps, far, gaps.reshape(100, 500), np.asfortranarray(gaps.reshape(100, 500)), gaps[::2], days[:300], days[:3], days[:0]):
        d = x.astype("datetime64[D]")
        for unit in ("M", "Y", "D", "W", "h", "2M"):
            _both(lambda: d.astype(f"datetime64[{unit}]"))
            _both(lambda: d.astype(np.dtype(f"datetime64[{unit}]"), copy=False))
        _both(lambda: d.astype("datetime64[M]").astype("datetime64[Y]"))
        _both(lambda: d.astype("datetime64[2D]").astype("datetime64[M]"))
        _both(lambda: d.astype(">M8[D]").astype("datetime64[M]"))
        _both(lambda: x.astype("timedelta64[D]").astype("timedelta64[W]"))


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u4", "i4", "i8", "u8", "?", "f8", "M8[D]", ">i4"])
def test_few_kinds_of_numbers(dtype):
    r = np.random.default_rng(11)
    for n in (0, 1, 255, 256, 257, 5000, 70_000):
        for top in (1, 100, 2**40):
            x = r.integers(-top, top, n).astype("u8" if dtype == "u8" else "i8").astype(dtype)
            for v in (x, x[::-1], x[: n // 4 * 4].reshape(4, -1), x[: n // 4 * 4].reshape(4, -1).T):
                _both(lambda: np.unique(v))
                _both(lambda: np.unique(v, axis=0))
                _both(lambda: np.unique(v, False, True))
                _both(lambda: np.unique(v, sorted=True))
                _both(lambda: np.unique_values(v))


def test_few_kinds_of_odd_numbers():
    r = np.random.default_rng(12)
    odd = np.array([0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, 1.5, -1.5, 5e-324])
    if not turbonum.kernels.X86:  # numpy's sort leaves these in an order that varies
        odd[[1, 3]] = odd[[0, 2]]
    for dtype in ("f8", "f4", "f2", "c16"):
        for n in (1, 2, 9, 40, 3000):
            for some in (odd, odd[[0, 1, 4, 6]], odd[:2], odd[2:3]):
                x = r.choice(some, n).astype(dtype)
                _both(lambda: np.unique(x))
                _both(lambda: np.unique(x, equal_nan=False))
                _both(lambda: np.unique(x.reshape(-1, 1)))
    _both(lambda: np.unique(np.array(3)))
    _both(lambda: np.unique(np.array(3.5)))
    _both(lambda: np.unique([3, 1, 3]))
    _both(lambda: np.unique(np.arange(12).reshape(3, 4).T))
