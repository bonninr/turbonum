"""Operations on whole arrays: values, type, layout, warnings and errors are those of numpy."""
import warnings

import numpy as np
import pytest
from numpy._core import umath

import turbonum
from turbonum import _core

KINDS = "?bBhHiIlLqQfdFD"
NUMBERS = [2, 3.5, True, 0, -1, 300, 2.0, 1e300, 1j]


@pytest.fixture(autouse=True)
def _plain():
    threads = turbonum.threads()
    turbonum.uninstall()
    turbonum.set_threads(max(threads, 4))
    yield
    turbonum.uninstall()
    turbonum.set_threads(threads)


def lay(r, shape, dtype, kind=None):
    """Random values in one of the ways an array lies in memory."""
    kind = r.integers(8) if kind is None else kind
    big = [s + 2 for s in shape] if kind == 1 else [s * 2 for s in shape] if kind == 2 else shape
    dtype = np.dtype(dtype)
    x = r.normal(0, 3, big) if r.random() < 0.7 else r.integers(-5, 6, big).astype(float)
    if dtype.kind in "fc" and r.random() < 0.3:
        x = np.where(r.random(big) < 0.02, r.choice([np.nan, np.inf, -np.inf, 0.0, -0.0, 1e300, 1e-310], big), x)
    if dtype.kind == "c":
        x = x + 1j * r.normal(size=big)
    with np.errstate(all="ignore"):
        x = (np.abs(x) if dtype.kind in "bu" else x).astype(dtype)
    if kind == 1:
        x = x[tuple(slice(1, -1) for _ in shape)]
    elif kind == 2:
        x = x[tuple(slice(None, None, 2) for _ in shape)]
    elif kind == 3:
        x = np.asfortranarray(x)
    elif kind == 4:
        x = x[::-1]
    elif kind == 5 and len(shape) > 1:
        x = np.ascontiguousarray(x.swapaxes(0, -1)).swapaxes(0, -1)
    elif kind == 6 and len(shape) > 1:
        x = x.swapaxes(0, 1).copy().swapaxes(0, 1)[:, ::-1]
    elif kind == 7:
        x = x.view(x.dtype.newbyteorder("S")).byteswap() if dtype.itemsize > 1 else x
    return x


def outcome(f, *args, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            value = f(*args, **options)
        except Exception as error:
            value = (type(error), str(error))
    return value, sorted(str(w.message) for w in seen)


def assert_same(a, b, about):
    assert a[1] == b[1], about
    a, b = a[0], b[0]
    if isinstance(a, tuple):
        assert a == b, about
        return
    assert type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape, about
    assert a.strides == b.strides and a.flags.c_contiguous == b.flags.c_contiguous, about
    assert a.tobytes() == b.tobytes(), about


def both(f, args, about, **options):
    one = outcome(f, *args, **options)
    turbonum.install()
    two = outcome(f, *args, **options)
    turbonum.uninstall()
    assert_same(one, two, about)


@pytest.mark.parametrize("seed", range(24))
def test_any_operation(seed):
    r = np.random.default_rng(seed)
    names, taken = sorted(turbonum.UFUNCS), _core.whole_calls()[0]
    for _ in range(40):
        name = names[r.integers(len(names))]
        f, axes = getattr(umath, name), int(r.integers(1, 5))
        shape = [max(1, int(s)) for s in np.exp(r.dirichlet(np.ones(axes)) * np.log(2 ** r.uniform(14, 18)))]
        kind, args = r.choice(list(KINDS)), []
        for i in range(f.nin):
            how, own = r.random(), kind if r.random() < 0.6 else r.choice(list(KINDS))
            if i and how < 0.15:
                args.append(NUMBERS[r.integers(len(NUMBERS))])
            elif i and how < 0.25:
                args.append(np.dtype(own).type(2))
            elif how < 0.45:
                part = [s if r.random() < 0.6 else 1 for s in shape]
                args.append(lay(r, part[r.integers(axes) :], own))
            else:
                args.append(lay(r, shape, own))
        about = name, [(a.dtype, a.shape, a.strides) if isinstance(a, np.ndarray) else a for a in args]
        options = {"dtype": "f8"} if r.random() < 0.05 else {"order": "C"} if r.random() < 0.05 else {}
        with np.errstate(all=r.choice(["warn", "ignore", "raise"], p=[0.7, 0.2, 0.1])):
            both(f, args, about, **options)
    assert _core.whole_calls()[0] > taken


@pytest.mark.parametrize("kind", range(7))
@pytest.mark.parametrize("name", ["add", "multiply", "hypot", "greater", "maximum"])
def test_in_place(name, kind):
    r = np.random.default_rng(kind)
    f = getattr(umath, name)
    base, y = lay(r, [300, 400], "f8", kind), lay(r, [300, 400], "f8")
    results = []
    for installed in (False, True):
        whole = np.zeros((302, 402)) if name != "greater" else np.zeros((302, 402), bool)
        x = whole[1:-1, 1:-1]
        if name != "greater":
            x[...] = base
            args = (x, y)
        else:
            args = (base, y)
        if installed:
            turbonum.install()
        value = f(*args, out=x)
        assert value is x
        f(*args, x)
        turbonum.uninstall()
        results.append(whole.tobytes())
    assert results[0] == results[1]


def test_outputs_that_overlap():
    r = np.random.default_rng(1)
    start = r.normal(size=(500, 500))
    moves = [
        lambda a: np.add(a[1:], a[:-1], out=a[1:]),
        lambda a: np.add(a[:, 1:], 1, out=a[:, :-1]),
        lambda a: np.multiply(a, a.T, out=a),
        lambda a: np.add(a[0], a, out=a),
        lambda a: np.add(a[:, :1], a, out=a),
        lambda a: np.exp(a[::-1], out=a),
        lambda a: np.add(a, 1, out=a[::-1]),
    ]
    for move in moves:
        a, b = start.copy(), start.copy()
        with np.errstate(all="ignore"):
            move(a)
            turbonum.install()
            move(b)
            turbonum.uninstall()
        assert a.tobytes() == b.tobytes()


def test_what_goes_on_to_numpy():
    class Own(np.ndarray):
        pass

    class Answers:
        __array_ufunc__ = None

        def __radd__(self, other):
            return "mine"

    x = np.arange(250_000.0).reshape(500, 500)[:, :-1]
    masked = np.ma.masked_greater(x, 5)
    turbonum.install()
    assert type(x.view(Own) + 1) is Own
    assert x + Answers() == "mine"
    assert (masked + 1).mask[1].all()
    assert (x.astype(object) + 1).dtype == object
    assert (x + np.float32(1)).dtype == np.float64
    assert (x.astype("f4") + 1.5).dtype == np.float32
    assert np.add(x, 1, where=x > 5, out=np.zeros_like(x))[0, 0] == 0
    with pytest.raises(ValueError, match="broadcast"):
        x + np.ones((500, 500))
    with pytest.raises(OverflowError):
        x.astype("i1") + 1000
    with pytest.raises(TypeError):
        np.add(x, 1, x, x, x)
    read_only = x.copy()
    read_only.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        np.add(x, 1, out=read_only)


def test_no_result_is_shared():
    x = np.arange(1_000_000.0).reshape(1000, 1000)
    turbonum.install()
    a, b = x[:, 1:] + 1, x[:, 1:] + 1
    assert a.flags.owndata and a.flags.writeable and not np.shares_memory(a, b)


REDUCTIONS = {
    "sum": np.sum,
    "mean": np.mean,
    "max": np.max,
    "min": np.min,
    "prod": np.prod,
    "any": np.any,
    "all": np.all,
    "std": np.std,
    "ptp": np.ptp,
    "add.reduce": np.add.reduce,
    "logical_or.reduce": np.logical_or.reduce,
    "method sum": lambda x, **options: x.sum(**options),
    "method mean": lambda x, **options: x.mean(**options),
}


@pytest.mark.parametrize("seed", range(24))
def test_any_reduction(seed):
    r = np.random.default_rng(seed)
    names, taken = sorted(REDUCTIONS), _core.reductions()
    for _ in range(80):
        name, axes = names[r.integers(len(names))], int(r.integers(1, 6))
        shape = [max(1, int(s)) for s in np.exp(r.dirichlet(np.ones(axes) * 0.7) * np.log(2 ** r.uniform(9, 19)))]
        x = lay(r, shape, r.choice(list(KINDS) + ["f", "d"] * 6 + ["?"] * 2))
        how, options = r.random(), {}
        if how < 0.35:
            options["axis"] = None
        elif how < 0.75:
            options["axis"] = int(r.integers(-axes, axes))
        else:
            options["axis"] = tuple(int(v) for v in r.permutation(axes)[: r.integers(1, axes + 1)])
        if r.random() < 0.25:
            options["keepdims"] = bool(r.random() < 0.8)
        if r.random() < 0.1 and name in ("sum", "mean", "prod", "add.reduce", "method sum"):
            options["dtype"] = r.choice(["f8", "f4", "i8", "i4"])
        if r.random() < 0.05 and name in ("sum", "max", "min", "method sum"):
            options["initial"] = 3
        with np.errstate(all=r.choice(["warn", "ignore", "raise"], p=[0.7, 0.2, 0.1])):
            both(REDUCTIONS[name], [x], (name, options, x.dtype, x.shape, x.strides), **options)
    assert _core.reductions() > taken


def test_reductions_that_go_on_to_numpy():
    x = np.arange(100_000.0).reshape(100, 1000)
    turbonum.install()
    out = np.zeros(1000)
    assert x.sum(axis=0, out=out) is out and out[1] == x[:, 1].sum()
    assert np.sum(x, where=x < 3) == 3
    assert np.add.reduce(x, 0, None, None, True).shape == (1, 1000)
    assert np.add.reduce(x).shape == (1000,)
    assert np.add.reduce(array=x, axis=1).shape == (100,)
    assert type(x.sum()) is np.float64 and type(x.astype("f4").max()) is np.float32
    with pytest.raises(np.exceptions.AxisError):
        x.sum(axis=2)
    with pytest.raises(ValueError, match="duplicate"):
        x.sum(axis=(0, 0))
    with pytest.raises(TypeError):
        np.add.reduce()
    with pytest.raises(TypeError):
        np.add.reduce(x, nothing=1)
    bound = np.add.reduce
    turbonum.uninstall()
    assert bound(x, None) == x.sum() and np.add.reduce(x, None) == x.sum()


def _shape(r, low, high, most=4):
    n = int(r.integers(1, most + 1))
    return [max(1, int(s)) for s in np.exp(r.dirichlet(np.ones(n) * 0.8) * np.log(2 ** r.uniform(low, high)))]


def _masked(r, x, share):
    mask = r.random(x.shape) < share
    mask = np.asfortranarray(mask) if r.random() < 0.2 else mask
    value = [0, 1, -1, 2.5, 300, 1e40, np.nan, True, np.float32(3), np.int64(-7), 1j][r.integers(11)]

    def put(a):
        b = a.copy(order="K")
        b[mask] = value
        return b

    def double(a):
        b = a.copy()
        b[mask] = b[mask] * 2
        return b

    rows = mask.reshape(len(x), -1)[:, 0]
    return [("mask", lambda a: a[mask]), ("rows", lambda a: a[rows]), (("put", value), put), ("double", double)][r.integers(4)]


def _places(r, x, share):
    kind, n = r.choice(list("bBhHiIlLqQ")), len(x)
    low, high = 0 if kind in "BHILQ" else -min(n, 120), min(n, np.iinfo(kind).max) + (r.random() < 0.08)
    places = r.integers(low, high, _shape(r, *((8, 17) if x.size // n < 50 else (2, 6)), 3)).astype(kind)
    return ("places", kind, places.shape), lambda a: a[places]


def _astype(r, x, share):
    kind = r.choice(list(KINDS))
    return ("astype", kind), (lambda a: a.astype(kind)) if share < 0.5 else (lambda a: a.astype(np.dtype(kind), copy=False))


def _along(r, x, share):
    axis = None if r.random() < 0.2 else int(r.integers(-x.ndim, x.ndim))
    name = r.choice(["argmin", "argmax", "cumsum", "cumprod"])
    f = getattr(np.maximum if share < 0.5 else np.minimum, "accumulate")
    calls = [lambda a: getattr(np, name)(a, axis=axis), lambda a: getattr(a, name)(axis), lambda a: f(a, axis=axis or 0)]
    which = r.integers(3)
    return (name, which, axis), calls[which]


def _roll(r, x, share):
    if share < 0.5:
        shift, axis = int(r.integers(-99_999, 99_999)), None if share < 0.2 else int(r.integers(-x.ndim, x.ndim))
    else:
        shift, axis = tuple(r.integers(-50, 50, x.ndim).tolist()), tuple(r.permutation(x.ndim).tolist())
    return ("roll", shift, axis), lambda a: np.roll(a, shift, axis)


@pytest.mark.parametrize("make", [_masked, _places, _astype, _along, _roll])
@pytest.mark.parametrize("seed", range(6))
def test_any_method(seed, make):
    r = np.random.default_rng(seed)
    taken = _core.indexed() + _core.methods_taken()
    for i in range(80):
        if i >= 20 and _core.indexed() + _core.methods_taken() > taken:
            break
        x = lay(r, _shape(r, 18, 21) if make in (_astype, _along, _roll) else _shape(r, 12, 18), r.choice(list(KINDS) + ["f", "d", "B", "i"] * 2))
        what, call = make(r, x, r.choice([0, 0.001, 0.03, 0.5, 0.97, 1]))
        with np.errstate(all=r.choice(["warn", "ignore", "raise"], p=[0.7, 0.2, 0.1])):
            both(call, [x], (what, x.dtype, x.shape, x.strides))
    assert _core.indexed() + _core.methods_taken() > taken


def test_booleans_of_other_bytes():
    x = np.tile(np.array([2, 0, 1, 255], "u1"), 300_000).reshape(1000, 1200).view(bool)
    for call in (lambda: x.sum(), lambda: x.sum(axis=0), lambda: x.astype("i4"), lambda: x.cumsum(axis=1), lambda: x[x], lambda: x.argmin(axis=1)):
        expected = call()
        turbonum.install()
        found = call()
        turbonum.uninstall()
        assert expected.tobytes() == found.tobytes()


@pytest.mark.parametrize("seed", range(8))
def test_counting(seed):
    r = np.random.default_rng(seed)
    for _ in range(12):
        n = int(2 ** r.uniform(16, 20))
        kind = r.choice(list("fdfdbBhHiIlL"))
        x = lay(r, [n], kind, 0)
        if r.random() < 0.5:
            x = np.nan_to_num(np.round(x.astype("f8"), 1), posinf=9, neginf=-9).astype(kind)  # many on the edges of bins
        bins, limits = int(r.choice([1, 2, 10, 50, 256, 5000])), None if r.random() < 0.6 else (-1.5, 2) if r.random() < 0.8 else (0, 3)
        for call in (
            lambda a: np.histogram(a, bins, limits)[0],
            lambda a: np.histogram(a, bins, limits)[1],
            lambda a: np.bincount(a),
            lambda a: np.bincount(np.abs(a), minlength=300),
        ):
            both(call, [x], (kind, n, bins, limits))


@pytest.mark.parametrize("seed", range(8))
def test_lexsort(seed):
    r = np.random.default_rng(seed)
    for _ in range(6):
        n = int(2 ** r.uniform(16, 19))
        keys = []
        for _ in range(int(r.integers(2, 5))):
            kind = r.choice(list("bBhHiIlL"))
            info = np.iinfo(kind)
            wide = r.random() < 0.3
            low, high = (info.min, info.max) if wide else (max(info.min, -9), min(info.max, int(r.choice([1, 5, 99, 100_000]))))
            keys.append(r.integers(low, high, n, endpoint=True, dtype=kind))
        if r.random() < 0.2:
            keys[0] = keys[0].astype("f8")
        both(np.lexsort, [tuple(keys)], [k.dtype for k in keys])
        both(lambda k: np.lexsort(k, axis=0), [list(keys)], [k.dtype for k in keys])
