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
