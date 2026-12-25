"""Random expressions: results, warnings, errors and operands as in numpy.

Results that go straight into the next operation are held back and computed in
one pass, so what counts here is how operations follow each other.
"""
import sys
import warnings

import numpy as np
import pytest

import turbonum
from turbonum import _core

r = np.random.default_rng(0)


def pick(*a): return a[int(r.integers(len(a)))]
KINDS = "ddddffffilBbhHqQIL?FD"
def shape():
    while True:
        n = int(r.integers(1, 5)); s = [int(pick(1, 2, 3, 4, 7, 30, 100, 257, 1000, 3000, 20000)) for _ in range(n)]
        if 9000 < np.prod(s) < 400000: return s
def array(s, kind):
    s = list(s)
    if r.random() < .3:
        s = [1 if r.random() < .4 else k for k in s]
        while len(s) > 1 and r.random() < .3: s = s[1:]
    gaps = [int(pick(1, 1, 1, 2)) for _ in s]
    full = [k * g + int(pick(0, 0, 1)) for k, g in zip(s, gaps)]
    if kind == "?": a = r.integers(0, 2, full).astype(bool)
    elif kind in "FD": a = (r.normal(0, 2, full) + 1j * r.normal(0, 2, full)).astype(kind)
    elif kind in "fd":
        a = r.normal(0, 3, full).astype(kind)
        if r.random() < .3: a = np.round(a)
        if r.random() < .25: a.ravel()[r.integers(0, a.size, 5)] = [np.nan, np.inf, -np.inf, 1e38, -0.0]
    else: a = r.integers(0 if kind in "BHQIL" else -100, 100, full).astype(kind)
    a = a[tuple(slice(0, k * g, g) for k, g in zip(s, gaps))]
    m = r.random()
    if m < .06: a = a[..., ::-1]
    elif m < .1: a = np.asfortranarray(a)
    return a
def leaf(names):
    x = r.random()
    if x < .62: return pick(*names)
    if x < .72: return pick("2", "3", "0.5", "-1", "1e30", "2.0", "1", "0", "300", "1j", "g", "s", "o.c", "o.s")
    if x < .8: return "o." + pick("x", "y")
    if x < .86: return pick(*names) + pick("[...]", "[:]", "[0:]", "[..., :]")
    if x < .9: return pick(*names) + ".real"
    return pick("G", "np.pi", pick(*names))
BIN = ["+", "-", "*", "/", "//", "%", "**", "&", "|", "^", ">", "<=", "==", "!=", "<<", ">>"] + ["+", "-", "*", "/"] * 5
UN = "exp log sqrt sin cos tanh abs absolute square negative floor isnan rint sign log1p arctan hypot maximum minimum power add multiply greater logical_and logical_not clip where".split()
def expr(names, depth):
    if depth == 0 or r.random() < .12: return leaf(names)
    x = r.random()
    if x < .06:
        return f"{pick(*names)}.astype({pick('np.float64', 'np.float32', 'float', 'np.int64', 'np.complex128', 'bool', 'np.uint8')})"
    if x < .7:
        op = pick(*BIN); return f"({expr(names, depth - 1)} {op} {expr(names, depth - 1) if op != '**' or r.random() < .2 else pick('2', '2', '0.5', '-1', '3', '0', '2.5')})"
    if x < .78: return f"({pick('-', '-', '~')}{expr(names, depth - 1)})"
    f = pick(*UN)
    if f == "abs": return f"abs({expr(names, depth - 1)})"
    n = 2 if f in "hypot maximum minimum power add multiply greater logical_and".split() else 3 if f in ("clip", "where") else 1
    return f"np.{f}({', '.join(expr(names, depth - 1) for _ in range(n))})"
class O: pass
def make():
    s = shape(); names = list("abcde")
    env = {k: array(s, pick(*KINDS)) for k in names}
    if r.random() < .5:
        kind = pick("d", "f")
        for k in names: env[k] = array(s, kind)
    G = array(s, pick(*KINDS)); o = O(); o.x = array(s, pick(*KINDS)); o.y = array(s, "d"); o.c = 1.5; o.s = np.float32(2.5)
    e = expr(names, int(r.integers(1, 5)))
    x = r.random()
    if x < .12: e = f"{e}.{pick('sum', 'mean', 'max', 'min', 'any', 'all')}({pick('', 'axis=0', '0', 'axis=-1', '-1', 'axis=None', 'axis=0, keepdims=True')})" if e[0] == "(" else e
    y = r.random(); args = ", ".join(names)
    if y < .55: src = f"def f({args}, g, s, o):\n    return {e}\n"
    elif y < .75: src = f"def f({args}, g, s, o):\n    q = {pick(*names)}.copy()\n    q{pick('', '[...]', '[1:]')} {pick('+=', '-=', '*=', '/=', '=')} {e}\n    return q\n"
    elif y < .85: src = f"def f({args}, g, s, o):\n    def h():\n        return {e}\n    return h()\n"
    elif y < .92: src = f"def f({args}, g, s, o):\n    def h():\n        for i in range(2):\n            try:\n                yield {e}\n            finally:\n                pass\n    return list(h())[1]\n"
    else: src = f"def f({args}, g, s, o):\n    t = ({e}, 1)\n    u = {e}\n    return u if t[1] else {leaf(names)}\n"
    space = {"np": np, "G": G}
    exec(compile(src, "<expr>", "exec"), space)
    return src, space["f"], [env[k] for k in names] + [float(pick(1.5, -2.0, 1e-3)), pick(np.float64(2), np.float32(3), np.int64(3), np.uint8(7), np.bool_(True), np.array(2.0), np.array([3])), o]
def run(f, args, mode, level):
    with warnings.catch_warnings(record=True) as w, np.errstate(all=mode):
        warnings.simplefilter(level)
        try: got = f(*args)
        except Exception as e: got = (type(e), str(e)); e.__traceback__ = None
    return got, [(str(m.message), m.lineno, m.filename, m.category) for m in w]
def same(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, tuple): return a == b
    if isinstance(a, np.ndarray): return a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides and a.tobytes() == b.tobytes() and a.flags.owndata == b.flags.owndata and a.flags.writeable == b.flags.writeable
    return np.asarray(a).tobytes() == np.asarray(b).tobytes() and np.asarray(a).dtype == np.asarray(b).dtype


@pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="nothing is held back in this version of Python")
@pytest.mark.parametrize("seed", range(12))
def test_expressions(seed):
    global r
    r = np.random.default_rng(seed)
    batch = []
    for _ in range(40):
        src, f, args = make()
        mode, level = pick("warn", "warn", "warn", "ignore", "raise"), pick("always", "always", "always", "error", "default")
        before = [a.tobytes() for a in args[:5]]
        batch.append((src, f, args, mode, level, before, run(f, args, mode, level)))
    turbonum.install()
    try:
        ran = _core.chained()[1]
        for src, f, args, mode, level, before, want in batch:
            for _ in range(2):  # with what is known from the first time as well
                got = run(f, args, mode, level)
                assert same(want[0], got[0]), src
                assert want[1] == got[1], src
                assert before == [a.tobytes() for a in args[:5]], src
        assert _core.chained()[1] > ran
    finally:
        turbonum.uninstall()


def test_docs_of_methods():
    want = [getattr(np.ndarray, name).__doc__ for name in ("sum", "mean", "astype")]
    turbonum.install()
    try:
        assert [getattr(np.ndarray, name).__doc__ for name in ("sum", "mean", "astype")] == want
    finally:
        turbonum.uninstall()


@pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="nothing is held back in this version of Python")
@pytest.mark.parametrize("kind", "fdFD")
@pytest.mark.parametrize("n", (16_384, 40_000, 70_000))
def test_results_written_over(n, kind):
    """numpy writes a * (b + c) over the sum, as (b + c) * a: the last bits of
    complex products and the NaN that is kept show it."""
    r = np.random.default_rng(n)

    def some():
        x = r.normal(size=n) + (1j * r.normal(size=n) if kind in "FD" else 0)
        x[:: int(r.integers(5, 9))] = np.array([0x7FF8000000000000 | int(r.integers(1, 99)) << 32], np.uint64).view(float)[0]
        return x.astype(kind)

    a, b, c = some(), some(), some()
    f, d, wide, one = a.real.astype("f"), a.real.astype("d"), some()[None], some()[:1]
    codes = """a * (b + c)|a + (b * c)|(a + b) * (b + c)|(a - b) + (b * c)|a * (b * (c * (a - b)))|2.0 * (a * b)|2 * (a + b)|1j * (a * b)|f * (b * c)|d * (b * c)|(f + 1) * (b * c)|(b * c) * d
        |one * (b * c)|wide * (b * c)|np.float32(2) * (b * c)|np.float64(2) * (b * c)|np.multiply(a, b * c)|np.add(a, b + c)|a - (b * c)|a * (b + c) + a * (c - b)|a * -(b * c)|a * np.negative(b * c)|a[::-1] * (b * c)|a * (b * c).astype(a.dtype)
        |(d + f) + (b * c)|a.real * (b * c).real|np.exp(a) * (b * c)|a * b * (b + c) * (c * a)""".replace("\n", "").split("|")
    places = [compile(code.strip(), "<code>", "eval") for code in codes]
    space = {"np": np, "a": a, "b": b, "c": c, "f": f, "d": d, "wide": wide, "one": one}
    before = [x.tobytes() for x in (a, b, c, f, d, wide, one)]
    with np.errstate(all="ignore"):
        want = [eval(code, space) for code in places]
        turbonum.install()
        try:
            got = [eval(code, space) for code in places]
            space["x"] = a.copy()
            exec("x *= b + c", space)
            now = space.pop("x")
        finally:
            turbonum.uninstall()
        space["x"] = a.copy()
        exec("x *= b + c", space)
    assert now.tobytes() == space["x"].tobytes()
    for code, x, y in zip(codes, want, got):
        assert same(x, y), code
    assert before == [x.tobytes() for x in (a, b, c, f, d, wide, one)]
