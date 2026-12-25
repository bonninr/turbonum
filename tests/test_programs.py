"""Random programs whose statements depend on each other: every variable, error
and warning as in numpy. Here results that are held back meet writes in place,
views, masks and errors half way."""
import warnings

import numpy as np
import pytest

import turbonum

KINDS = ["f8"] * 6 + ["f4", "f4", "i8", "i8", "i4", "u1", "?", "c16", "i2", "u8", "f2"]
OPERATORS = ("+", "-", "*", "/", "+", "-", "*", "//", "%")
ONE = "exp sqrt abs sin cos log tanh square negative floor rint isnan sign log1p arctan logical_not conj isfinite".split()
TWO = "maximum minimum hypot arctan2 fmod logical_and copysign power".split()
METHODS = "sum mean max min std any all argmax cumsum prod var argmin".split()
FUNCTIONS = "sort argsort unique median diff nonzero ravel cumsum sum mean flatnonzero abs".split()
NUMBERS = ("2", "0.5", "-1", "3.0", "0", "1e-3", "np.float32(1.5)", "np.pi", "True", "7", "-0.0")
CHANGES = ("astype(np.float32)", "astype(float)", "copy()", "T.T", "astype(int, copy=False)", "round(2)", "clip(-1, 1)")


class Writer:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)
        self.names = list("abc")

    def pick(self, *x):
        return x[self.r.integers(len(x))]

    def array(self, shape):
        r, kind = self.r, self.pick(*KINDS)
        if self.r.random() < 0.1:
            shape = shape[-1:]
        elif r.random() < 0.06:
            shape = (*shape[:-1], 1)
        n = int(np.prod(shape))
        if kind == "?":
            x = r.random(n) < 0.5
        elif kind == "c16":
            x = r.normal(size=n) + 1j * r.normal(size=n)
        elif kind[0] in "iu":
            x = r.integers(0 if kind[0] == "u" else -100, 100, n).astype(kind)
        else:
            x = r.normal(size=n) * self.pick(1, 1, 100, 1e-3)
            if r.random() < 0.3:
                x[r.integers(0, n, max(1, n // 50))] = self.pick(np.nan, np.inf, -np.inf, 0.0, -0.0, 6e4)
            x = x.astype(kind)
        x, form = x.reshape(shape), r.random()
        if form < 0.08:
            return np.asfortranarray(x)
        if form < 0.16:
            return np.repeat(x, 2, axis=-1)[..., ::2]
        return x[::-1] if form < 0.2 else x

    def name(self):
        return self.pick(*self.names)

    def value(self, depth):
        """An expression."""
        kind, pick, value = self.r.random(), self.pick, self.value
        if depth <= 0 or kind < 0.15:
            return self.name()
        depth -= 1
        if kind < 0.22:
            return pick(*NUMBERS)
        if kind < 0.62:
            return f"({value(depth)} {pick(*OPERATORS, '**' if depth < 1 else '*')} {value(depth)})"
        if kind < 0.68:
            return f"({value(depth)} {pick('>', '<', '>=', '==', '!=')} {value(depth)})"
        if kind < 0.85:
            return f"np.{pick(*ONE)}({value(depth)})"
        if kind < 0.91:
            return f"np.{pick(*TWO)}({value(depth)}, {value(depth)})"
        if kind < 0.93:
            return f"np.where({value(depth)} > 0, {value(depth)}, {value(depth)})"
        return f"({value(depth)}).{pick(*CHANGES)}"

    def statement(self, k):
        pick, value, v, new, kind = self.pick, self.value, self.name(), f"v{k}", self.r.random()
        # these change a variable
        if kind < 0.10:
            return f"{v} {pick('+=', '-=', '*=', '/=')} {value(2)}"
        if kind < 0.14:
            return f"{v}[{value(2)} > 0] = {pick('0', '1.5', '-1', v + '.max()')}"
        if kind < 0.17:
            return f"{v}[{pick('1:', ':-1', '::2', '...')}] = {v}[{pick(':-1', '1:', '::2', '...')}] {pick('+', '*')} {pick(*NUMBERS)}"
        if kind < 0.20:
            return f"np.{pick('add', 'multiply', 'subtract', 'maximum')}({self.name()}, {self.name()}, out={v})"
        # these make one
        if kind < 0.62:
            made = value(int(self.r.integers(1, 5)))
        elif kind < 0.72:
            made = f"({value(3)}).{pick(*METHODS)}(axis={pick('None', '0', '-1')})"
        elif kind < 0.76:
            made = f"{v}[{self.name()} > {pick(*NUMBERS)}]"
        elif kind < 0.80:
            made = f"{v}[{pick('1:', ':-1', '::2', '::-1', '...', 'None', '0')}]"
        elif kind < 0.84:
            made = f"np.{pick(*FUNCTIONS)}({value(2)})"
        elif kind < 0.87:
            made = f"np.{pick('concatenate', 'stack', 'vstack')}([{self.name()}, {value(2)}])"
        elif kind < 0.90:
            made = f"(lambda x: x * 2 + x)({value(2)})"
        elif kind < 0.93:
            made = f"[x * 2 for x in ({value(2)},)][0]"
        elif kind < 0.96:
            made = f"({value(2)})[:200] @ {self.name()}[:200].T"
        else:
            made = f"np.random.default_rng({k}).{pick('normal', 'random', 'integers')}({pick('5', '100')}, size={v}.shape) * {v} + 1"
        self.names.append(new)
        return f"{new} = {made}"

    def program(self):
        self.names = list("abc")
        size, wide = int(self.pick(1, 5, 300, 5_000, 40_000, 200_000)), int(self.pick(1, 2, 3, 8, 50))
        long = max(size // wide, 1)
        # (long, 1) and (long,) would make a table of long x long
        shape = self.pick((size,), (long, wide), (wide, long), (max(size // 12, 1), 4, 3)) if wide > 1 else (size,)
        start = {name: self.array(shape) for name in "abc"}
        return [self.statement(k) for k in range(int(self.r.integers(2, 12)))], start


def run(lines, start):
    space = {"np": np} | {k: v.copy(order="K") if v.flags.c_contiguous or v.flags.f_contiguous else np.repeat(v, 2, axis=-1)[..., ::2] for k, v in start.items()}
    error = None
    with warnings.catch_warnings(record=True) as seen, np.errstate(all="warn"):
        warnings.simplefilter("always")
        try:
            exec(compile("\n".join(lines), "<program>", "exec"), space)
        except Exception as e:
            error = type(e).__name__, str(e), e.__traceback__.tb_next.tb_lineno if e.__traceback__.tb_next else 0
    return {k: v for k, v in space.items() if k not in ("np", "__builtins__", "__warningregistry__")}, error, sorted((str(w.message), w.lineno) for w in seen)


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(same, a, b))
    if not isinstance(a, (np.ndarray, np.generic)):
        return a == b or (a != a and b != b)
    if a.dtype != b.dtype or a.shape != b.shape or (a.size > 1 and a.strides != b.strides):
        return False
    if a.tobytes() == b.tobytes():
        return True
    # which NaN it is may differ, everything else may not
    parts = [(a.real, b.real), (a.imag, b.imag)] if a.dtype.kind == "c" else [(a, b)]
    return all(np.array_equal(np.isnan(x), np.isnan(y)) and np.where(np.isnan(x), 0, x).tobytes() == np.where(np.isnan(y), 0, y).tobytes() for x, y in parts)


@pytest.mark.parametrize("seed", range(10))
def test_programs(seed):
    writer = Writer(seed)
    for _ in range(50):
        lines, start = writer.program()
        if sum(v.nbytes for v in start.values()) > 1 << 24:
            continue
        want = run(lines, start)
        for _ in range(12):  # most of them without the lines that raise
            if want[1] is None or writer.r.random() < 0.1:
                break
            del lines[want[1][2] - 1]
            want = run(lines, start)
        if want[1] and ("allocate" in want[1][1] or "Cannot cast ufunc" in want[1][1]):
            continue  # numpy itself trips over bool // bool where it reuses memory
        turbonum.install()
        try:
            got = run(lines, start)
        finally:
            turbonum.uninstall()
        text = "\n".join(lines) + f"\n{ {k: (v.dtype.str, v.shape, v.strides) for k, v in start.items()} }"
        assert want[1] == got[1], text
        assert list(want[0]) == list(got[0]), text
        for name, x in want[0].items():
            assert same(x, got[0][name]), f"{name} in\n{text}"
        if want[1] is None:  # an error ends a chain before its warnings
            assert want[2] == got[2], text
