"""np.loadtxt and np.savetxt: the same numbers, the same files."""
import io
import re
import warnings

import numpy as np
import pytest

import turbonum


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    monkeypatch.setattr(turbonum.kernels, "MIN_TEXT", 1)
    yield
    turbonum.uninstall()


def _run(job):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            found = job()
        except Exception as error:
            return type(error), str(error)
    return found.dtype, found.shape, found.strides, found.tobytes(), found.flags.writeable, [(re.sub("0x[0-9a-fA-F]+", "", str(w.message)), w.filename) for w in seen]


def _both(job):
    want = _run(job)
    turbonum.install()
    got = _run(job)
    turbonum.uninstall()
    assert got == want


NUMBERS = """0 -0 1 -1.5 +2 .5 5. 1e5 1E-5 1e+300 1e-320 4.9e-324 2.2250738585072011e-308 0.1 123456789012345678901234567890 0.30000000000000004
9007199254740993 1.7976931348623157e308 nan NaN inf -inf Infinity 000123.4500 3.141592653589793238462643383279 -0.0 1e22 1e23 8.5e15 123456789012345
0.000001 999999999999999.9 1e-400 1.00000000000000011102230246251565404236316680908203125""".split()
ODD = ["1e400", "-nan", "1_0", "0x10", "", "a", "1.2.3", "1e", "--1", "+-1", "1 2", "1d5", ".", "+", "1j", "\u0661", "True"]


@pytest.mark.parametrize("between", [",", None, ";", "\t", "|"])
def test_numbers(tmp_path, between):
    path = str(tmp_path / "x.csv")
    rows = [(between or " ").join(NUMBERS[(i + k) % len(NUMBERS)] for k in range(5)) for i in range(400)]
    for end in ("\n", "\r\n"):
        for last in ("", end):
            with open(path, "w", newline="", encoding="utf-8") as f:
                f.write(end.join(rows) + last)
            for kw in ({}, dict(skiprows=3), dict(unpack=True), dict(ndmin=2), dict(comments=None), dict(skiprows=1000), dict(max_rows=5), dict(usecols=(1, 0)), dict(dtype="f4")):
                _both(lambda: np.loadtxt(path, delimiter=between, **kw))
    for odd in ODD:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("\n".join([*rows, rows[0] + (between or " ") + odd]))
        _both(lambda: np.loadtxt(path, delimiter=between))
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("\n".join([*rows, (between or " ").join([odd, *NUMBERS[:4]])]))
        _both(lambda: np.loadtxt(path, delimiter=between))


@pytest.mark.parametrize("text", [
    "", "\n\n", "# only\n", "1,2\n3,4", "1,2\n\n3,4\n", "1,2\n  \n3,4\n", "1,2 # x\n#y\n3,4#", "a,b\n1,2\n3,4", "1,2\n3\n", "1\n2\n3\n", "1,2,3\n", "5", "1,2\r3,4\r",
    "1,2,\n3,4,\n", " 1 , 2\t\n3,4", "1,2\x00\n3,4", "\ufeff1,2\n3,4", '"1",2\n3,4', "1,2\n3,4\r", "1\x0b,2\n3,4\x0c", "1,2\x1c\n3,4",
])
def test_layouts(tmp_path, text):
    path = tmp_path / "x.csv"
    path.write_bytes(text.encode("utf-8"))
    for kw in ({}, dict(skiprows=1), dict(ndmin=1), dict(ndmin=2), dict(comments=None), dict(delimiter=None), dict(comments=["#", "%"]), dict(comments=","), dict(encoding="latin1")):
        _both(lambda: np.loadtxt(path, **{"delimiter": ",", **kw}))
        _both(lambda: np.loadtxt(io.StringIO(text), **{"delimiter": ",", **kw}))
    _both(lambda: np.loadtxt(tmp_path / "missing.csv"))


def _written(tmp_path, x, **kw):
    out = []
    for on in (False, True):
        path = tmp_path / f"out{on}"
        if on:
            turbonum.install()
        try:
            np.savetxt(path if on else str(path), x, **kw)
            out.append(path.read_bytes())
        except Exception as error:
            out.append((type(error), str(error)))
        turbonum.uninstall()
    return out


@pytest.mark.parametrize("fmt", ["%.18e", "%.5f", "%f", "%g", "%.3g", "%.0f", "%.1e", "%12.4f", "%d", "%5d", "%i", "%-8.2f", "%05.1f", "%+.2f", "%s", "%r", "x%.2f", "%.2f%%", "%", "%.60f", "%8g"])
def test_written(tmp_path, fmt):
    r = np.random.default_rng(1)
    x = r.normal(size=(700, 5)) * 10.0 ** r.integers(-12, 12, (700, 5))
    x[:3, 0], x[3, :4], x[4, :3] = [0.0, -0.0, 0.5], [np.nan, np.inf, -np.inf, -np.nan], [1e300, 5e-324, 2.5]
    whole = r.integers(-10**9, 10**9, (700, 5))
    for y in (x, x.astype("f4"), x[:, 0], x[::-1, ::2], x.T, whole, whole.astype("u4"), whole.astype("i8") * 10**9, whole.astype("u8"), x > 0, x + 1j, x.astype("f2")):
        with np.errstate(all="ignore"):
            a, b = _written(tmp_path, y, fmt=fmt)
        assert a == b


def test_written_around(tmp_path):
    x = np.random.default_rng(1).normal(size=(700, 5))
    for kw in (dict(delimiter=", "), dict(delimiter="%"), dict(newline="\r\n"), dict(newline=""), dict(header="a\nb", footer="c\nd"), dict(header="ä", encoding="utf-8"), dict(header="ä", encoding="ascii"),
               dict(comments="", header="q"), dict(delimiter="ü"), dict(fmt=["%.1f"] * 5), dict(fmt="%.1f %.1f %.1f %.1f %.2f")):
        a, b = _written(tmp_path, x, **kw)
        assert a == b
    a, b = _written(tmp_path, np.random.default_rng(1).normal(size=(300_000, 5)), fmt="%.3f")
    assert a == b
    turbonum.install()
    with pytest.raises(OSError):
        np.savetxt(tmp_path / "none" / "x", x)
