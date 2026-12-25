"""np.einsum on threads: the same bits in the same layout."""
import numpy as np
import pytest

import turbonum
from turbonum import kernels, split


@pytest.fixture(autouse=True)
def _installed():
    yield
    turbonum.uninstall()


def _same(a, b):
    assert type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape and a.strides == b.strides
    assert a.tobytes() == b.tobytes()


SUMS = [
    ("ij,jk,ik->i", dict(i=5000, j=20, k=20)),
    ("ij,jk,ik->i", dict(i=300, j=100, k=110)),
    ("ij,ij->i", dict(i=30, j=20_000)),
    ("ij,ij->i", dict(i=20_000, j=30)),
    ("ij,ij->j", dict(i=700, j=600)),
    ("ij,jk->ik", dict(i=90, j=80, k=70)),
    ("ij,kj->ki", dict(i=90, j=80, k=70)),
    ("ij,jk->ki", dict(i=90, j=80, k=70)),
    ("ij,jk", dict(i=90, j=80, k=70)),
    ("bij,bjk->bik", dict(b=6, i=40, j=50, k=60)),
    ("bij,bjk->kbi", dict(b=6, i=40, j=50, k=60)),
    ("ncyxhw,kchw->nkyx", dict(n=4, c=3, y=30, x=31, h=3, w=3, k=8)),
    ("ncyxhw,kchw->nkyx", dict(n=1, c=3, y=30, x=31, h=3, w=3, k=8)),
    ("i,j->ij", dict(i=900, j=800)),
    ("i,j,k->ijk", dict(i=90, j=80, k=70)),
    ("ijk,ijk->", dict(i=90, j=80, k=70)),
    ("ijk,jil->lk", dict(i=30, j=40, k=50, l=20)),
    ("ijk,ijk->ik", dict(i=90, j=80, k=70)),
]


@pytest.mark.parametrize("dtype", ["f8", "f4", "c16", "i4", "i8", "u1"])
@pytest.mark.parametrize("text, size", SUMS, ids=lambda v: v if isinstance(v, str) else "x".join(map(str, v.values())))
def test_einsum(text, size, dtype):
    r = np.random.default_rng(1)
    terms = text.partition("->")[0].split(",")
    for way in ("C", "F", "steps", "back", "mixed"):
        ops = []
        for k, term in enumerate(terms):
            shape = [size[c] for c in term]
            x = r.normal(size=shape) * 100
            if dtype == "c16":
                x = x + 1j * r.normal(size=shape)
            x = np.abs(x).astype(dtype) if dtype == "u1" else x.astype(dtype)
            if way == "F" or (way == "mixed" and k % 2):
                x = np.asfortranarray(x)
            elif way == "steps":
                wide = np.zeros([2 * n for n in shape], dtype)
                wide[tuple(slice(None, None, 2) for _ in shape)] = x
                x = wide[tuple(slice(None, None, 2) for _ in shape)]
            elif way == "back":
                x = x[::-1]
            ops.append(x)
        want = np.einsum(text, *ops)
        turbonum.install()
        got = np.einsum(text, *ops)
        turbonum.uninstall()
        _same(got, want)


def test_random_sums():
    r = np.random.default_rng(2)
    taken = 0
    for _ in range(300):
        labels = "abcde"[: r.integers(2, 6)]
        size = {c: int(r.integers(1, 5)) if r.random() < 0.25 else int(r.integers(5, 60)) for c in labels}
        terms = ["".join(r.permutation(list(labels))[: r.integers(1, len(labels) + 1)]) for _ in range(r.integers(2, 4))]
        used = sorted(set("".join(terms)))
        total = np.prod([size[c] for c in used])
        if not 1 << 18 <= total < 1 << 23:
            continue
        right = "".join(r.permutation(used)[: r.integers(0, len(used) + 1)])
        text = ",".join(terms) + "->" + right
        ops = []
        for t in terms:
            x = r.normal(size=[size[c] for c in t]).astype("f4")
            ops.append(x if r.random() < 0.6 else np.asfortranarray(x))
        want = np.einsum(text, *ops)
        got = kernels.einsum(np.einsum, text, *ops)
        if got is not None:
            taken += 1
            _same(got, want)
    assert taken > 10


def test_einsum_with_special_values():
    x = np.random.default_rng(3).normal(size=(4000, 90))
    x[5, 7], x[9, 3], x[2000] = np.nan, np.inf, -0.0
    want = np.einsum("ij,ij->i", x, x[::-1])
    _same(kernels.einsum(np.einsum, "ij,ij->i", x, x[::-1]), want)


def test_einsum_left_to_numpy():
    x = np.ones((600, 600))
    for args in [("ii,ij->i", x, x), ("...j,...j->...", x, x), ("ij,ij->i", x, x[:1]), ("ij,ij->i", x, x.astype("f4")), (x, [0, 1], x, [0, 1], [0]), ("ij->i", x)]:
        assert kernels.einsum(np.einsum, *args) is None
    assert kernels.einsum(np.einsum, "ij,ij->i", x, x, optimize=True) is None
    turbonum.install()
    with pytest.raises(ValueError):
        np.einsum("ij,jk->iz", x, x)
    with pytest.raises(ValueError):
        np.einsum("ij,jk->ii", x, x)


def test_einsum_without_threads(monkeypatch):
    x = np.random.default_rng(3).normal(size=(4000, 90))
    want = np.einsum("ij,ij->i", x, x)
    monkeypatch.setattr(split, "pieces", lambda *args: None)
    turbonum.install()
    _same(np.einsum("ij,ij->i", x, x), want)
