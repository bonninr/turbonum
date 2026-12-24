"""numpy as it is against turbonum, engines taking turns. Args: [items] [rounds] [only cases with this text]"""
import statistics
import sys
import time

import numpy as np

import turbonum

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rng = np.random.default_rng(0)
x, y = rng.random(N) + 0.1, rng.random(N) + 0.1
m = x[: N // 1000 * 1000].reshape(-1, 1000)
grid = np.sort(x[:100_000])
whole = (x * 2**60).astype("i8")  # distinct integers
ids = rng.integers(0, 1000, N)  # few distinct ones
gaps = np.where(ids == 0, np.nan, x)
large = x > 0.6
x32 = x.astype("f4")

cases = {n: (lambda f: (lambda: f(x)))(getattr(np, n)) for n in "exp log log1p sin tanh arctan cbrt sqrt".split()}
cases |= {n: (lambda f: (lambda: f(x, y)))(getattr(np, n)) for n in "power arctan2 hypot floor_divide fmod".split()}
cases |= {
    "x + y": lambda: x + y,
    "x * 2.5 + y": lambda: x * 2.5 + y,
    "median, rows": lambda: np.median(m, axis=1),
    "sort, rows": lambda: np.sort(m, axis=1),
    "argsort, rows": lambda: np.argsort(m, axis=1),
    "interp": lambda: np.interp(y, grid, grid),
    "searchsorted": lambda: np.searchsorted(grid, y),
    "sort": lambda: np.sort(x),
    "sort, float32": lambda: np.sort(x32),
    "sort, integers": lambda: np.sort(whole),
    "sort, stable": lambda: np.sort(x, kind="stable"),
    "argsort": lambda: np.argsort(x),
    "argsort, stable": lambda: np.argsort(x, kind="stable"),
    "argsort, stable, ids": lambda: np.argsort(ids, kind="stable"),
    "median": lambda: np.median(x),
    "nanmedian": lambda: np.nanmedian(gaps),
    "percentile": lambda: np.percentile(x, [5, 50, 95]),
    "percentile, rows": lambda: np.percentile(m, 95, axis=1),
    "unique": lambda: np.unique(x),
    "unique, integers": lambda: np.unique(whole),
    "unique, ids": lambda: np.unique(ids),
    "unique, inverse": lambda: np.unique(ids, return_inverse=True),
    "unique, counts": lambda: np.unique(x, return_counts=True),
    "isin": lambda: np.isin(x, grid),
    "isin, ids": lambda: np.isin(ids, ids[:200]),
    "nonzero": lambda: np.nonzero(large),
    "where": lambda: np.where(large, x, y),
    "bincount": lambda: np.bincount(ids),
    "cumsum, integers": lambda: np.cumsum(ids),
    "sort, 1000 items": lambda: [np.sort(x[:1000]) for _ in range(1000)],
    "exp, 1000 items": lambda: [np.exp(x[:1000]) for _ in range(1000)],
}


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


print(f"N={N:,}   median of {ROUNDS} rounds   numpy {np.__version__}   {turbonum.threads()} threads")
print(f"{'case':22s}{'numpy ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
ratios = []
if len(sys.argv) > 3:
    cases = {name: f for name, f in cases.items() if sys.argv[3] in name}
for name, f in cases.items():
    plain, turbo = [], []
    for _ in range(ROUNDS + 1):
        # Once more before the clock starts: either engine as it is in the middle
        # of a program, not right after the switch.
        turbonum.uninstall()
        once(f)
        plain.append(once(f))
        turbonum.install()
        once(f)
        turbo.append(once(f))
    a, b = statistics.median(plain[1:]), statistics.median(turbo[1:])
    ratios.append(a / b)
    print(f"{name:22s}{a:10.2f}{b:10.2f}{a / b:8.2f}x")
print(f"{'geometric mean':22s}{statistics.geometric_mean(ratios):28.2f}x")
