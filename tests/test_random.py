"""Random numbers and the state of the generator after them, as in numpy."""
import numpy as np
import pytest

import turbonum
from turbonum import _core

SIZES = [1 << 14, 16_385, 100_003, (300, 777), (3, 7, 5_000), 700_001]
DRAWS = {
    "exponential": lambda g, n: g.exponential(3.7, n),
    "exponential_names": lambda g, n: g.exponential(size=n),
    "exponential_none": lambda g, n: g.exponential(0.0, n),
    "exponential_below": lambda g, n: g.exponential(-0.0, n),
    "exponentials": lambda g, n: g.exponential([2.0], n),
    "standard_exponential": lambda g, n: g.standard_exponential(n),
    "standard_exponential_inv": lambda g, n: g.standard_exponential(n, method="inv"),
    "random": lambda g, n: g.random(n),
    "random_f4": lambda g, n: g.random(n, np.float32),
    "uniform": lambda g, n: g.uniform(-3, 2.5, n),
    "uniform_names": lambda g, n: g.uniform(size=n, high=5),
    "standard_normal": lambda g, n: g.standard_normal(n),
    "normal": lambda g, n: g.normal(5, 0.1, n),
    "normal_names": lambda g, n: g.normal(size=n),
    "normal_flat": lambda g, n: g.normal(1, 0, n),
    "coins": lambda g, n: g.integers(0, 2, n),
    "integers": lambda g, n: g.integers(1000, size=n),
    "integers_end": lambda g, n: g.integers(-3, 3, n, endpoint=True),
    "integers_i4": lambda g, n: g.integers(-3, 77, n, dtype=np.int32),
    "integers_u1": lambda g, n: g.integers(0, 77, n, dtype=np.uint8),
    "integers_thrown": lambda g, n: g.integers(0, 3_000_000_000, n),
    "integers_wide": lambda g, n: g.integers(0, 1 << 40, n),
    "integers_none": lambda g, n: g.integers(5, 5, n),
    "scale_below": lambda g, n: g.normal(0, -1, n),
    "scales": lambda g, n: g.normal(0, [1.0], n),
}


def run(draw, seed, size, half, kind=np.random.PCG64):
    g = np.random.Generator(kind(seed))
    if half:
        g.integers(0, 9, 3)  # half of a draw stays for the next
    try:
        found = draw(g, size)
    except Exception as error:
        return type(error), str(error), g.bit_generator.state
    return found.dtype, found.shape, found.flags.owndata, found.tobytes(), g.bit_generator.state, g.standard_normal(5).tobytes()


@pytest.mark.parametrize("name", DRAWS)
def test_draws(name):
    for seed in range(4):
        for size in SIZES:
            for half in (False, True):
                want = run(DRAWS[name], seed, size, half)
                turbonum.install()
                try:
                    assert run(DRAWS[name], seed, size, half) == want, (seed, size, half)
                finally:
                    turbonum.uninstall()


def test_other_generators():
    for kind in (np.random.MT19937, np.random.PCG64DXSM, np.random.Philox):
        want = run(DRAWS["normal"], 1, 50_000, False, kind)[3]
        turbonum.install()
        try:
            assert run(DRAWS["normal"], 1, 50_000, False, kind)[3] == want
        finally:
            turbonum.uninstall()


def test_many_seeds():
    # Where a piece starts in the middle of a value is a matter of luck.
    for seed in range(60):
        want = np.random.default_rng(seed).standard_normal(150_000).tobytes()
        turbonum.install()
        try:
            assert np.random.default_rng(seed).standard_normal(150_000).tobytes() == want, seed
        finally:
            turbonum.uninstall()


@pytest.mark.skipif(_core.threads() < 2, reason="one thread")
def test_interpolation_in_order():
    r = np.random.default_rng(0)
    for m in (2, 3, 100, 50_000, 300_000):
        at, height = np.sort(np.round(r.normal(0, 100, m), 2)), r.normal(0, 1, m)
        x = np.sort(np.concatenate([r.normal(0, 130, 200_000), r.choice(at, 1000), [np.inf, -np.inf]]))
        for ends in ({}, {"left": -7.0, "right": np.nan}):
            want = np.interp(x, at, height, **ends)
            turbonum.install()
            try:
                assert np.interp(x, at, height, **ends).tobytes() == want.tobytes(), m
            finally:
                turbonum.uninstall()


OLD = {
    "exponential": lambda g, n: g.exponential(3.7, n),
    "exponential_one": lambda g, n: g.exponential(size=n),
    "exponential_none": lambda g, n: g.exponential(0, n),
    "exponential_below": lambda g, n: g.exponential(-1, n),
    "standard_exponential": lambda g, n: g.standard_exponential(n),
    "rand": lambda g, n: g.rand(*n) if type(n) is tuple else g.rand(n),
    "random_sample": lambda g, n: g.random_sample(n),
    "random": lambda g, n: g.random(n),
    "uniform": lambda g, n: g.uniform(-3, 2.5, n),
    "randn": lambda g, n: g.randn(*n) if type(n) is tuple else g.randn(n),
    "standard_normal": lambda g, n: g.standard_normal(size=n),
    "normal": lambda g, n: g.normal(5, 0.1, n),
    "normal_flat": lambda g, n: g.normal(1, 0, n),
    "coins": lambda g, n: g.randint(2, size=n),
    "randint": lambda g, n: g.randint(0, 100, n),
    "randint_128": lambda g, n: g.randint(-64, 64, n),
    "randint_many": lambda g, n: g.randint(1, 3_000_000_000, n),
    "randint_most": lambda g, n: g.randint(0, 1 << 32, n),
    "randint_wide": lambda g, n: g.randint(0, 1 << 33, n),
    "randint_i4": lambda g, n: g.randint(0, 1000, n, dtype=np.int32),
    "randint_u1": lambda g, n: g.randint(0, 77, n, dtype=np.uint8),
    "randint_one": lambda g, n: g.randint(5, 6, n),
    "randint_none": lambda g, n: g.randint(5, 5, n),
    "choice": lambda g, n: g.choice(1000, n),
    "scale_below": lambda g, n: g.normal(0, -1, n),
}


def run_old(draw, g, size, before):
    g.seed(7)
    before(g)
    try:
        found = draw(g, size)
    except Exception as error:
        return type(error), str(error)
    state = g.get_state(legacy=False)
    key = state["state"].pop("key").tobytes()
    return found.dtype, found.shape, found.flags.owndata, found.tobytes(), key, str(state), g.standard_normal(5).tobytes()


@pytest.mark.parametrize("name", OLD)
def test_old_draws(name):
    starts = [lambda g: None, lambda g: g.randn(), lambda g: g.randint(0, 9, 621, dtype=np.int32), lambda g: (g.randn(3), g.randint(5))]
    for size in [*SIZES, 249_600, 16_384 * 3 + 1]:
        for before in starts:
            for g in (np.random.RandomState(1), np.random):
                want = run_old(OLD[name], g, size, before)
                turbonum.install()
                try:
                    assert run_old(OLD[name], g, size, before) == want, (size, starts.index(before))
                finally:
                    turbonum.uninstall()


def test_numpys_functions_are_back():
    before = [np.random.randn, np.random.rand, np.random.normal, np.random.RandomState.__dict__["randn"]]
    turbonum.install()
    assert np.random.randn is not before[0] and np.random.randn.__doc__ == before[0].__doc__
    turbonum.uninstall()
    assert [np.random.randn, np.random.rand, np.random.normal, np.random.RandomState.__dict__["randn"]] == before
