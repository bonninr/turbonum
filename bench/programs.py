"""What people write with numpy: the well-known exercises and everyday jobs, on
made-up data of a realistic size."""
import numpy as np

from harness import main, program


def picture(height=1536, width=2048, channels=3):
    """A photo of 3 megapixels: smooth areas, edges and noise."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[0:height, 0:width] / 200.0
    layers = [np.sin(x * (k + 1)) * np.cos(y * (k + 2) / 2) + (np.hypot(x - 4 - k, y - 3) < 1.5) for k in range(channels)]
    image = np.stack(layers, axis=-1) * 50 + 110 + r.normal(0, 6, (height, width, channels))
    return image.clip(0, 255).astype(np.uint8)


@program(lambda: (picture(),))
def photo(image):
    """Grey, contrast by the histogram, blur, edges, thumbnail."""
    small = image.astype(np.float32) / 255
    grey = small @ np.array([0.299, 0.587, 0.114], np.float32)
    levels = (grey * 255).astype(np.uint8)
    counts = np.bincount(levels.ravel(), minlength=256)
    spread = np.cumsum(counts) / levels.size
    even = spread[levels]
    low, high = np.percentile(grey, [1, 99])
    stretched = np.clip((grey - low) / (high - low), 0, 1)
    blurred = sum(stretched[1 + a : stretched.shape[0] - 1 + a, 1 + b : stretched.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
    gx, gy = blurred[:, 2:] - blurred[:, :-2], blurred[2:] - blurred[:-2]
    edges = np.hypot(gx[1:-1], gy[:, 1:-1])
    thumb = small.reshape(384, 4, 512, 4, 3).mean(axis=(1, 3))
    return even, edges, edges > edges.mean() + 2 * edges.std(), thumb


@program(lambda: (picture(768, 1024, 1)[:, :, 0],))
def svd_compression(image):
    u, s, v = np.linalg.svd(image / 255.0, full_matrices=False)
    return [(u[:, :k] * s[:k]) @ v[:k] for k in (10, 50)] + [np.cumsum(s**2) / np.sum(s**2)]


def readings():
    """A month of 1 Hz readings of a sensor, with gaps and spikes."""
    r, n = np.random.default_rng(1), 30 * 86_400
    t = np.arange(n, dtype=np.float64)
    x = 20 + 5 * np.sin(2 * np.pi * t / 86_400) + r.normal(0, 0.3, n)
    x[r.integers(0, n, 3_000)] += 40
    x[r.random(n) < 0.02] = np.nan
    return t, x


@program(readings)
def sensor(t, x):
    """Fill gaps, take out spikes, smooth, sum up by hour and day."""
    good = ~np.isnan(x)
    filled = np.interp(t, t[good], x[good])
    centre = np.median(filled)
    spread = 1.4826 * np.median(np.abs(filled - centre))
    clean = np.where(np.abs(filled - centre) > 6 * spread, centre, filled)
    total = np.cumsum(np.insert(clean, 0, 0.0))
    smooth = (total[60:] - total[:-60]) / 60
    hours = clean.reshape(-1, 3600)
    days = np.histogram(clean, bins=100)[0]
    return smooth, hours.mean(axis=1), hours.min(axis=1), hours.max(axis=1), np.percentile(hours, [5, 50, 95], axis=1), days, np.flatnonzero(np.diff(smooth > 22))


@program(lambda: tuple(np.random.default_rng(2).uniform(lo, hi, 1_000_000) for lo, hi in ((10, 200), (10, 200), (0.05, 2), (0.05, 0.6))))
def option_prices(spot, strike, years, vol):
    """Black-Scholes with the normal distribution of Abramowitz and Stegun."""

    def normal(x):
        k = 1 / (1 + 0.2316419 * np.abs(x))
        tail = np.exp(-x * x / 2) / np.sqrt(2 * np.pi) * k * (0.319381530 + k * (-0.356563782 + k * (1.781477937 + k * (-1.821255978 + k * 1.330274429))))
        return np.where(x > 0, 1 - tail, tail)

    rate, root = 0.03, vol * np.sqrt(years)
    d1 = (np.log(spot / strike) + (rate + vol**2 / 2) * years) / root
    d2 = d1 - root
    call = spot * normal(d1) - strike * np.exp(-rate * years) * normal(d2)
    return call, call - spot + strike * np.exp(-rate * years), normal(d1)


@program(lambda: ())
def portfolio_risk():
    """Monte Carlo: a year of daily prices, 20,000 times."""
    r = np.random.default_rng(3)
    steps = r.standard_normal((20_000, 252)) * 0.012 + 0.0003
    paths = 100 * np.exp(np.cumsum(steps, axis=1))
    last = paths[:, -1]
    drop = 1 - paths / np.maximum.accumulate(paths, axis=1)
    return np.percentile(last, [1, 5, 50, 95, 99]), last[last < np.percentile(last, 5)].mean(), drop.max(axis=1), (paths > 120).any(axis=1).mean()


@program(lambda: ())
def random_walks():
    r = np.random.default_rng(4)
    walks = np.where(r.integers(0, 2, (5_000, 1_000)) > 0, 1, -1).cumsum(axis=1)
    far = (np.abs(walks) >= 30).any(axis=1)
    return walks.max(), walks.min(), (np.abs(walks[far]) >= 30).argmax(axis=1).mean()


def customers():
    r = np.random.default_rng(5)
    centres = r.uniform(-10, 10, (6, 4))
    return (centres[r.integers(0, 6, 200_000)] + r.normal(0, 1, (200_000, 4)),)


@program(customers)
def k_means(x):
    centres = x[:6].copy()
    for _ in range(12):
        distance = ((x[:, None, :] - centres) ** 2).sum(axis=2)
        nearest = distance.argmin(axis=1)
        centres = np.array([x[nearest == k].mean(axis=0) for k in range(6)])
    return centres, nearest


def digits():
    r = np.random.default_rng(6)
    centres = r.random((10, 784))
    y = r.integers(0, 10, 10_000)
    return (centres[y] + r.normal(0, 0.4, (10_000, 784))).astype(np.float32), y


@program(digits)
def neural_network(x, y):
    """Two layers, trained by mini-batches."""
    r = np.random.default_rng(7)
    a, b = (r.normal(0, 0.1, shape).astype(np.float32) for shape in ((784, 100), (100, 10)))
    wanted = np.eye(10, dtype=np.float32)[y]
    for _ in range(3):
        order = r.permutation(len(x))
        for lo in range(0, len(x), 100):
            rows = order[lo : lo + 100]
            hidden = np.maximum(x[rows] @ a, 0)
            scores = hidden @ b
            chance = np.exp(scores - scores.max(axis=1, keepdims=True))
            chance /= chance.sum(axis=1, keepdims=True)
            error = (chance - wanted[rows]) / 100
            back = (error @ b.T) * (hidden > 0)
            b -= 0.1 * hidden.T @ error
            a -= 0.1 * x[rows].T @ back
    return ((np.maximum(x @ a, 0) @ b).argmax(axis=1) == y).mean()


@program(lambda: ())
def mandelbrot():
    y, x = np.ogrid[-1.4:1.4:800j, -2:0.8:800j]
    c = x + 1j * y
    z, steps = np.zeros_like(c), np.full(c.shape, 50)
    for k in range(50):
        z = z**2 + c
        gone = z * np.conj(z) > 4
        steps[gone & (steps == 50)] = k
        z[gone] = 2
    return steps


@program(lambda: (np.random.default_rng(8).integers(0, 2, (1024, 1024), dtype=np.uint8),))
def game_of_life(cells):
    for _ in range(50):
        around = sum(np.roll(cells, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
        cells = ((around == 3) | ((cells == 1) & (around == 2))).astype(np.uint8)
    return cells


@program(lambda: ())
def heat():
    """Heat in a plate of 1000 x 1000 points, 100 steps."""
    u = np.zeros((1000, 1000))
    u[0], u[:, 0] = 100, 50
    for _ in range(100):
        u[1:-1, 1:-1] += 0.2 * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1])
    return u


@program(lambda: (np.random.default_rng(9).normal(size=(1_000, 3)), np.random.default_rng(10).uniform(0.5, 2, 1_000)))
def n_body(place, mass):
    place, speed = place.copy(), np.zeros((1_000, 3))
    for _ in range(10):
        away = place[None] - place[:, None]
        near = (away**2).sum(axis=2) + 0.01
        speed += 0.01 * (away * (mass / (near * np.sqrt(near)))[:, :, None]).sum(axis=1)
        place += 0.01 * speed
    return place, speed


def visits():
    r, n = np.random.default_rng(11), 2_000_000
    return (r.zipf(1.3, n) % 100_000).astype(np.int64), r.integers(0, 86_400 * 30, n), r.exponential(30, n)


@program(visits)
def web_log(user, second, spent):
    """Visitors, busiest hours, best users, sessions."""
    who, counts = np.unique(user, return_counts=True)
    time = np.bincount(user, weights=spent, minlength=100_000)
    best = np.argsort(time, kind="stable")[::-1][:100]
    order = np.lexsort((second, user))
    u, s = user[order], second[order]
    starts = np.r_[True, (u[1:] != u[:-1]) | (np.diff(s) > 1800)]
    return who, counts, best, np.bincount(second // 3600), starts.sum(), np.isin(user, best).mean(), np.histogram(spent, bins=50)[0]


if __name__ == "__main__":
    main("turbonum")
