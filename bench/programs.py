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


@program(lambda: (np.random.default_rng(20).normal(size=(100_000, 20)), np.random.default_rng(21).normal(size=100_000)))
def linear_regression(x, noise):
    """Fitted by the normal equations and by gradient descent."""
    y = x @ np.arange(20.0) + 3 + noise
    x = np.c_[np.ones(len(x)), (x - x.mean(axis=0)) / x.std(axis=0)]
    exact = np.linalg.solve(x.T @ x, x.T @ y)
    w, costs = np.zeros(21), []
    for _ in range(50):
        error = x @ w - y
        costs.append((error**2).mean() / 2)
        w -= 0.1 * (x.T @ error) / len(y)
    left = y - x @ exact
    return exact, w, np.array(costs), 1 - (left**2).sum() / ((y - y.mean()) ** 2).sum()


@program(lambda: (np.random.default_rng(22).normal(size=(50_000, 30)),))
def logistic_regression(x):
    y = (x[:, 0] - 2 * x[:, 1] + 0.5 * x[:, 2] > 0).astype(float)
    w, b, losses = np.zeros(30), 0.0, []
    for _ in range(60):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        losses.append(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
        w -= 0.5 * (x.T @ (p - y)) / len(y)
        b -= 0.5 * np.mean(p - y)
    seen = (p > 0.5) == (y == 1)
    return w, b, np.array(losses), seen.mean()


def digits_and_labels():
    r = np.random.default_rng(23)
    return r.integers(0, 256, (5_000, 784)).astype(float), r.integers(0, 10, 5_000), r.integers(0, 256, (500, 784)).astype(float)


@program(digits_and_labels)
def nearest_neighbours(train, label, test):
    """The k nearest of all pictures vote."""
    far = np.sqrt((test**2).sum(axis=1)[:, None] + (train**2).sum(axis=1) - 2 * test @ train.T)
    order = np.argsort(far, axis=1)
    found = []
    for k in (1, 5, 15):
        votes = label[order[:, :k]]
        found.append(np.array([np.bincount(v, minlength=10).argmax() for v in votes]))
    return far, found


@program(lambda: (np.random.default_rng(24).normal(size=(20_000, 100)), np.random.default_rng(25).integers(0, 10, 20_000)))
def softmax_classifier(x, y):
    w = np.zeros((100, 10))
    rows, losses = np.arange(len(x)), []
    for _ in range(30):
        scores = x @ w
        scores -= scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=1, keepdims=True)
        losses.append(-np.log(p[rows, y]).mean() + 1e-3 * np.sum(w * w))
        p[rows, y] -= 1
        w -= 0.3 * (x.T @ p / len(x) + 2e-3 * w)
    return w, np.array(losses), np.mean(np.argmax(x @ w, axis=1) == y)


@program(lambda: (np.random.default_rng(26).normal(size=(8, 256, 64)),))
def attention(x):
    """The heads of a transformer's layer."""
    r = np.random.default_rng(27)
    q, k, v = (x @ r.normal(size=(64, 64)) for _ in range(3))
    q, k, v = (m.reshape(8, 256, 4, 16).transpose(0, 2, 1, 3) for m in (q, k, v))
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(16)
    scores = np.where(np.tril(np.ones((256, 256), dtype=bool)), scores, -1e9)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    out = (p @ v).transpose(0, 2, 1, 3).reshape(8, 256, 64) + x
    out = (out - out.mean(axis=-1, keepdims=True)) / np.sqrt(out.var(axis=-1, keepdims=True) + 1e-5)
    return out, np.maximum(0, out @ r.normal(size=(64, 256))) @ r.normal(size=(256, 64))


@program(lambda: (np.random.default_rng(28).random((4, 3, 64, 64)), np.random.default_rng(29).normal(size=(8, 3, 3, 3))))
def convolution_layer(x, w):
    """A layer of a convolutional network, with its maxima of 2 x 2."""
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    made = np.maximum(np.einsum("ncyxhw,kchw->nkyx", windows, w), 0)
    n, k, height, width = made.shape
    return made, made.reshape(n, k, height // 2, 2, width // 2, 2).max(axis=(3, 5))


@program(lambda: (picture(1080, 1920, 1)[..., 0],))
def equalize(image):
    """Levels of grey spread evenly, and a picture turned and made smaller."""
    count, edges = np.histogram(image.ravel(), 256, (0, 256))
    share = count.cumsum()
    share = 255 * share / share[-1]
    even = np.interp(image.ravel(), edges[:-1], share).reshape(image.shape).astype(np.uint8)
    y, x = np.mgrid[0:1080, 0:1920]
    c, s = np.cos(0.3), np.sin(0.3)
    row = np.clip((c * (y - 540) - s * (x - 960) + 540).round().astype(int), 0, 1079)
    column = np.clip((s * (y - 540) + c * (x - 960) + 960).round().astype(int), 0, 1919)
    small = even[: 1080 // 4 * 4, : 1920 // 4 * 4].reshape(270, 4, 480, 4).mean(axis=(1, 3))
    return even, even[row, column], small


def scene():
    r = np.random.default_rng(30)
    return r.integers(0, 10_000, (4, 1_500, 1_500)).astype(np.uint16), r.random((1_500, 1_500)) < 0.1


@program(scene)
@np.errstate(all="ignore")
def vegetation(bands, clouds):
    """Indices from the bands of a satellite."""
    blue, green, red, near = (band.astype(np.float32) / 10_000 for band in bands)
    ndvi = (near - red) / (near + red)
    evi = 2.5 * (near - red) / (near + 6 * red - 7.5 * blue + 1)
    water = (green - near) / (green + near)
    ndvi[clouds] = np.nan
    kind = np.digitize(np.nan_to_num(ndvi), [0, 0.2, 0.5])
    rgb = np.dstack([red, green, blue])
    low, high = np.percentile(rgb, (2, 98))
    rgb = (np.clip((rgb - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    return ndvi, evi, water > 0.3, np.nanmean(ndvi), np.nanstd(ndvi), np.bincount(kind.ravel()), rgb


def land():
    y, x = np.mgrid[0:1_200, 0:1_200] / 100.0
    return (300 * np.sin(x) * np.cos(y) + 80 * np.sin(3 * x + y) + np.random.default_rng(31).normal(0, 1, x.shape),)


@program(land)
def hillshade(height):
    """Slopes, their directions and the light on them."""
    down, across = np.gradient(height, 30.0)
    slope = np.arctan(np.hypot(down, across))
    aspect = np.arctan2(-across, down)
    zenith, azimuth = np.radians(45), np.radians(315)
    light = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(azimuth - aspect)
    return np.degrees(slope), (255 * np.clip(light, 0, 1)).astype(np.uint8), np.percentile(np.degrees(slope), [10, 50, 90])


@program(lambda: (np.random.default_rng(32).uniform(-60, 60, (1_500, 2)),))
def distances_on_earth(place):
    """Haversine distances between all cities, and the closest of each."""
    lat, lon = np.radians(place).T
    a = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    far = 2 * 6371 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(far, np.inf)
    return far.argmin(axis=1), far.min(axis=1), (far < 500).sum(axis=1)


@program(lambda: ())
def reaction():
    """Patterns of Gray and Scott: two substances, 200 x 200 points."""
    u, v = np.ones((202, 202)), np.zeros((202, 202))
    u[90:110, 90:110], v[90:110, 90:110] = 0.5, 0.25
    a, b = u[1:-1, 1:-1], v[1:-1, 1:-1]
    for _ in range(400):
        lu = u[:-2, 1:-1] + u[1:-1, :-2] - 4 * a + u[1:-1, 2:] + u[2:, 1:-1]
        lv = v[:-2, 1:-1] + v[1:-1, :-2] - 4 * b + v[1:-1, 2:] + v[2:, 1:-1]
        abb = a * b * b
        a += 0.16 * lu - abb + 0.035 * (1 - a)
        b += 0.08 * lv + abb - (0.035 + 0.065) * b
    return u, v


@program(lambda: ())
def lattice_boltzmann():
    """Air around a cylinder, 400 x 100 points."""
    cx, cy = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1]), np.array([0, 1, 1, 0, -1, -1, -1, 0, 1])
    w = np.array([4 / 9, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36, 1 / 9, 1 / 36])
    x, y = np.meshgrid(range(400), range(100))
    f = 1 + 0.01 * np.random.default_rng(33).normal(size=(100, 400, 9))
    f[:, :, 3] += 2 * (1 + 0.2 * np.cos(2 * np.pi * x / 400 * 4))
    f *= (100 / f.sum(axis=2))[..., None]
    solid = (x - 100) ** 2 + (y - 50) ** 2 < 13**2
    for _ in range(60):
        for i in range(9):
            f[:, :, i] = np.roll(np.roll(f[:, :, i], cx[i], axis=1), cy[i], axis=0)
        back = f[solid][:, [0, 5, 6, 7, 8, 1, 2, 3, 4]]
        rho = f.sum(axis=2)
        ux, uy = (f * cx).sum(axis=2) / rho, (f * cy).sum(axis=2) / rho
        even = np.zeros(f.shape)
        for i in range(9):
            even[:, :, i] = rho * w[i] * (1 + 3 * (cx[i] * ux + cy[i] * uy) + 9 * (cx[i] * ux + cy[i] * uy) ** 2 / 2 - 3 * (ux**2 + uy**2) / 2)
        f += -(1 / 0.6) * (f - even)
        f[solid] = back
    return rho, ux, uy


@program(lambda: ())
def flock():
    """500 birds that keep together: 30 steps."""
    r = np.random.default_rng(34)
    place, speed = r.uniform(0, 500, (500, 2)), r.uniform(-1, 1, (500, 2))
    for _ in range(30):
        dx, dy = np.subtract.outer(place[:, 0], place[:, 0]), np.subtract.outer(place[:, 1], place[:, 1])
        far = np.hypot(dx, dy)
        near, close = (far > 0) & (far < 50), (far > 0) & (far < 25)
        count = np.maximum(near.sum(axis=1), 1).reshape(-1, 1)
        along = near @ speed / count - speed
        centre = near @ place / count - place
        apart = np.dstack((dx, dy))
        apart = np.divide(apart, far[..., None] ** 2, out=np.zeros_like(apart), where=close[..., None]).sum(axis=1)
        speed += 0.05 * along + 0.005 * centre + 0.5 * apart
        size = np.sqrt((speed * speed).sum(axis=1)).reshape(-1, 1)
        speed = np.where(size > 4, speed * 4 / np.maximum(size, 1e-9), speed)
        place = (place + speed) % 500
    return place, speed


@program(lambda: ())
def perlin_noise():
    """Clouds of five octaves, 1024 x 1024."""
    def noise(count, r):
        step = 1024 // count
        grid = np.mgrid[0:count : 1 / step, 0:count : 1 / step].transpose(1, 2, 0) % 1
        angle = 2 * np.pi * r.random((count + 1, count + 1))
        slope = np.dstack((np.cos(angle), np.sin(angle)))
        slope = slope.repeat(step, 0).repeat(step, 1)
        g00, g10, g01, g11 = slope[:-step, :-step], slope[step:, :-step], slope[:-step, step:], slope[step:, step:]
        n00 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1])) * g00, 2)
        n10 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1])) * g10, 2)
        n01 = np.sum(np.dstack((grid[:, :, 0], grid[:, :, 1] - 1)) * g01, 2)
        n11 = np.sum(np.dstack((grid[:, :, 0] - 1, grid[:, :, 1] - 1)) * g11, 2)
        t = 6 * grid**5 - 15 * grid**4 + 10 * grid**3
        n0, n1 = n00 * (1 - t[:, :, 0]) + t[:, :, 0] * n10, n01 * (1 - t[:, :, 0]) + t[:, :, 0] * n11
        return np.sqrt(2) * ((1 - t[:, :, 1]) * n0 + t[:, :, 1] * n1)

    r = np.random.default_rng(35)
    return sum(0.5**k * noise(4 * 2**k, r) for k in range(5))


@program(lambda: ())
def primes():
    """The sieve up to ten million, and the gaps between twins."""
    n = 10_000_000
    is_prime = np.ones(n, dtype=bool)
    is_prime[:2] = False
    is_prime[4::2] = False
    for k in range(3, int(n**0.5) + 1, 2):
        if is_prime[k]:
            is_prime[k * k :: 2 * k] = False
    found = np.flatnonzero(is_prime)
    gap = np.diff(found)
    return found, found[:-1][gap == 2], np.bincount(gap)


def rain():
    r = np.random.default_rng(36)
    return np.where(r.random(36_500) < 0.55, 0.0, r.exponential(0.3, 36_500)), np.datetime64("1920-01-01") + np.arange(36_500)


@program(rain)
def rainfall(inches, day):
    """A century of days: many questions, each on a small array."""
    month = day.astype("datetime64[M]").astype(int) % 12
    year = day.astype("datetime64[Y]").astype(int) + 1970
    wet = inches > 0
    summer = (month >= 5) & (month <= 7)
    by_month = np.array([[inches[month == m].sum(), wet[month == m].mean(), np.median(inches[(month == m) & wet]), inches[month == m].max()] for m in range(12)])
    by_year = np.array([inches[year == y].sum() for y in np.unique(year)])
    dry = np.flatnonzero(np.diff(np.r_[0, ~wet, 0]))
    return by_month, by_year, (dry[1::2] - dry[::2]).max(), np.sum(wet & summer), np.percentile(inches[wet], [25, 50, 75]), np.corrcoef(by_year[1:], by_year[:-1]), np.histogram(inches, 40)


def closes():
    r = np.random.default_rng(37)
    return (100 * np.exp(np.cumsum(r.normal(2e-4, 0.012, (2_520, 50)), axis=0)),)


@program(closes)
def portfolio_weights(price):
    """The efficient frontier from 20,000 random portfolios of 50 shares."""
    change = np.diff(np.log(price), axis=0)
    mean, cov = change.mean(axis=0) * 252, np.cov(change, rowvar=False) * 252
    w = np.random.default_rng(38).random((20_000, 50))
    w /= w.sum(axis=1, keepdims=True)
    gain = w @ mean
    risk = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    ratio = (gain - 0.02) / risk
    best = w[ratio.argmax()]
    top = np.maximum.accumulate(price, axis=0)
    return gain, risk, best, ((price - top) / top).min(axis=0), np.corrcoef(change.T)


@program(lambda: (np.random.default_rng(39).normal(100, 1, 200_000).cumsum() / 1_000,))
def moving_averages(x):
    """Smoothing, bands and crossings of one long series."""
    total = np.cumsum(np.insert(x, 0, 0.0))
    fast, slow = (total[20:] - total[:-20]) / 20, (total[100:] - total[:-100]) / 100
    windows = np.lib.stride_tricks.sliding_window_view(x, 20)
    middle, spread = windows.mean(axis=1), windows.std(axis=1)
    weights = np.exp(np.linspace(-1.0, 0.0, 50))
    smooth = np.convolve(x, weights / weights.sum(), mode="valid")
    cross = np.flatnonzero(np.diff(np.sign(fast[80:] - slow)))
    return middle + 2 * spread, middle - 2 * spread, smooth, cross, windows.max(axis=1) - windows.min(axis=1)


@program(lambda: ())
def asian_options():
    """Paths of a price, and the options on their averages."""
    r = np.random.default_rng(40)
    z = r.standard_normal((50_000, 100))
    z = np.vstack([z, -z])
    path = 100 * np.exp(np.cumsum((0.05 - 0.02) * 0.01 + 0.2 * 0.1 * z, axis=1))
    average, last = path.mean(axis=1), path[:, -1]
    pay = {"asian": np.maximum(average - 100, 0), "european": np.maximum(last - 100, 0), "lookback": path.max(axis=1) - last, "barrier": np.where(path.min(axis=1) > 80, np.maximum(last - 100, 0), 0)}
    return {name: (np.exp(-0.05) * p.mean(), p.std() / np.sqrt(len(p))) for name, p in pay.items()}


@program(lambda: ())
def kalman():
    """A filter that follows a car: 4,000 steps with small matrices."""
    r = np.random.default_rng(41)
    a = np.array([[1, 0, 0.1, 0], [0, 1, 0, 0.1], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    h, q, noise = np.eye(2, 4), 0.01 * np.eye(4), 0.5 * np.eye(2)
    x, p, seen, found = np.zeros(4), np.eye(4), r.normal(size=(4_000, 2)).cumsum(axis=0), []
    for z in seen:
        x = a @ x
        p = a @ p @ a.T + q
        s = h @ p @ h.T + noise
        k = p @ h.T @ np.linalg.inv(s)
        x = x + k @ (z - h @ x)
        p = (np.eye(4) - k @ h) @ p
        found.append(x.copy())
    return np.array(found), p


@program(lambda: ())
def orbits():
    """Planets by Runge and Kutta: 3,000 steps with vectors of a few numbers."""
    mass = np.array([1.0, 3e-6, 9.5e-4])
    place = np.array([[0.0, 0, 0], [1, 0, 0], [5.2, 0, 0]])
    speed = np.array([[0.0, 0, 0], [0, 1, 0], [0, 0.44, 0]])

    def pull(place):
        away = place[:, None, :] - place[None, :, :]
        far = np.sqrt((away**2).sum(axis=-1)) + np.eye(3)
        return -(away * (mass / far**3)[:, :, None]).sum(axis=1)

    track = []
    for _ in range(3_000):
        a1 = pull(place)
        half = speed + 0.005 * a1
        a2 = pull(place + 0.005 * speed)
        place = place + 0.01 * half
        speed = speed + 0.01 * a2
        track.append(np.linalg.norm(place[1] - place[0]))
    return place, speed, np.array(track)


@program(lambda: ())
def salesman():
    """A tour of 60 cities that anneals: 20,000 tries on small arrays."""
    r = np.random.default_rng(42)
    city = r.random((60, 2))
    far = np.sqrt(((city[:, None] - city) ** 2).sum(axis=2))
    tour, warm = np.arange(60), 1.0
    length = far[tour, np.roll(tour, -1)].sum()
    for _ in range(20_000):
        i, j = sorted(r.integers(0, 60, 2))
        new = tour.copy()
        new[i:j] = new[i:j][::-1]
        now = far[new, np.roll(new, -1)].sum()
        if now < length or r.random() < np.exp((length - now) / warm):
            tour, length = new, now
        warm *= 0.9995
    return tour, length


def genes():
    r = np.random.default_rng(43)
    return (r.negative_binomial(5, 0.05, (20_000, 40)).astype(float),)


@program(genes)
def gene_expression(count):
    """Reads of 20,000 genes in 40 samples: normalized, compared, reduced."""
    million = count / count.sum(axis=0) * 1e6
    level = np.log2(million + 1)
    order = np.argsort(level, axis=0)
    mean = np.sort(level, axis=0).mean(axis=1)
    even = np.empty_like(level)
    np.put_along_axis(even, order, mean[:, None], axis=0)
    a, b = even[:, :20], even[:, 20:]
    t = (a.mean(axis=1) - b.mean(axis=1)) / np.sqrt(a.var(axis=1, ddof=1) / 20 + b.var(axis=1, ddof=1) / 20)
    z = (even - even.mean(axis=1, keepdims=True)) / even.std(axis=1, keepdims=True)
    top = np.argsort(-np.abs(t), kind="stable")[:500]
    cov = np.cov(z[top].T)
    return even, t, top, np.linalg.eigvalsh(cov), np.corrcoef(even.T)


def letters():
    r = np.random.default_rng(44)
    words = np.array(["".join(chr(97 + c) for c in r.integers(0, 26, r.integers(2, 9))) for _ in range(5_000)])
    return r.integers(0, 2_000, 200_000), words[(5_000 * r.random(200_000) ** 2).astype(int)]


@program(letters)
def word_counts(document, word):
    """Words counted in documents, weighed, and compared."""
    known, at, total = np.unique(word, return_inverse=True, return_counts=True)
    table = np.zeros((2_000, len(known)))
    np.add.at(table, (document, at), 1)
    weight = table / np.maximum(table.sum(axis=1, keepdims=True), 1) * np.log(2_000 / (1 + (table > 0).sum(axis=0)))
    size = np.linalg.norm(weight, axis=1)
    alike = weight[:200] @ weight.T / (size[:200, None] * size + 1e-12)
    return known, total, np.argsort(-total, kind="stable")[:20], alike, np.argsort(-alike, axis=1, kind="stable")[:, :5]


def measured():
    import tempfile
    r = np.random.default_rng(45)
    path = tempfile.mktemp(".csv")
    np.savetxt(path, r.normal(size=(20_000, 8)), delimiter=",", header="a,b,c,d,e,f,g,h", fmt="%.6f")
    return (path,)


@program(measured)
def table_of_text(path):
    """A file of numbers read, cleaned, and written."""
    import os
    x = np.loadtxt(path, delimiter=",", skiprows=1)
    x = x[(np.abs(x - x.mean(axis=0)) < 3 * x.std(axis=0)).all(axis=1)]
    x = (x - x.min(axis=0)) / (x.max(axis=0) - x.min(axis=0))
    np.savetxt(path + ".out", x, delimiter=",", fmt="%.5f")
    np.save(path + ".npy", x)
    found = np.load(path + ".npy"), os.path.getsize(path + ".out")
    return *found, np.cov(x.T)


@program(lambda: ())
def page_rank():
    """Ranks of 3,000 pages by repeated steps."""
    r = np.random.default_rng(46)
    link = (r.random((3_000, 3_000)) < 0.004).astype(float)
    out = link.sum(axis=0)
    step = np.where(out > 0, link / np.where(out > 0, out, 1), 1 / 3_000)
    rank = np.full(3_000, 1 / 3_000)
    for _ in range(50):
        new = 0.85 * step @ rank + 0.15 / 3_000
        if np.abs(new - rank).sum() < 1e-10:
            break
        rank = new
    return rank, np.argsort(rank)[::-1][:10]


@program(lambda: ())
def sound():
    """A chord made, filtered through its spectrum, and written as whole numbers."""
    t = np.linspace(0, 10, 441_000, endpoint=False)
    x = sum(np.sin(2 * np.pi * f * t) / (k + 1) for k, f in enumerate((220, 277.18, 329.63, 440)))
    x *= np.minimum(1, t * 5) * np.exp(-t / 4)
    x += 0.05 * np.random.default_rng(47).normal(size=t.size)
    spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(t.size, 1 / 44_100)
    spectrum[(f > 2_000) | (np.abs(spectrum) < 50)] = 0
    clean = np.fft.irfft(spectrum, t.size)
    frames = np.lib.stride_tricks.sliding_window_view(clean, 2_048)[::512] * np.hanning(2_048)
    loud = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)
    return (clean / np.abs(clean).max() * 32_767).astype(np.int16), loud, f[np.argsort(np.abs(spectrum))[-8:]]


if __name__ == "__main__":
    import more_programs  # noqa: F401

    main("turbonum")
