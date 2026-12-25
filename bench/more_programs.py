"""More of what people write with numpy: exercises, simulations, learning
algorithms, pictures, money, text and dates, on made-up data."""
import io

import numpy as np

from harness import program


def exercises_data():
    r = np.random.default_rng(101)
    return r.integers(0, 10, 200_000), r.random((1000, 1000)), r.integers(0, 5, (20_000, 3)), r.random((300, 2)), r.random(200_000)


@program(exercises_data)
def hundred_exercises(z, square, rows, points, x):
    """A round through the well-known hundred exercises."""
    board = np.zeros((512, 512), int)
    board[1::2, ::2] = board[::2, 1::2] = 1
    border = np.ones((400, 400))
    border[1:-1, 1:-1] = 0
    normal = (square - square.mean()) / square.std()
    gaps = np.sqrt((points[:, None, 0] - points[None, :, 0]) ** 2 + (points[:, None, 1] - points[None, :, 1]) ** 2)
    nearest = x[np.abs(x - 0.5).argmin()]
    order = square[square[:, 1].argsort()]
    sums = np.add.reduceat(x, np.arange(0, x.size, 10))
    weights = np.bincount(z, x)
    unique = np.unique(rows, axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(x[:50_000], 5).mean(axis=-1)
    blocks = np.lib.stride_tricks.sliding_window_view(square[:200, :200], (3, 3)).sum(axis=(2, 3))
    most = np.bincount(z).argmax()
    top = x[np.argpartition(-x, 10)[:10]]
    spread = np.zeros(1000)
    np.add.at(spread, z[:50_000] * 100 + np.arange(50_000) % 100, x[:50_000])
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 300)), axis=-1).reshape(-1, 2)
    return board.sum(), border.sum(axis=0), normal.max(), gaps, nearest, order[:5], sums, weights, unique, windows, blocks, most, np.sort(top), spread, grid.sum(axis=0), np.tile(np.array([[0, 1], [1, 0]]), (200, 200)).trace(), np.unravel_index(square.argmax(), square.shape)


def weather_chain(n=6_000, states=12, kinds=30):
    r = np.random.default_rng(102)
    move, show, first = r.random((states, states)) + 5 * np.eye(states), r.random((states, kinds)) ** 3, r.random(states)
    return move / move.sum(1, keepdims=True), show / show.sum(1, keepdims=True), first / first.sum(), r.integers(0, kinds, n)


@program(weather_chain)
def hidden_markov(move, show, first, seen):
    """The likeliest path of hidden states, and the odds of each: two loops over time."""
    logs, before = np.log(move), np.log(first) + np.log(show[:, seen[0]])
    back = np.zeros((len(seen), len(first)), int)
    for t in range(1, len(seen)):
        scores = before[:, None] + logs
        back[t] = scores.argmax(axis=0)
        before = scores.max(axis=0) + np.log(show[:, seen[t]])
    path = [int(before.argmax())]
    for t in range(len(seen) - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    alpha, total = first * show[:, seen[0]], 0.0
    for k in seen[1:]:
        scale = alpha.sum()
        total += np.log(scale)
        alpha = (alpha / scale) @ move * show[:, k]
    return np.array(path[::-1]), before.max(), total + np.log(alpha.sum())


@program(lambda: (np.random.default_rng(103).choice([-1, 1], (256, 256)),))
def magnet(spins):
    """The Ising model on a chequerboard, 40 sweeps."""
    r, spins = np.random.default_rng(7), spins.copy()
    dark = np.indices(spins.shape).sum(axis=0) % 2 == 0
    energy = []
    for _ in range(40):
        for mask in (dark, ~dark):
            near = np.roll(spins, 1, 0) + np.roll(spins, -1, 0) + np.roll(spins, 1, 1) + np.roll(spins, -1, 1)
            cost = 2 * spins * near
            flip = (cost <= 0) | (r.random(spins.shape) < np.exp(-cost / 2.27))
            spins = np.where(mask & flip, -spins, spins)
        energy.append(-(spins * np.roll(spins, 1, 0) + spins * np.roll(spins, 1, 1)).mean())
    return spins, np.array(energy), np.abs(spins.mean())


@program(lambda: (512, 200))
def water_waves(n, steps):
    """The wave equation in single precision, with walls that swallow."""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    now = np.exp(-((x - n / 3) ** 2 + (y - n / 2) ** 2) / 50).astype(np.float32)
    before, speed = now.copy(), np.where(x > n * 0.6, np.float32(0.15), np.float32(0.4))
    damp = np.ones((n, n), np.float32)
    damp[:20] = damp[-20:] = damp[:, :20] = damp[:, -20:] = 0.95
    for _ in range(steps):
        bend = np.zeros_like(now)
        bend[1:-1, 1:-1] = now[2:, 1:-1] + now[:-2, 1:-1] + now[1:-1, 2:] + now[1:-1, :-2] - 4 * now[1:-1, 1:-1]
        now, before = (2 * now - before + speed * bend) * damp, now
    return now, np.abs(now).max(), (now**2).sum(axis=0)


@program(lambda: (30, 4001))
def rule_thirty(rule, width):
    """An automaton of one line, 2,000 generations."""
    table = np.array([(rule >> k) & 1 for k in range(8)], np.uint8)
    rows = np.zeros((2000, width), np.uint8)
    rows[0, width // 2] = 1
    for t in range(1, len(rows)):
        row = rows[t - 1]
        rows[t] = table[4 * np.roll(row, 1) + 2 * row + np.roll(row, -1)]
    return rows.sum(axis=1), np.packbits(rows, axis=1), rows[-1]


@program(lambda: (np.random.default_rng(104).gamma(2, 30, 2_000), np.random.default_rng(105).gamma(2.2, 30, 1_800)))
def bootstrap(before, after):
    """How sure is a difference: 4,000 samples drawn again, and labels shuffled."""
    r = np.random.default_rng(8)
    one = before[r.integers(0, len(before), (4_000, len(before)))].mean(axis=1)
    two = after[r.integers(0, len(after), (4_000, len(after)))].mean(axis=1)
    both, found = np.concatenate([before, after]), []
    for _ in range(1_000):
        mixed = r.permutation(both)
        found.append(mixed[: len(before)].mean() - mixed[len(before) :].mean())
    found = np.array(found)
    return np.percentile(two - one, [2.5, 50, 97.5]), (np.abs(found) >= abs(after.mean() - before.mean())).mean(), np.histogram(one, 50)


def marketing(n=60_000, columns=12):
    r = np.random.default_rng(106)
    x = r.normal(size=(n, columns))
    return x, 3 * (x[:, 0] > 0.3) + x[:, 1] * x[:, 2] + r.normal(0, 0.3, n)


@program(marketing)
def boosted_stumps(x, y):
    """Gradient boosting with histograms: 25 rounds of one split."""
    edges = np.quantile(x, np.linspace(0, 1, 65)[1:-1], axis=0)
    bins = np.stack([np.searchsorted(edges[:, k], x[:, k]) for k in range(x.shape[1])], axis=1)
    guess, rules = np.full(len(y), y.mean()), []
    for _ in range(25):
        rest, best = y - guess, (-np.inf,)
        for k in range(x.shape[1]):
            sums, counts = np.bincount(bins[:, k], rest, 64), np.bincount(bins[:, k], minlength=64)
            left, n = np.cumsum(sums)[:-1], np.cumsum(counts)[:-1]
            gain = left**2 / n + (sums.sum() - left) ** 2 / (len(y) - n)
            at = int(gain.argmax())
            if gain[at] > best[0]:
                best = gain[at], k, at, left[at] / n[at], (sums.sum() - left[at]) / (len(y) - n[at])
        _, k, at, low, high = best
        guess = guess + 0.3 * np.where(bins[:, k] <= at, low, high)
        rules.append((k, at))
    return guess, np.array(rules), ((y - guess) ** 2).mean()


def ratings(users=600, films=400, taste=8):
    r = np.random.default_rng(107)
    full = r.normal(size=(users, taste)) @ r.normal(size=(films, taste)).T + r.normal(0, 0.5, (users, films))
    seen = r.random((users, films)) < 0.15
    return np.where(seen, full, 0), seen


@program(ratings)
def recommend(table, seen):
    """Films for users by alternating least squares: thousands of small systems."""
    r, k = np.random.default_rng(9), 8
    users, films = r.normal(0, 0.1, (table.shape[0], k)), r.normal(0, 0.1, (table.shape[1], k))
    for _ in range(3):
        for i in range(len(users)):
            mine = films[seen[i]]
            users[i] = np.linalg.solve(mine.T @ mine + 0.5 * np.eye(k), mine.T @ table[i, seen[i]])
        for j in range(len(films)):
            mine = users[seen[:, j]]
            films[j] = np.linalg.solve(mine.T @ mine + 0.5 * np.eye(k), mine.T @ table[seen[:, j], j])
    guess = users @ films.T
    return np.sqrt(((guess - table)[seen] ** 2).mean()), np.argsort(-np.where(seen, -np.inf, guess), axis=1, kind="stable")[:, :10]


def sequences(steps=60, batch=64, inputs=32, hidden=96):
    r = np.random.default_rng(108)
    return r.normal(size=(steps, batch, inputs)), r.normal(0, 0.1, (4 * hidden, inputs)), r.normal(0, 0.1, (4 * hidden, hidden)), r.normal(0, 0.1, 4 * hidden)


@program(sequences)
def lstm(x, w, u, b):
    """A recurrent layer over a batch of sequences, forwards, ten times."""
    hidden = u.shape[1]
    for _ in range(10):
        h, c, out = np.zeros((x.shape[1], hidden)), np.zeros((x.shape[1], hidden)), []
        for t in range(len(x)):
            z = x[t] @ w.T + h @ u.T + b
            gates = 1 / (1 + np.exp(-z[:, : 3 * hidden]))
            i, f, o = gates[:, :hidden], gates[:, hidden : 2 * hidden], gates[:, 2 * hidden :]
            c = f * c + i * np.tanh(z[:, 3 * hidden :])
            h = o * np.tanh(c)
            out.append(h)
    return np.stack(out), c


@program(lambda: (100 * np.exp(np.cumsum(np.random.default_rng(109).normal(0.0002, 0.01, (2_520, 200)), axis=0)),))
def backtest(prices):
    """Strategies on 200 shares over ten years: momentum, drawdowns, turnover."""
    change = np.diff(np.log(prices), axis=0)
    found = []
    for days in (21, 63, 126, 252):
        past = np.log(prices[days:-1] / prices[: -days - 1])
        rank = past.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
        weights = np.where(rank >= 160, 1 / 40, np.where(rank < 40, -1 / 40, 0.0))
        daily = (weights * change[days:]).sum(axis=1)
        worth = np.cumprod(1 + daily)
        fall = worth / np.maximum.accumulate(worth) - 1
        found.append((daily.mean() / daily.std() * np.sqrt(252), fall.min(), np.abs(np.diff(weights, axis=0)).sum(axis=1).mean(), worth[-1]))
    return np.array(found), np.corrcoef(change[:, :40].T)


@program(lambda: (np.datetime64("2020-01-01", "s") + np.sort(np.random.default_rng(110).integers(0, 3 * 365 * 86_400, 300_000)).astype("m8[s]"),))
def calendar(when):
    """Dates: parts, working days, months, gaps and business hours."""
    day, month, year = when.astype("M8[D]"), when.astype("M8[M]"), when.astype("M8[Y]")
    hour = (when - day).astype("m8[h]").astype(int)
    weekday = (day.astype(int) + 3) % 7
    open_ = (hour >= 9) & (hour < 17) & np.is_busday(day)
    per_month = np.unique(month, return_counts=True)
    gaps = np.diff(when) / np.timedelta64(1, "m")
    return hour, weekday, open_.sum(), per_month[1], (month - year).astype(int), gaps.max(), np.busday_count(day[:20_000], day[-20_000:]), np.histogram(hour, 24)[0], np.bincount(weekday * 24 + hour, minlength=168).reshape(7, 24)


def staff_records(n=100_000):
    r = np.random.default_rng(111)
    t = np.zeros(n, dtype=[("id", "i8"), ("team", "i4"), ("age", "i2"), ("pay", "f8"), ("city", "U8")])
    t["id"], t["team"], t["age"], t["pay"] = np.arange(n), r.integers(0, 50, n), r.integers(18, 67, n), r.lognormal(8, 0.4, n).round(2)
    t["city"] = np.array(["Oslo", "Rome", "Lima", "Quito", "Cairo", "Delhi"])[r.integers(0, 6, n)]
    return (t,)


@program(staff_records)
def records(t):
    """Structured arrays: fields, sorting, groups without another library."""
    old = t[(t["age"] > 40) & (t["pay"] > 3_000)]
    order = np.argsort(t["pay"], kind="stable")
    teams, place = np.unique(t["team"], return_inverse=True)
    mean = np.bincount(place, t["pay"]) / np.bincount(place)
    most = np.full(len(teams), -np.inf)
    np.maximum.at(most, place, t["pay"])
    cities, counts = np.unique(t["city"], return_counts=True)
    table = np.sort(t[["team", "age"]][:20_000], order=["team", "age"])
    return len(old), old["id"][:100], t["id"][order[-10:]], mean, most, cities, counts, table["age"][:50], t["pay"][t["city"] == "Rome"].mean()


@program(lambda: (np.array([f"{a.title()} {b}-{k}" for k, (a, b) in enumerate(zip(np.random.default_rng(112).choice(["anna", "bob", "carla", "dmitri"], 60_000), np.random.default_rng(113).choice(["Main St", "Oak Ave", "High Rd"], 60_000)))]),))
def text_columns(names):
    """Texts in arrays: case, search, replace, split, numbers in them."""
    low = np.strings.lower(names)
    dash = np.strings.rfind(names, "-")
    number = np.strings.slice(names, dash + 1, np.strings.str_len(names)).astype(int)
    who = np.strings.partition(low, " ")[0]
    kinds, counts = np.unique(who, return_counts=True)
    return low[:10], np.strings.replace(names, "St", "Street")[:10], number.sum(), kinds, counts, np.strings.startswith(low, "anna").sum(), np.strings.count(low, "a").sum(), np.strings.isalpha(who).all(), np.strings.add(who, "@mail")[:5]


@program(lambda: (np.random.default_rng(114).integers(0, 2**63, (20_000, 4), np.uint64), np.random.default_rng(115).integers(0, 2**63, (40, 4), np.uint64)))
def fingerprints(table, asked):
    """Molecules as bits: the likest by Tanimoto, bits by hand and packed."""
    ones = np.bitwise_count(table).sum(axis=1)
    found = []
    for q in asked:
        both = np.bitwise_count(table & q).sum(axis=1)
        share = both / (ones + np.bitwise_count(q).sum() - both)
        best = np.argsort(-share, kind="stable")[:5]
        found.append((best, share[best]))
    bits = np.unpackbits(table[:5_000].view(np.uint8), axis=1)
    return [f[0] for f in found], np.array([f[1] for f in found]), bits.mean(axis=0), np.packbits(bits ^ bits[:1], axis=1).sum(), (table >> np.uint64(5) & np.uint64(7)).sum(axis=0)


@program(lambda: (np.random.default_rng(116).integers(0, 256, (480, 640, 3), np.uint8),))
def warp(image):
    """A picture turned and made larger between its points, brightness by gamma."""
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    a = np.deg2rad(20)
    u, v = np.cos(a) * (x - w / 2) + np.sin(a) * (y - h / 2) + w / 2, -np.sin(a) * (x - w / 2) + np.cos(a) * (y - h / 2) + h / 2
    left, up = np.clip(np.floor(u).astype(int), 0, w - 2), np.clip(np.floor(v).astype(int), 0, h - 2)
    fx, fy = np.clip(u - left, 0, 1)[..., None], np.clip(v - up, 0, 1)[..., None]
    out = image[up, left] * (1 - fx) * (1 - fy) + image[up, left + 1] * fx * (1 - fy) + image[up + 1, left] * (1 - fx) * fy + image[up + 1, left + 1] * fx * fy
    light = (255 * (out / 255) ** (1 / 2.2)).astype(np.uint8)
    hidden = (image & 0xFE) | (light >> 7)
    return light, hidden, np.flip(image, 1)[::4, ::4], np.pad(image, ((8, 8), (8, 8), (0, 0)), mode="reflect").shape, np.rot90(image).sum(axis=(0, 1))


@program(lambda: (320, 240))
def ray_tracer(width, height):
    """Three balls, their light and shadows."""
    x, y = np.meshgrid(np.linspace(-1.33, 1.33, width), np.linspace(1, -1, height))
    ray = np.stack([x, y, np.ones_like(x)], axis=-1).reshape(-1, 3)
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    balls = [(np.array([0.0, -0.1, 3.0]), 0.6, np.array([1, 0.3, 0.3])), (np.array([0.9, 0.2, 3.5]), 0.5, np.array([0.3, 1, 0.3])), (np.array([0, -100.7, 3.0]), 100, np.array([0.8, 0.8, 0.8]))]
    light, start = np.array([5, 5, -5.0]), np.zeros(3)

    def hit(start, ray, ball, size):
        away = start - ball
        b = 2 * (ray * away).sum(axis=-1)
        c = (away * away).sum(axis=-1) - size**2
        under = b * b - 4 * c
        root = np.sqrt(np.maximum(under, 0))
        near, far = (-b - root) / 2, (-b + root) / 2
        t = np.where(near > 1e-4, near, far)
        return np.where((under > 0) & (t > 1e-4), t, np.inf)

    far = np.stack([hit(start, ray, ball, size) for ball, size, _ in balls])
    first, depth = far.argmin(axis=0), far.min(axis=0)
    seen, picture = np.isfinite(depth), np.zeros((len(ray), 3))
    at = ray[seen] * depth[seen, None]
    centre, colour = np.stack([b[0] for b in balls])[first[seen]], np.stack([b[2] for b in balls])[first[seen]]
    up = at - centre
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    to = light - at
    to /= np.linalg.norm(to, axis=1, keepdims=True)
    dark = np.min([hit(at + 1e-3 * up, to, ball, size) for ball, size, _ in balls], axis=0) < np.inf
    bright = np.clip((up * to).sum(axis=1), 0, 1) * np.where(dark, 0.3, 1.0)
    picture[seen] = colour * (0.1 + 0.9 * bright[:, None])
    return (picture.reshape(height, width, 3) * 255).astype(np.uint8), seen.mean()


@program(lambda: (np.random.default_rng(117).random((60, 2)) * 500, np.random.default_rng(118).random((60, 3)) * 255))
def mosaic(seeds, colours):
    """Every point of a picture belongs to its closest seed."""
    y, x = np.mgrid[0:500, 0:500]
    far = (y[..., None] - seeds[:, 0]) ** 2 + (x[..., None] - seeds[:, 1]) ** 2
    owner = far.argmin(axis=-1)
    area = np.bincount(owner.ravel(), minlength=len(seeds))
    centre = np.stack([np.bincount(owner.ravel(), y.ravel()) / area, np.bincount(owner.ravel(), x.ravel()) / area], axis=1)
    lines = (owner[1:, 1:] != owner[:-1, 1:]) | (owner[1:, 1:] != owner[1:, :-1])
    return colours[owner].astype(np.uint8), area, centre, lines.sum()


@program(lambda: (np.linspace(0, 10, 20_000), np.random.default_rng(119).normal(0, 0.2, 20_000)))
def trend_lines(x, noise):
    """Polynomials fitted, evaluated, multiplied; smoothing by convolution."""
    y = 0.02 * x**3 - 0.3 * x**2 + x + noise
    fits = [np.polyfit(x, y, k) for k in range(1, 6)]
    left = [((np.polyval(f, x) - y) ** 2).sum() for f in fits]
    window = np.hanning(101)
    smooth = np.convolve(y, window / window.sum(), mode="same")
    slope = np.gradient(smooth, x)
    turn = np.flatnonzero(np.diff(np.sign(slope)))
    return fits, np.array(left), smooth, turn, np.roots(fits[2]), np.trapezoid(smooth, x), np.interp([1.5, 2.5], x, smooth), np.polymul(fits[1], fits[2])


@program(lambda: (np.where((lambda r: r < 0.04)(np.random.default_rng(120).random((260, 260))), np.random.default_rng(121).integers(1, 100, (260, 260)).astype(float), np.inf),))
def shortest_ways(gaps):
    """Floyd and Warshall between 260 towns."""
    far = gaps.copy()
    np.fill_diagonal(far, 0)
    for k in range(len(far)):
        far = np.minimum(far, far[:, k, None] + far[k])
    reached = np.isfinite(far)
    return far, reached.sum(axis=1), np.where(reached, far, 0).max(), np.unravel_index(np.where(reached, far, -1).argmax(), far.shape)


@program(lambda: (np.random.default_rng(122).normal(15, 8, (3_650, 60)), np.random.default_rng(123).random((3_650, 60)) < 0.05))
def masked_weather(t, gone):
    """Temperatures with gaps, as masked arrays and with NaN."""
    m = np.ma.masked_array(t, gone)
    nan = np.where(gone, np.nan, t)
    year = nan.reshape(10, 365, 60)
    normal = np.nanmean(year, axis=0)
    odd = nan - np.tile(normal, (10, 1))
    return m.mean(axis=0).filled(0), m.std(axis=0).filled(0), m.max(), np.ma.median(m[:, :10], axis=0).filled(0), np.nanpercentile(nan, [5, 95], axis=0), np.nanmax(np.abs(odd)), (m > 25).sum(axis=0).filled(0), np.nanargmax(nan, axis=0), m.anom(axis=0).filled(0).sum()


@program(lambda: (np.random.default_rng(124).normal(size=(20_000, 128)).astype(np.float32), np.random.default_rng(125).normal(size=(50, 128)).astype(np.float32)))
def embeddings(table, asked):
    """The closest texts by the cosine of their vectors; duplicates dropped."""
    unit = table / np.linalg.norm(table, axis=1, keepdims=True)
    q = asked / np.linalg.norm(asked, axis=1, keepdims=True)
    like = q @ unit.T
    best = np.argpartition(-like, 10, axis=1)[:, :10]
    score = np.take_along_axis(like, best, axis=1)
    order = np.argsort(-score, axis=1, kind="stable")
    codes = np.clip(np.round(unit * 127), -127, 127).astype(np.int8)
    rough = q @ (codes.astype(np.float32).T / 127)
    return np.take_along_axis(best, order, axis=1), np.take_along_axis(score, order, axis=1), np.abs(rough - like).max(), (like > 0.2).sum(axis=1), unit.mean(axis=0)


@program(lambda: (np.random.default_rng(126).normal(size=(200_000, 2)) @ np.array([[1, 0.5], [0, 0.8]]),))
def scatter_counts(points):
    """Many points as a map of counts, and shares within rings."""
    x, y = points.T
    counts, a, b = np.histogram2d(x, y, bins=80, range=[[-4, 4], [-4, 4]])
    r = np.hypot(x, y)
    ring = np.digitize(r, [0.5, 1, 1.5, 2, 3])
    angle = np.degrees(np.arctan2(y, x)) % 360
    rose = np.histogram(angle, bins=np.arange(0, 361, 10), weights=r)[0]
    return counts, a, np.bincount(ring, minlength=6) / len(r), [r[ring == k].mean() for k in range(6)], rose, np.quantile(r, [0.5, 0.9, 0.99]), np.cov(points.T)


@program(lambda: ("".join(np.random.default_rng(127).choice(list("ACGT"), 1_500)), "".join(np.random.default_rng(128).choice(list("ACGT"), 1_400))))
def sequences_aligned(a, b):
    """The edits between two pieces of DNA, by rows; counts of triples."""
    x, y = np.frombuffer(a.encode(), np.uint8), np.frombuffer(b.encode(), np.uint8)
    steps = np.arange(len(y) + 1)
    row = steps.copy()
    for k, letter in enumerate(x):
        new = np.minimum(row[:-1] + (y != letter), row[1:] + 1)
        new = np.concatenate([[k + 1], new])
        row = np.minimum.accumulate(new - steps) + steps
    code = np.searchsorted(np.frombuffer(b"ACGT", np.uint8), x)
    triples = np.bincount(code[:-2] * 16 + code[1:-1] * 4 + code[2:], minlength=64)
    same = (x[:, None] == y[None, :]).sum()
    return row[-1], triples, same, (code == 1).sum() + (code == 2).sum()


def survey(n=4_000):
    r = np.random.default_rng(129)
    return r.normal(size=(n, 12)) @ r.normal(size=(12, 12)), r.normal(size=n)


@program(survey)
def small_models(x, y):
    """Ridge with ten folds and eight strengths, and components of 12 columns."""
    folds, found = np.arange(len(x)) % 10, []
    for strength in np.logspace(-3, 4, 8):
        errors = []
        for k in range(10):
            a, b = x[folds != k], y[folds != k]
            mean, spread = a.mean(axis=0), a.std(axis=0)
            z = (a - mean) / spread
            w = np.linalg.solve(z.T @ z + strength * np.eye(12), z.T @ (b - b.mean()))
            errors.append(((y[folds == k] - b.mean() - (x[folds == k] - mean) / spread @ w) ** 2).mean())
        found.append(np.mean(errors))
    values, vectors = np.linalg.eigh(np.cov(x.T))
    return np.array(found), values[::-1], np.abs(x @ vectors[:, -2:]).mean(axis=0), np.linalg.cond(x), np.linalg.matrix_rank(x), np.linalg.det(np.corrcoef(x.T))


@program(lambda: ({f"layer{k}": np.random.default_rng(130 + k).normal(size=(400, 300)).astype("f4" if k % 2 else "f8") for k in range(8)},))
def saved_model(layers):
    """Arrays kept in a file of their own kind and read again."""
    one, many = io.BytesIO(), io.BytesIO()
    np.save(one, layers["layer0"])
    np.savez(many, **layers)
    one.seek(0)
    many.seek(0)
    again = np.load(many)
    sizes = {k: again[k].nbytes for k in again.files}
    flat = np.concatenate([again[k].ravel() for k in again.files])
    kept = np.abs(flat) > np.quantile(np.abs(flat), 0.9)
    return np.load(one).sum(), sizes["layer1"], np.where(kept, flat, 0).astype("f4").tobytes()[:64], kept.mean(), flat.std(), np.array_equal(again["layer3"], layers["layer3"])


@program(lambda: (np.random.default_rng(140).random((512, 512)) + np.hypot(*(np.mgrid[0:512, 0:512] - 256)) / 200,))
def blurred_picture(image):
    """A picture blurred and restored through its two-dimensional spectrum."""
    y, x = np.mgrid[0:512, 0:512] - 256
    kernel = np.exp(-(x**2 + y**2) / 18.0)
    kernel = np.fft.fft2(np.fft.ifftshift(kernel / kernel.sum()))
    blurred = np.fft.ifft2(np.fft.fft2(image) * kernel).real
    restored = np.fft.ifft2(np.fft.fft2(blurred) * kernel.conj() / (np.abs(kernel) ** 2 + 1e-3)).real
    power = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean()))) ** 2
    ring = np.hypot(x, y).astype(int)
    return blurred, restored, np.bincount(ring.ravel(), power.ravel()) / np.bincount(ring.ravel()), np.fft.rfft2(image)[:8, :8], np.abs(restored - image).mean()
