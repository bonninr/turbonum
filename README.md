# turbonum

[![Wheels](https://github.com/bonninr/turbonum/actions/workflows/wheels.yml/badge.svg)](https://github.com/bonninr/turbonum/actions/workflows/wheels.yml) [![Release](https://img.shields.io/github/v/release/bonninr/turbonum)](https://github.com/bonninr/turbonum/releases) [![BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

turbonum runs numpy on all cores. Programs stay as they are, and results are the same bit for bit; the few exceptions, about NaN and warnings, are listed below, and those of ARM64 and macOS under [Build and test](#build-and-test).

| Measured on 12 cores | Against numpy |
|---|---|
| 40 whole programs, geometric mean | **3.28x** |
| 44 single operations on 2,000,000 values, geometric mean | **17.53x** |

Conditions and every single figure are under [Speed](#speed).

## Install

```
pip install --find-links https://github.com/bonninr/turbonum/releases/expanded_assets/v0.1.0 \
    turbonum==0.1.0
```

Wheels for Python 3.12 to 3.15 on Linux (x86-64, ARM64), Windows (x86-64, ARM64) and macOS (Intel, Apple silicon). Needs numpy 2.5; chains of operations run in one pass on Python 3.13. From source, with a C++20 compiler: `pip install git+https://github.com/bonninr/turbonum`.

## Use

```python
import turbonum
turbonum.install()
```

## What may differ from numpy

In a chain of operations, on Python 3.13:

- Where two NaNs meet, which one is kept: only the sign and the bits of the NaN show it.
- A warning may come after that of a calculation with plain numbers in the same statement. Where an error ends the statement, warnings of its last operations are left out.
- `(a < b) // c` of large booleans gives its result, where numpy reports a type error on some systems.

## What is faster

- **Element-wise functions**: `exp`, `log`, `sin`, `tanh`, `power`, `arctan2`, `floor_divide`, `sqrt` and others (`turbonum.UFUNCS`), operators such as `a + b` included.
- **Long arrays**: `np.sort`, `np.argsort`, `np.unique`, `np.isin`, `np.median`, `np.nanmedian`, `np.percentile`, `np.quantile`, `np.nonzero`, `np.where`, `np.bincount` and integer `np.cumsum`, on kernels of their own for 32-bit and 64-bit numbers.
- **Chains of operations** (Python 3.13): in `(a - b) * c + d` each result that goes straight into the next operation is held back, and the chain runs in one pass, in blocks that fit the first cache.
- **Reductions**: `sum`, `mean`, `prod`, `min`, `max`, `any` and `all` over any axes, `std`, `var`, `argmin`, `argmax`, `cumsum`, the running versions of sums, products and extremes, and `nansum`, `nanmean`, `nanstd`, `nanvar`.
- **Selections**: `a[mask]`, `a[places]`, `a[rows, columns]`, `a[mask] = value`, slice assignment, `np.where`, `np.take_along_axis`, `np.put_along_axis`, `np.add.at`, and operations with `out=` and `where=`.
- **Copies**: `copy`, `astype`, `np.concatenate`, `np.dstack`, `np.roll`, `np.copyto`, `np.nan_to_num`.
- **Products**: whole numbers and booleans in `@`, `np.matmul` and `np.dot`; stacks of matrices times vectors; `np.einsum`, `np.add.outer`, `np.convolve` and `np.correlate`.
- **Fourier transforms** of many lines: `np.fft.fft`, `rfft` and their inverses.
- **Text**: `np.loadtxt` and `np.savetxt` of numbers, and `np.unique` of short texts.
- **Dates**: days to months and to years with `astype`.
- **Many small calls**: operators, `@`, reductions, indexing, `np.roll`, `np.eye`, `np.unique` of numbers, `np.linalg.inv`, `solve` and `norm`, and random numbers for a few items at a time, by a shorter way to the same loops.
- **Random numbers**: `random`, `uniform`, `normal`, `standard_normal`, `integers` and `exponential` of `numpy.random.default_rng()` and of the older functions, with the same sequence and the same state after it.
- **Counts**: `np.histogram`, `np.digitize`, `np.lexsort`.
- **Large new arrays**: up to 256 MB of freed arrays stay with the process, so that the next ones need no fresh pages; `turbonum.install(keep=0)` turns this off.
- **Rows of a matrix**: `np.median`, `np.percentile`, `np.quantile`, `np.sort` and `np.argsort` along the last axis; the last two along the first one as well.
- **Lookups**: `np.interp` and `np.searchsorted`.
- **Short arrays**: `np.sort` of 64-bit numbers and the math functions with kernels of their own (`exp`, `log`, `sin`, `cos`, `arctan`, `power`, `arctan2`, `fmod`, `remainder`, `floor_divide`), from a few items on, on processors with AVX2.

## Speed

Speed-up over numpy 2.5.5, 2,000,000 values, 24 threads on a 12-core Ryzen 9 5900X with Linux, otherwise idle, median of 5 rounds (`python bench/bench.py 2000000 5`). float64 unless noted; `ids` are integers below 1000:

<details>
<summary>All 44 cases</summary>

| Case | numpy ms | turbonum ms | Faster |
|---|---|---|---|
| unique, integers | 590.87 | 2.33 | 254.01x |
| searchsorted | 240.29 | 2.02 | 118.93x |
| interp | 302.87 | 3.41 | 88.95x |
| floor_divide | 40.89 | 0.47 | 87.25x |
| unique, ids | 41.73 | 0.49 | 85.25x |
| sort, stable | 189.95 | 2.26 | 84.17x |
| argsort, stable | 249.26 | 3.19 | 78.20x |
| unique, inverse | 54.30 | 0.86 | 62.95x |
| argsort, stable, ids | 112.13 | 1.94 | 57.71x |
| median, rows | 22.76 | 0.48 | 47.09x |
| percentile, rows | 19.64 | 0.50 | 39.54x |
| percentile | 35.80 | 1.03 | 34.80x |
| fmod | 15.23 | 0.44 | 34.61x |
| isin | 106.21 | 3.17 | 33.49x |
| exp | 8.79 | 0.39 | 22.55x |
| arctan2 | 34.67 | 1.56 | 22.19x |
| argsort | 60.58 | 2.78 | 21.80x |
| sin | 17.25 | 0.92 | 18.82x |
| median | 16.77 | 0.91 | 18.36x |
| isin, ids | 5.78 | 0.32 | 17.87x |
| nanmedian | 19.34 | 1.10 | 17.63x |
| argsort, rows | 28.60 | 1.80 | 15.92x |
| where | 7.02 | 0.46 | 15.11x |
| arctan | 16.51 | 1.13 | 14.66x |
| power | 24.41 | 1.69 | 14.45x |
| sort, rows | 11.97 | 0.83 | 14.38x |
| log | 9.25 | 0.71 | 13.09x |
| unique, counts | 31.65 | 2.52 | 12.55x |
| hypot | 37.09 | 3.08 | 12.02x |
| sort, integers | 23.41 | 2.18 | 10.76x |
| cbrt | 29.00 | 2.94 | 9.86x |
| unique | 22.40 | 2.36 | 9.47x |
| sort | 20.47 | 2.24 | 9.12x |
| log1p | 18.35 | 2.03 | 9.04x |
| bincount | 6.06 | 0.71 | 8.47x |
| tanh | 23.28 | 3.13 | 7.45x |
| sqrt | 2.40 | 0.35 | 6.82x |
| sort, float32 | 12.37 | 2.10 | 5.89x |
| x * 2.5 + y | 3.70 | 0.75 | 4.91x |
| cumsum, integers | 2.88 | 0.78 | 3.71x |
| nonzero | 0.89 | 0.25 | 3.51x |
| x + y | 1.04 | 0.41 | 2.53x |
| exp, 1000 items | 5.15 | 3.07 | 1.68x |
| sort, 1000 items | 5.66 | 3.69 | 1.53x |
| geometric mean of 44 cases | | | **17.53x** |

</details>

Forty whole programs from well-known tutorials, over made-up data of a realistic size, 24 threads on a 12-core Ryzen 9 3900X with Linux: the median of 3 rounds (`python bench/programs.py --rounds 3`). Results are identical in all of them:

<details>
<summary>All 40 programs</summary>

| Program | numpy ms | turbonum ms | Faster |
|---|---|---|---|
| web log | 404.3 | 29.5 | 13.69x |
| distances on earth | 76.2 | 7.6 | 10.02x |
| table of text | 52.9 | 6.7 | 7.84x |
| photo | 211.0 | 29.2 | 7.23x |
| vegetation | 162.5 | 23.4 | 6.96x |
| perlin noise | 967.9 | 150.1 | 6.45x |
| k means | 554.1 | 86.6 | 6.40x |
| n body | 456.4 | 81.1 | 5.63x |
| mandelbrot | 276.7 | 50.8 | 5.45x |
| random walks | 57.8 | 10.7 | 5.43x |
| hillshade | 129.2 | 24.7 | 5.23x |
| sensor | 138.9 | 26.8 | 5.18x |
| heat | 394.4 | 84.2 | 4.69x |
| option prices | 64.6 | 13.8 | 4.67x |
| equalize | 120.8 | 26.4 | 4.57x |
| moving averages | 36.9 | 8.2 | 4.48x |
| portfolio risk | 116.1 | 28.3 | 4.10x |
| salesman | 350.4 | 85.6 | 4.09x |
| portfolio weights | 65.7 | 17.3 | 3.79x |
| flock | 300.8 | 80.7 | 3.73x |
| asian options | 156.3 | 43.3 | 3.61x |
| kalman | 99.1 | 30.8 | 3.22x |
| word counts | 123.3 | 39.8 | 3.10x |
| attention | 35.5 | 12.4 | 2.86x |
| orbits | 104.2 | 39.8 | 2.62x |
| primes | 16.8 | 6.9 | 2.43x |
| logistic regression | 58.8 | 24.6 | 2.39x |
| sound | 55.9 | 27.8 | 2.01x |
| game of life | 33.7 | 17.2 | 1.96x |
| nearest neighbours | 66.2 | 33.8 | 1.96x |
| gene expression | 37.3 | 19.8 | 1.89x |
| page rank | 222.2 | 129.2 | 1.72x |
| reaction | 134.3 | 82.3 | 1.63x |
| lattice boltzmann | 336.5 | 216.2 | 1.56x |
| convolution layer | 10.1 | 6.9 | 1.47x |
| rainfall | 4.7 | 3.2 | 1.45x |
| softmax classifier | 108.8 | 76.0 | 1.43x |
| linear regression | 38.6 | 28.5 | 1.35x |
| neural network | 117.5 | 113.7 | 1.03x |
| svd compression | 184.5 | 185.3 | 1.00x |
| geometric mean | | | **3.28x** |

</details>

| Slower than numpy | Speed |
|---|---|
| `np.unique` with `return_inverse=True`, 36,500 spread integers | 0.84x |

Programs that spend their time in products of matrices stay near 1x: numpy's own library already runs those on all cores.

A single light operation or a sum over less than 3 MB (393,216 numbers of `float64`) runs on one core, near the speed of numpy; chains of operations and functions such as `exp` use all cores from much shorter arrays on.

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the 44 single operations with 1,000,000 values reach **3.44x**. Highest: `unique` with the inverse 39.2x, `isin` 24.1x. Lowest: `exp` of 1000 items 1.00x, `sort` of 1000 items 1.11x, `nonzero` 1.17x, `x * 2.5 + y` 1.20x.

## How it works

numpy has an official call to replace one of the inner loops of a ufunc (`PyUFunc_ReplaceLoopBySignature`). turbonum puts a loop there that cuts long inputs into pieces and hands them to numpy's own loop on several threads. `np.exp` stays the same object.

Rules that keep results identical:

- numpy's code computes every floating-point value; turbonum decides which thread runs it. The kernels compare, count and move values. The exceptions follow, all for float64: `fmod`, `remainder` and `floor_divide` on processors with SSE4.2, the others with AVX2 and FMA.
- `exp`, `log`, `sin`, `cos`, `arctan`, `power` and `arctan2` with glibc 2.29 or later: turbonum computes the value with some 60 bits. The C library errs by less than 0.57 units in the last place, so wherever the exact value is further than that from the middle between two floating-point numbers, both round to the same one. The other places, 4 to 14 %, go to numpy's own loop, as do infinities, NaN and very large or small numbers.
- `fmod`, `remainder` and `floor_divide` are exact: the quotient and the rest come from one division and an exact product.
- Each of these kernels is compared with numpy's loop on 4096 values before its first use, and left out if a bit differs.
- Sorting deals the values out to ranges that fit in a core's cache. Up to 4096 numbers of 64 bits that are spread out evenly enough get a cell each, by their place between the lowest and the highest.
- `argsort` packs the key and the row into 64 bits, so a sort moves half as much memory.
- `searchsorted` and `interp` find the place in an ordered grid through a table of cells; other grids go to numpy whole.
- Part k of a loop goes to the same last-level cache every time, so arrays that fit all caches together stay there. Loops of more and of fewer parts are cut at the same places between caches.
- Percentiles and medians use numpy's formula; a kernel looks up the values that the formula asks for.
- Where numpy's order of equal items depends on its algorithm, numpy does the work: ties in the default `argsort`, zeros of both signs, NaNs with different bits.
- Sums add up in numpy's order: the axes that stay are shared out among the threads, and a long line of floating-point numbers is cut where numpy's own sum halves it.
- An operation in a chain runs the same loop on the same values as alone, and what it raises is reported under its name. Where numpy writes `a * (b + c)` over the sum, with the operands turned, the chain turns them as well: the last bits of complex products depend on it.
- Products of whole numbers are exact in any order. Those of floating-point matrices stay with numpy's own library.
- Threads draw random numbers from places of their own in the one sequence, which the generator can reach by a jump.
- Overlapping memory runs in one piece.
- Floating-point flags of all threads are merged, so `np.errstate` warnings and errors are unchanged.
- Functions replaced at Python level run again in one piece when a piece raises or warns.
- Work goes only to threads that exist: where the system gives fewer than asked for, or none, those there are do it all. A process made by fork starts threads of its own.
- Results that do not fit in the last-level cache are computed a block at a time and written past it, which saves reading the memory they replace.
- Small inputs, strided arrays, subclasses, other types, `out=` and unusual arguments go straight to numpy.

`turbonum.split` is the shared part for libraries of the same family.

## Build and test

```
pip install .[test]
python -m pytest
```

`TURBO_THREADS` or `turbonum.set_threads(n)` limits the threads.

The processor decides between the loops for AVX2 and, on Linux and macOS, those for SSE4.2; `TURBONUM_SIMD=sse4` asks for the latter and `TURBONUM_SIMD=basic` for neither. On ARM64 the plain C++ loops run; those for NEON are experimental, and `TURBONUM_SIMD=neon` turns them on. The presets `sse4`, `pi5`, `pi4` and `pi3` in `CMakePresets.json` compile everything for one processor.

On ARM64 numpy's own `sort` leaves zeros of both signs in an order that varies from call to call, and `reciprocal` of the integer 0 depends on the length of the array; the results there are numpy's in the same sense.

On macOS numpy takes dot products from the BLAS of the system, whose last bits depend on where the numbers lie in memory: two calls with equal numbers may differ in numpy itself. `np.convolve` and `np.correlate` run in numpy there.

`tools/tables.py` writes the tables of the math functions, `csrc/math_tables.h`.

## Roadmap

- Default `argsort` of arrays with ties, and sorting of arrays with zeros of both signs.
- Chains of operations for Python 3.12 and 3.14.
- Free-threaded Python.

Same family: [turbopan](https://github.com/bonninr/turbopan) for pandas, [turbosci](https://github.com/bonninr/turbosci) for scipy, [turbosk](https://github.com/bonninr/turbosk) for scikit-learn.

## Licence

BSD 3-Clause, the licence of numpy itself: see `LICENSE`. `NOTICE` names the works whose formulas and order of operations the code follows, with their licences.

turbonum is an independent project, not affiliated with or endorsed by the numpy project.
