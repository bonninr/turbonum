# turbonum

Runs numpy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbonum
turbonum.install()
```

Status: draft. Tested on Linux x64 with Python 3.13 and numpy 2.5.

## What is faster

- **Element-wise functions**: `exp`, `log`, `sin`, `tanh`, `power`, `arctan2`, `floor_divide`, `sqrt` and others (`turbonum.UFUNCS`), operators such as `a + b` included.
- **Long arrays**: `np.sort`, `np.argsort`, `np.unique`, `np.isin`, `np.median`, `np.nanmedian`, `np.percentile`, `np.quantile`, `np.nonzero`, `np.where`, `np.bincount` and integer `np.cumsum`, on kernels of their own for 32-bit and 64-bit numbers.
- **Rows of a matrix**: `np.median`, `np.percentile`, `np.quantile`, `np.sort` and `np.argsort` along the last axis.
- **Lookups**: `np.interp` and `np.searchsorted`.
- **Short arrays**: `np.sort` of 64-bit numbers and the math functions with kernels of their own (`exp`, `log`, `sin`, `cos`, `arctan`, `power`, `arctan2`, `fmod`, `remainder`, `floor_divide`), from a few items on, on processors with AVX2.

Speed-up over numpy 2.5.5, 2,000,000 values, 24 threads on a 12-core Ryzen 9 5900X with Linux, otherwise idle, median of 5 rounds (`python bench/bench.py 2000000 5`). float64 unless noted; `ids` are integers below 1000:

| Case | numpy ms | turbonum ms | Faster |
|---|---|---|---|
| unique, integers | 633.43 | 2.55 | 248.44x |
| searchsorted | 242.31 | 2.20 | 110.02x |
| interp | 302.40 | 3.33 | 90.87x |
| floor_divide | 40.94 | 0.47 | 87.64x |
| sort, stable | 189.42 | 2.21 | 85.82x |
| argsort, stable | 247.44 | 3.00 | 82.37x |
| unique, ids | 41.11 | 0.50 | 81.91x |
| argsort, stable, ids | 112.39 | 1.90 | 59.09x |
| median, rows | 22.82 | 0.46 | 49.91x |
| percentile | 35.75 | 0.94 | 38.02x |
| percentile, rows | 19.55 | 0.52 | 37.55x |
| unique, inverse | 52.63 | 1.49 | 35.22x |
| fmod | 15.23 | 0.45 | 34.02x |
| isin | 106.51 | 3.16 | 33.76x |
| arctan2 | 34.67 | 1.47 | 23.57x |
| sin | 18.50 | 0.91 | 20.30x |
| exp | 8.79 | 0.43 | 20.24x |
| argsort | 59.58 | 3.05 | 19.54x |
| median | 16.73 | 0.86 | 19.50x |
| nanmedian | 19.35 | 1.00 | 19.37x |
| argsort, rows | 28.53 | 1.55 | 18.36x |
| isin, ids | 5.79 | 0.33 | 17.72x |
| arctan | 16.51 | 1.06 | 15.57x |
| sort, rows | 12.15 | 0.82 | 14.79x |
| power | 24.41 | 1.70 | 14.32x |
| cbrt | 39.23 | 2.96 | 13.27x |
| log | 9.25 | 0.70 | 13.12x |
| hypot | 37.09 | 3.09 | 11.99x |
| where | 7.01 | 0.62 | 11.26x |
| sort, integers | 23.35 | 2.12 | 11.00x |
| unique | 22.35 | 2.33 | 9.58x |
| sort | 20.48 | 2.24 | 9.14x |
| log1p | 18.36 | 2.04 | 9.02x |
| tanh | 23.29 | 3.11 | 7.49x |
| sqrt | 2.41 | 0.33 | 7.26x |
| x * 2.5 + y | 4.98 | 0.69 | 7.23x |
| unique, counts | 31.77 | 4.48 | 7.10x |
| sort, float32 | 12.38 | 2.02 | 6.14x |
| bincount | 2.33 | 0.38 | 6.12x |
| cumsum, integers | 2.74 | 0.71 | 3.83x |
| nonzero | 0.90 | 0.25 | 3.58x |
| x + y | 1.06 | 0.41 | 2.56x |
| exp, 1000 items | 5.17 | 2.74 | 1.88x |
| sort, 1000 items | 5.65 | 3.67 | 1.54x |
| geometric mean of 44 cases | | | **17.37x** |

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the same 44 cases with 1,000,000 values reach **3.44x**. Highest: `unique` with the inverse 39.2x, `isin` 24.1x. Lowest: `exp` of 1000 items 1.00x, `sort` of 1000 items 1.11x, `nonzero` 1.17x, `x * 2.5 + y` 1.20x.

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
- Part k of a loop goes to the same last-level cache every time, so arrays that fit all caches together stay there.
- Percentiles and medians use numpy's formula; a kernel looks up the values that the formula asks for.
- Where numpy's order of equal items depends on its algorithm, numpy does the work: ties in the default `argsort`, zeros of both signs, NaNs with different bits.
- Reductions, accumulations and overlapping memory run in one piece.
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

The processor decides between the loops for AVX2 and, on Linux and macOS, those for SSE4.2; `TURBONUM_SIMD=sse4` asks for the latter and `TURBONUM_SIMD=basic` for neither. The loops for ARM64 (NEON) are untested and off: `TURBONUM_SIMD=neon` turns them on. The presets `sse4`, `pi5`, `pi4` and `pi3` in `CMakePresets.json` compile everything for one processor.

`tools/tables.py` writes the tables of the math functions, `csrc/math_tables.h`.

## Roadmap

- Default `argsort` of arrays with ties, and sorting of arrays with zeros of both signs.
- Boolean masks and fancy indexing, which numpy builds into its array type.
- Free-threaded Python.
