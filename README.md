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
- **Short arrays**: `np.sort` and `np.exp` of 64-bit numbers from a few items on, on processors with AVX2.

Speed-up over numpy 2.5.5, 2,000,000 values, 8 threads on a 4-core Xeon E3-1240 v3 with Linux, otherwise idle, median of 3 rounds (`python bench/bench.py 2000000 3`). float64 unless noted; `ids` are integers below 1000:

| Case | numpy ms | turbonum ms | Faster |
|---|---|---|---|
| unique, integers | 1132.86 | 12.63 | 89.72x |
| isin | 226.70 | 5.80 | 39.12x |
| unique, inverse | 150.17 | 6.46 | 23.24x |
| unique, ids | 66.45 | 3.98 | 16.69x |
| sort, stable | 178.79 | 11.84 | 15.10x |
| argsort, stable | 248.11 | 17.51 | 14.17x |
| isin, ids | 12.13 | 1.11 | 10.92x |
| argsort, stable, ids | 168.71 | 15.75 | 10.71x |
| argsort | 132.33 | 18.24 | 7.26x |
| exp | 12.95 | 1.80 | 7.18x |
| interp | 309.46 | 51.88 | 5.97x |
| sort, rows | 17.54 | 2.96 | 5.93x |
| percentile | 35.48 | 6.38 | 5.56x |
| floor_divide | 35.29 | 6.38 | 5.54x |
| hypot | 38.30 | 7.34 | 5.22x |
| fmod | 24.10 | 4.62 | 5.22x |
| cbrt | 56.33 | 10.96 | 5.14x |
| sin | 24.40 | 4.77 | 5.12x |
| searchsorted | 246.03 | 49.90 | 4.93x |
| power | 42.09 | 9.14 | 4.60x |
| log1p | 23.43 | 5.47 | 4.28x |
| tanh | 32.70 | 7.74 | 4.22x |
| arctan2 | 44.68 | 10.69 | 4.18x |
| arctan | 17.79 | 4.44 | 4.01x |
| log | 12.82 | 3.32 | 3.86x |
| median, rows | 23.24 | 6.26 | 3.71x |
| argsort, rows | 45.64 | 12.65 | 3.61x |
| unique, counts | 48.93 | 13.83 | 3.54x |
| where | 8.69 | 2.57 | 3.38x |
| sort, integers | 41.37 | 12.42 | 3.33x |
| percentile, rows | 20.05 | 6.05 | 3.32x |
| cumsum, integers | 4.86 | 1.60 | 3.04x |
| median | 17.31 | 5.89 | 2.94x |
| nanmedian | 19.96 | 6.81 | 2.93x |
| unique | 34.81 | 12.02 | 2.90x |
| sort | 31.04 | 11.81 | 2.63x |
| sqrt | 4.21 | 1.64 | 2.57x |
| sort, float32 | 17.06 | 7.64 | 2.23x |
| bincount | 3.45 | 1.60 | 2.16x |
| nonzero | 1.50 | 0.77 | 1.96x |
| exp, 1000 items | 7.44 | 3.94 | 1.89x |
| x + y | 3.56 | 2.42 | 1.47x |
| sort, 1000 items | 8.19 | 6.17 | 1.33x |
| x * 2.5 + y | 4.99 | 3.95 | 1.26x |
| geometric mean of 44 cases | | | **4.85x** |

## How it works

numpy has an official call to replace one of the inner loops of a ufunc (`PyUFunc_ReplaceLoopBySignature`). turbonum puts a loop there that cuts long inputs into pieces and hands them to numpy's own loop on several threads. `np.exp` stays the same object.

Rules that keep results identical:

- numpy's code computes every floating-point value; turbonum only decides which thread runs it. The kernels compare, count and move values. The one exception is `exp`, below.
- `exp` of float64 with glibc on processors with AVX2: turbonum computes the value with an error below 0.005 units in the last place. The C library errs by less than 0.512 units, so wherever the exact value is further than that from the middle between two floating-point numbers, both round to the same one. The other places, about 4 %, go to numpy's own loop.
- Sorting deals the values out to ranges that fit in a core's cache; numpy's own sort then orders each range. Up to 4096 numbers of 64 bits that are spread out evenly enough take two rounds of a radix sort by their place between the lowest and the highest.
- Percentiles and medians use numpy's formula; a kernel looks up the values that the formula asks for.
- Where numpy's order of equal items depends on its algorithm, numpy does the work: ties in the default `argsort`, zeros of both signs, NaNs with different bits.
- Reductions, accumulations and overlapping memory run in one piece.
- Floating-point flags of all threads are merged, so `np.errstate` warnings and errors are unchanged.
- Functions replaced at Python level run again in one piece when a piece raises or warns.
- Results that do not fit in the last-level cache are computed a block at a time and written past it, which saves reading the memory they replace.
- Small inputs, strided arrays, subclasses, other types, `out=` and unusual arguments go straight to numpy.

`turbonum.split` is the shared part for libraries of the same family.

## Build and test

```
pip install .[test]
python -m pytest
```

`TURBO_THREADS` or `turbonum.set_threads(n)` limits the threads.

## Roadmap

- Default `argsort` of arrays with ties, and sorting of arrays with zeros of both signs.
- Boolean masks and fancy indexing, which numpy builds into its array type.
- Linux and macOS builds; free-threaded Python.
