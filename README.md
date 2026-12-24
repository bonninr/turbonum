# turbonum

Runs numpy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbonum
turbonum.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and numpy 2.5.

## What is faster

- **Element-wise functions**: `exp`, `log`, `sin`, `tanh`, `power`, `arctan2`, `floor_divide`, `sqrt` and others (`turbonum.UFUNCS`), operators such as `a + b` included.
- **Long arrays**: `np.sort`, `np.argsort`, `np.unique`, `np.isin`, `np.median`, `np.nanmedian`, `np.percentile`, `np.quantile`, `np.nonzero`, `np.where`, `np.bincount` and integer `np.cumsum`, on kernels of their own for 32-bit and 64-bit numbers.
- **Rows of a matrix**: `np.median`, `np.percentile`, `np.quantile`, `np.sort` and `np.argsort` along the last axis.
- **Lookups**: `np.interp` and `np.searchsorted`.
- **Short arrays**: `np.sort` and `np.exp` of 64-bit numbers from a few items on, on processors with AVX2.

Speed-up over numpy 2.5.5, 2,000,000 values, 8 threads on an 8-core i7-9700 with other programs running, 100 % CPU load (`python bench/bench.py 2000000 3`). float64 unless noted; `ids` are integers below 1000:

| Case | numpy ms | turbonum ms | Faster |
|---|---|---|---|
| unique, integers | 3162.98 | 30.40 | 104.04x |
| isin, 100,000 values | 1279.57 | 13.85 | 92.37x |
| unique with inverse, ids | 557.99 | 15.95 | 34.99x |
| argsort, stable | 558.81 | 49.95 | 11.19x |
| argsort | 396.44 | 40.44 | 9.80x |
| unique, ids | 41.53 | 5.45 | 7.61x |
| sort, stable | 244.04 | 34.36 | 7.10x |
| unique | 203.76 | 36.26 | 5.62x |
| percentile, three | 53.71 | 10.48 | 5.13x |
| nanmedian | 48.85 | 9.79 | 4.99x |
| bincount, ids | 12.80 | 3.11 | 4.12x |
| searchsorted | 358.85 | 91.46 | 3.92x |
| power | 70.43 | 18.00 | 3.91x |
| floor_divide | 59.75 | 16.77 | 3.56x |
| interp | 378.10 | 109.39 | 3.46x |
| percentile, rows | 31.46 | 9.93 | 3.17x |
| sort | 55.67 | 18.44 | 3.02x |
| median, rows | 34.28 | 11.62 | 2.95x |
| median | 26.01 | 9.52 | 2.73x |
| sort, float32 | 33.96 | 13.95 | 2.43x |
| nonzero, booleans | 9.66 | 4.19 | 2.31x |
| exp | 14.86 | 6.55 | 2.27x |
| where | 23.19 | 11.89 | 1.95x |
| x * 2.5 + y | 31.31 | 16.31 | 1.92x |
| cumsum, ids | 21.13 | 16.82 | 1.26x |
| exp, 1000 items | 14.99 | 14.58 | 1.03x |
| sort, 1000 items | 22.36 | 23.49 | 0.95x |
| geometric mean of 44 cases | | | **4.14x** |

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
