# turbonum

Runs numpy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbonum
turbonum.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and numpy 2.5.

## What is faster

- **Element-wise functions**: `exp`, `log`, `sin`, `tanh`, `power`, `arctan2`, `floor_divide`, `sqrt` and others (`turbonum.UFUNCS`), operators such as `a + b` included.
- **Rows of a matrix**: `np.median`, `np.sort` and `np.argsort` along the last axis.
- **Lookups**: `np.interp` and `np.searchsorted`.

Speed-up over numpy 2.5.5, 2,000,000 float64 values, 8 cores (`python bench/bench.py`):

| Case | Faster |
|---|---|
| floor_divide | 5.57x |
| interp | 3.98x |
| power | 3.95x |
| cbrt | 3.85x |
| searchsorted | 3.12x |
| tanh | 3.08x |
| median, rows | 2.67x |
| exp | 2.28x |
| x + y | 1.77x |
| sort, rows | 1.46x |
| x * 2.5 + y | 1.44x |
| exp, 1000 items | 1.03x |
| geometric mean of 21 cases | **2.5x** |

## How it works

numpy has an official call to replace one of the inner loops of a ufunc (`PyUFunc_ReplaceLoopBySignature`). turbonum puts a loop there that cuts long inputs into pieces and hands them to numpy's own loop on several threads. `np.exp` stays the same object.

Rules that keep results identical:

- numpy's code computes every value; turbonum only decides which thread runs it.
- Reductions, accumulations and overlapping memory run in one piece.
- Floating-point flags of all threads are merged, so `np.errstate` warnings and errors are unchanged.
- Functions replaced at Python level run again in one piece when a piece raises or warns.
- Small inputs go straight to numpy.

`turbonum.split` is the shared part for libraries of the same family.

## Build and test

```
pip install .[test]
python -m pytest
```

`TURBO_THREADS` or `turbonum.set_threads(n)` limits the threads.

## Roadmap

- Own kernels for `unique`, `isin`, `argsort` and percentiles of long 1-D arrays.
- Boolean masks and fancy indexing, which numpy builds into its array type.
- Linux and macOS builds; free-threaded Python.
