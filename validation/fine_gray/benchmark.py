"""Run with one BLAS thread. Report peak RSS for the entire Python process."""

import resource
import sys
from time import perf_counter

import numpy as np

from biomed_parity.fine_gray import fine_gray


def example(n):
    rng = np.random.default_rng(57183)
    x = rng.normal(size=(n, 3))
    group = rng.integers(1, 4, size=n)
    times = np.column_stack((rng.exponential(np.exp(-.4 * x[:, 0] + .2 * x[:, 1])),
                             rng.exponential(1.5, size=n), rng.exponential(3 / group)))
    start = perf_counter()
    fit = fine_gray(times.min(axis=1), times.argmin(axis=1) + 1, x, cengroup=group, cencode=3)
    elapsed = perf_counter() - start
    assert fit.converged and np.isfinite(fit.covariance).all()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(n, len(fit.event_times), fit.iterations, round(elapsed, 3), round(peak, 1))


if __name__ == "__main__":
    example(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000)
