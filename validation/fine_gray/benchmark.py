"""Run with one BLAS thread. Report peak RSS for the entire Python process."""

import resource
import sys
from time import perf_counter

import numpy as np

from biomed_parity.fine_gray import fine_gray


def example(n, varying=False):
    rng = np.random.default_rng(57183)
    x = rng.normal(size=(n, 3))
    group = rng.integers(1, 4, size=n)
    times = np.column_stack((rng.exponential(np.exp(-.4 * x[:, 0] + .2 * x[:, 1])),
                             rng.exponential(1.5, size=n), rng.exponential(3 / group)))
    options = {}
    if varying:
        options = dict(cov2=x[:, 1:], tf=lambda t: np.column_stack((t >= .5, np.where(t < 1, 1, -1))))
    start = perf_counter()
    fit = fine_gray(times.min(axis=1), times.argmin(axis=1) + 1, x, cengroup=group, cencode=3, **options)
    elapsed = perf_counter() - start
    assert fit.converged and np.isfinite(fit.covariance).all()
    start = perf_counter()
    result = fit.predict(x, [.25, .5, 1.], cov2=x[:, 1:] if varying else None)
    duration = perf_counter() - start
    assert result.shape == (n, 3) and np.isfinite(result).all() and np.all(np.diff(result) >= 0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(n, len(fit.event_times), fit.iterations, round(elapsed, 3), round(duration, 3), round(peak, 1))


def continuous(n):
    rng = np.random.default_rng(5744)
    x = rng.normal(size=(n, 24))
    status = rng.integers(0, 3, n)
    time = rng.exponential(size=n)
    group = rng.integers(0, 3, n)
    for width in (3, 24):
        start = perf_counter()
        model = fine_gray(time, status, x[:, :width - 2], cov2=x[:, -2:],
                          tf=lambda t: np.column_stack((t, np.log1p(t))), cengroup=group)
        elapsed = perf_counter() - start
        assert model.converged and np.isfinite(model.covariance).all()
        print(n, len(model.event_times), width, model.iterations, round(elapsed, 3), model.loglik)


def grouped(n):
    rng = np.random.default_rng(685)
    x = rng.normal(size=(n, 8))
    group = rng.integers(0, 80, n)
    time, status = rng.exponential(size=n), rng.integers(0, 3, n)
    start = perf_counter()
    fit = fine_gray(time, status, x[:, :6], cov2=x[:, 6:],
                    tf=lambda t: np.column_stack((t, np.log1p(t))), cengroup=group)
    elapsed = perf_counter() - start
    assert fit.converged and np.isfinite(fit.covariance).all()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(n, len(fit.event_times), len(np.unique(group)), round(elapsed, 3), round(peak, 1), fit.loglik)


def wide(n, distinct=False):
    rng = np.random.default_rng(29105)
    x = rng.normal(size=(n, 26))
    status = rng.integers(0, 3, n)
    time = rng.exponential(size=n)
    group = rng.integers(0, 8, n)
    for repeat in ((1,) if distinct else (1, 4, 24)):
        z = np.repeat(x[:, 2:2 + 24 // repeat], repeat, axis=1)

        def basis(t):
            if distinct:
                return np.cos(t[:, None] * np.arange(1, 25))
            return np.tile(np.cos(t[:, None] * np.arange(1, repeat + 1)), (1, 24 // repeat))

        start = perf_counter()
        model = fine_gray(time, status, x[:, :2], cov2=z, tf=basis, cengroup=group)
        elapsed = perf_counter() - start
        assert model.converged and np.isfinite(model.covariance).all()
        print(n, len(model.event_times), 24 // repeat, 24 if distinct else repeat, round(elapsed, 3), model.loglik, flush=True)


def influence_benchmark(n, stream):
    rng = np.random.default_rng(4375)
    x = rng.normal(size=(n, 4))
    status = rng.integers(0, 3, n)
    time = rng.exponential(size=n)
    start = perf_counter()
    model = fine_gray(time, status, x[:, :2], censoring_covariates=x[:, 2:],
                      influence="stream" if stream else True)
    fitted = perf_counter()
    se = model.predict_se(x[:5, :2], [.15, .25, .5])
    elapsed = perf_counter() - fitted
    assert model.converged and np.isfinite(se).all()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(n, len(model.event_times), stream, round(fitted-start, 3), round(elapsed, 3), round(peak, 1), se.sum())


if __name__ == "__main__":
    if "--influence" in sys.argv[2:]:
        influence_benchmark(int(sys.argv[1]), "--stream" in sys.argv[2:])
    elif "--wide" in sys.argv[2:]:
        wide(int(sys.argv[1]), "--distinct" in sys.argv[2:])
    elif "--grouped" in sys.argv[2:]:
        grouped(int(sys.argv[1]))
    elif "--continuous" in sys.argv[2:]:
        continuous(int(sys.argv[1]))
    else:
        example(int(sys.argv[1]) if len(sys.argv) > 1 else 100_000, "--varying" in sys.argv[2:])
