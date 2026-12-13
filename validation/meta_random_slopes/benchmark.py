"""Run sparse random intercept and slope REML with four effects per study."""

from time import perf_counter
import resource
import sys

import numpy as np
from scipy.sparse import diags

from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes


def run(studies):
    rng = np.random.default_rng(2781)
    group = np.repeat(np.arange(studies), 4)
    age = np.tile([-1., -.4, .3, 1.], studies)
    lower = np.linalg.cholesky([[.25, .06], [.06, .12]])
    coefficients = [.1, -.2] + np.einsum("ij,kj->ki", lower, rng.standard_normal((studies, 2)))
    y = coefficients[group, 0] + coefficients[group, 1] * age + rng.normal(0, .2, len(group))
    start = perf_counter()
    result = meta_random_slopes(y, diags(np.full(len(group), .04)),
                                {"study": MetaRandomSlopeTerm(group, age)}, moderators=age)
    elapsed = perf_counter() - start
    fit = result.fit
    assert fit.marginal_covariance.nnz <= 16 * studies
    np.testing.assert_allclose(result.random_covariances["study"], [[.25, .06], [.06, .12]], atol=.03, rtol=0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(len(group), fit.marginal_covariance.nnz, round(elapsed, 3), round(peak, 1))


if __name__ == "__main__":
    run(3000)
