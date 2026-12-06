"""Compare optional Python packages against the lmekin R fixture."""

from importlib.metadata import version
import json
from pathlib import Path
import warnings

import numpy as np
from glimix_core.lmm import LMM
from numpy_sugar.linalg import economic_qs_linear
from scipy.linalg import eigh
from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec


def _compare(beta, variance, scale, covariance, likelihood, reference):
    return dict(beta_max_abs=float(np.max(np.abs(beta - reference["beta"]))),
                kernel_scale_max_abs=float(np.max(np.abs(variance - reference["variance"]))),
                residual_variance_abs=float(abs(scale - reference["residual"])),
                fixed_covariance_max_abs=float(np.max(np.abs(covariance - reference["fixed_covariance"]))),
                loglik_abs=float(abs(likelihood - reference["loglik"])))


def main():
    reference = json.loads(Path(__file__).with_name("expected.json").read_text())
    data = reference["data"]
    y = np.asarray(data["y"])
    x = np.column_stack((np.ones(len(y)), data["x"], data["z"]))
    sites, site_code = np.unique(data["site"], return_inverse=True)
    labs, lab_code = np.unique(data["lab"], return_inverse=True)
    grouped = np.eye(len(sites))[site_code]
    crossed = np.column_stack((grouped, grouped * x[:, 1:2], np.eye(len(labs))[lab_code]))
    output = {"versions": {name: version(name) for name in ("statsmodels", "glimix-core", "numpy", "scipy")},
              "statsmodels": {}, "glimix_core": {}}
    for case in ("ml", "reml", "crossed", "weighted_offset"):
        explicit = case in ("crossed", "weighted_offset")
        response = np.asarray(data["y_crossed"]) if explicit else y
        fixed = x
        random_design = crossed if explicit else grouped
        kernels = reference["kernels"]["crossed"] if explicit else [reference["kernels"]["site"]]
        jacobian = 0.
        if case == "weighted_offset":
            weights = np.sqrt(data["weights"])
            response = weights * (response - data["known_offset"])
            fixed = weights[:, None] * x
            random_design = weights[:, None] * random_design
            jacobian = float(np.log(weights).sum())
        roots = []
        for kernel in kernels:
            eigenvalues, vectors = eigh(kernel)
            active = eigenvalues > 1e-12
            roots.append(vectors[:, active] * np.sqrt(eigenvalues[active]))
        names = [f"kernel{i}" for i in range(len(roots))]
        columns = [[[f"component{j}" for j in range(root.shape[1])]] for root in roots]
        spec = VCSpec(names, columns, [[random_design @ root] for root in roots])
        with warnings.catch_warnings(record=True) as seen:
            fit = MixedLM(response, fixed, groups=np.zeros(len(y)), exog_re=np.empty((len(y), 0)), exog_vc=spec).fit(
                reml=case != "ml", method="lbfgs", maxiter=300,
            )
            covariance = fit.cov_params()[:x.shape[1], :x.shape[1]]
            likelihood = fit.llf + jacobian
            boundaries = np.cumsum([root.shape[1] for root in roots])[:-1]
            blocks = np.split(np.asarray(fit.random_effects[0]), boundaries)
        recorded = reference["cases"][case]
        result = _compare(fit.fe_params, fit.vcomp, fit.scale, covariance, likelihood, recorded)
        random = sum(root @ block for root, block in zip(roots, blocks, strict=True))
        result.update(converged=bool(fit.converged), random_effect_max_abs=float(np.max(np.abs(random - recorded["random"]))),
                      warnings=sorted({str(warning.message) for warning in seen}))
        output["statsmodels"][case] = result

    root = np.linalg.cholesky(reference["kernels"]["site"])
    decomposition = economic_qs_linear(grouped @ root)
    for case in ("ml", "reml"):
        fit = LMM(y, x, decomposition, restricted=case == "reml")
        fit.fit(verbose=False)
        raw = fit.lml()
        adjustment = .5 * np.linalg.slogdet(x.T @ x)[1] if case == "reml" else 0.
        result = _compare(fit.beta, fit.v0, fit.v1, fit.beta_covariance, raw - adjustment, reference["cases"][case])
        result.update(raw_loglik_difference=float(raw - reference["cases"][case]["loglik"]),
                      likelihood_adjustment=float(adjustment))
        output["glimix_core"][case] = result
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
