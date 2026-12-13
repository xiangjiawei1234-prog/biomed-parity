"""Compare public spline Cox fits against flexsurv on the installed lung cohort."""

import json
from pathlib import Path
import subprocess
import warnings

import lifelines
from lifelines import CoxPHFitter
import numpy as np
import pandas as pd

from biomed_parity.lifelines_spline import royston_parmar_from_lifelines


reference = Path(__file__).with_name("lung.R")
d = json.loads(subprocess.check_output(["Rscript", "--vanilla", str(reference), "--rows"], text=True))
columns = ["decade", "female"]
frame = pd.DataFrame(d["rows"], columns=["years", "death", *columns])
profiles = pd.DataFrame(d["profiles"], columns=columns)
output = {"lifelines": lifelines.__version__, "cases": {}}
for name, options, expected in [
    ("explicit", dict(knots=d["knots"]), d["cases"][0]),
    ("automatic", dict(n_baseline_knots=5), d["automatic"]),
]:
    fitter = CoxPHFitter(baseline_estimation_method="spline", **options)
    with warnings.catch_warnings(record=True) as record:
        fitter.fit(frame, "years", "death", fit_options={"ftol": 1e-12, "maxiter": 2500})
    model = royston_parmar_from_lifelines(fitter, columns=columns)
    times = np.array(d["times"])
    source = fitter.predict_survival_function(profiles, times=times).values
    native = model.predict(times[:, None], profiles.values[None, :, :]).survival
    np.testing.assert_allclose(source, native, atol=1e-12, rtol=0)
    np.testing.assert_allclose(source, expected["survival"], atol=2e-6, rtol=0)
    params = np.r_[model.gamma, model.coefficients]
    np.testing.assert_allclose(params, expected["coefficients"], atol=1e-4, rtol=0)
    covariance_error = np.linalg.norm(model.covariance - expected["covariance"]) / np.linalg.norm(expected["covariance"])
    assert covariance_error < 1e-4
    output["cases"][name] = dict(
        parameters=len(fitter.params_), rank=int(np.linalg.matrix_rank(fitter.variance_matrix_)),
        noninvertible=any("Hessian was not invertible" in str(w.message) for w in record),
        loglik_difference=abs(model.log_likelihood - expected["loglik"]),
        max_parameter_error=float(np.max(abs(params - expected["coefficients"]))),
        relative_covariance_error=float(covariance_error),
        max_survival_error=float(np.max(abs(source - expected["survival"]))),
        max_conversion_error=float(np.max(abs(source - native))),
        names=list(fitter.params_.index), estimates=fitter.params_.tolist(),
        covariance=fitter.variance_matrix_.values.tolist(), loglik=model.log_likelihood,
    )
print(json.dumps(output, indent=2))
