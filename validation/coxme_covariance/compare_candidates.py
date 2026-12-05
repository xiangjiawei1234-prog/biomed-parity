"""Compare the pinned optional Python Cox engines on shared R cases."""

import json
from importlib.metadata import version
from pathlib import Path

import interlace
import numpy as np
import pandas as pd
from surpyval import CoxMixedEffects
from surpyval.univariate.regression.frailty.cox_mixed_effects import RandomEffect


def maximum_difference(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def covariance_from_r(values):
    matrix = np.atleast_2d(values)
    scales = np.sqrt(matrix.diagonal())
    covariance = matrix * np.outer(scales, scales)
    np.fill_diagonal(covariance, matrix.diagonal())
    return covariance


def compare_surpyval(data, reference, case):
    delayed = case == "efron_entry"
    terms = [RandomEffect(data.center, slopes=[0] if case == "slope" else [], name="center")]
    if case == "nested":
        terms.append(RandomEffect(data.ward, name="ward"))
    result = CoxMixedEffects.fit(
        data.stop if delayed else data.time, data[["x", "z"]].to_numpy(), c=1 - data.event,
        tl=data.start if delayed else None, random_effects=terms, tie_method="efron" if delayed else "breslow",
    )
    return {
        "max_coefficient_difference": maximum_difference(result.beta, reference["beta"]),
        "max_fixed_covariance_difference": maximum_difference(result.covariance(), reference["fixed_covariance"]),
        "integrated_likelihood_difference": result.log_likelihood - reference["loglik"][0],
        "partial_likelihood_difference": result.log_likelihood_fitted - reference["loglik"][1],
        "penalized_likelihood_difference": result.log_likelihood_penalised - reference["raw_loglik"][2],
        "max_random_covariance_difference": max(
            maximum_difference(term["covariance"], covariance_from_r(reference["variance"][term["name"]]))
            for term in result.terms
        ),
        "max_random_mode_difference": max(
            maximum_difference(modes.loc[reference["random_labels"][name]].to_numpy(),
                               np.asarray(reference["random"][name]).reshape(modes.shape))
            for name, modes in result.random_effects.items()
        ),
    }


def compare_interlace(data, reference, case):
    delayed = case == "efron_entry"
    lhs = "Surv(start, stop, event)" if delayed else "Surv(time, event)"
    random = ["(1 + x | center)"] if case == "slope" else ["(1 | center)"]
    if case == "nested":
        random.append("(1 | ward)")
    try:
        result = interlace.coxme(f"{lhs} ~ x + z", data, random=random)
    except ValueError as error:
        return {"error": str(error)}
    return {"converged": bool(result.converged),
            "max_coefficient_difference": maximum_difference(result.fe_params, reference["beta"]),
            "integrated_likelihood_difference": result.llf - reference["loglik"][0]}


if __name__ == "__main__":
    fixture = json.loads(Path(__file__).with_name("expected.json").read_text())
    frame = pd.DataFrame(fixture["data"])
    cases = ("intercept", "slope", "efron_entry", "nested")
    output = {"versions": {name: version(name) for name in ("surpyval", "interlace-lme", "numpy", "scipy")}}
    for engine, compare in (("surpyval", compare_surpyval), ("interlace-lme", compare_interlace)):
        output[engine] = {case: compare(frame, fixture["cases"][case], case) for case in cases}
    print(json.dumps(output, indent=2))
