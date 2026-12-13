import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from biomed_parity.lifelines_spline import royston_parmar_from_lifelines
from biomed_parity.royston_parmar_regression import fit_royston_parmar

REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "adoption" / "lifelines"
R = json.loads((REFERENCE / "expected.json").read_text())
SOURCE = json.loads((REFERENCE / "lifelines.json").read_text())
COLUMNS = ("decade", "female")


class _LabeledArray(np.ndarray):
    """Replay the two labeled arrays without a pandas dependency."""

    def __new__(cls, values, labels):
        instance = np.asarray(values).view(cls)
        instance.index = instance.columns = labels
        return instance


def _fitted(name):
    case = SOURCE["cases"][name]
    names = [tuple(key) for key in case["names"]]
    return SimpleNamespace(baseline_estimation_method="spline", durations=range(R["n"]),
                           knots=R["knots" if name == "explicit" else "automatic_knots"],
                           log_likelihood_=case["loglik"], params_=_LabeledArray(case["estimates"], names),
                           variance_matrix_=_LabeledArray(case["covariance"], names))


def _compare(model, reference, case, *, native):
    assert model.n_observations == 228
    coefficients = np.r_[model.gamma, model.coefficients]
    np.testing.assert_allclose(coefficients, case["coefficients"], atol=1e-6 if native else 1e-5, rtol=0)
    np.testing.assert_allclose(model.log_likelihood, case["loglik"], atol=1e-9, rtol=0)
    relative = np.linalg.norm(model.covariance - case["covariance"]) / np.linalg.norm(case["covariance"])
    assert relative < 5e-6
    predictions = model.predict(np.asarray(reference["times"])[:, None], np.asarray(reference["profiles"])[None])
    np.testing.assert_allclose(predictions.survival, case["survival"], atol=5e-8 if native else 1e-6, rtol=0)


@pytest.mark.parametrize("name", ("explicit", "automatic"))
def test_lifelines_spline_import_against_flexsurv(name):
    fitted = _fitted(name)
    fit = royston_parmar_from_lifelines(fitted, columns=COLUMNS)
    _compare(fit, R, R["cases"][0] if name == "explicit" else R["automatic"], native=False)
    reordered = royston_parmar_from_lifelines(fitted, columns=COLUMNS[::-1])
    order = [*range(6), 7, 6]
    np.testing.assert_array_equal(reordered.covariance, fit.covariance[np.ix_(order, order)])
    np.testing.assert_array_equal(reordered.coefficients, fit.coefficients[::-1])


def test_lifelines_rejects_unexpected_terminal_parameter():
    source = _fitted("explicit")
    source.variance_matrix_[-1, -1] = 1
    with pytest.raises(ValueError, match="terminal"):
        royston_parmar_from_lifelines(source, columns=COLUMNS)


@pytest.mark.parametrize("option", [dict(strata="sex"), dict(penalizer=.1), dict(knots=[1, 3, 3])])
def test_lifelines_out_of_scope_model(option):
    source = _fitted("automatic")
    vars(source).update(option)
    with pytest.raises(ValueError):
        royston_parmar_from_lifelines(source, columns=COLUMNS)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_lung_cohort_identical_start_and_default_fit():
    env = os.environ.copy()
    if library := env.get("BIOMED_FLEXSURV_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [library, env.get("R_LIBS_USER")]))
    output = subprocess.check_output(["Rscript", "--vanilla", str(REFERENCE / "lung.R"), "--rows"],
                                     env=env, text=True)
    reference = json.loads(output)
    assert reference["events"] == 165
    rows = np.asarray(reference["rows"])
    left = rows[:, 0]
    right = np.where(rows[:, 1] == 1, left, np.inf)
    for case in [*reference["cases"], reference["automatic"], None]:
        knots = reference["automatic_knots" if case is reference["automatic"] else "knots"]
        model = fit_royston_parmar(left, right, rows[:, 2:], knots=np.log(knots),
                                   initial=None if case is None else case["initial"])
        _compare(model, reference, case or reference["cases"][0], native=True)
    # Keep the same predictors but place the second one only 1e-7 away
    # from the first. Recover the original effects for comparison to R.
    age, female = rows[:, 2:].T
    delta = 1e-7
    encoded = np.column_stack((age, age + delta * female))
    fit = fit_royston_parmar(left, right, encoded, knots=np.log(reference["knots"]))
    expected = reference["cases"][0]
    assert fit.diagnostics.orthogonalized == (0,)
    recovered = [sum(fit.coefficients), delta * fit.coefficients[1]]
    np.testing.assert_allclose(recovered, expected["coefficients"][-2:], atol=1e-6, rtol=0)
    np.testing.assert_allclose(fit.log_likelihood, expected["loglik"], atol=1e-6, rtol=0)
