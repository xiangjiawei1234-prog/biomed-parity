import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import roots_hermitenorm
from scipy.stats import norm

from biomed_parity.group_sequential_predictive import predictive_power


HERE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_predictive"
CASES = json.loads((HERE / "cases.json").read_text())
SNAPSHOT = json.loads((HERE / "expected.json").read_text())


def _compare(spec, reference):
    result = predictive_power(
        reference["information"], np.asarray(reference["lower"], dtype=float), reference["upper"],
        look=spec["look"], z=spec["z"], effects=spec["effects"], prior_weights=spec.get("prior_weights"),
        respect_lower=spec.get("respect_lower", True),
    )
    np.testing.assert_array_equal(result.information_fractions, reference["information"][spec["look"] + 1:])
    for actual, key in ((result.upper, "predictive_upper"), (result.lower, "predictive_lower"),
                        (result.continuing, "continuing")):
        np.testing.assert_allclose(actual, reference[key], rtol=0, atol=7e-10)
    np.testing.assert_allclose(result.posterior_weights, reference["posterior_weights"], rtol=0, atol=3e-14)
    assert result.upper_total == pytest.approx(reference["upper_total"], abs=7e-10)
    np.testing.assert_allclose(np.cumsum(result.upper + result.lower) + result.continuing, 1, rtol=0, atol=2e-12)


@pytest.mark.parametrize("spec,reference", list(zip(CASES, SNAPSHOT["results"], strict=True)),
                         ids=[case["id"] for case in CASES])
def test_recorded_gspp(spec, reference):
    _compare(spec, reference)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_gspp():
    run = subprocess.run(["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
                         capture_output=True, text=True, timeout=60, check=True)
    live = json.loads(run.stdout)
    for spec, reference in zip(CASES, live["results"], strict=True):
        _compare(spec, reference)
    tail = live["tail_case"]
    assert tail["stable_upper"] == pytest.approx(SNAPSHOT["tail_case"]["stable_upper"], abs=3e-14)
    np.testing.assert_allclose(tail["posterior_weights"], SNAPSHOT["tail_case"]["posterior_weights"], atol=3e-14, rtol=0)


def test_continuous_normal_prior_quadrature_matches_conjugate_prediction():
    fraction, z, prior_mean, prior_sd = 0.32, 0.89, 0.5, 1.16
    scores, weights = roots_hermitenorm(38)
    upper_bound, lower_bound = 1.98, -0.85
    result = predictive_power([fraction, 1.0], [-4, lower_bound], [4, upper_bound], look=0, z=z,
                              effects=prior_mean + prior_sd * scores, prior_weights=weights)
    posterior_variance = 1 / (1 / prior_sd**2 + fraction)
    posterior_mean = (prior_mean / prior_sd**2 + np.sqrt(fraction) * z) * posterior_variance
    future_mean = np.sqrt(fraction) * z + (1 - fraction) * posterior_mean
    future_sd = np.sqrt((1 - fraction) + (1 - fraction)**2 * posterior_variance)
    np.testing.assert_allclose(result.upper[0], norm.sf(upper_bound, loc=future_mean, scale=future_sd), atol=2e-13, rtol=0)
    np.testing.assert_allclose(result.lower[0], norm.cdf(lower_bound, loc=future_mean, scale=future_sd), atol=2e-13, rtol=0)


def test_tail_posterior_stays_finite_and_invariant_to_weight_scale():
    fraction, z = 0.01, 65.0
    effects = np.array([-1.0, 0.0, 1.0])
    weights = np.array([1.0, 0.5, 2.0])
    # Each individual likelihood is already below the positive floating-point range.
    np.testing.assert_array_equal(norm.pdf(z - np.sqrt(fraction) * effects), np.zeros(3))
    upper_bound = 6.5
    result = predictive_power([fraction, 1.0], [-np.inf] * 2, [80, upper_bound], look=0, z=z,
                              effects=effects, prior_weights=weights * 1e290)
    ref_weights = weights * np.exp(z * np.sqrt(fraction) * effects - 0.5 * fraction * effects**2)
    expected_powers = norm.sf((upper_bound - np.sqrt(fraction) * z - (1 - fraction) * effects) / np.sqrt(1 - fraction))
    np.testing.assert_allclose(result.posterior_weights, ref_weights / ref_weights.sum(), atol=1e-14, rtol=0)
    assert result.upper_total == pytest.approx(np.average(expected_powers, weights=ref_weights), abs=1e-14)
    assert result.upper_total == pytest.approx(SNAPSHOT["tail_case"]["stable_upper"], abs=3e-14)


@pytest.mark.parametrize("options,match", [
    ({"look": 1}, "nonfinal"), ({"z": np.nan}, "z must"), ({"effects": []}, "finite real"),
    ({"prior_weights": [0]}, "positive total"), ({"prior_weights": [-1]}, "nonnegative"),
    ({"effects": [1, 2], "prior_weights": [1]}, "one finite nonnegative weight"),
])
def test_invalid_predictive_inputs(options, match):
    with pytest.raises(ValueError, match=match):
        predictive_power([0.35, 1.0], [-4, 1.9], [4, 1.9], **({"look": 0, "z": 0.7, "effects": 1} | options))
