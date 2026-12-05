import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from biomed_parity._jomo_ordinal_mixed import _complete_case_ordinal
from biomed_parity.jomo_substantive_mixed import (
    SubstantiveMixedOptions,
    _complete_case_logit,
    _complete_case_reml,
    impute_substantive_mixed,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "jomo_substantive_mixed"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
CONDITIONAL = json.loads((REFERENCE / "expected-conditional.json").read_text())
PROBIT = json.loads((REFERENCE / "expected-probit.json").read_text())
ORDINAL = json.loads((REFERENCE / "expected-ordinal.json").read_text())
HETEROGENEOUS = json.loads((REFERENCE / "expected-heterogeneous.json").read_text())
DF_CONTINUED = json.loads((REFERENCE / "expected-df-continued.json").read_text())
CLUSTER_COVARIATES = json.loads((REFERENCE / "expected-cluster-covariates.json").read_text())
CLUSTER_NOMINAL = json.loads((REFERENCE / "expected-cluster-nominal.json").read_text())
CLUSTER_PROBIT = json.loads((REFERENCE / "expected-cluster-probit.json").read_text())
CLUSTER_PROBIT_HETEROGENEOUS = json.loads((REFERENCE / "expected-cluster-probit-heterogeneous-corrected.json").read_text())
CLUSTER_ORDINAL = json.loads((REFERENCE / "expected-cluster-ordinal.json").read_text())
CLUSTER_ORDINAL_HETEROGENEOUS = json.loads((REFERENCE / "expected-cluster-ordinal-heterogeneous-corrected.json").read_text())
CLUSTER_PARAMETERS = json.loads((REFERENCE / "expected-cluster-parameters.json").read_text())


def _design(x):
    exposure, arm, adjustment = x.T
    return np.column_stack((np.ones(len(x)), exposure, arm, exposure ** 2, adjustment, exposure * arm))


def _random(x):
    return np.column_stack((np.ones(len(x)), x[:, 0]))


def _ordinal_design(x):
    return _design(x)[:, 1:]


def _inputs(reference):
    data = reference["data"]
    label = {"control": 0., "active": 1., None: np.nan}
    outcome = data["outcome"]
    if "outcome_labels" in reference:
        codes = {code: index for index, code in enumerate(reference["outcome_labels"])}
        outcome = [codes.get(value, np.nan) for value in outcome]
    y = np.asarray(outcome, dtype=float)
    x = np.column_stack((np.asarray(data["exposure"], dtype=float), [label[v] for v in data["arm"]], data["adjustment"]))
    return y, x, np.asarray(data["site"])


def test_complete_case_reml_matches_jomo_mixed_prior():
    y, x, group = _inputs(EXPECTED)
    eligible = np.isfinite(y) & np.isfinite(x).all(axis=1)
    _, residual, covariance = _complete_case_reml(y[eligible], _design(x[eligible]), _random(x[eligible]), group[eligible])
    np.testing.assert_allclose(residual, EXPECTED["substantive_residual_prior"], rtol=2e-5)
    np.testing.assert_allclose(covariance, EXPECTED["substantive_random_prior"], rtol=3e-5, atol=1e-6)


def test_substantive_mixed_continuous_covariates_and_string_groups():
    y, mixed, group = _inputs(EXPECTED)
    x = mixed[:, [0, 2]]
    labels = np.asarray([f"site-{g:02}" for g in group])

    def design(values):
        return np.column_stack((np.ones(len(values)), values, values[:, 0] ** 2))

    options = SubstantiveMixedOptions(burn_in=30, thin=5, covariate_prior_scale=np.diag([1., 2.]),
                                      covariate_random_prior_scale=np.eye(2), substantive_random_prior_scale=np.eye(2))
    result = impute_substantive_mixed(y, x, labels, design, _random, options=options, m=2, seed=821)
    relabeled = impute_substantive_mixed(y, x, group, design, _random, options=options, m=2, seed=821)
    np.testing.assert_array_equal(result.cluster_ids, np.unique(labels))
    np.testing.assert_array_equal(result.outcomes, relabeled.outcomes)
    np.testing.assert_array_equal(result.covariates, relabeled.covariates)
    np.testing.assert_array_equal(result.random_effects, relabeled.random_effects)
    assert result.random_effects.shape == (2, len(np.unique(labels)), 2)
    assert result.covariate_trace is None and result.covariate_residual_covariance is None
    assert np.isfinite(result.covariates).all() and np.isfinite(result.random_effects).all()


@pytest.fixture(scope="module")
def mixed_moments():
    y, x, group = _inputs(EXPECTED)
    result = impute_substantive_mixed(y, x, group, _design, _random, category_levels={1: [0, 1]},
                                      options=SubstantiveMixedOptions(burn_in=2800, thin=40), m=288, seed=718)
    return _batch_moments(_gaussian_statistics(result, y, x, group, EXPECTED["visit"]))


def _gaussian_statistics(result, y, x, group, visit, *, high=None):
    draws = len(result.outcomes)
    my, mx = np.isnan(y), np.isnan(x)
    assert np.isfinite(result.outcomes).all() and np.isfinite(result.covariates).all()
    assert (result.residual_variance > 0).all() and (np.linalg.eigvalsh(result.random_covariance) > 0).all()
    np.testing.assert_array_equal(result.outcomes[:, ~my], np.broadcast_to(y[~my], (draws, (~my).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~mx], np.broadcast_to(x[~mx], (draws, (~mx).sum())))
    np.testing.assert_array_equal(result.cluster_ids, np.unique(group))

    fitted = []
    for values, outcome in zip(result.covariates, result.outcomes, strict=True):
        beta, residual, covariance = _complete_case_reml(outcome, _design(values), _random(values), group)
        fitted.append(np.r_[beta, residual, covariance[0, 0], covariance[0, 1], covariance[1, 1]])
    marker, treatment, adjustment = result.covariates.transpose(2, 0, 1)
    outcome = result.outcomes
    residual = outcome - (.55 + .46 * marker + .52 * marker ** 2 + .4 * treatment + .55 * marker * treatment
                          + .28 * adjustment)
    visit = np.asarray(visit)
    missing_exposure, missing_arm = mx[:, 0], mx[:, 1]
    moments = np.column_stack((
        marker[:, missing_exposure].mean(axis=1), (marker[:, missing_exposure] ** 2).mean(axis=1),
        (marker * outcome)[:, missing_exposure & ~my].mean(axis=1), treatment[:, missing_arm].mean(axis=1),
        (treatment * marker)[:, missing_arm].mean(axis=1), outcome[:, my].mean(axis=1),
        (outcome[:, my] ** 2).mean(axis=1), (residual[:, visit == 1] * residual[:, visit == 2]).mean(axis=1), fitted,
    ))
    if high is not None:
        high_missing, low_missing = missing_exposure & high, missing_exposure & ~high
        moments = np.column_stack((moments, (marker[:, high_missing] ** 2).mean(axis=1),
                                   (marker[:, low_missing] ** 2).mean(axis=1),
                                   (marker * outcome)[:, high_missing & ~my].mean(axis=1),
                                   (marker * outcome)[:, low_missing & ~my].mean(axis=1)))
    return moments


def _batch_moments(moments):
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    return moments.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(len(batches))


def _compare(python_moments, reference):
    mean, mcse = python_moments
    error = np.hypot(mcse, reference["mcse"])
    np.testing.assert_array_less(abs(mean - reference["expected"]) / error, 4.)


@pytest.mark.parametrize("reference", [EXPECTED, CONDITIONAL], ids=["cran", "conditional"])
def test_substantive_mixed_matches_saved_jomo_moments(mixed_moments, reference):
    _compare(mixed_moments, reference)


def _live_moments(expected=EXPECTED, script="oracle.R", env=None, args=()):
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / script), *args], check=True, capture_output=True,
                            text=True, env=env)
    data = json.loads(result.stdout)
    y, x, group = _inputs(data)
    expected_y, expected_x, expected_group = _inputs(expected)
    np.testing.assert_allclose(y, expected_y, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(x, expected_x, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(group, expected_group)
    return data


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_mixed_matches_live_jomo(mixed_moments):
    _compare(mixed_moments, _live_moments())


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_mixed_matches_live_conditional_proposal(mixed_moments):
    library = os.environ.get("BIOMED_JOMO_MIXED_PROPOSAL_LIB")
    if not library:
        pytest.skip("set BIOMED_JOMO_MIXED_PROPOSAL_LIB to the isolated jomo reference library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = _live_moments(env=dict(os.environ, R_LIBS_USER=paths))
    _compare(mixed_moments, result)
    np.testing.assert_allclose(result["expected"], CONDITIONAL["expected"], rtol=.012, atol=1e-4)


def test_complete_case_logit_matches_jomo_probit_mixed_prior():
    y, x, group = _inputs(PROBIT)
    eligible = np.isfinite(y) & np.isfinite(x).all(axis=1)
    beta, covariance = _complete_case_logit(y[eligible], _design(x[eligible]), _random(x[eligible]), group[eligible])
    np.testing.assert_allclose(beta, PROBIT["substantive_fixed_initial"], rtol=.004, atol=1e-4)
    np.testing.assert_allclose(covariance, PROBIT["substantive_random_prior"], rtol=.002, atol=1e-4)


@pytest.fixture(scope="module")
def probit_moments():
    y, x, group = _inputs(PROBIT)
    draws = 384
    result = impute_substantive_mixed(y, x, group, _design, _random, family="binomial", category_levels={1: [0, 1]},
                                      options=SubstantiveMixedOptions(burn_in=4500, thin=55), m=draws, seed=1679)
    my, mx = np.isnan(y), np.isnan(x)
    np.testing.assert_array_equal(result.residual_variance, np.ones(draws))
    np.testing.assert_array_equal(result.outcomes[:, ~my], np.broadcast_to(y[~my], (draws, (~my).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~mx], np.broadcast_to(x[~mx], (draws, (~mx).sum())))
    assert np.isin(result.outcomes, [0, 1]).all() and (np.linalg.eigvalsh(result.random_covariance) > 0).all()
    marker, treatment, _ = result.covariates.transpose(2, 0, 1)
    event, covariance = result.outcomes, result.random_covariance
    missing_exposure, missing_arm = mx[:, 0], mx[:, 1]
    visit = np.asarray(PROBIT["visit"])
    moments = np.column_stack((
        marker[:, missing_exposure].mean(axis=1), (marker[:, missing_exposure] ** 2).mean(axis=1),
        (marker * event)[:, missing_exposure & ~my].mean(axis=1), treatment[:, missing_arm].mean(axis=1),
        (treatment * marker)[:, missing_arm].mean(axis=1), event[:, my].mean(axis=1),
        (event * treatment)[:, my].mean(axis=1), (event * marker)[:, my].mean(axis=1),
        (event[:, visit == 1] * event[:, visit == 2]).mean(axis=1), result.coefficients,
        covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1],
    ))
    return _batch_moments(moments)


def test_substantive_probit_mixed_matches_saved_jomo_moments(probit_moments):
    _compare(probit_moments, PROBIT)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_probit_mixed_matches_live_jomo(probit_moments):
    _compare(probit_moments, _live_moments(PROBIT, "probit.R"))


def test_complete_case_ordinal_matches_jomo_mixed_prior():
    y, x, group = _inputs(ORDINAL)
    eligible = np.isfinite(y) & np.isfinite(x).all(axis=1)
    beta, thresholds, covariance = _complete_case_ordinal(y[eligible], _ordinal_design(x[eligible]), _random(x[eligible]),
                                                           group[eligible], len(ORDINAL["outcome_labels"]))
    np.testing.assert_allclose(beta, ORDINAL["substantive_fixed_initial"], rtol=5e-5, atol=3e-6)
    np.testing.assert_allclose(thresholds, ORDINAL["substantive_threshold_initial"], rtol=5e-5, atol=3e-6)
    np.testing.assert_allclose(covariance, ORDINAL["substantive_random_prior"], rtol=5e-4, atol=3e-6)


@pytest.fixture(scope="module")
def ordinal_moments():
    y, x, group = _inputs(ORDINAL)
    my, mx = np.isnan(y), np.isnan(x)
    labels = np.array([11., 41., 7., 21.])
    y[~my] = labels[y[~my].astype(int)]
    draws = 384
    result = impute_substantive_mixed(y, x, group, _ordinal_design, _random, family="ordinal", outcome_levels=labels,
                                      category_levels={1: [0, 1]},
                                      options=SubstantiveMixedOptions(burn_in=4500, thin=55), m=draws, seed=5903)
    np.testing.assert_array_equal(result.residual_variance, np.ones(draws))
    np.testing.assert_array_equal(result.outcomes[:, ~my], np.broadcast_to(y[~my], (draws, (~my).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~mx], np.broadcast_to(x[~mx], (draws, (~mx).sum())))
    assert np.isin(result.outcomes, labels).all() and (np.diff(result.thresholds, axis=1) > 0).all()
    marker, treatment, _ = result.covariates.transpose(2, 0, 1)
    event = (result.outcomes[..., None] == labels).argmax(axis=-1) / (len(labels) - 1)
    covariance = result.random_covariance
    missing_exposure, missing_arm = mx[:, 0], mx[:, 1]
    visit = np.asarray(ORDINAL["visit"])
    moments = np.column_stack((
        marker[:, missing_exposure].mean(axis=1), (marker[:, missing_exposure] ** 2).mean(axis=1),
        (marker * event)[:, missing_exposure & ~my].mean(axis=1), treatment[:, missing_arm].mean(axis=1),
        (treatment * marker)[:, missing_arm].mean(axis=1), event[:, my].mean(axis=1),
        (event * treatment)[:, my].mean(axis=1), (event * marker)[:, my].mean(axis=1),
        ((event[:, visit == 1] == 1) & (event[:, visit == 2] == 1)).mean(axis=1),
        *((result.outcomes[:, my] == label).mean(axis=1) for label in labels), result.coefficients, result.thresholds,
        covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1],
    ))
    return _batch_moments(moments)


def test_substantive_ordinal_mixed_matches_saved_jomo_moments(ordinal_moments):
    _compare(ordinal_moments, ORDINAL)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_ordinal_mixed_matches_live_jomo(ordinal_moments):
    _compare(ordinal_moments, _live_moments(ORDINAL, "ordinal.R"))


@pytest.fixture(scope="module")
def heterogeneous_moments():
    y, x, group = _inputs(HETEROGENEOUS)
    options = SubstantiveMixedOptions(burn_in=3500, thin=45, covariate_residual_covariance="random")
    result = impute_substantive_mixed(y, x, group, _design, _random, category_levels={1: [0, 1]},
                                      options=options, m=288, seed=4869)
    covariance = result.covariate_residual_covariance
    assert covariance.shape == (288, len(result.cluster_ids), 3, 3)
    assert (np.linalg.eigvalsh(covariance) > 0).all()
    assert (result.covariate_residual_degrees >= 3).all()
    high = result.cluster_ids % 2 == 0
    assert covariance[:, high, 0, 0].mean() > 1.5 * covariance[:, ~high, 0, 0].mean()
    return _batch_moments(_gaussian_statistics(result, y, x, group, HETEROGENEOUS["visit"], high=group % 2 == 0))


def test_substantive_heterogeneous_alias_and_restart():
    y, x, group = _inputs(HETEROGENEOUS)
    settings = SubstantiveMixedOptions(burn_in=10, thin=5, covariate_residual_covariance="random")

    def draw(options):
        return impute_substantive_mixed(y, x, group, _design, _random, category_levels={1: [0, 1]},
                                        options=options, m=2, seed=591)

    reference = draw(settings)
    alias = draw(replace(settings, covariate_residual_covariance="fixed"))
    np.testing.assert_array_equal(reference.covariates, alias.covariates)
    np.testing.assert_array_equal(reference.covariate_residual_degrees, alias.covariate_residual_degrees)
    restarted = draw(replace(settings, restart_covariate_residual_df=True))
    assert not np.array_equal(reference.covariate_residual_degrees, restarted.covariate_residual_degrees)
    previous = draw(replace(settings, covariate_residual_scale_update="previous_df"))
    assert not np.array_equal(reference.covariate_residual_covariance, previous.covariate_residual_covariance)


@pytest.mark.parametrize("reference", [HETEROGENEOUS, DF_CONTINUED], ids=["cran", "continued-df"])
def test_substantive_heterogeneous_matches_saved_jomo_moments(heterogeneous_moments, reference):
    _compare(heterogeneous_moments, reference)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_heterogeneous_matches_live_jomo(heterogeneous_moments):
    alias = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "heterogeneous.R"), "--check-alias"],
                           check=True, capture_output=True, text=True)
    assert "Identical fixed and random draws" in alias.stdout
    _compare(heterogeneous_moments, _live_moments(HETEROGENEOUS, "heterogeneous.R"))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_heterogeneous_matches_live_continued_jomo(heterogeneous_moments):
    library = os.environ.get("BIOMED_JOMO_SMC_DF_LIB")
    if not library:
        pytest.skip("set BIOMED_JOMO_SMC_DF_LIB to the isolated jomo reference library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    _compare(heterogeneous_moments, _live_moments(DF_CONTINUED, "heterogeneous.R", dict(os.environ, R_LIBS_USER=paths)))


def _site_design(values):
    exposure, arm, adjustment, risk = values.T
    return np.column_stack((np.ones(len(values)), exposure, risk, exposure ** 2, arm, adjustment, exposure * risk))


def _site_average(values, group, count):
    return np.column_stack([values[:, group == i].mean(axis=1) for i in range(count)])


def test_substantive_nominal_cluster_covariates_keep_declared_codes():
    y, x, groups = _inputs(EXPECTED)
    labels = np.array([10., 30., 20.])
    sites = np.unique(groups)
    categories = np.resize(labels, len(sites))
    categories[::4] = np.nan

    def fixed(values):
        return np.column_stack((_design(values[:, :-1]), values[:, -1] == 30))

    result = impute_substantive_mixed(
        y, x, groups, fixed, _random, category_levels={1: [0, 1]}, cluster_covariates=categories[:, None],
        cluster_category_levels={0: labels},
        options=SubstantiveMixedOptions(burn_in=20, thin=5, cluster_coefficient_update="conditional",
                                        covariate_random_prior_scale=np.eye(5)),
        m=3, seed=1867,
    )
    np.testing.assert_array_equal(result.cluster_ids, sites)
    imputed = result.cluster_covariates[:, :, 0]
    assert imputed.shape == (3, len(sites)) and np.isin(imputed, labels).all()
    known = np.isfinite(categories)
    np.testing.assert_array_equal(imputed[:, known], np.broadcast_to(categories[known], (3, known.sum())))


@pytest.fixture(scope="module")
def site_draws():
    y, x, cluster = _inputs(CLUSTER_COVARIATES)
    _, first = np.unique(cluster, return_index=True)
    observed_site = np.asarray(CLUSTER_COVARIATES["data"]["risk"], dtype=float)[first, None]
    options = SubstantiveMixedOptions(burn_in=3500, thin=45, record_covariate_parameters=True)
    return impute_substantive_mixed(y, x, cluster, _site_design, _random, category_levels={1: [0, 1]},
                                    cluster_covariates=observed_site, options=options, m=288, seed=79219)


@pytest.fixture(scope="module")
def site_covariate_moments(site_draws):
    y, x, cluster = _inputs(CLUSTER_COVARIATES)
    ids, first, group = np.unique(cluster, return_index=True, return_inverse=True)
    observed_risk = np.asarray(CLUSTER_COVARIATES["data"]["risk"], dtype=float)
    observed_site = observed_risk[first, None]
    draws = 288
    result = site_draws
    my, mx, mr = np.isnan(y), np.isnan(x), np.isnan(observed_risk)
    site_missing = mr[first]
    site_risk = result.cluster_covariates[:, :, 0]
    np.testing.assert_array_equal(result.cluster_ids, ids)
    np.testing.assert_array_equal(site_risk[:, ~site_missing],
                                  np.broadcast_to(observed_site[~site_missing, 0], (draws, (~site_missing).sum())))
    np.testing.assert_array_equal(result.outcomes[:, ~my], np.broadcast_to(y[~my], (draws, (~my).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~mx], np.broadcast_to(x[~mx], (draws, (~mx).sum())))
    assert np.isfinite(site_risk).all() and np.isfinite(result.covariates).all() and np.isfinite(result.outcomes).all()
    risk = site_risk[:, group]
    outcome = result.outcomes
    exposure, arm, _ = result.covariates.transpose(2, 0, 1)
    site_exposure = _site_average(exposure, group, len(ids))
    site_outcome = _site_average(outcome, group, len(ids))
    fitted = []
    for values, site_values, response in zip(result.covariates, risk, outcome, strict=True):
        completed = np.column_stack((values, site_values))
        beta, residual, covariance = _complete_case_reml(response, _site_design(completed), _random(completed), group)
        fitted.append(np.r_[beta, residual, covariance[0, 0], covariance[0, 1], covariance[1, 1]])
    missing_exposure, missing_arm = mx[:, 0], mx[:, 1]
    moments = np.column_stack((
        site_risk[:, site_missing].mean(axis=1), (site_risk[:, site_missing] ** 2).mean(axis=1),
        (site_risk * site_exposure)[:, site_missing].mean(axis=1), (site_risk * site_outcome)[:, site_missing].mean(axis=1),
        exposure[:, missing_exposure].mean(axis=1), (exposure[:, missing_exposure] ** 2).mean(axis=1),
        (exposure * risk)[:, missing_exposure & mr].mean(axis=1), arm[:, missing_arm].mean(axis=1),
        (arm * risk)[:, missing_arm & mr].mean(axis=1), outcome[:, my].mean(axis=1),
        (outcome[:, my] ** 2).mean(axis=1), (outcome * risk)[:, mr & ~my].mean(axis=1), fitted,
    ))
    return _batch_moments(moments)


def test_substantive_cluster_covariates_match_saved_jomo_moments(site_covariate_moments):
    _compare(site_covariate_moments, CLUSTER_COVARIATES)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_cluster_covariates_match_live_jomo(site_covariate_moments):
    reference = _live_moments(CLUSTER_COVARIATES, "cluster-covariates.R")
    np.testing.assert_allclose(np.asarray(reference["data"]["risk"], dtype=float),
                               np.asarray(CLUSTER_COVARIATES["data"]["risk"], dtype=float), rtol=1e-13, atol=1e-14)
    _compare(site_covariate_moments, reference)


def _site_nominal_inputs(reference):
    y, x, cluster = _inputs(reference)
    levels = np.array([10., 30., 20.])
    coding = dict(zip(reference["region_levels"], levels, strict=True))
    region = [coding.get(value, np.nan) for value in reference["data"]["region"]]
    risk = np.asarray(reference["data"]["risk"], dtype=float)
    ids, first, group = np.unique(cluster, return_index=True, return_inverse=True)
    return y, x, cluster, ids, group, np.column_stack((risk, region))[first], levels


@pytest.fixture(scope="module")
def site_nominal_moments():
    y, x, cluster, ids, group, x2, levels = _site_nominal_inputs(CLUSTER_NOMINAL)

    def design(values):
        exposure, arm, adjustment, risk, region = values.T
        return np.column_stack((np.ones(len(values)), exposure, risk, exposure ** 2, region == 30., region == 20.,
                                arm, adjustment, exposure * risk))

    result = impute_substantive_mixed(
        y, x, cluster, design, _random, cluster_covariates=x2, category_levels={1: [0, 1]},
        cluster_category_levels={1: levels}, options=SubstantiveMixedOptions(burn_in=3300, thin=45), m=288, seed=72481,
    )
    site = result.cluster_covariates
    np.testing.assert_array_equal(result.cluster_ids, ids)
    known = np.isfinite(x2)
    np.testing.assert_array_equal(site[:, known], np.broadcast_to(x2[known], (len(site), known.sum())))
    assert np.isfinite(site).all() and np.isin(site[:, :, 1], levels).all()
    risk, region = site.transpose(2, 0, 1)
    exposure = result.covariates[:, :, 0]
    outcome = result.outcomes
    site_x, site_y = _site_average(exposure, group, len(ids)), _site_average(outcome, group, len(ids))
    missing_risk, missing_region = np.isnan(x2).T
    fitted = []
    for values, cluster_values, response in zip(result.covariates, site, outcome, strict=True):
        analysis = np.column_stack((values, cluster_values[group]))
        coefficient, _, _ = _complete_case_reml(response, design(analysis), _random(analysis), group)
        fitted.append(coefficient)
    moments = np.column_stack((
        *((region[:, missing_region] == label).mean(axis=1) for label in levels),
        ((region == 30.) * risk)[:, missing_region].mean(axis=1), ((region == 20.) * site_x)[:, missing_region].mean(axis=1),
        ((region == 30.) * site_y)[:, missing_region].mean(axis=1), risk[:, missing_risk].mean(axis=1),
        (risk[:, missing_risk] ** 2).mean(axis=1), exposure[:, np.isnan(x[:, 0])].mean(axis=1),
        outcome[:, np.isnan(y)].mean(axis=1), fitted,
    ))
    return _batch_moments(moments)


def test_substantive_nominal_cluster_covariates_match_saved_jomo_moments(site_nominal_moments):
    _compare(site_nominal_moments, CLUSTER_NOMINAL)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_nominal_cluster_covariates_match_live_jomo(site_nominal_moments):
    reference = _live_moments(CLUSTER_NOMINAL, "cluster-nominal.R")
    np.testing.assert_allclose(_site_nominal_inputs(reference)[5], _site_nominal_inputs(CLUSTER_NOMINAL)[5],
                               rtol=1e-13, atol=1e-14)
    _compare(site_nominal_moments, reference)


@pytest.fixture(scope="module", params=["binomial", "ordinal", "binomial-heterogeneous", "ordinal-heterogeneous"])
def categorical_site_moments(request):
    ordinal = request.param.startswith("ordinal")
    heterogeneous = request.param.endswith("heterogeneous")
    reference, script = {
        "binomial": (CLUSTER_PROBIT, "cluster-probit.R"),
        "ordinal": (CLUSTER_ORDINAL, "cluster-ordinal.R"),
        "binomial-heterogeneous": (CLUSTER_PROBIT_HETEROGENEOUS, "cluster-heterogeneous.R"),
        "ordinal-heterogeneous": (CLUSTER_ORDINAL_HETEROGENEOUS, "cluster-heterogeneous.R"),
    }[request.param]
    y, x, cluster = _inputs(reference)
    ids, first, group = np.unique(cluster, return_index=True, return_inverse=True)
    risk = np.asarray(reference["data"]["risk"], dtype=float)
    x2 = risk[first, None]
    missing_y, missing_risk = np.isnan(y), np.isnan(risk)
    missing_exposure, missing_arm = np.isnan(x[:, 0]), np.isnan(x[:, 1])
    missing_site = missing_risk[first]
    levels = np.array([7., 19., 11., 31.]) if ordinal else np.array([0., 1.])
    y[~missing_y] = levels[y[~missing_y].astype(int)]

    def design(values):
        matrix = _site_design(values)
        return matrix[:, 1:] if ordinal else matrix

    result = impute_substantive_mixed(
        y, x, cluster, design, _random, cluster_covariates=x2, family="ordinal" if ordinal else "binomial",
        outcome_levels=levels if ordinal else None, category_levels={1: [0, 1]},
        options=SubstantiveMixedOptions(burn_in=3500, thin=45,
                                        covariate_residual_covariance="random" if heterogeneous else "common"),
        m=288, seed=9367 if ordinal else 9375,
    )
    np.testing.assert_array_equal(result.residual_variance, np.ones(len(result.outcomes)))
    np.testing.assert_array_equal(result.outcomes[:, ~missing_y], np.broadcast_to(y[~missing_y], (288, (~missing_y).sum())))
    assert np.isin(result.outcomes, levels).all()
    event = result.outcomes == levels[-1]
    site = result.cluster_covariates[:, :, 0]
    np.testing.assert_array_equal(site[:, ~missing_site], np.broadcast_to(x2[~missing_site, 0], (288, (~missing_site).sum())))
    exposure, treated, _ = result.covariates.transpose(2, 0, 1)
    repeated = site[:, group]
    site_exposure = _site_average(exposure, group, len(ids))
    site_events = _site_average(event, group, len(ids))
    predictions = (
        site[:, missing_site].mean(axis=1), (site[:, missing_site] ** 2).mean(axis=1),
        (site * site_exposure)[:, missing_site].mean(axis=1), (site * site_events)[:, missing_site].mean(axis=1),
        exposure[:, missing_exposure].mean(axis=1), (exposure[:, missing_exposure] ** 2).mean(axis=1),
        (exposure * repeated)[:, missing_exposure & missing_risk].mean(axis=1), treated[:, missing_arm].mean(axis=1),
        (treated * repeated)[:, missing_arm & missing_risk].mean(axis=1), event[:, missing_y].mean(axis=1),
        (event * repeated)[:, missing_risk & ~missing_y].mean(axis=1),
    )
    parameters = (result.coefficients,)
    if heterogeneous:
        high = cluster % 2 == 0
        predictions += tuple((exposure[:, missing_exposure & stratum] ** 2).mean(axis=1) for stratum in (high, ~high))
        residual = result.covariate_residual_covariance[:, :, 0, 0]
        assert residual[:, ids % 2 == 0].mean() > residual[:, ids % 2 != 0].mean()
        assert (result.covariate_residual_degrees > 3).all()
    if ordinal:
        assert (np.diff(result.thresholds, axis=1) > 0).all()
        predictions += tuple((result.outcomes[:, missing_y] == level).mean(axis=1) for level in levels)
        parameters += (result.thresholds,)
    covariance = result.random_covariance
    return (_batch_moments(np.column_stack((*predictions, *parameters, covariance[:, 0, 0],
                                            covariance[:, 0, 1], covariance[:, 1, 1]))),
            reference, script)


def test_substantive_categorical_outcome_cluster_matches_saved_jomo(categorical_site_moments):
    moments, reference, _ = categorical_site_moments
    _compare(moments, reference)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_categorical_outcome_cluster_matches_live_jomo(categorical_site_moments):
    moments, expected, script = categorical_site_moments
    env = None
    args = ()
    if script == "cluster-heterogeneous.R":
        library = os.environ.get("BIOMED_JOMO_LEVEL2_SMC_LIB")
        if not library:
            pytest.skip("set BIOMED_JOMO_LEVEL2_SMC_LIB to the isolated jomo reference library")
        paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
        env = dict(os.environ, R_LIBS_USER=paths)
        if expected is CLUSTER_ORDINAL_HETEROGENEOUS:
            args = ("--ordinal",)
    reference = _live_moments(expected, script, env=env, args=args)
    np.testing.assert_allclose(np.asarray(reference["data"]["risk"], dtype=float),
                               np.asarray(expected["data"]["risk"], dtype=float), rtol=1e-13, atol=1e-14)
    _compare(moments, reference)


@pytest.fixture(scope="module")
def covariate_parameter_moments(site_draws):
    trace = site_draws.covariate_trace
    covariance = trace.random_covariance
    residual = site_draws.covariate_residual_covariance
    expected = CLUSTER_COVARIATES
    _, rows, ids = _inputs(expected)
    known_exposure = np.isfinite(rows[:, 0])
    np.testing.assert_array_equal(trace.latent_rows[:, known_exposure, 0],
                                  np.broadcast_to(rows[known_exposure, 0], (288, known_exposure.sum())))
    np.testing.assert_array_equal(residual[:, 1, 1], np.ones(len(residual)))
    assert trace.latent_clusters.shape == (288, np.unique(ids).size, 1)
    assert (np.linalg.eigvalsh(covariance) > 0).all() and np.isfinite(trace.random_effects).all()
    centered = trace.latent_clusters[:, :, 0] - trace.cluster_coefficients[:, 0, None]
    moments = np.column_stack((
        trace.row_coefficients[:, [0, 2, 1]], trace.cluster_coefficients, residual[:, 0, 0], residual[:, 2, 2],
        residual[:, 0, 2], covariance[:, 0, 0], covariance[:, 2, 2], covariance[:, 1, 1], covariance[:, 3, 3],
        covariance[:, 0, 3], covariance[:, 2, 3], (trace.random_effects[:, :, 0] * centered).mean(axis=1),
    ))
    return _batch_moments(moments)


def test_substantive_covariate_parameters_match_saved_jomo_trace(covariate_parameter_moments):
    _compare(covariate_parameter_moments, CLUSTER_PARAMETERS)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_substantive_covariate_parameters_match_live_jomo_trace(covariate_parameter_moments):
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "cluster-covariates.R"), "--parameters"],
                            check=True, capture_output=True, text=True)
    _compare(covariate_parameter_moments, json.loads(result.stdout))
