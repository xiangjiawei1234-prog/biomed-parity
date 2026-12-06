import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

from biomed_parity._cox import _RiskSets, _fit_likelihood
from biomed_parity.jomo_substantive import SubstantiveModelOptions
from biomed_parity.jomo_substantive_cox import _CoxImputationRisk, impute_substantive_cox


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "jomo_substantive_cox"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
DELAYED_ENTRY = json.loads((REFERENCE / "expected-delayed-entry.json").read_text())
PATHS = json.loads((REFERENCE / "expected-paths.json").read_text())
PATHS_EFRON = json.loads((REFERENCE / "expected-paths-efron.json").read_text())


def _design(x):
    exposure, arm, adjustment = x.T
    return np.column_stack((exposure, arm, exposure ** 2, adjustment, exposure * arm))


def _inputs(reference):
    data = reference["data"]
    code = {"control": 0., "active": 1., None: np.nan}
    x = np.column_stack((np.asarray(data["exposure"], dtype=float), [code[value] for value in data["arm"]],
                         data["adjustment"]))
    return np.asarray(data["time"]), np.asarray(data["status"], dtype=bool), x


@pytest.mark.parametrize("sequential", [False, True], ids=["breslow", "sequential"])
def test_proposed_cox_likelihood_updates_all_affected_risk_sets(sequential):
    time = np.array([1., 1., 1., 2., 3., 4.])
    event = np.array([True, True, False, True, False, True])
    eta = np.array([.2, 1., -.3, .7, 2., -.6])
    risk = _CoxImputationRisk(time, event, sequential)

    def likelihood(prior):
        actual = 0.
        for row in np.flatnonzero(event):
            eligible = np.arange(len(time)) >= row if sequential else time >= time[row]
            actual += prior[row] - logsumexp(prior[eligible])
        return actual

    for row, candidate in [(0, .8), (1, -2.), (4, -40.), (5, 42.)]:
        changed = eta.copy()
        changed[row] = candidate
        difference = likelihood(changed) - likelihood(eta)
        assert not risk.accept(eta, np.array([row]), np.array([candidate]), np.array([difference + 1e-10]))[0]
        assert risk.accept(eta, np.array([row]), np.array([candidate]), np.array([difference - 1e-10]))[0]
        np.testing.assert_array_equal(eta, changed)


def _event_risk_weights(time, entry, event, *, efron):
    event_times = time[event]
    eligible = ((entry < event_times[:, None]) & (event_times[:, None] <= time)).astype(float)
    if efron:
        for index, instant in enumerate(event_times):
            tied = event & (time == instant)
            eligible[index, tied] -= np.count_nonzero(event_times[:index] == instant) / tied.sum()
    return eligible


@pytest.mark.parametrize("efron", [False, True], ids=["breslow", "efron"])
def test_delayed_entry_likelihood_uses_open_starts_and_closed_ends(efron):
    time = np.array([1., 2., 2., 2.5, 4., 5., 6., 7.])
    entry = np.array([0., 0., 1., 2., 2., 4., 5., 6.])
    event = np.array([True, True, True, False, True, False, True, False])
    eta = np.array([48., 1., -.3, 2., -.6, 1.8, .7, -1.])
    risk = _CoxImputationRisk(time, event, False, entry=entry, efron=efron)
    eligible = _event_risk_weights(time, entry, event, efron=efron)

    def likelihood(values):
        totals = logsumexp(np.broadcast_to(values, eligible.shape), axis=1, b=eligible)
        return np.sum(values[event] - totals)

    rows = np.array([0, 4, 3, 1, 6, 7])
    proposals = np.array([-.8, 1.6, 82., -17., 40., 12.])
    thresholds = []
    expected = eta.copy()
    accepted = np.array([True, False, True, False, True, True])
    for row, proposal, accept in zip(rows, proposals, accepted, strict=True):
        changed = expected.copy()
        changed[row] = proposal
        thresholds.append(likelihood(changed) - likelihood(expected) + (-1e-10 if accept else 1e-10))
        if accept:
            expected = changed
    np.testing.assert_array_equal(risk.accept(eta, rows, proposals, thresholds), accepted)
    np.testing.assert_array_equal(eta, expected)

    coupled_rows = np.array([0, 4, 1, 5])
    coupled_proposals = np.array([2., -.2, 1.2, 4.])
    first = eta.copy()
    first[coupled_rows[:2]] = coupled_proposals[:2]
    second = first.copy()
    second[coupled_rows[2:]] = coupled_proposals[2:]
    thresholds = (likelihood(first) - likelihood(eta) - 1e-10, likelihood(second) - likelihood(first) + 1e-10)
    np.testing.assert_array_equal(risk.accept(eta, coupled_rows, coupled_proposals, thresholds, boundaries=np.array([0, 2, 4])),
                                  [True, False])
    np.testing.assert_array_equal(eta, first)


def test_substantive_cox_rejects_overlapping_subject_intervals():
    with pytest.raises(ValueError, match="must not overlap"):
        impute_substantive_cox([2, 3, 4], [0, 1, 1], [[-1.], [1.]], lambda x: x,
                               entry=[0, 1, 2], unit_index=[0, 0, 1])


@pytest.fixture(scope="module")
def cox_moments():
    time, event, x = _inputs(EXPECTED)
    indices = np.arange(len(time))
    draws = 240
    result = impute_substantive_cox(time[::-1], event[::-1], x[::-1], _design, category_levels={1: [0, 1]},
                                   options=SubstantiveModelOptions(burn_in=2400, thin=42), m=draws, seed=6913)
    covariates = result.covariates[:, ::-1]
    missing = np.isnan(x)
    assert np.isfinite(covariates).all()
    np.testing.assert_array_equal(covariates[:, ~missing], np.broadcast_to(x[~missing], (draws, (~missing).sum())))
    marker, treatment, _ = covariates.transpose(2, 0, 1)
    missing_exposure, missing_treatment = missing[:, 0], missing[:, 1]
    fitted = []
    for values in covariates:
        risk = _RiskSets.build(time, event, _design(values), np.ones(len(time)), indices)
        coef, loglik, _, _ = _fit_likelihood([risk], 5, "breslow")
        fitted.append(np.r_[coef, loglik])
    moments = np.column_stack((
        marker[:, missing_exposure].mean(axis=1), (marker[:, missing_exposure] ** 2).mean(axis=1),
        (marker * event)[:, missing_exposure].mean(axis=1), (marker * np.log1p(time))[:, missing_exposure].mean(axis=1),
        treatment[:, missing_treatment].mean(axis=1), (treatment * marker)[:, missing_treatment].mean(axis=1),
        (treatment * event)[:, missing_treatment].mean(axis=1), fitted,
    ))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    return moments.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(len(batches))


def _compare(moments, reference):
    mean, mcse = moments
    np.testing.assert_array_less(abs(mean - reference["expected"]) / np.hypot(mcse, reference["mcse"]), 4.)


def test_cox_substantive_imputation_matches_saved_jomo_moments(cox_moments):
    _compare(cox_moments, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_cox_substantive_imputation_matches_live_jomo(cox_moments):
    library = os.environ.get("BIOMED_JOMO_COX_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_JOMO_COX_REFERENCE_LIB to the isolated jomo Cox reference library")
    libraries = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True, env=dict(os.environ, R_LIBS_USER=libraries))
    reference = json.loads(result.stdout)
    for actual, saved in zip(_inputs(reference), _inputs(EXPECTED), strict=True):
        np.testing.assert_allclose(actual, saved, rtol=1e-13, atol=1e-14)
    _compare(cox_moments, reference)


def _delayed_entry_inputs(reference):
    data = reference["data"]
    return (np.asarray(data["entry"]), np.asarray(data["time"]), np.asarray(data["event"], dtype=bool),
            np.asarray(data["exposure"], dtype=float))


def _path_inputs(reference):
    rows = reference["records"]
    return (np.asarray(rows["entry"]), np.asarray(rows["time"]), np.asarray(rows["event"], dtype=bool),
            np.asarray(rows["unit"]) - 1, np.asarray(rows["active"]))


@pytest.fixture(scope="module", params=["left-entry", "paths", "paths-efron"])
def delayed_entry_moments(request):
    reference = {"left-entry": DELAYED_ENTRY, "paths": PATHS, "paths-efron": PATHS_EFRON}[request.param]
    paths = "records" in reference
    ties = reference.get("ties", "breslow")
    entry, time, event, exposure = _delayed_entry_inputs(reference)

    def design(values):
        marker = values[:, 0]
        columns = (marker, marker ** 2)
        if paths:
            active = values[:, 1]
            columns += (active, marker * active)
        return np.column_stack(columns)

    draws = 288
    if paths:
        start, stop, status, units, active = _path_inputs(reference)
        subject_values = exposure[:, None]
        path_options = dict(unit_index=units[::-1], record_covariates=active[::-1, None])
    else:
        start, stop, status = entry, time, event
        subject_values = exposure[::-1, None]
        path_options = {}
    result = impute_substantive_cox(stop[::-1], status[::-1], subject_values, design, entry=start[::-1], ties=ties,
                                   options=SubstantiveModelOptions(burn_in=1500, thin=28), m=draws, seed=60179, **path_options)
    values = result.covariates[:, :, 0] if paths else result.covariates[:, ::-1, 0]
    missing = np.isnan(exposure)
    np.testing.assert_array_equal(values[:, ~missing], np.broadcast_to(exposure[~missing], (draws, (~missing).sum())))
    assert np.isfinite(values).all() and np.unique(values[:, missing]).size > missing.sum()
    eligible = _event_risk_weights(stop, start, status, efron=ties == "efron")
    for x, coefficients, observed in zip(values, result.coefficients, result.partial_log_likelihood, strict=True):
        model_values = np.column_stack((x[units], active)) if paths else x[:, None]
        eta = np.einsum("ni,i->n", design(model_values), coefficients)
        likelihood = eta[status].sum() - logsumexp(np.broadcast_to(eta, eligible.shape), axis=1, b=eligible).sum()
        np.testing.assert_allclose(observed, likelihood, rtol=1e-12, atol=2e-11)
    moments = np.column_stack((values[:, missing].mean(axis=1), (values[:, missing] ** 2).mean(axis=1),
                               (values * event)[:, missing].mean(axis=1), (values * entry)[:, missing].mean(axis=1),
                               values[:, missing & (entry >= 2)].mean(axis=1), values[:, missing & (entry < 2)].mean(axis=1),
                               result.coefficients, result.partial_log_likelihood))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    return (moments.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(len(batches))), reference


def test_cox_delayed_entry_matches_saved_r_sampler(delayed_entry_moments):
    moments, reference = delayed_entry_moments
    _compare(moments, reference)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_cox_delayed_entry_matches_live_r_sampler(delayed_entry_moments):
    moments, saved_reference = delayed_entry_moments
    arguments = ["--paths"] if "records" in saved_reference else []
    if saved_reference.get("ties") == "efron":
        arguments.append("--efron")
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "delayed-entry.R"), *arguments], check=True,
                            capture_output=True, text=True)
    reference = json.loads(result.stdout)
    for actual, saved in zip(_delayed_entry_inputs(reference), _delayed_entry_inputs(saved_reference), strict=True):
        np.testing.assert_allclose(actual, saved, rtol=1e-13, atol=1e-14)
    if "records" in saved_reference:
        for actual, saved in zip(_path_inputs(reference), _path_inputs(saved_reference), strict=True):
            np.testing.assert_array_equal(actual, saved)
    _compare(moments, reference)
