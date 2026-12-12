import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.survey_mixed_cox import svycoxme, svycoxme_pps, svycoxme_replicates, svycoxme_twophase
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_mixed_cox"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
RANDOM_DESIGN_SOURCE = REFERENCE.with_name("coxme_covariance") / "expected-random-design.json"
RANDOM_DESIGN = json.loads(RANDOM_DESIGN_SOURCE.read_text())
CROSSED = json.loads((REFERENCE / "expected-random-design.json").read_text())
TWO_PHASE = json.loads((REFERENCE / "expected-two-phase.json").read_text())
PPS = json.loads((REFERENCE / "expected-pps.json").read_text())
CASES = ("taylor", "counting", "analytic", "combined", "uncombined", "stratified", "offset_taylor", "offset_replicates")


def _fit(reference, case, *, hold_scale=False):
    data = reference["data"]
    x = np.column_stack((data["x"], data["z"]))
    weight = np.asarray(data["sample_weight"])
    offset = data["known_offset"] if case.startswith("offset_") else None
    if case in ("taylor", "counting", "analytic", "stratified", "offset_taylor"):
        stratified = case in ("stratified", "offset_taylor")
        counting = stratified or case == "counting"
        psu = np.column_stack((data["site"], data["patient"]))
        fpc = np.column_stack((8 / np.asarray(data["psu_total"]), 18 / np.asarray(data["person_total"])))
        return svycoxme(data["stop"] if counting else data["time"], data["event"], x, data["site"], weight,
                         start=data["start"] if counting else None, offset=offset, psu=psu, strata=data["sample_stratum"], fpc=fpc,
                         model_strata=data["cohort"] if stratified else None,
                         covariance_kernels=reference["kernel"] if stratified else None,
                         kernel_scales=[reference["cases"][case]["variance"]] if hold_scale else None,
                         case_weights=data["analytic_weight"] if case == "analytic" else None,
                         subset=data["in_domain"] if case == "counting" else None, ties="efron" if counting else "breslow")
    combined = case != "uncombined"
    factors = np.asarray(reference["replicates"])
    repweights = factors * weight[:, None] if combined else factors
    design = svrepdesign(repweights, weight, type="other", scale=reference["scale"], rscales=reference["rscales"],
                         combined_weights=combined, mse=combined)
    return svycoxme_replicates(data["time"], data["event"], x, data["site"], design, offset=offset,
                                kernel_scales=[reference["cases"][case]["variance"]] if case == "offset_replicates" else None,
                                rescale=None if combined else True, keep_fits=case == "offset_replicates", ties="breslow")


@pytest.fixture(scope="module")
def fits():
    return {case: _fit(EXPECTED, case) for case in CASES}


def _check(fit, reference, case):
    expected = reference["cases"][case]
    if case in ("stratified", "offset_taylor"):
        np.testing.assert_allclose(fit.fit.integrated_log_likelihood, expected["integrated"], rtol=0, atol=5e-8)
        np.testing.assert_allclose(fit.fit.kernel_scales[0], expected["variance"], rtol=3e-4)
        fit = _fit(reference, case, hold_scale=True)
    np.testing.assert_allclose(fit.coefficients, expected["beta"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], rtol=0, atol=2e-7)
    assert fit.residual_df == expected["design_df"]
    if case == "uncombined":
        assert fit.fit.kernel_scales[0] < 1e-4 and expected["variance"] < 1e-4
    else:
        np.testing.assert_allclose(fit.fit.kernel_scales[0], expected["variance"], rtol=1e-5)
    if case in ("combined", "uncombined", "offset_replicates"):
        np.testing.assert_allclose(fit.replicate_estimates, expected["replicates"], rtol=0, atol=1e-6)
        center = fit.replicate_estimates.mean(axis=0) if case == "uncombined" else fit.coefficients
        np.testing.assert_allclose(fit.variance_center, center, rtol=0, atol=1e-12)
    else:
        np.testing.assert_allclose(fit.fit.covariance, expected["naive_covariance"], rtol=0, atol=1e-7)
        if case == "counting":
            np.testing.assert_array_equal(fit.included, reference["data"]["in_domain"])
            assert np.count_nonzero(fit.linearized[~fit.included]) == 0
        if case in ("stratified", "offset_taylor"):
            np.testing.assert_allclose(fit.linearized, expected["linearized"], rtol=0, atol=1e-7)


@pytest.mark.parametrize("case", CASES)
def test_svycoxme_matches_saved_r(fits, case):
    _check(fits[case], EXPECTED, case)


def _live_survey_reference(script, source):
    library = os.environ.get("BIOMED_SVYCOXME_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_SVYCOXME_REFERENCE_LIB to the svycoxme R library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("BIOMED_COXME_REFERENCE_LIB"),
                                           os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / script), str(source)], check=True,
                            capture_output=True, text=True, env=dict(os.environ, R_LIBS_USER=paths))
    return json.loads(result.stdout)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_svycoxme_matches_live_r(fits):
    reference = _live_survey_reference("oracle.R", REFERENCE.with_name("coxme_covariance") / "expected.json")
    for case in CASES:
        _check(fits[case], reference, case)


def _crossed_random_design(data):
    x = np.column_stack((data["x"], data["z"]))
    sites, site_code = np.unique(data["site"], return_inverse=True)
    labs, lab_code = np.unique(data["lab"], return_inverse=True)
    site_design = np.eye(len(sites))[site_code]
    random_design = np.column_stack((site_design, site_design * x[:, :1], np.eye(len(labs))[lab_code]))
    return x, site_code, random_design


@pytest.fixture(scope="module")
def crossed_survey_fits():
    data = RANDOM_DESIGN["data"]
    metadata = CROSSED["design"]
    x, site_code, random_design = _crossed_random_design(data)
    args = (data["time"], data["event"], x, None)
    options = dict(random_design=random_design, random_effect_ids=RANDOM_DESIGN["labels"], start=data["entry"],
                   covariance_kernels=RANDOM_DESIGN["kernels"], kernel_scales=CROSSED["kernel_scales"],
                   offset=data["known_offset"], ties="breslow")
    weight = np.asarray(metadata["sample_weight"])
    psu = np.column_stack((site_code, metadata["patient"]))
    fpc = np.column_stack((7 / np.asarray(metadata["psu_total"]), 18 / np.asarray(metadata["person_total"])))
    taylor = svycoxme(*args, weight, psu=psu, strata=metadata["sample_stratum"], fpc=fpc,
                       subset=metadata["in_domain"], keep_prediction_data=True, **options)
    repweights = np.asarray(CROSSED["factors"]) * weight[:, None]
    design = svrepdesign(repweights, weight, type="other", combined_weights=True, mse=True,
                         scale=CROSSED["scale"], rscales=CROSSED["rscales"])
    replicate = svycoxme_replicates(*args, design, rescale=None, keep_fits=True, **options)
    return {"taylor": taylor, "replicate": replicate}


def _check_crossed(fit, reference, method):
    expected = reference[method]
    assert fit.fit.random_effect_ids == tuple(RANDOM_DESIGN["labels"])
    np.testing.assert_allclose(fit.coefficients, expected["beta"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], atol=1e-8, rtol=0)
    if method == "taylor":
        assert fit.design_df == expected["design_df"]
        np.testing.assert_array_equal(fit.included, reference["design"]["in_domain"])
        _check_curves(fit, expected["prediction"])
        np.testing.assert_allclose(fit.linearized, expected["linearized"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(fit.fit.covariance, expected["naive_covariance"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(fit.fit.random_effects, expected["random"], atol=1e-8, rtol=0)
    else:
        assert fit.residual_df == expected["residual_df"]
        np.testing.assert_allclose(fit.replicate_estimates, expected["estimates"], atol=1e-8, rtol=0)
        _check_curves(fit, expected["prediction"])


def _check_curves(fit, reference, mean_centered=False):
    data = RANDOM_DESIGN["data"]
    x, _, z = _crossed_random_design(data)
    rows = np.asarray(reference["rows"]) - 1
    options = dict(random_design=z[rows], offset=np.asarray(data["known_offset"])[rows],
                   entry=reference["entry"], confidence_level=.90)
    for name in (("mean_centered",) if mean_centered else ("conditional", "marginal")):
        method = fit.predict_marginal_survival if name == "marginal" else fit.predict_survival
        result = method(reference["times"], x[rows], **options)
        for key, expected in reference[name].items():
            np.testing.assert_allclose(getattr(result, key), expected, atol=1e-8, rtol=0, err_msg=name + key)


def test_replicate_curve_mean_centering():
    data = RANDOM_DESIGN["data"]
    x, _, z = _crossed_random_design(data)
    weight = np.asarray(CROSSED["design"]["sample_weight"])
    design = svrepdesign(np.asarray(CROSSED["factors"]) * weight[:, None], weight, type="other",
                         combined_weights=True, mse=False, scale=CROSSED["scale"], rscales=CROSSED["rscales"])
    fit = svycoxme_replicates(data["time"], data["event"], x, None, design, rescale=None, keep_fits=True,
                               random_design=z, random_effect_ids=RANDOM_DESIGN["labels"], start=data["entry"],
                               covariance_kernels=RANDOM_DESIGN["kernels"], kernel_scales=CROSSED["kernel_scales"],
                               offset=data["known_offset"], ties="breslow")
    _check_curves(fit, CROSSED["replicate"]["prediction"], mean_centered=True)


def test_replicate_curve_requires_retained_models(fits):
    fit = fits["combined"]
    with pytest.raises(ValueError, match="keep_fits"):
        fit.predict_survival([0, 1], [[.1, .3]])
    point = fit.predict_survival([0, 1], [[.1, .3]], confidence_level=None)
    assert point.survival_se is None


@pytest.mark.parametrize("method", ["taylor", "replicate"])
def test_crossed_survey_cox_matches_saved_r(crossed_survey_fits, method):
    _check_crossed(crossed_survey_fits[method], CROSSED, method)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_crossed_survey_cox_matches_live_r(crossed_survey_fits):
    reference = _live_survey_reference("random-design.R", RANDOM_DESIGN_SOURCE)
    for method, fit in crossed_survey_fits.items():
        _check_crossed(fit, reference, method)


@pytest.fixture(scope="module")
def two_phase_fits():
    reference = TWO_PHASE
    data = RANDOM_DESIGN["data"]
    x, _, random_design = _crossed_random_design(data)
    offset = np.asarray(data["known_offset"])
    strata = np.asarray(reference["phase1_stratum"])
    cases = {}
    for name, values in reference["cases"].items():
        phase2 = np.asarray(values["phase2"], dtype=bool)
        units = values["unit_index"]
        repeated = units is not None
        rows = np.asarray(units) if repeated else phase2
        start, stop, event = (np.asarray(values[key]) for key in ("start", "stop", "event"))
        if not repeated:
            start, stop, event = start[phase2], stop[phase2], event[phase2]
        case_x = x[rows].copy()
        case_offset = offset[rows].copy()
        if name.endswith("_na"):
            patient = (rows if repeated else np.flatnonzero(rows)) + 1
            case_x[(patient % 7 == 0) & (start == np.asarray(data["entry"])[rows]), 1] = np.nan
            case_offset[patient % 13 == 0] = np.nan
        cases[name] = svycoxme_twophase(
            stop, event, case_x, None if repeated else np.asarray(data["site"])[phase2], phase2,
            phase1_population=reference["population"], phase1_strata=strata, phase2_strata=values["phase2_stratum"],
            phase2_psu=data["site"] if repeated else None, subset=reference["in_domain"],
            keep_prediction_data=True, start=start, unit_index=units, model_strata=strata[rows], offset=case_offset,
            missing="omit" if name.endswith("_na") else "raise",
            covariance_kernels=RANDOM_DESIGN["kernels"] if repeated else None,
            random_design=random_design[rows] if repeated else None,
            random_effect_ids=RANDOM_DESIGN["labels"] if repeated else None,
            kernel_scales=np.atleast_1d(values["kernel_scales"]),
        )
    return cases


def _check_design_curves(fit, expected, strata=None):
    args = ([2, 5], [[.4, -.2]])
    conditional = fit.predict_survival(*args, entry=.75, strata=strata)
    marginal = fit.predict_marginal_survival(*args, random_variance=.65, entry=.75, strata=strata)
    np.testing.assert_allclose(np.r_[conditional.cumulative_hazard_se[0], marginal.cumulative_hazard_se[0]],
                               expected, atol=1e-7, rtol=0)


def _check_two_phase(fit, reference, name):
    case = reference["cases"][name]
    _check_design_curves(fit, case["curve_se"], "north")
    np.testing.assert_array_equal(fit.included, case["included"])
    np.testing.assert_array_equal(fit.record_included, case["record_included"])
    np.testing.assert_allclose(fit.coefficients, case["beta"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.fit.covariance, case["naive_covariance"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.fit.random_effects, case["random"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.linearized, case["influence"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.covariance, case["covariance"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.phase1_covariance, case["phase1_covariance"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.phase2_covariance, case["phase2_covariance"], rtol=0, atol=1e-8)


@pytest.mark.parametrize("name", list(TWO_PHASE["cases"]))
def test_two_phase_survey_mixed_cox_matches_saved_r(two_phase_fits, name):
    _check_two_phase(two_phase_fits[name], TWO_PHASE, name)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_two_phase_survey_mixed_cox_matches_live_r(two_phase_fits):
    reference = _live_survey_reference("two-phase.R", RANDOM_DESIGN_SOURCE)
    for name, fit in two_phase_fits.items():
        _check_two_phase(fit, reference, name)


@pytest.fixture(scope="module")
def pps_fits():
    data = RANDOM_DESIGN["data"]
    x, _, random_design = _crossed_random_design(data)
    rows = PPS["sampled_rows"]
    time, event, site, start, offset = (np.asarray(data[key])[rows] for key in ("time", "event", "site", "entry", "known_offset"))
    joint = np.asarray(PPS["joint"])
    labels = PPS["labels"]
    options = dict(keep_prediction_data=True, psu=site, strata=PPS["strata"], subset=PPS["in_domain"], start=start, offset=offset,
                   random_design=random_design[rows], random_effect_ids=RANDOM_DESIGN["labels"],
                   covariance_kernels=RANDOM_DESIGN["kernels"], kernel_scales=PPS["kernel_scales"])
    models = {
        "HT": svycoxme_pps(time, event, x[rows], None, joint, variance="HT", **options),
        "YG": svycoxme_pps(time, event, x[rows], None, joint[::-1, ::-1], psu_order=labels[::-1], variance="YG", **options),
    }

    for name in ("overton", "HR", "population"):
        for variance in ("HT", "YG"):
            models[f"{name}_{variance}"] = svycoxme_pps(
                time, event, x[rows], None, inclusion=joint.diagonal()[::-1], psu_order=labels[::-1],
                approximation="overton" if name == "overton" else "HR",
                hr_psum=PPS["psum"] if name == "population" else None, variance=variance, **options,
            )
    return models


def _check_pps(fit, reference, estimator):
    _check_design_curves(fit, reference["cases"][estimator]["curve_se"])
    assert fit.design_df == reference["cases"][estimator]["design_df"]
    np.testing.assert_array_equal(fit.included, reference["in_domain"])
    np.testing.assert_allclose(fit.coefficients, reference["beta"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.fit.covariance, reference["naive_covariance"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.linearized, reference["influence"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.covariance, reference["cases"][estimator]["covariance"], rtol=0, atol=1e-8)


@pytest.fixture(scope="module")
def brewer_fits():
    data = RANDOM_DESIGN["data"]
    x, site, random_design = _crossed_random_design(data)
    metadata = PPS["brewer"]
    rows = np.asarray(metadata["sampled_rows"])[::-1]
    time, event, start, offset = (np.asarray(data[key])[rows] for key in ("time", "event", "entry", "known_offset"))
    psu = np.column_stack((site[rows], rows))
    options = dict(psu=psu, strata=metadata["strata"][::-1], subset=metadata["in_domain"][::-1], start=start, offset=offset,
                   random_design=random_design[rows], random_effect_ids=RANDOM_DESIGN["labels"],
                   covariance_kernels=RANDOM_DESIGN["kernels"], kernel_scales=PPS["kernel_scales"],
                   fpc=metadata["fpc"][::-1], pps="brewer")
    return {level: svycoxme(time, event, x[rows], None, metadata["weights"][::-1], ultimate_cluster=level == "ultimate_covariance",
                            **options) for level in ("covariance", "ultimate_covariance")}


def _check_brewer(fit, reference, level):
    expected = reference["brewer"]
    np.testing.assert_array_equal(fit.included[::-1], expected["in_domain"])
    assert fit.design_df == expected["design_df"]
    np.testing.assert_allclose(fit.coefficients, expected["beta"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.fit.covariance, expected["naive_covariance"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.linearized[::-1], expected["influence"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit.covariance, expected[level], rtol=0, atol=1e-8)


@pytest.mark.parametrize("estimator", list(PPS["cases"]))
def test_pps_survey_mixed_cox_matches_saved_r(pps_fits, estimator):
    _check_pps(pps_fits[estimator], PPS, estimator)


@pytest.mark.parametrize("level", ["covariance", "ultimate_covariance"])
def test_brewer_pps_survey_mixed_cox_matches_saved_r(brewer_fits, level):
    _check_brewer(brewer_fits[level], PPS, level)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_pps_survey_mixed_cox_matches_live_r(pps_fits, brewer_fits):
    reference = _live_survey_reference("pps.R", RANDOM_DESIGN_SOURCE)
    for estimator, fit in pps_fits.items():
        _check_pps(fit, reference, estimator)
    for level, fit in brewer_fits.items():
        _check_brewer(fit, reference, level)


def test_replicate_curve_omitted_cluster(fits):
    fit = fits["offset_replicates"]
    with pytest.raises(ValueError, match="cluster"):
        fit.predict_survival([0, 2], [[.2, .4]], cluster=fit.fit.cluster_ids[0])
    with pytest.raises(ValueError, match="identical"):
        fit.predict_survival([0, 2], [[.2, .4]], random_design=np.ones((1, len(fit.fit.cluster_ids))))
    marginal = fit.predict_marginal_survival([0, 2], [[.2, .4]], random_variance=.65)
    assert marginal.survival_se[0, 0] == 0 < marginal.survival_se[0, 1]
    assert marginal.lower[0, 1] < marginal.survival[0, 1] < marginal.upper[0, 1]


@pytest.mark.parametrize("rescale", [False, True])
def test_taylor_curve_efron_weight_derivatives(rescale):
    data = EXPECTED["data"]
    x = np.column_stack((data["x"], data["z"]))
    sample = np.asarray(data["sample_weight"])
    units = np.arange(len(x)) % 7

    def predict(weights, retain):
        model = svycoxme(data["stop"], data["event"], x, data["site"], weights,
                         start=data["start"], case_weights=data["analytic_weight"], kernel_scales=[.8],
                         rescale=rescale, psu=units, offset=data["known_offset"], model_strata=data["cohort"],
                         ties="efron", keep_prediction_data=retain)
        return model.predict_survival([5, 0, 2, 5], x[:2], cluster=data["site"][:2], strata=["north", "south"],
                                      entry=[1, .4], confidence_level=.90 if retain else None)

    predicted = predict(sample, True)
    gradients = []
    for unit in np.unique(units):
        step = 1e-4 * (units == unit)
        above = predict(sample * (1 + step), False)
        below = predict(sample * (1 - step), False)
        gradients.append((above.cumulative_hazard - below.cumulative_hazard) / 2e-4)
    expected = np.std(gradients, axis=0, ddof=1) * np.sqrt(len(gradients))
    np.testing.assert_allclose(predicted.cumulative_hazard_se, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("method", ["HR", "overton"])
@pytest.mark.parametrize("variance", ["HT", "YG"])
def test_marginal_pps_factors_match_dense_with_complementary_pairs(method, variance):
    from biomed_parity._survey_mixed_curves import _approximate_pps

    prob = np.array([.3, .7, .5, .5, .6, .4, .2, 1., 1.])
    strata = np.array([0] * 6 + [1, 2, 2])
    units = np.array([4, 5, 3, 2, 2, 6, 7, 8, 0, 0])
    block = np.random.default_rng(517).normal(size=(len(units), 4))
    evaluate = _approximate_pps(units, prob, strata, ("a", "b", "c"), method, None, variance)
    factors = np.zeros((len(prob), len(prob)))
    for group in np.unique(strata):
        ix = np.flatnonzero(strata == group)
        p = prob[ix]
        n = len(p)
        if n > 1:
            total = np.add.outer(p, p)
            if method == "HR":
                values = np.where(total == 1., 0., (total - 1 - p.mean()) / (n - 1))
            else:
                values = (.5 * total - 1) / (n - 1)
            factors[np.ix_(ix, ix)] = values
    np.fill_diagonal(factors, 1 - prob)
    if variance == "YG":
        factors[np.diag_indices(len(prob))] -= factors.sum(axis=1)
    aggregate = np.zeros((len(prob), 4))
    np.add.at(aggregate, units, block)
    expected = np.einsum("ip,ij,jq->pq", aggregate, factors, aggregate)
    np.testing.assert_allclose(evaluate(block), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("options", [
    dict(inclusion=[.5, .5]),
    dict(inclusion=[0., .6], approximation="HR"),
    dict(inclusion=[.5], approximation="overton"),
    dict(inclusion=[.5, .6], approximation="overton", hr_psum=.6),
    dict(inclusion=[.5, .6], approximation="HR", hr_psum={"a": .5}, strata=["a", "b"]),
    dict(inclusion=[.5, .6], approximation="HR", hr_psum=1.2),
    dict(inclusion=[.5, .6], approximation="HR", joint_inclusion=np.eye(2)),
])
def test_invalid_marginal_design(options):
    with pytest.raises(ValueError, match="inclusion|hr_psum"):
        svycoxme_pps([1, 2], [1, 0], [[1], [0]], ["a", "b"], **options)


def test_missing_entire_cluster_preserves_original_kernel_order():
    data = RANDOM_DESIGN["data"]
    x, _, _ = _crossed_random_design(data)
    phase2 = np.asarray(TWO_PHASE["cases"]["grouped"]["phase2"])
    site = np.asarray(data["site"], dtype=object)
    labels = np.unique(site[phase2])[::-1]
    kernel = np.diag(np.linspace(.5, 1.5, len(labels)))
    keep = (site != labels[2]) & (np.arange(len(site)) % 12 != 1)
    options = dict(phase2=phase2, covariance_kernels=kernel, cluster_order=labels, kernel_scales=[.65])
    baseline = svycoxme_twophase(data["time"], data["event"], x, site, subset=keep, **options)
    site[site == labels[2]] = None
    x[~keep, 1] = np.nan
    observed = svycoxme_twophase(data["time"], data["event"], x, site, missing="omit", **options)
    np.testing.assert_array_equal(observed.record_included, keep[phase2])
    np.testing.assert_allclose(observed.coefficients, baseline.coefficients, atol=1e-12, rtol=0)
    np.testing.assert_allclose(observed.covariance, baseline.covariance, atol=1e-12, rtol=0)
