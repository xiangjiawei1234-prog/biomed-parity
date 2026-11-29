import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.competing_calibration import _local_risk
from biomed_parity.risk_external_bootstrap import bootstrap_external_competing_risks


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "risk_external_bootstrap"
OPTIONS = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _models(reference, cause):
    development = {k: np.asarray(x) for k, x in reference["development"].items()}

    def model(name, groups):
        groups = np.asarray(groups)

        def predict(train, visit, times):
            result = np.empty((len(visit), len(times)))
            for group in np.unique(groups[visit]):
                selected = train[development[name][train] == group]
                result[groups[visit] == group] = [
                    _local_risk(development["time"][selected], development["status"][selected], cause, h) for h in times
                ]
            return result

        return predict

    return {name: model(name, groups) for name, groups in reference["groups"].items()}


def _verify(case, reference):
    options = OPTIONS[case["id"]]
    mode = options["resample"]
    fit = bootstrap_external_competing_risks(
        reference["time"], reference["status"], reference["horizons"], _models(reference, options["cause"]),
        training_size=len(reference["development"]["time"]), cause=options["cause"], resample=mode,
        training_indices=None if mode == "validation" else case["training_indices"],
        validation_indices=None if mode == "training" else case["validation_indices"],
        censoring_covariates=reference["z"] if options["cox"] else None,
        censoring_strata=reference["groups"]["site"] if options.get("strata") else None,
        confidence_level=.9,
    )
    assert fit.model_names == ("marker", "site")
    assert len(fit.contrasts) == 1
    np.testing.assert_array_equal(fit.training_indices, case["training_indices"])
    np.testing.assert_array_equal(fit.validation_indices, case["validation_indices"])
    np.testing.assert_array_equal(fit.point.horizons, reference["horizons"])
    for name in ("auc", "brier", "integrated_brier"):
        point = getattr(fit.point, name)
        if name != "integrated_brier":
            point = point.estimate
        atol = 4e-8 if options["cox"] else 2e-13
        np.testing.assert_allclose(point, np.asarray(case["point"][name], dtype=float), atol=atol, rtol=0)
        for summary, expected in ((getattr(fit, name), case["summaries"][name]),
                                  (getattr(fit.contrasts[0], name), case["contrasts"][name])):
            for field in ("estimate", "standard_error", "lower", "upper", "replicates"):
                np.testing.assert_allclose(getattr(summary, field), np.asarray(expected[field], dtype=float),
                                           atol=atol, rtol=0)
            np.testing.assert_array_equal(summary.valid_counts, np.isfinite(np.asarray(expected["replicates"], float)).sum(axis=0))
    if options.get("short_draw"):
        assert np.isfinite(fit.brier.replicates[-1, :, 0]).all()
        assert np.isnan(fit.brier.replicates[-1, :, 1:]).all()


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_external_bootstrap_matches_recorded_r(case):
    _verify(case, FIXTURE)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_external_bootstrap_matches_live_r():
    out = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                         text=True, capture_output=True, check=True, timeout=90)
    reference = json.loads(out.stdout)
    for case in reference["cases"]:
        _verify(case, reference)


def test_validation_only_holds_the_fitted_model_fixed():
    calls = []

    def predict(train, visit, horizons):
        calls.append(train.copy())
        return np.full((len(visit), len(horizons)), .1 * len(calls))

    fit = bootstrap_external_competing_risks([1., 2., 3., 4.], [1, 2, 1, 0], [2.], {"model": predict},
                            training_size=2, resample="validation", n_resamples=3, seed=42)
    assert len(calls) == 1
    np.testing.assert_array_equal(fit.training_indices, [[0, 1]] * 3)


def test_supplied_indices_replay_seeded_two_sample_draws():
    def predict(train, visit, horizons):
        return np.full((len(visit), len(horizons)), train.mean() / 4)

    args = ([1., 2., 3., 4.], [1, 2, 1, 0], [2., 3.], {"model": predict})
    fit = bootstrap_external_competing_risks(*args, training_size=4, n_resamples=6, seed=112)
    replay = bootstrap_external_competing_risks(*args, training_size=4, training_indices=fit.training_indices,
                                               validation_indices=fit.validation_indices)
    np.testing.assert_array_equal(fit.brier.replicates, replay.brier.replicates)
    with pytest.raises(ValueError, match="same number"):
        bootstrap_external_competing_risks(*args, training_size=4, training_indices=fit.training_indices,
                                          validation_indices=fit.validation_indices[:2])
