import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.competing_calibration import _local_risk
from biomed_parity.risk_apparent_bootstrap import bootstrap_apparent_competing_risks


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "risk_apparent_bootstrap"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
METRICS = ("auc", "brier", "integrated_brier")


def _fit(case, reference):
    data = {name: np.asarray(values) for name, values in reference["cohort"].items()}

    def model(column):
        def predict(train, visit, horizons):
            values = np.empty((len(visit), len(horizons)))
            for group in np.unique(data[column][visit]):
                rows = train[data[column][train] == group]
                times, status = data["time"][rows], data["status"][rows]
                final = times.max()
                values[data[column][visit] == group] = [
                    _local_risk(times, status, case["cause"], min(t, final)) for t in horizons
                ]
            return values
        return predict

    return bootstrap_apparent_competing_risks(
        data["time"], data["status"], reference["horizons"], {name: model(name) for name in ("marker", "site")},
        train_indices=case["train_indices"], cause=case["cause"], confidence_level=.9,
        censoring_covariates=data["z"] if case["cox"] else None,
        censoring_strata=data["site"] if case["cox"] else None,
    )


def _check(case, reference):
    fit = _fit(case, reference)
    assert fit.model_names == ("marker", "site")
    np.testing.assert_array_equal(fit.train_indices, case["train_indices"])
    np.testing.assert_array_equal(fit.point.horizons, reference["horizons"])
    assert len(fit.contrasts) == 1
    assert (fit.contrasts[0].model, fit.contrasts[0].reference) == (1, 0)
    tolerance = 8e-8 if case["cox"] else 4e-13
    for name in METRICS:
        point = getattr(fit.point, name)
        value = point if name == "integrated_brier" else point.estimate
        np.testing.assert_allclose(value, case["point"][name], atol=tolerance, rtol=0)
        for metric, expected in ((getattr(fit, name), case["summaries"][name]),
                                 (getattr(fit.contrasts[0], name), case["contrasts"][name])):
            np.testing.assert_allclose(metric.optimism_corrected, np.asarray(expected["optimism_corrected"], float),
                                       atol=tolerance, rtol=0)
            for component in ("apparent", "original", "optimism"):
                summary = getattr(metric, component)
                values = expected[component]
                for key in ("replicates", "estimate", "standard_error", "lower", "upper"):
                    np.testing.assert_allclose(getattr(summary, key), np.asarray(values[key], float), atol=tolerance, rtol=0)
                np.testing.assert_array_equal(summary.valid_counts, np.isfinite(np.asarray(values["replicates"], float)).sum(axis=0))
                covariance, mask = metric.covariance(component)
                np.testing.assert_array_equal(mask, values["valid"])
                np.testing.assert_allclose(covariance, np.asarray(values["covariance"], float), atol=tolerance, rtol=0)
    if case["short"]:
        assert np.isnan(fit.brier.apparent.replicates[-1, :, 1:]).all()
        assert np.isfinite(fit.brier.original.replicates[-1]).all()
        assert np.isnan(fit.brier.optimism.replicates[-1, :, 1:]).all()


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_same_cohort_bootstrap_matches_recorded_r(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_same_cohort_bootstrap_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    result = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    reference = json.loads(result.stdout)
    for case in reference["cases"]:
        _check(case, reference)


def test_one_refit_per_draw_reuses_predictions_and_omits_unsupported_scores():
    calls = []

    def model(train, visit, horizons):
        calls.append(train.copy())
        assert not train.flags.writeable and not visit.flags.writeable
        np.testing.assert_array_equal(visit, np.arange(4))
        return np.broadcast_to((.15 + .1 * visit)[:, None], (4, len(horizons))).copy()

    indices = [[0, 1, 2, 3], [0, 0, 0, 0]]
    fit = bootstrap_apparent_competing_risks([1, 2, 3, 4], [1, 2, 0, 1], [2., 4.], {"marker": model},
                                             train_indices=indices)
    np.testing.assert_array_equal(calls, [indices[0], *indices])
    np.testing.assert_array_equal(fit.brier.optimism.replicates[0], np.zeros((1, 2)))
    assert np.isfinite(fit.brier.original.replicates).all()
    assert np.isnan(fit.brier.apparent.replicates[1]).all()
    covariance, mask = fit.brier.covariance()
    np.testing.assert_array_equal(mask, [True, False])
    assert covariance.shape == (2, 2) and np.isnan(covariance).all()
