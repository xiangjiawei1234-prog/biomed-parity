import json
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import pytest

from biomed_parity.roc_bandwidth import select_density_bandwidth
from biomed_parity.roc_smooth_bootstrap import bootstrap_smooth_auc_ci, bootstrap_smooth_sensitivity_ci
from biomed_parity.roc_smoothing import smooth_roc


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "roc_bandwidth"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text())
LABELS = CASES["labels"]
SCORES = np.asarray(CASES["datasets"]["roc"])


def _with_boundaries(function, *args, **kwargs):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", RuntimeWarning)
        value = function(*args, **kwargs)
    assert all(issubclass(item.category, RuntimeWarning) and "one end" in str(item.message) for item in seen)
    return value, len(seen)


def _check_bandwidth(case, target):
    data = CASES["datasets"][case["data"]]
    options = {key: case[key] for key in ("n_bins", "lower", "upper", "tolerance") if key in case}
    for method, reference in target.items():
        if "error" in reference:
            with pytest.raises(ValueError):
                select_density_bandwidth(data, method, **options)
        else:
            result, boundaries = _with_boundaries(select_density_bandwidth, data, method, **options)
            relative = 2e-12 if method.startswith("SJ") else 3e-10
            assert result == pytest.approx(reference["value"], rel=relative, abs=0), method
            assert boundaries == int(reference["boundary"]), method


def _settings(case):
    return dict(method="density", bw=case["selector"], n=case["n"],
                kernel=case.get("kernel", "gaussian"), adjust=case.get("adjust", 1), cut=case.get("cut", 3),
                percent=case.get("percent", False))


def _check_curve(case, reference):
    settings = _settings(case)
    result, boundaries = _with_boundaries(
        smooth_roc, LABELS, SCORES, direction=case.get("direction", "<"),
        partial_auc=case.get("partial_auc"), **settings,
    )
    assert result.bandwidth == pytest.approx(reference["bandwidth"], rel=3e-10, abs=0)
    assert boundaries == int(reference["boundary"])
    assert result.direction == reference["direction"]
    scale = 100 if settings["percent"] else 1
    np.testing.assert_allclose(result.specificity, reference["specificity"], rtol=0, atol=5e-10 * scale)
    np.testing.assert_allclose(result.sensitivity, reference["sensitivity"], rtol=0, atol=5e-10 * scale)
    assert result.auc == pytest.approx(reference["auc"], abs=5e-10 * scale)


def _check_bootstrap(case, reference):
    settings = _settings(case)
    indices = np.asarray(reference["indices"])
    selector = case["selector"]
    for rows, bandwidth, warning in zip(indices, reference["draw_bandwidths"], reference["draw_boundaries"], strict=True):
        estimate, warning_count = _with_boundaries(select_density_bandwidth, SCORES[rows], selector)
        assert estimate * settings["adjust"] == pytest.approx(bandwidth, rel=3e-10, abs=0)
        assert warning_count == int(warning)

    if "specificity" in case:
        result, warning_count = _with_boundaries(
            bootstrap_smooth_sensitivity_ci, LABELS, SCORES, case["specificity"],
            bootstrap_indices=indices, **settings,
        )
        observed, intervals = result.sensitivity, result.intervals
    else:
        result, warning_count = _with_boundaries(
            bootstrap_smooth_auc_ci, LABELS, SCORES, partial_auc=case.get("partial_auc"),
            bootstrap_indices=indices, **settings,
        )
        observed = [result.auc]
        intervals = [[result.confidence_interval[0], result.median, result.confidence_interval[1]]]
    tolerance = 6e-8 if settings["percent"] else 6e-10
    np.testing.assert_allclose(observed, reference["observed"], rtol=0, atol=tolerance)
    np.testing.assert_allclose(intervals, reference["intervals"], rtol=0, atol=tolerance)
    assert warning_count == int(reference["boundary"]) + sum(reference["draw_boundaries"])
    assert result.n_resamples == case["repeats"]
    assert result.omitted_resamples == 0


@pytest.mark.parametrize("case", CASES["bandwidths"], ids=lambda spec: spec["id"])
def test_bandwidths_against_r_stats(case):
    _check_bandwidth(case, EXPECTED["bandwidths"][case["id"]])


@pytest.mark.parametrize("case", CASES["curves"], ids=lambda spec: spec["id"])
def test_density_curves_against_proc(case):
    _check_curve(case, EXPECTED["curves"][case["id"]])


@pytest.mark.parametrize("case", CASES["bootstrap"], ids=lambda spec: spec["id"])
def test_selected_bandwidths_refit_in_bootstrap(case):
    _check_bootstrap(case, EXPECTED["bootstrap"][case["id"]])


def test_named_alias_and_direct_plugin_have_statistical_syntax():
    reference = select_density_bandwidth(SCORES, "SJ-ste")
    assert select_density_bandwidth(SCORES, "SJ") == reference
    assert select_density_bandwidth(SCORES, "sj-STE") == reference
    dpi = select_density_bandwidth(SCORES, "SJ-dpi")
    assert select_density_bandwidth(SCORES, "SJ-dpi", lower=0, upper=0) == dpi


@pytest.mark.parametrize(("value", "selector", "options"), [
    ([1., np.inf], "SJ", {}),
    ([1.], "SJ", {}),
    ([1., 2., 3.], "other", {}),
    ([1., 2., 3.], "SJ", {"n_bins": 0}),
    ([1., 2., 3.], "SJ", {"lower": 0, "upper": 2}),
    ([1., 2., 3.], "bcv", {"lower": 0}),
    ([1., 2., 3.], "ucv", {"lower": 2, "upper": 1}),
])
def test_bandwidth_input_errors(value, selector, options):
    with pytest.raises(ValueError):
        select_density_bandwidth(value, selector, **options)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_r_bandwidths_and_proc_curves():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120,
    )
    actual = json.loads(run.stdout)
    for group, check in (("bandwidths", _check_bandwidth), ("curves", _check_curve), ("bootstrap", _check_bootstrap)):
        for case in CASES[group]:
            check(case, actual[group][case["id"]])
