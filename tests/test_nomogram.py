import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import expit

from biomed_parity.calibration import _logistic_fit
from biomed_parity.nomogram import NomogramTerm, _pretty_ticks, nomogram
from biomed_parity.nomogram_plot import _page_layout, plot_nomogram, plot_nomogram_pages
from biomed_parity.rms_prediction import datadist
from biomed_parity.splines import fit_restricted_cubic_spline


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "nomogram"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def _fit(case, bootstrap=None, grouping="all"):
    j = np.arange(180)
    age = ((j * 13 % 41) - 20) / 4
    z = ((j * 7 % 19) - 9) / 7
    treated = j % 2
    data = dict(age=age, arm=np.where(treated == 1, "therapy", "control"), z=z)
    distribution = datadist(data, factor_levels={"arm": ["control", "therapy"]})
    basis = fit_restricted_cubic_spline(age, knots=[-4, -1, 1.5, 4])
    interacting = case["model"] == "lrm"

    def design(grid):
        arm = (grid["arm"] == "therapy").astype(float)
        raw = basis.transform(grid["age"])
        columns = [np.ones(len(arm)), raw, arm, grid["z"]]
        if interacting:
            columns.append(raw * arm[:, None])
        return np.column_stack(columns)

    x = design(data)
    confidence = case.get("confidence")
    covariance = None
    if interacting:
        prob = expit(-0.35 + .16 * age + .08 * age**2 + .3 * z + treated * (.3 - .2 * age))
        y = ((j * 8917 % 487) / 487 < prob).astype(float)
        beta = _logistic_fit(x[:, 1:], y)
        if confidence:
            fitted = expit(np.einsum("ni,i->n", x, beta))
            covariance = np.linalg.inv(np.einsum("n,ni,nj->ij", fitted * (1 - fitted), x, x))
        terms = {
            "age": NomogramTerm([1, 2, 3, 4, 6, 7, 8], case.get("age"), by={"arm": None}),
            "z": NomogramTerm([5], case.get("z")),
        }
        outcome = expit
    else:
        y = .75 + .21 * age + .1 * age**2 + .48 * z - .8 * treated + .2 * np.sin(j)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        if confidence:
            residual = y - np.einsum("ni,i->n", x, beta)
            covariance = (np.dot(residual, residual) / (len(x) - x.shape[1])) * np.linalg.inv(np.einsum("ni,nj->ij", x, x))
        terms = {
            "age": NomogramTerm([1, 2, 3], case.get("age")), "arm": NomogramTerm([4]),
            "z": NomogramTerm([5], case.get("z")),
        }
        outcome = np.exp
    automatic = case.get("automatic", False)
    result = nomogram(
        distribution, terms, design, beta, max_points=case["max_points"],
        linear_ticks=case.get("lp"), outcomes={"outcome": (outcome, case.get("outcome_at"))},
        tick_rule="rms" if automatic else "even", n_ticks=case.get("n_ticks", 10),
        observed_linear_predictor=np.einsum("ni,i->n", x, beta) if automatic else None,
        covariance=covariance if bootstrap is None else None, bootstrap_coefficients=bootstrap,
        confidence_levels=confidence, confidence_linear=case.get("confidence_linear", "none") if bootstrap is None else grouping,
    )
    return result, design, beta


def _compare_confidence(native, reference):
    if reference is None:
        assert native is None
        return
    for name, actual in (("points", native.points), ("se", native.standard_error), ("lower", native.lower), ("upper", native.upper)):
        np.testing.assert_allclose(actual, reference[name], rtol=2e-6, atol=2e-5)


def _compare(case, reference):
    result, design, beta = _fit(case)
    if reference.get("bootstrap"):
        ref = reference["bootstrap"]
        boot, _, _ = _fit(case, ref["draws"])
        for axis, expected in zip(boot.predictor_axes, ref["axes"], strict=True):
            _compare_confidence(axis.confidence, expected)
        _compare_confidence(boot.linear_confidence, ref["linear"])
    for count, separate, key in ((3, False, "pages"), (5, True, "separate")):
        pages = _page_layout(result, count, separate)
        for page, expected in zip(pages, reference[key], strict=True):
            np.testing.assert_allclose([y for _, y in page], expected, atol=1e-13)
    assert len(result.predictor_axes) == len(reference["axes"])
    for native, expected in zip(result.predictor_axes, reference["axes"], strict=True):
        assert native.predictor == expected["predictor"]
        assert native.by.get("arm") == expected["by"]
        if native.ticks.dtype.kind in "uif" and case.get("automatic", False):
            np.testing.assert_allclose(native.ticks, expected["ticks"], rtol=0, atol=1e-13)
        else:
            np.testing.assert_array_equal(native.ticks, expected["ticks"])
        np.testing.assert_allclose(native.effects, expected["effects"], rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(native.points, expected["points"], rtol=2e-6, atol=2e-5)
        _compare_confidence(native.confidence, expected["confidence"])
    np.testing.assert_allclose(result.points_per_unit, reference["scale"], rtol=2e-6)
    np.testing.assert_allclose(result.zero_point_predictor, reference["zero"], rtol=1e-6, atol=2e-7)
    np.testing.assert_allclose(result.linear_axis.ticks, reference["lp_ticks"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.linear_axis.points, reference["lp_points"], rtol=2e-6, atol=2e-5)
    if case.get("automatic", False):
        np.testing.assert_allclose(result.total_ticks, reference["total_ticks"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(result.points_ticks, reference["score_ticks"], atol=1e-13, rtol=0)
    outcome = result.outcome_axes["outcome"]
    _compare_confidence(result.linear_confidence, reference["linear_confidence"])
    np.testing.assert_allclose(outcome.ticks, reference["outcome_label"], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(outcome.linear_predictor, reference["outcome_lp"], atol=1e-13)
    np.testing.assert_allclose(outcome.points, reference["outcome_points"], rtol=2e-6, atol=2e-5)

    total = 0
    predictors = {"age": np.array([2]), "arm": np.array(["therapy"]), "z": np.array([1])}
    if case.get("automatic", False):
        for axis in result.predictor_axes:
            if axis.predictor != "arm" and axis.by.get("arm", "therapy") == "therapy":
                predictors[axis.predictor] = axis.ticks[:1]
    for axis in result.predictor_axes:
        if all(predictors[name][0] == value for name, value in axis.by.items()):
            chosen = axis.ticks == predictors[axis.predictor][0]
            total += axis.points[chosen][0]
    np.testing.assert_allclose(result.to_linear_predictor(total), np.sum(design(predictors)[0] * beta),
                               atol=1e-13, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_nomogram_matches_rms_snapshot(case):
    _compare(case, EXPECTED["results"][case["id"]])


def _check_pretty_cases(cases):
    for case in cases:
        np.testing.assert_allclose(_pretty_ticks(case["values"], case["n"]), case["ticks"], rtol=2e-14, atol=1e-19,
                                   err_msg=f"pretty({case['values']}, n={case['n']})")


def test_automatic_ticks_match_saved_pretty_ranges():
    _check_pretty_cases(EXPECTED["pretty_cases"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_nomogram_matches_live_rms():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    reference = json.loads(run.stdout)
    for case in CASES:
        _compare(case, reference["results"][case["id"]])
    _check_pretty_cases(reference["pretty_cases"])


def test_nomogram_rejects_overlapping_terms_and_unknown_numeric_interaction_ticks():
    distribution = datadist({"x": [1, 2, 3, 4], "z": [1, 2, 3, 4]})

    def design(grid):
        return np.column_stack((np.ones(len(grid["x"])), grid["x"], grid["z"]))

    with pytest.raises(ValueError, match="partition"):
        nomogram(distribution, {"x": NomogramTerm([1, 2]), "z": NomogramTerm([2])}, design, [0, 5, 1])
    with pytest.raises(ValueError, match="give interaction levels"):
        nomogram(distribution, {"x": NomogramTerm([1, 2], by={"z": None})}, design, [0, 5, 1])


def test_nomogram_plot_positions_and_rows_match_rms_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    case = next(case for case in CASES if case["id"] == "automatic-factor-interaction")
    model, _, _ = _fit(case)
    expected = EXPECTED["results"][case["id"]]
    figure, ax = plot_nomogram(model, predictor_labels={"age": "Age", "arm": "Arm"}, show_guides=False, show_confidence=False)
    try:
        figure.canvas.draw()
        titles = [artist.get_text() for artist in ax.texts if artist.get_ha() == "right"]
        assert titles == ["Points", "Age (Arm=control)", "Age (Arm=therapy)", "z", "Total Points", "Linear Predictor", "outcome"]
        first = [expected["score_ticks"], *(axis["points"] for axis in expected["axes"])]
        last = [expected["total_ticks"], expected["lp_points"], expected["outcome_points"]]
        positions = [np.asarray(values) / case["max_points"] for values in first]
        positions += [np.asarray(values) / max(expected["total_ticks"]) for values in last]
        for ticks, reference in zip(ax.collections[1::2], positions, strict=True):
            coordinates = np.asarray(ticks.get_segments())[:, 0, 0]
            np.testing.assert_allclose(coordinates, reference, atol=2e-7, rtol=2e-6)
        lanes = {}
        for artist in ax.texts:
            if artist.get_ha() == "center":
                lanes.setdefault(artist.get_position()[1], []).append(artist.get_window_extent())
        for lane in lanes.values():
            lane.sort(key=lambda box: box.xmin)
            assert all(left.xmax <= right.xmin for left, right in zip(lane, lane[1:]))
    finally:
        plt.close(figure)


def test_nomogram_plot_can_use_existing_axes_without_linear_row():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    model, _, _ = _fit(CASES[0])
    figure, ax = plt.subplots()
    try:
        assert plot_nomogram(model, ax=ax, show_linear=False) == (figure, ax)
        assert "Linear Predictor" not in [artist.get_text() for artist in ax.texts]
    finally:
        plt.close(figure)


def test_nomogram_plot_draws_confidence_bounds_on_the_correct_scale():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    case = next(case for case in CASES if case["id"] == "automatic-spline-ols")
    model, _, _ = _fit(case)
    expected = EXPECTED["results"][case["id"]]
    figure, ax = plot_nomogram(model, show_guides=False)
    try:
        figure.canvas.draw()
        intervals = [artist for artist in ax.collections if artist.get_alpha() == .42]
        reference = [(axis["confidence"], case["max_points"]) for axis in expected["axes"]]
        reference.append((expected["linear_confidence"], max(expected["total_ticks"])))
        endpoints = [np.column_stack((np.asarray(item["lower"])[:, level], np.asarray(item["upper"])[:, level])) / scale
                     for item, scale in reference for level in (1, 0)]
        for artist, coordinates in zip(intervals, endpoints, strict=True):
            np.testing.assert_allclose(np.asarray(artist.get_segments())[:, :, 0], coordinates, atol=2e-7, rtol=2e-6)
        assert any("70%, 90%" in artist.get_text() for artist in ax.texts)
    finally:
        plt.close(figure)


def test_paginated_nomogram_preserves_scale_and_headers():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    model, _, _ = _fit(CASES[-1])
    pages = plot_nomogram_pages(model, naxes=3)
    try:
        assert len(pages) == 3
        for figure, ax in pages:
            figure.canvas.draw()
            np.testing.assert_allclose(ax.get_xlim(), pages[0][1].get_xlim())
        labels = [[t.get_text() for t in ax.texts if t.get_ha() == "right"] for _, ax in pages]
        assert labels == [["Points", "age (arm=control)", "age (arm=therapy)"],
                          ["Points", "z", "Total Points"], ["Linear Predictor", "outcome"]]
    finally:
        for figure, _ in pages:
            plt.close(figure)


def test_bootstrap_representatives_share_coefficient_draws():
    case = CASES[-1]
    model, _, beta = _fit(case)
    draws = np.tile(beta, (7, 1))
    draws[:, 0] += [-2, -.1, 0, .2, .5, .6, .7]
    boot, _, _ = _fit(case, draws, "representative")
    confidence = boot.linear_confidence
    assert 1 <= len(confidence.points) <= 10
    tails = (1 - confidence.levels) / 2
    spread = np.quantile(draws[:, 0] - beta[0], tails) * model.points_per_unit
    np.testing.assert_allclose(confidence.lower, confidence.points[:, None] + spread)
    assert _fit(case, draws, "none")[0].linear_confidence is None
    with pytest.raises(ValueError, match="bootstrap_coefficients"):
        _fit(case, draws[:1])


def test_bootstrap_plot_uses_percentile_label():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    case = CASES[-1]
    model, _, _ = _fit(case, EXPECTED["results"][case["id"]]["bootstrap"]["draws"])
    figure, ax = plot_nomogram(model)
    try:
        figure.canvas.draw()
        assert any("Bootstrap percentile" in text.get_text() for text in ax.texts)
    finally:
        plt.close(figure)
