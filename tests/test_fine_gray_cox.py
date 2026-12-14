import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.fine_gray import fine_gray
from biomed_parity.fine_gray_formula import fine_gray_formula


HERE = Path(__file__).resolve().parents[1] / "validation" / "fine_gray"
DATA = json.loads((HERE / "cox.json").read_text())
REFERENCE = json.loads((HERE / "cox-independent.json").read_text())


def _fit(data, case, mode, varying=False):
    extra = dict(cov2=np.array(data["z"])[:, 1], tf=np.log1p) if varying else {}
    result = fine_gray(case["time"], data["status"], data["x"], censoring_covariates=data["z"],
                       cengroup=data["group"] if case["stratified"] else None, gtol=1e-11,
                       conservative=mode == "conservative", influence=True, **extra)
    assert result.converged
    return result


def _package(data):
    for i, case in enumerate(data["cases"]):
        for mode in ("full", "conservative"):
            fit = _fit(data, case, mode)
            # In wtcrsk 1.6 only the first sorted row uses the next knot's
            # censoring denominator. Check both orders when that row competes.
            ref = case[mode]
            if i >= 2:
                assert .0003 < abs(ref["beta"][0] - fit.coefficients[0]) < .00045
                ref = case["permuted" if mode == "full" else "permuted_conservative"]
            np.testing.assert_allclose(fit.coefficients, ref["beta"], atol=2e-7, rtol=0)
            np.testing.assert_allclose(fit.event_times, ref["time"], atol=1e-7, rtol=0)
            np.testing.assert_allclose(fit.jumps.cumsum(), ref["baseline"], atol=3e-7, rtol=0)
            se = np.sqrt(fit.covariance.diagonal())
            if mode == "conservative":
                np.testing.assert_allclose(fit.baseline_se, ref["baseline_se"], atol=2e-7, rtol=0)
            elif i == 0:
                assert .0027 < max(abs(fit.baseline_se - ref["baseline_se"])) < .0028
            if case["stratified"] and mode == "full":
                assert .0004 < np.max(np.abs(se-ref["se"])) < .0007
            else:
                np.testing.assert_allclose(se, ref["se"], atol=2e-7, rtol=0)


def _independent(ref):
    for i, expected in enumerate([*ref["fixed"], ref["varying"]]):
        for mode in ("full", "conservative"):
            result = _fit(DATA, DATA["cases"][min(i, 3)], mode, varying=i == 4)
            for actual, target in ((result.coefficients, "beta"), (result.censoring_coefficients, "censor_beta"),
                                   (result.covariance, mode), (result.information, "information"),
                                   (result.jumps, "jumps")):
                np.testing.assert_allclose(actual, expected[target], rtol=0, atol=1e-9)
            z = [DATA["z"][0][1]] if i == 4 else None
            predicted = result.predict_se(DATA["x"][:1], cov2=z)[0]
            np.testing.assert_allclose(np.r_[result.baseline_se, predicted], expected[mode + "_se"], atol=1e-9, rtol=0)
            observed = np.r_[result.coefficient_influence[0], result.baseline_influence[0]]
            np.testing.assert_allclose(observed, expected[mode + "_row"][:len(observed)], atol=1e-9, rtol=0)
            np.testing.assert_allclose(result.coefficient_influence.sum(axis=0), 0, atol=1e-8)
            np.testing.assert_allclose(result.log_jump_influence.sum(axis=0), 0, atol=1e-8)


def test_cox_censoring_references():
    _package(DATA)
    _independent(REFERENCE)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_cox_censoring_independent_live():
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "cox-independent.R"), str(HERE / "cox.json")],
                            capture_output=True, text=True, check=True, timeout=120)
    _independent(json.loads(result.stdout))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_cox_censoring_wtcrsk_live():
    env = os.environ.copy()
    library = env.get("BIOMED_WTCRSK_REFERENCE_LIB", str(HERE.parents[1] / ".r-lib" / "wtcrsk-reference"))
    env["R_LIBS_USER"] = os.pathsep.join(filter(None, (library, env.get("R_LIBS_USER"))))
    probe = 'quit(status=as.integer(!requireNamespace("wtcrsk", quietly=TRUE) || packageVersion("wtcrsk")!="1.6"))'
    if subprocess.run(["Rscript", "--vanilla", "-e", probe], env=env, capture_output=True).returncode:
        pytest.skip("archived wtcrsk 1.6 is required for this check")
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "cox.R")], env=env,
                            capture_output=True, text=True, check=True, timeout=60)
    _package(json.loads(result.stdout))


def test_cox_formula_alignment_and_tie_order():
    case = DATA["cases"][3]
    expected = _fit(DATA, case, "full")
    x, y = np.array(DATA["x"]).T
    z = np.array(DATA["z"])[:, 1]
    data = dict(t=case["time"], status=DATA["status"], x=x, y=y, z=z, site=DATA["group"])
    order = np.arange(len(x))[::-1]
    model = fine_gray_formula("Crsk(t,status) ~ x + y", data, cengroup="site", subset=order, gtol=1e-11, influence=True,
                              censoring_formula="Cens(t,status) ~ x + z")
    np.testing.assert_allclose(model.fit.coefficients, expected.coefficients, atol=1e-11, rtol=0)
    np.testing.assert_allclose(model.fit.covariance, expected.covariance, atol=1e-11, rtol=0)
    np.testing.assert_allclose(model.predict(dict(x=x[:2], y=y[:2])), expected.predict(np.column_stack((x,y))[:2]))
    errors = model.predict_se(dict(x=x[:2], y=y[:2]), [3, 0, 3])
    np.testing.assert_allclose(errors, expected.predict_se(np.column_stack((x,y))[:2], [3, 0, 3]), atol=1e-10)
    np.testing.assert_array_equal(errors[:, 1], 0)
    z[5] = np.nan
    omitted = fine_gray_formula("Hist(t,status) ~ x + y", data, censoring_formula="~ x + z")
    np.testing.assert_array_equal(omitted.included, np.delete(np.arange(len(x)), 5))
    with pytest.raises(ValueError, match="same response"):
        fine_gray_formula("Hist(t,status) ~ x + y", data, censoring_formula="Cens(t,y) ~ x + z")


@pytest.mark.parametrize("options", [
    dict(influence=True), dict(variance=False, influence=True, censoring_covariates=DATA["z"]),
    dict(conservative=True), dict(censoring_covariates=[1, 2]), dict(censoring_covariates=np.ones(96)),
    dict(censoring_covariates=DATA["z"], conservative="yes"),
])
def test_cox_censoring_invalid(options):
    with pytest.raises(ValueError):
        fine_gray(DATA["cases"][0]["time"], DATA["status"], DATA["x"], **options)


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("conservative", [False, True])
def test_streamed_standard_errors_against_case_perturbations(monkeypatch, varying, conservative):
    from biomed_parity.fine_gray import _IndividualWeightedRisk

    case = DATA["cases"][3]
    mode = "conservative" if conservative else "full"
    reference = REFERENCE["varying"] if varying else REFERENCE["fixed"][3]
    dense = _fit(DATA, case, mode, varying)
    options = dict(cov2=np.array(DATA["z"])[:, 1], tf=np.log1p) if varying else {}
    seen = []
    columns = _IndividualWeightedRisk.jump_columns

    def track(*args):
        for column in columns(*args):
            seen.append(1)
            yield column

    monkeypatch.setattr(_IndividualWeightedRisk, "jump_columns", track)
    model = fine_gray(case["time"], DATA["status"], DATA["x"], cengroup=DATA["group"],
                      censoring_covariates=DATA["z"], conservative=conservative,
                      influence="stream", gtol=1e-11, **options)
    assert not seen and model.log_jump_influence is None
    grid = [model.event_times[2], -1, model.event_times[0], model.event_times[2]]
    np.testing.assert_allclose(model.baseline_se_at(grid), dense.baseline_se_at(grid), atol=1e-12)
    assert len(seen) == 3
    profiles = np.asarray(DATA["x"])[:70]
    z = np.asarray(DATA["z"])[:70, 1] if varying else None
    actual = model.predict_se(profiles, grid, cov2=z)
    assert len(seen) == 9
    np.testing.assert_allclose(actual, dense.predict_se(profiles, grid, cov2=z), atol=1e-12, rtol=0)
    full = model.predict_se(profiles[:1], cov2=z[:1] if varying else None)
    np.testing.assert_allclose(np.r_[model.baseline_se, full[0]], reference[mode + "_se"], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(model.predict_se(profiles, [-1], cov2=z), np.zeros((70, 1)))


def test_streamed_extreme_profiles_and_options():
    case = DATA["cases"][0]
    args = (case["time"], DATA["status"], DATA["x"])
    model = fine_gray(*args, censoring_covariates=DATA["z"], influence="stream")
    np.testing.assert_array_equal(model.predict_se([[1e6, 0], [-1e6, 0]], [1.]), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="influence"):
        fine_gray(*args, censoring_covariates=DATA["z"], influence="unsupported")
