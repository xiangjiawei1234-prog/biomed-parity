import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_cox import svycoxph
from biomed_parity.survey_cox_replicates import svycoxph_replicates
from biomed_parity.survey_cox_twophase import svycoxph_twophase
from biomed_parity.survey_replicates import svrepdesign


VALIDATION = Path(__file__).resolve().parents[1] / "validation"
FIXTURES = VALIDATION / "survey_cox_path"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _model(case):
    sources = json.loads((VALIDATION / case["source_directory"] / "expected.json").read_text())["cases"]
    inputs = next(row for row in sources if row["id"] == case["source_case"])
    if case["method"] == "taylor":
        return svycoxph(**inputs["input"], keep_model=True)
    if case["method"] == "twophase":
        return svycoxph_twophase(**inputs["input"], keep_model=True)
    options = {key: inputs[key] for key in ("start", "model_strata", "subset", "ties")}
    return svycoxph_replicates(inputs["time"], inputs["status"], inputs["moderators"], svrepdesign(**inputs["design"]),
                               convention=case["convention"], keep_model=True, **options)


def _check(case):
    model = _model(case)
    replicated = case["method"] == "replicates"
    config = dict(case["intervals"])
    result = model.predict_survival_path(**config, **(dict(full_covariance=True, return_replicates=True) if replicated else {}))
    assert result.path_ids == tuple(case["path_ids"])
    np.testing.assert_array_equal(result.time, config["times"])
    point = model.predict_survival_path(**config, se=False)
    assert point.variance_log_survival is None
    np.testing.assert_array_equal(point.survival, result.survival)
    for field, values in case["result"].items():
        if field == "public_curve":
            public = model.predict_survival_path(**dict(config, times=values["time"]), se=False)
            np.testing.assert_allclose(public.survival[public.path_ids.index(values["path_id"])], values["survival"],
                                       atol=3e-9, rtol=0)
        else:
            np.testing.assert_allclose(getattr(result, field), values, atol=1.5e-8 if replicated else 2e-9, rtol=0)
    gap = result.cumulative_hazard[result.path_ids.index("gap")]
    in_gap = (result.time >= 4) & (result.time <= 8)
    np.testing.assert_array_equal(gap[in_gap], np.full(in_gap.sum(), gap[in_gap][0]))
    if replicated:
        assert result.valid_replicates.all()
        np.testing.assert_allclose(np.diag(result.covariance_log_survival), result.variance_log_survival.ravel(),
                                   atol=5e-15, rtol=0)


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda c: c.get("convention", c["method"]))
def test_cox_path_matches_r(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for live R parity")
def test_cox_paths_match_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    run = subprocess.run(["Rscript", str(FIXTURES / "oracle.R"), str(VALIDATION)],
                         capture_output=True, text=True, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _check(case)


@pytest.mark.parametrize("case", EXPECTED["cases"][:3], ids=lambda c: c["method"])
def test_constant_paths_reproduce_fixed_profile_inference(case):
    model = _model(case)
    profiles = [[-.5, 0.], [1., 1.]]
    labels = None if case["method"] == "twophase" else ["A", "B"]
    options = dict(model_strata=labels, times=[3., 6., 8., 16.])
    fixed = model.predict_survival(profiles, **options)
    path = model.predict_survival_path([-20., -20.], [30., 30.], profiles, **options)
    np.testing.assert_allclose(path.cumulative_hazard, fixed.cumulative_hazard, atol=6e-15, rtol=0)
    np.testing.assert_allclose(path.variance_log_survival, fixed.variance_log_survival, atol=7e-15, rtol=0)


def test_path_overlap_is_rejected_and_pre_event_survival_is_one():
    case = EXPECTED["cases"][0]
    model = _model(case)
    overlap = case["intervals"]["stop"].copy()
    overlap[0] = 7.5
    with pytest.raises(ValueError, match="must not overlap"):
        model.predict_survival_path(**dict(case["intervals"], stop=overlap))
    curve = model.predict_survival_path(**dict(case["intervals"], times=[-100]))
    np.testing.assert_array_equal(curve.survival, np.ones((3, 1)))
    np.testing.assert_array_equal(curve.standard_errors, np.zeros((3, 1)))
