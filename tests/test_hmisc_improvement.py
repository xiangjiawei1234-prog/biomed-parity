import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.hmisc_improvement import improve_prob

REF = Path(__file__).resolve().parents[1] / "validation" / "hmisc_improvement"


def _parse(text):
    return json.loads(text.replace('"NA"', 'null'))


def _check(case):
    fit = improve_prob(case["old"], case["new"], case["y"])
    np.testing.assert_allclose(fit, np.array(case["values"], float), atol=1e-13, rtol=0)
    np.testing.assert_allclose(fit.summary(case["level"]), np.array(case["summary"], float),
                               atol=1e-13, rtol=0)


@pytest.mark.parametrize("case", _parse((REF / "expected.json").read_text()))
def test_recorded(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                         text=True, capture_output=True, check=True)
    for case in _parse(run.stdout):
        _check(case)


@pytest.mark.parametrize("kw", [dict(old=[1.1, .4]), dict(new=[-.1, .2]), dict(outcome=[0, 0]),
                                 dict(old=[1]), dict(outcome=[1, 2]), dict(new=[1, None])])
def test_invalid(kw):
    with pytest.raises(ValueError):
        improve_prob(**(dict(old=[.1, .4], new=[.2, .3], outcome=[1, 0]) | kw))


def test_invalid_level():
    with pytest.raises(ValueError):
        improve_prob([.2, .4], [.4, .1], [1, 0]).summary(1)
