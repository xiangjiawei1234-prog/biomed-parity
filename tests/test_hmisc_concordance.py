import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.hmisc_concordance import rcorr_cens, rcorrp_cens

REF = Path(__file__).resolve().parents[1] / "validation" / "hmisc_concordance"
CASES = json.loads((REF / "expected.json").read_text())


def _check(d):
    for outx, key in enumerate(("all", "distinct")):
        args = (d["time"], d["event"])
        single = rcorr_cens(d["x"], *args, outx=bool(outx))
        np.testing.assert_allclose(single, np.array(d[key]["single"], float), atol=1e-12, rtol=0)
        for m, expected in enumerate(d[key]["paired"], 1):
            paired = rcorrp_cens(d["x"], d["z"], *args, method=m, outx=bool(outx))
            np.testing.assert_allclose(paired, np.array(expected, float), atol=1e-12, rtol=0)


@pytest.mark.parametrize("d", CASES)
def test_recorded(d):
    _check(d)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                            text=True, capture_output=True, check=True)
    for case in json.loads(result.stdout):
        _check(case)


@pytest.mark.parametrize("outx", [True, False])
def test_rank_tree_matches_direct_pair_enumeration(outx):
    rng = np.random.default_rng(701)
    for n in (2, 7, 51, 108):
        for _ in range(10):
            x, t, e = (rng.integers(k, size=n) for k in (6, 8, 2))
            fit = rcorr_cens(x, t, e, outx=outx)
            # With a constant second score the paired margin equals single Dxy.
            paired = rcorrp_cens(x, np.zeros(n), t, e, outx=outx)
            np.testing.assert_allclose([fit.dxy, fit.sd, fit.c_index, fit.relevant, fit.uncertain],
                                       [paired.dxy, paired.sd, paired.c_first, paired.relevant, paired.uncertain],
                                       rtol=0, atol=1e-14)


def test_paired_tie_convention():
    args = ([1, 1], [1, 2], [1, 2])
    assert rcorrp_cens(*args, method=1, outx=True).dxy == -1
    assert rcorrp_cens(*args, method=2, outx=True).dxy == 0
    assert rcorrp_cens(args[1], args[0], args[2], method=2).dxy == 1


@pytest.mark.parametrize("kw", [dict(event=[0, 2]), dict(event=[0]), dict(x=[np.inf, 1]),
                                 dict(time=[[0, 1]]), dict(outx=2)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        rcorr_cens(**(dict(x=[1, 2], time=[1, 2]) | kw))


def test_invalid_pair():
    with pytest.raises(ValueError):
        rcorrp_cens([1, 2], [None, 3], [2, 1])
    with pytest.raises(ValueError):
        rcorrp_cens([1, 2], [1, 2], [2, 1], method=3)


@pytest.mark.parametrize("outx", [True, False])
@pytest.mark.parametrize("kind", ["integer", "real", "duplicate", "same", "censored", "skew"])
@pytest.mark.parametrize("method", [1, 2])
def test_paired_sweep_against_direct(outx, kind, method):
    from biomed_parity.hmisc_concordance import _direct, _paired_sweep

    rng = np.random.default_rng(55)
    n = 320
    x, z = rng.normal(size=(2, n))
    if kind == "integer":
        x, z = rng.integers(-5, 6, (2, n)).astype(float)
    if kind == "duplicate":
        x[1::2], z[1::2] = x[::2], z[::2]
    if kind == "skew":
        x[10:] = 1.
    if kind == "same":
        z = x = np.round(x)
    t = rng.integers(10, size=n)
    e = (rng.random(n) < (.6 if kind != "censored" else 0))
    counts = (n, 0, int(e.sum()))
    ref = _direct(x, z, t, e, outx, method, counts)
    assert _paired_sweep(x, z, t, e, outx, counts) is not None
    np.testing.assert_allclose(rcorrp_cens(x, z, t, e, outx=outx, method=method), ref, atol=1e-14, rtol=0)


def test_reassociation_is_corrected():
    from biomed_parity.hmisc_concordance import _paired_sweep

    x = np.tile([1., 1e-20], 150)
    z = np.tile([1., 0.], 150)
    t = np.tile([1., 2.], 150)
    assert _paired_sweep(x, z, t, np.ones(len(t), bool), False, (300, 0, 300)).dxy == 0
    assert rcorrp_cens(x, z, t).dxy == 0


@pytest.mark.parametrize("outx", [False, True])
def test_decimal_ties_and_censoring(outx):
    from biomed_parity.hmisc_concordance import _direct

    rng = np.random.default_rng(57)
    x, z = rng.integers(0, 8, (2, 500))/10
    t = rng.integers(0, 7, size=len(x))
    e = rng.random(len(x)) < .6
    ref = _direct(x, z, t, e, outx, 1, (len(x), 0, e.sum()))
    np.testing.assert_allclose(rcorrp_cens(x, z, t, e, outx=outx), ref, atol=1e-14, rtol=0)


def test_exact_shift_skips_all_pair_corrections(monkeypatch):
    from biomed_parity.hmisc_concordance import _correct_close_scores

    n = 10000
    x = np.arange(n, dtype=float)/32
    z = x+.125
    margin = np.zeros(n)

    def unexpected(*args, **kwargs):
        pytest.fail("no direct pair evaluation is necessary for an exact shift")

    monkeypatch.setattr(np, "sign", unexpected)
    assert _correct_close_scores(x, z, x-z, x, np.ones(n, bool), margin, z.max()) == 0
    assert not margin.any()


def test_rounded_equal_deltas_can_have_different_residuals():
    from biomed_parity.hmisc_concordance import _direct

    # All rounded x-z are one, but the exact differences need not agree.
    rng = np.random.default_rng(550)
    x = np.ones(320)
    z = rng.uniform(0, 2**-55, len(x))
    t, e = rng.integers(12, size=len(x)), rng.random(len(x)) < .7
    expected = _direct(x, z, t, e, False, 1, (len(x), 0, e.sum()))
    np.testing.assert_allclose(rcorrp_cens(x, z, t, e), expected, atol=1e-14, rtol=0)
