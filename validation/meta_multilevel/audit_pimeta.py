"""Compare the optional pimeta package against the archived local R results."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pimeta
import scipy


FIXTURES = Path(__file__).resolve().parent


def _absolute_difference(actual, expected):
    actual = np.asarray(actual, dtype=float).ravel()
    expected = np.asarray(expected, dtype=float).ravel()
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)):
        raise ValueError("candidate returned a nonfinite vector or unexpected shape")
    return float(np.max(np.abs(actual - expected)))


def _inputs(data):
    v = np.asarray(data["variances"])
    groups = np.asarray(data["sampling_clusters"])
    sampling = data["sampling_correlation"] * np.sqrt(v[:, None] * v) * (groups[:, None] == groups)
    np.fill_diagonal(sampling, v)
    labels = {}
    for name, values in data["groups"].items():
        values = np.asarray(values)
        labels[name] = values[:, -1] if values.ndim == 2 else values
    return data["effects"], sampling, pd.DataFrame(labels), groups


def _probe(run):
    try:
        value = run()
    except (TypeError, ValueError, AttributeError, NotImplementedError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    return {"result_type": type(value).__name__}


def _extended_audit(data, expected):
    y, sampling, labels, groups = _inputs(data)
    fit_options = dict(V=sampling, mods=data["moderators"], data=labels, random="~ 1 | study/endpoint")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        nested = pimeta.rma_mv(y, **fit_options)
        fixed = pimeta.rma_mv(y, **fit_options, sigma2=[.12, np.nan], method="ML", test="t", level=90)
        result = {
            "fixed_sigma2_ml": {
                "coefficient_max_abs_difference": _absolute_difference(fixed.beta, expected["coefficients"]),
                "variance_max_abs_difference": _absolute_difference(
                    fixed.sigma2, list(expected["variance_components"].values()),
                ),
            },
            "sigma2_profile_curve": _probe(
                lambda: pimeta.profile_rmamv(nested, sigma2=1, steps=7, xlim=(.005, .22), plot=False),
            ),
            "sigma2_profile_interval": _probe(lambda: pimeta.confint_rma_mv(nested, sigma2=1, level=.9)),
            "known_R_correlation": _probe(lambda: pimeta.rma_mv(y, **fit_options, R={})),
            "joint_HTZ": _probe(lambda: pimeta.robust(nested, cluster=groups, clubSandwich=True, coef_test="HTZ")),
        }
        labels = labels.assign(location=np.arange(len(y), dtype=float) % 4)
        spatial_options = dict(V=sampling, data=labels, random="~ location | study")
        result["spatial_manhattan"] = _probe(lambda: pimeta.rma_mv(
            y, **spatial_options, struct="SPEXP", dist="manhattan",
        ))
        result["spatial_spherical"] = _probe(lambda: pimeta.rma_mv(y, **spatial_options, struct="SPSPH"))
        result["two_covariance_structures"] = _probe(lambda: pimeta.rma_mv(
            y, V=sampling, data=labels, random=["~ location | study", "~ endpoint | study"],
            struct=["CS", "AR"],
        ))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true", help="check selected compatibility gaps with pimeta 1.1.10")
    options = parser.parse_args()
    inputs = json.loads((FIXTURES / "cases.json").read_text())["datasets"]
    archive = json.loads((FIXTURES / "expected.json").read_text())
    cases = (
        ("nested", "nested-reml-profile-and-crve", "~ 1 | study/endpoint", "t", "contain"),
        ("crossed", "crossed-reml", ["~ 1 | study", "~ 1 | center"], "z", "residual"),
    )
    signature = inspect.signature(pimeta.rma_mv).parameters
    report = {
        "pimeta_version": pimeta.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "metafor_version": archive["package_version"],
        "rma_mv_fixed_variance_argument": "sigma2" in signature,
        "rma_mv_known_correlation_argument": "R" in signature,
        "cases": {},
    }
    for dataset, case_id, formula, test, dfs in cases:
        data = inputs[dataset]
        expected = archive["results"][case_id]
        y, sampling, labels, groups = _inputs(data)
        # NumPy on macOS can signal spurious flags in BLAS matrix products.
        # The finite checks below still fail for nonfinite candidate output.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            fit = pimeta.rma_mv(
                y, V=sampling, mods=data["moderators"], data=labels,
                random=formula, method="REML", test=test, dfs=dfs,
            )
            case = {
                "coefficient_max_abs_difference": _absolute_difference(fit.beta, expected["coefficients"]),
                "variance_max_abs_difference": _absolute_difference(
                    fit.sigma2, list(expected["variance_components"].values())
                ),
                "coefficient_covariance_max_abs_difference": _absolute_difference(
                    fit.vb, expected["covariance"]
                ),
                "log_likelihood_abs_difference": abs(fit.ll - expected["log_likelihood"]),
                "confint_keys": list(pimeta.confint(fit)),
            }
            if "CR2" in expected.get("robust", {}):
                robust = pimeta.robust(fit, cluster=groups, clubSandwich=True)
                target = expected["robust"]["CR2"]
                case["cr2_standard_error_max_abs_difference"] = _absolute_difference(
                    robust["se"], target["standard_errors"]
                )
                case["cr2_df_max_abs_difference"] = _absolute_difference(
                    robust["dfs"], target["degrees_of_freedom"]
                )
                case["cr2_result_fields"] = sorted(robust)
                try:
                    pimeta.profile_rma(fit)
                except (TypeError, ValueError, AttributeError, NotImplementedError) as error:
                    case["profile_rma_failure"] = f"{type(error).__name__}: {error}"
                else:
                    case["profile_rma_failure"] = None
        report["cases"][case_id] = case
    if options.extended:
        report["extended"] = _extended_audit(
            inputs["nested"], archive["results"]["nested-ml-fixed-outer-and-single-wald"],
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
