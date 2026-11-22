"""Exercise the public mixed-marker jmbayes API with the synthetic JM cohort."""

import argparse
import json
from pathlib import Path
import sys
import warnings

import jmbayes as jmb
import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true", help="Reproduce the short float64 run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reference = Path(__file__).resolve().parents[2] / "joint_gaussian" / "expected.json"
    data = json.loads(reference.read_text())["fit"]["jm_random_intercept"]
    subjects = np.arange(len(data["exit_time"]))
    patients = pd.DataFrame(
        {"id": subjects, "exit": data["exit_time"], "event": data["event"], "z": data["survival_design"]}
    )
    visits = pd.DataFrame([
        {"id": subject, "time": time, "marker": value}
        for subject in subjects
        for time, value in zip(data["times"][subject], data["measurements"][subject], strict=True)
    ]).merge(patients, on="id")
    probability = 1 / (1 + np.exp(0.6 - 0.5 * visits["time"] - 0.1 * visits["z"]))
    visits["binary_marker"] = np.random.default_rng(78).binomial(1, probability)
    time = jmb.var("time")
    model = jmb.JointModel(
        jmb.Event("exit", "event", covariates="z"),
        [jmb.Marker("marker", fixed=time), jmb.Marker("binary_marker", fixed=time, family="binomial")],
        id="id", time="time",
    )
    run = dict(n_iter=160, n_burnin=80, dtype="float64") if args.short else dict(
        n_iter=1200, n_burnin=500, dtype="float32",
    )
    subject = patients.loc[(patients["event"] == 0) & (patients["exit"] > 1.5), "id"].iloc[0]
    new = visits.loc[(visits["id"] == subject) & (visits["time"] < 1.5)].copy()
    new["exit"] = 1.5
    new["event"] = 0
    horizons = [1.5, 2., 3., 4.5]
    result = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "n_subjects": len(patients),
        "n_visits": len(visits),
        "fit_options": run,
        "maximum_follow_up": patients["exit"].max(),
        "requested_horizons": horizons,
    }
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", RuntimeWarning)
        fit = model.fit(
            visits, patients, **run, n_chains=2, seed=713, base_hazard_segments=4,
            marginal_stats=False, verbose=False, device="cpu",
        )
        result["max_rhat"] = {
            "gaussian": fit.coefficients("marker")["Rhat"].max(),
            "binomial": fit.coefficients("binary_marker")["Rhat"].max(),
        }
        result["hazard_ratios"] = fit.hazard_ratios().reset_index().to_dict("records")
        try:
            for name, compatible in (("default", False), ("r_sampling", True)):
                result[name] = fit.predict(new, times=horizons, r_sampling=compatible).to_dict("records")
        except np.linalg.LinAlgError as error:
            result["prediction_error"] = str(error)
        result["runtime_warnings"] = sorted({str(w.message) for w in recorded
                                             if issubclass(w.category, RuntimeWarning)})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
