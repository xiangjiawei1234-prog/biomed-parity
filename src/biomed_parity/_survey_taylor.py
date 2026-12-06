"""Sampling layouts and recursive Taylor linearization shared by survey methods."""

from numbers import Real

import numpy as np

from ._survival_inputs import _encode_labels


def _stage_groups(clusters, n):
    labels = np.asarray(clusters, dtype=object)
    if labels.ndim == 1:
        labels = labels[:, None]
    if labels.ndim != 2 or len(labels) != n or not labels.shape[1]:
        raise ValueError("clusters must have one row per unit and one column per stage")
    for index, column in enumerate(labels.T, start=1):
        _encode_labels(column, None, n, f"clusters at stage {index}")
    return labels


def _variance_codes(labels, n):
    return np.column_stack([
        _encode_labels(column, None, n, "sampling labels")[1] for column in labels.T
    ])


def _survey_covariance(linearized, strata, psu, fpc):
    dimension = linearized.shape[1]
    covariance = np.zeros((dimension, dimension))
    design_df = 0
    for stratum in np.unique(strata):
        mask = strata == stratum
        fractions = fpc[mask]
        fraction = float(fractions[0])
        if np.any(fractions != fraction):
            raise ValueError("fpc sampling fraction must be constant within each stratum")
        clusters, indices = np.unique(psu[mask], return_inverse=True)
        count = len(clusters)
        design_df += count - 1
        if fraction == 1:
            continue
        if count < 2:
            raise ValueError("a sampling stratum has only one non-certainty PSU")
        totals = np.zeros((count, dimension))
        np.add.at(totals, indices, linearized[mask])
        centered = totals - totals.mean(axis=0)
        covariance += ((1 - fraction) * count / (count - 1)) * (centered.T @ centered)
    return covariance, design_df


def _design_codes(psu, strata, fpc, n):
    labels = np.arange(n)[:, None] if psu is None else _stage_groups(psu, n)
    clusters = _variance_codes(labels, n)
    groups = np.zeros_like(clusters)
    fractions = np.zeros(clusters.shape)
    if strata is not None:
        stage_labels = _stage_groups(strata, n)
        if stage_labels.shape[1] > clusters.shape[1]:
            raise ValueError("strata cannot specify more stages than psu")
        groups[:, :stage_labels.shape[1]] = _variance_codes(stage_labels, n)
    if fpc is not None:
        supplied = np.asarray(fpc)
        if supplied.dtype.kind not in "buif" and (
            supplied.dtype.kind != "O" or not all(isinstance(value, Real) for value in supplied.flat)
        ):
            raise ValueError("fpc must be numeric")
        supplied = supplied.astype(float)
        if supplied.ndim == 1:
            supplied = supplied[:, None]
        if (supplied.ndim != 2 or len(supplied) != n or not 1 <= supplied.shape[1] <= clusters.shape[1]
                or not np.isfinite(supplied).all() or np.any((supplied < 0) | (supplied > 1))):
            raise ValueError("fpc must contain row-by-stage sampling fractions in [0, 1]")
        fractions[:, :supplied.shape[1]] = supplied
    return clusters, groups, fractions


def _design_df(clusters, strata, included):
    first_stage = np.column_stack((strata[included, 0], clusters[included, 0]))
    return len(np.unique(first_stage, axis=0)) - len(np.unique(first_stage[:, 0]))


def _group_rows(rows, labels):
    ordered = rows[np.argsort(labels[rows], kind="stable")]
    edges = np.flatnonzero(np.diff(labels[ordered])) + 1
    return np.split(ordered, edges)


def _recursive_variance(influence, included, clusters, strata, fractions, ultimate_cluster, lonely_psu, *, brewer_pps=False):
    dimension = influence.shape[1]

    def stage_variance(rows, stage):
        covariance = np.zeros((dimension, dimension))
        cells = [group for group in _group_rows(rows, strata[:, stage]) if included[group].any()]
        sampled = [_group_rows(group, clusters[:, stage]) for group in cells]
        n_strata = len(cells)
        counted = n_strata
        if lonely_psu == "adjust" and n_strata:
            center = influence[rows].sum(axis=0) / sum(map(len, sampled))
        for group, units in zip(cells, sampled, strict=True):
            fraction = fractions[group[0], stage]
            if brewer_pps:
                unit_fractions = np.array([fractions[unit[0], stage] for unit in units])
                if any(np.any(fractions[unit, stage] != proportion) for unit, proportion in zip(units, unit_fractions, strict=True)):
                    raise ValueError("PPS sampling fractions must be constant within each sampling unit")
                if len(units) > 1:
                    corrections = 1 - unit_fractions
                    if np.any(corrections >= 1e-7):
                        totals = np.array([influence[unit].sum(axis=0) for unit in units])
                        centered = totals - totals.mean(axis=0)
                        covariance += len(units) / (len(units) - 1) * np.einsum("n,ni,nj->ij", corrections, centered, centered)
                    continue
            elif np.any(fractions[group, stage] != fraction):
                raise ValueError("fpc must be constant within each stratum and parent sampling unit")
            if 1 - fraction >= 1e-7:
                if len(units) > 1 or lonely_psu == "fail":
                    component, _ = _survey_covariance(
                        influence[group], strata[group, stage], clusters[group, stage], fractions[group, stage],
                    )
                    covariance += component
                elif lonely_psu == "adjust":
                    residual = influence[group].sum(axis=0) - center
                    covariance += (1 - fraction) * np.outer(residual, residual)
                elif lonely_psu == "average":
                    counted -= 1
        if counted < n_strata:
            covariance = covariance * (n_strata / counted) if counted else np.full_like(covariance, np.nan)

        if not ultimate_cluster and stage + 1 < clusters.shape[1]:
            for units in sampled:
                for unit in units:
                    fraction = fractions[unit[0], stage]
                    if fraction > 0 and included[unit].any():
                        covariance += fraction * stage_variance(unit, stage + 1)
        return covariance

    return stage_variance(np.arange(len(included)), 0)
