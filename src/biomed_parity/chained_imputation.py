"""Fully conditional imputation for numeric and categorical data."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import qr, solve_triangular
from scipy.special import expit

from ._contrasts import _factor_contrasts
from .categorical_imputation import augment_categorical, categorical_probabilities
from .jomo_cluster_responses import impute_jomo_cluster_responses
from .multilevel_binary import TwoLevelBinaryOptions, _draw_binary_for_chain
from .multilevel_gaussian_block import TwoLevelGaussianBlockOptions, _draw_gaussian_block
from .multilevel_imputation import TwoLevelOptions, _draw_for_chain
from .multilevel_mixed_jomo import TwoLevelMixedJomoOptions, _mixed_options, _sample_mixed
from .multilevel_nominal import TwoLevelNominalOptions, _draw_nominal_for_chain


PassiveImputation = Callable[[NDArray], ArrayLike]
ImputationMethod = str | PassiveImputation | None
_CATEGORICAL_METHODS = {"polyreg", "polr", "2l.nominal"}
_TWO_LEVEL_METHODS = {"2l.pan", "2l.norm", "2l.bin", "2l.nominal"}
_MNAR_METHODS = {"mnar.norm", "mnar.logreg"}
_METHODS = (
    {"pmm", "norm", "norm.predict", "mean", "logreg"}
    | _CATEGORICAL_METHODS | _TWO_LEVEL_METHODS | _MNAR_METHODS
)


@dataclass(frozen=True)
class GaussianImputationBlock:
    """Numeric columns jointly imputed with one common two-level design."""

    columns: Sequence[int]
    predictor_types: ArrayLike
    options: TwoLevelGaussianBlockOptions = TwoLevelGaussianBlockOptions(thin=1)


@dataclass(frozen=True)
class MixedImputationBlock:
    """Joint jomo updates for continuous and nominal columns in a two-level design."""

    columns: Sequence[int]
    predictor_types: ArrayLike
    options: TwoLevelNominalOptions = TwoLevelNominalOptions(thin=1)


@dataclass(frozen=True)
class ClusterResponseImputationBlock:
    """Jointly update row- and cluster-level outcomes in a row-based table."""

    columns: Sequence[int]
    predictor_types: ArrayLike
    cluster_responses: Sequence[int]
    cluster_predictors: Sequence[int] = ()
    options: TwoLevelMixedJomoOptions = TwoLevelMixedJomoOptions(thin=1)


@dataclass(frozen=True)
class ChainedImputations:
    """Completed data (chain × row × column) and per-sweep diagnostics."""

    completed: NDArray[np.float64] | NDArray[np.object_]
    chain_mean: NDArray[np.float64]
    chain_variance: NDArray[np.float64]
    where: NDArray[np.bool_]
    factor_labels: dict[int, tuple[str, ...]] = field(default_factory=dict)


def _numeric_matrix(data, name):
    matrix = np.asarray(data)
    if (
        matrix.ndim != 2 or not all(matrix.shape) or matrix.dtype.kind not in "buif"
        or np.isinf(matrix).any()
    ):
        raise ValueError(f"{name} must be a nonempty numeric matrix of finite values or NaN")
    return matrix.astype(float)


def _missing_cell(value):
    return value is None or isinstance(value, (float, np.floating)) and np.isnan(value)


def _numeric_values(values, name):
    if any(not _missing_cell(value) and not isinstance(value, (Real, np.bool_)) for value in values):
        raise ValueError(f"{name} must contain numeric values or missing cells")
    result = np.asarray(values, dtype=float)
    if np.isinf(result).any():
        raise ValueError(f"{name} must contain finite values or missing cells")
    return result


def _encode_labels(values, labels, name):
    if values.ndim != 1:
        raise ValueError(f"{name} must provide one value per row")
    index = {label: i for i, label in enumerate(labels)}
    try:
        return np.array([np.nan if _missing_cell(value) else index[value] for value in values], dtype=float)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{name} must use the declared string labels") from error


def _labelled_data(data, category_levels):
    if category_levels is not None and not isinstance(category_levels, Mapping):
        raise ValueError("category_levels must map zero-based column indices to category labels")
    declared = dict(category_levels or {})
    matrix = np.asarray(data)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("data must be a nonempty two-dimensional matrix")
    for column in declared:
        if _positive_integer(column, "category_levels column", 0) >= matrix.shape[1]:
            raise ValueError("category_levels column is out of range")
    string_declarations = {
        column for column, values in declared.items() if any(isinstance(value, str) for value in np.atleast_1d(values))
    }
    if matrix.dtype.kind in "buif" and not string_declarations:
        return _numeric_matrix(matrix, "data"), declared, {}
    matrix = np.asarray(data, dtype=object)
    encoded = np.empty(matrix.shape)
    labels = {}
    for column, values in enumerate(matrix.T):
        if column not in string_declarations and not any(isinstance(value, str) for value in values):
            encoded[:, column] = _numeric_values(values, f"data column {column}")
            continue
        categories = (declared[column] if column in declared
                      else sorted({value for value in values if isinstance(value, str)}))
        categories = np.asarray(categories, dtype=object)
        if (categories.ndim != 1 or not 1 <= len(categories) <= 50
                or not all(isinstance(value, str) for value in categories) or len(set(categories)) != len(categories)):
            raise ValueError("string category levels must contain 1 to 50 distinct labels")
        labels[column] = tuple(categories)
        encoded[:, column] = _encode_labels(values, labels[column], f"data column {column}")
        declared[column] = np.arange(len(categories), dtype=float)
    return encoded, declared, labels


def _labelled_initial(initial, shape, labels):
    values = np.asarray(initial, dtype=object)
    if values.shape != shape:
        raise ValueError("initial must have the same shape as data")
    result = np.empty(shape)
    for column, cells in enumerate(values.T):
        name = f"initial column {column}"
        result[:, column] = (_encode_labels(cells, labels[column], name) if column in labels
                             else _numeric_values(cells, name))
    return result


def _decode_labels(encoded, labels):
    if not labels:
        return encoded
    result = encoded.astype(object)
    for column, categories in labels.items():
        values = encoded[..., column]
        observed = np.isfinite(values)
        result[..., column][observed] = np.asarray(categories, dtype=object)[values[observed].astype(int)]
    return result


def _mask(values, shape, name):
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean array with shape {shape}")
    return array.copy()


def _positive_integer(value, name, minimum=1):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return int(value)


def _methods(methods, n_columns):
    if methods is None:
        return ("pmm",) * n_columns
    if len(methods) != n_columns:
        raise ValueError("methods must have one entry per column")
    normalized = tuple(None if isinstance(m, str) and not m else m for m in methods)
    if not all(m is None or callable(m) or isinstance(m, str) and m in _METHODS
               for m in normalized):
        supported = ", ".join(sorted(_METHODS))
        raise ValueError(f"methods must select {supported}, or a callable")
    return normalized


def _factor_levels(raw, methods, category_levels):
    if category_levels is None:
        category_levels = {}
    if not isinstance(category_levels, Mapping):
        raise ValueError("category_levels must map zero-based column indices to numeric levels")
    levels = {}
    for key, values in category_levels.items():
        column = _positive_integer(key, "category_levels column", 0)
        if column >= raw.shape[1]:
            raise ValueError("category_levels column is out of range")
        provided = np.asarray(values)
        if (
            provided.ndim != 1 or not 1 <= len(provided) <= 50
            or provided.dtype.kind not in "buif" or not np.isfinite(provided).all()
            or len(np.unique(provided.astype(float))) != len(provided)
        ):
            raise ValueError("category_levels must contain 1 to 50 distinct finite numeric labels")
        levels[column] = provided.astype(float)

    for column, method in enumerate(methods):
        observed = raw[np.isfinite(raw[:, column]), column]
        if isinstance(method, str) and method in _CATEGORICAL_METHODS and column not in levels:
            levels[column] = np.unique(observed)
        if column in levels and (len(levels[column]) > 50
                                 or not np.isin(observed, levels[column]).all()):
            raise ValueError(f"column {column} must use the declared labels and at most 50 levels")
    return levels


def _predictor_codes(raw, predictor_matrix, multilevel):
    n_columns = raw.shape[1]
    if predictor_matrix is None:
        if multilevel:
            raise ValueError("two-level methods require an explicit predictor_matrix with cluster code -2")
        return (~np.eye(n_columns, dtype=bool)).astype(int)
    codes = np.asarray(predictor_matrix)
    if codes.shape != (n_columns, n_columns) or codes.dtype.kind not in "buif":
        raise ValueError("predictor_matrix must be a square matrix of numeric predictor codes")
    if np.any(np.diag(codes)):
        raise ValueError("predictor_matrix cannot select a column as its own predictor")
    for column, row in enumerate(codes):
        if column not in multilevel:
            if not np.isin(row, (0, 1)).all():
                raise ValueError("predictor_matrix requires 0/1 indicators for single-level methods")
            continue
        if not np.isin(row, (-2, 0, 1, 2, 3, 4)).all():
            raise ValueError("two-level predictor_matrix rows must use codes -2, 0, 1, 2, 3 or 4")
        cluster = row == -2
        if cluster.sum() != 1 or not np.isfinite(raw[:, cluster]).all():
            raise ValueError(f"predictor_matrix row {column} needs one complete cluster column coded -2")
    return codes.astype(int)


def _two_level_settings(methods, options):
    defaults = {"2l.bin": TwoLevelBinaryOptions(), "2l.nominal": TwoLevelNominalOptions(thin=1)}
    multilevel = {column: defaults.get(method, TwoLevelOptions())
                  for column, method in enumerate(methods)
                  if isinstance(method, str) and method in _TWO_LEVEL_METHODS}
    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError("two_level_options must map two-level outcome columns to sampler settings")
        for column, settings in options.items():
            column = _positive_integer(column, "two_level_options column", 0)
            if column not in multilevel or not isinstance(settings, type(multilevel[column])):
                raise ValueError("two_level_options must match the two-level method selected for each column")
            multilevel[column] = settings
    return multilevel


def _block_settings(raw, blocks, levels, block_type, argument):
    if blocks is None:
        return {}
    if not isinstance(blocks, Mapping):
        raise ValueError(f"{argument} must map names to {block_type.__name__} settings")
    normalized = {}
    for name, block in blocks.items():
        if not isinstance(name, str) or not name or not isinstance(block, block_type):
            raise ValueError(f"{argument} must map nonempty names to {block_type.__name__} settings")
        columns = tuple(_positive_integer(j, "imputation block column", 0) for j in block.columns)
        if not columns or len(set(columns)) != len(columns) or any(j >= raw.shape[1] for j in columns):
            raise ValueError("imputation blocks need distinct, in-range outcome columns")
        categorical = set(columns) & levels.keys()
        if block_type is GaussianImputationBlock and categorical:
            raise ValueError("each Gaussian block needs numeric outcome columns")
        codes = np.asarray(block.predictor_types)
        if (codes.shape != (raw.shape[1],) or codes.dtype.kind not in "buif"
                or not np.isin(codes, (-2, -1, 0, 1, 2)).all() or np.any(codes[list(columns)])):
            raise ValueError("imputation blocks need one valid predictor code per column and zero for block outcomes")
        cluster = codes == -2
        if cluster.sum() != 1 or not np.isfinite(raw[:, cluster]).all():
            raise ValueError("an imputation block needs one complete cluster column coded -2")
        normalized[name] = replace(block, columns=columns, predictor_types=codes)
        if isinstance(block, ClusterResponseImputationBlock):
            if not isinstance(block.options, TwoLevelNominalOptions):
                raise ValueError("cluster response block options must be TwoLevelMixedJomoOptions or TwoLevelNominalOptions")
            responses = tuple(_positive_integer(j, "cluster response column", 0) for j in block.cluster_responses)
            predictors = tuple(_positive_integer(j, "cluster predictor column", 0) for j in block.cluster_predictors)
            if len(responses) != len(set(responses)) or not set() < set(responses) < set(columns):
                raise ValueError("a cluster response block needs distinct row- and cluster-level outcomes")
            if (len(predictors) != len(set(predictors)) or set(predictors) & set(columns)
                    or any(j >= raw.shape[1] or codes[j] == -2 for j in predictors)):
                raise ValueError("cluster predictors must be distinct non-outcome, non-ID columns")
            normalized[name] = replace(normalized[name], cluster_responses=responses, cluster_predictors=predictors)
    return normalized


def _collapse_cluster_values(values, groups, count):
    row, column = np.nonzero(np.isfinite(values))
    location = groups[row], column
    low = np.full((count, values.shape[1]), np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, location, values[row, column])
    np.maximum.at(high, location, values[row, column])
    if np.any(np.isfinite(low) & (low != high)):
        raise ValueError("cluster responses and predictors must be constant within each cluster")
    return np.where(np.isfinite(low), low, np.nan)


def _cluster_initializers(raw, blocks, visit, active, requested, excluded):
    by_column = {}
    for name in dict.fromkeys(visit):
        block = blocks.get(name)
        if not isinstance(block, ClusterResponseImputationBlock):
            continue
        id_column = int(np.flatnonzero(block.predictor_types == -2)[0])
        ids, groups = np.unique(raw[:, id_column], return_inverse=True)
        for column in block.cluster_responses:
            if column in by_column and by_column[column][0] != id_column:
                raise ValueError("all updates to a cluster response must use the same cluster ID")
            raw_column = raw[:, [column]]
            _collapse_cluster_values(raw_column, groups, len(ids))
            eligible = np.where(excluded[:, None], np.nan, raw_column)
            donors = _collapse_cluster_values(eligible, groups, len(ids))[:, 0]
            by_column[column] = (id_column, groups, donors)
    for item in dict.fromkeys(visit):
        if isinstance(item, str):
            block = blocks[item]
            allowed = block.cluster_responses if isinstance(block, ClusterResponseImputationBlock) else ()
            if any(j in by_column and j not in allowed and requested[:, j].any() for j in block.columns):
                raise ValueError("a cluster response must be updated as a cluster response in every active block")
    if by_column.keys() & active:
        raise ValueError("a cluster response must use joint cluster updates during the chain")
    return by_column


def _visit_cluster_responses(raw, current, block, codes, x, types, requested, excluded, levels, contrasts, rng):
    cluster = raw[:, codes == -2][:, 0]
    ids, group = np.unique(cluster, return_inverse=True)
    cluster_columns = list(block.cluster_responses)
    row_columns = [column for column in block.columns if column not in block.cluster_responses]
    response = np.where(excluded[:, None], np.nan, raw)
    y1 = response[:, row_columns]
    y2 = _collapse_cluster_values(response[:, cluster_columns], group, len(ids))
    target1 = requested[:, row_columns]
    target2 = np.zeros(y2.shape, dtype=bool)
    np.logical_or.at(target2, group, requested[:, cluster_columns])
    if np.any(requested[:, block.columns] & np.isfinite(response[:, block.columns])):
        raise ValueError("jomo cluster-response targets must be excluded from observed")
    target2 &= np.isnan(y2)
    fixed = x[:, np.isin(types, (1, 2))]
    random = x[:, np.isin(types, (-1, 2))]
    cluster_chosen = np.isin(np.arange(raw.shape[1]), block.cluster_predictors)
    cluster_values = _encode_predictors(current, cluster_chosen, levels, contrasts)
    fixed2 = _collapse_cluster_values(cluster_values, group, len(ids))
    options = _mixed_options(block.options)
    if options.intercept:
        fixed = np.column_stack((np.ones(len(raw)), fixed))
        random = np.column_stack((np.ones(len(raw)), random))
        fixed2 = np.column_stack((np.ones(len(ids)), fixed2))
    first_levels = {j: levels[column] for j, column in enumerate(row_columns) if column in levels}
    second_levels = {j: levels[column] for j, column in enumerate(cluster_columns) if column in levels}
    draws = impute_jomo_cluster_responses(y1, y2, cluster, fixed=fixed, random=random, cluster_fixed=fixed2,
                                          category_levels=first_levels, cluster_category_levels=second_levels,
                                          where=target1, cluster_where=target2, options=options, m=1,
                                          seed=int(rng.integers(np.iinfo(np.int64).max)))
    output = np.empty((len(raw), len(block.columns)))
    output[:, [block.columns.index(j) for j in row_columns]] = draws.level1[0]
    output[:, [block.columns.index(j) for j in cluster_columns]] = draws.level2[0, group]
    return output


def _visit_block(raw, current, block, requested, excluded, levels, contrasts, rng):
    columns = list(block.columns)
    codes = np.asarray(block.predictor_types)
    chosen = np.isin(codes, (-1, 1, 2))
    x = _encode_predictors(current, chosen, levels, contrasts)
    repeats = [contrasts[j].shape[1] if j in contrasts else 1 for j in np.flatnonzero(chosen)]
    types = np.repeat(codes[chosen], np.asarray(repeats, dtype=int))
    if isinstance(block, ClusterResponseImputationBlock):
        return _visit_cluster_responses(raw, current, block, codes, x, types, requested, excluded, levels, contrasts, rng)
    types = np.r_[-2, types]
    response = raw[:, columns]
    observed = np.isfinite(response) & ~excluded[:, None]
    design = np.column_stack((raw[:, codes == -2], x))
    target = requested[:, columns]
    if isinstance(block, MixedImputationBlock):
        categorical = {j: levels[column] for j, column in enumerate(columns) if column in levels}
        return _sample_mixed(response, design, types, categorical, observed, target, block.options, 1, rng)[0]
    return _draw_gaussian_block(response, design, types, observed, target, block.options, 1, rng)[0]


def _mnar_settings(methods, offsets, n_rows):
    columns = {column for column, method in enumerate(methods)
               if isinstance(method, str) and method in _MNAR_METHODS}
    offsets = {} if offsets is None else offsets
    if not isinstance(offsets, Mapping):
        raise ValueError("mnar_offsets must map MNAR outcome columns to sensitivity offsets")
    for index in offsets:
        _positive_integer(index, "mnar_offsets column", 0)
    if set(offsets) != columns:
        raise ValueError("mnar_offsets must specify each mnar.norm or mnar.logreg column")
    settings = {}
    for column, value in offsets.items():
        if callable(value):
            settings[column] = value
            continue
        array = np.asarray(value)
        if (array.shape not in ((), (n_rows,)) or array.dtype.kind not in "buif"
                or not np.isfinite(array).all()):
            raise ValueError("each MNAR offset must be a finite scalar, a finite row vector, or a callable")
        settings[column] = array.astype(float)
    return settings


def _encode_predictors(current, chosen, levels, contrasts):
    if not levels:
        return current[:, chosen]
    columns = []
    for column in np.flatnonzero(chosen):
        values = current[:, column]
        if column in levels:
            matches = values[:, None] == levels[column]
            encoded = matches.astype(float) @ contrasts[column]
            encoded[~np.isfinite(values)] = np.nan
            columns.append(encoded)
        else:
            columns.append(values[:, None])
    return np.column_stack(columns) if columns else np.empty((len(current), 0))


def _design(x, train):
    """Center predictors and retain a full-rank design of estimable columns."""
    observed = x[train]
    center = observed.mean(axis=0)
    scale = observed.std(axis=0)
    keep = scale > 0
    standardized = (x[:, keep] - center[keep]) / scale[keep]
    if standardized.shape[1]:
        _, triangular, pivot = qr(standardized[train], mode="economic", pivoting=True)
        diagonal = abs(np.diag(triangular))
        rank = np.count_nonzero(diagonal > diagonal.max() * 1e-10)
        standardized = standardized[:, np.sort(pivot[:rank])]
    return np.column_stack((np.ones(len(x)), standardized))


def _normal_fit(design, outcome):
    orthogonal, triangular = qr(design, mode="economic")
    coef = solve_triangular(triangular, orthogonal.T @ outcome)
    residual = outcome - design @ coef
    if np.isclose(residual @ residual, 0, atol=np.finfo(float).eps**2 * (outcome @ outcome),
                  rtol=0):
        residual = np.zeros_like(residual)
    return coef, triangular, residual


def _pmm_donors(observed, predicted_observed, predicted_target, donors, rng):
    pool_size = min(len(observed), donors)
    if pool_size == len(observed):
        return rng.choice(observed, size=len(predicted_target))
    order = np.argsort(predicted_observed, kind="stable")
    scores = predicted_observed[order]
    values = observed[order]
    draws = np.empty(len(predicted_target))
    positions = np.searchsorted(scores, predicted_target)
    for row, (target, middle) in enumerate(zip(predicted_target, positions, strict=True)):
        lower, upper = max(0, middle - pool_size), middle + pool_size
        distances = abs(scores[lower:upper] - target)
        threshold = np.partition(distances, pool_size - 1)[pool_size - 1]
        # Distances grow monotonically away from the insertion point.
        left, right = scores[:middle][::-1], scores[middle:]
        left_count = bisect_left(left, threshold, key=lambda value: target - value)
        right_count = bisect_left(right, threshold, key=lambda value: value - target)
        closer = left_count + right_count
        ticket = rng.integers(pool_size)
        if ticket < closer:
            donor = middle - ticket - 1 if ticket < left_count else middle + ticket - left_count
        else:
            left_ties = bisect_right(left, threshold, key=lambda value: target - value) - left_count
            right_ties = bisect_right(right, threshold, key=lambda value: value - target) - right_count
            index = rng.integers(left_ties + right_ties)
            if index < left_ties:
                donor = middle - left_count - index - 1
            else:
                donor = middle + right_count + index - left_ties
        draws[row] = values[donor]
    return draws


def _continuous_draw(method, design, y, train, target, donors, match_type, rng, offset=0):
    observed_design = design[train]
    coef, triangular, residual = _normal_fit(observed_design, y)
    target_design = design[target]
    if method == "norm.predict":
        return target_design @ coef
    if method == "pmm" and match_type == 0:
        return _pmm_donors(y, observed_design @ coef, target_design @ coef, donors, rng)

    df = max(1, len(y) - len(coef))
    sigma = np.linalg.norm(residual) / np.sqrt(rng.chisquare(df))
    draw = coef + sigma * solve_triangular(triangular, rng.standard_normal(len(coef)))
    if method in ("norm", "mnar.norm"):
        return target_design @ draw + offset + sigma * rng.standard_normal(target.sum())

    donor_coef = draw if match_type == 2 else coef
    return _pmm_donors(y, observed_design @ donor_coef, target_design @ draw, donors, rng)


def _logistic_draw(design, y, train, target, unignored, rng, offset=0):
    if len(np.unique(y)) != 2 or not np.all((y == 0) | (y == 1)):
        raise ValueError("logreg requires both observed binary classes coded 0 and 1")
    x, response, case_weights = augment_categorical(
        design, y, train, unignored, np.array([0.0, 1.0]),
    )
    signed = 2 * response - 1
    coefficients = np.zeros(x.shape[1])
    for _ in range(80):
        eta = x @ coefficients
        variance = case_weights * expit(eta) * expit(-eta)
        information = x.T @ (variance[:, None] * x)
        gradient = x.T @ (case_weights * signed * expit(-signed * eta))
        step = np.linalg.solve(information, gradient)
        if np.max(abs(step)) < 1e-8:
            factor = np.linalg.cholesky(information)
            draw = coefficients + solve_triangular(
                factor.T, rng.standard_normal(len(coefficients)), lower=False,
            )
            probabilities = expit(design[target] @ draw + offset)
            return rng.random(len(probabilities)) < probabilities
        loss = case_weights @ np.logaddexp(0, -signed * eta)
        for discount in 0.5 ** np.arange(30):
            candidate = coefficients + discount * step
            candidate_loss = case_weights @ np.logaddexp(0, -signed * (x @ candidate))
            if candidate_loss <= loss + 1e-12:
                coefficients = candidate
                break
        else:
            break
    raise ValueError("logreg could not fit a finite logistic model")


def _callback_values(function, data, target, name, labels, column=None):
    readonly = _decode_labels(data, labels).view()
    readonly.flags.writeable = False
    values = np.asarray(function(readonly))
    if values.shape != (len(data),):
        raise ValueError(f"{name} must return one value per row")
    imputed = (_encode_labels(values[target], labels[column], name) if column in labels
               else _numeric_values(values[target], name))
    if not np.isfinite(imputed).all():
        raise ValueError(f"{name} returned missing or infinite values at target rows")
    return imputed


def _initial_cluster_values(groups, donors, targets, initial, rng):
    requested_groups = groups[targets]
    values = donors.copy()
    if initial is not None:
        if not np.isfinite(initial[targets]).all():
            raise ValueError("initial must supply finite values for requested cells")
        start = _collapse_cluster_values(initial[targets, None], requested_groups, len(donors))[:, 0]
        both = np.isfinite(start) & np.isfinite(donors)
        if np.any(start[both] != donors[both]):
            raise ValueError("initial cluster responses must match eligible observed copies in that cluster")
        values = np.where(np.isfinite(start), start, donors)
    else:
        needs_draw = np.unique(requested_groups[~np.isfinite(donors[requested_groups])])
        pool = donors[np.isfinite(donors)]
        if needs_draw.size and not pool.size:
            raise ValueError("a cluster response has no eligible observed initialization values")
        if needs_draw.size:
            values[needs_draw] = rng.choice(pool, size=len(needs_draw))
    return values[requested_groups]


def _initialize(raw, methods, requested, visit, ignore, initial, rng, labels, cluster_initializers):
    data = raw.copy()
    latest = raw.copy()
    missing = np.isnan(raw)
    for column in dict.fromkeys(visit):
        targets = requested[:, column]
        if column in cluster_initializers:
            _, groups, donors = cluster_initializers[column]
            values = _initial_cluster_values(groups, donors, targets, None if initial is None else initial[:, column], rng)
        elif initial is not None:
            values = initial[targets, column]
            if not np.isfinite(values).all():
                raise ValueError("initial must supply finite values for requested cells")
        elif callable(methods[column]):
            continue
        else:
            donors = raw[~ignore & ~missing[:, column], column]
            if not len(donors):
                raise ValueError(f"column {column} has no eligible observed initialization values")
            values = rng.choice(donors, size=int(targets.sum()))
        latest[targets, column] = values
        data[missing[:, column] & targets, column] = latest[missing[:, column] & targets, column]
    if initial is None:
        for column in dict.fromkeys(visit):
            if callable(methods[column]):
                targets = requested[:, column]
                latest[targets, column] = _callback_values(
                    methods[column], data, targets, "passive method", labels, column,
                )
                missing_targets = targets & missing[:, column]
                data[missing_targets, column] = latest[missing_targets, column]
    return data, latest


def _visit_column(
    raw, current, column, codes, method, target, ignore, levels, contrasts, options,
    donors, match_type, rng, labels,
):
    if callable(method):
        return _callback_values(method, current, target, "passive method", labels, column)
    chosen = codes > 0
    available = np.isfinite(current[:, chosen]).all(axis=1)
    if np.any(target & ~available):
        raise ValueError("a requested row has an incomplete predictor")
    train = ~np.isnan(raw[:, column]) & available & ~ignore
    y = raw[train, column]
    if not len(y):
        raise ValueError("no eligible observed outcomes")
    if method == "mean":
        return np.full(target.sum(), y.mean())
    x = _encode_predictors(current, chosen, levels, contrasts)
    if method in _TWO_LEVEL_METHODS:
        repeats = [contrasts[j].shape[1] if j in contrasts else 1 for j in np.flatnonzero(chosen)]
        types = np.r_[-2, np.repeat(codes[chosen], np.asarray(repeats, dtype=int))]
        predictors = np.column_stack((raw[:, codes == -2], x))
        if method == "2l.bin":
            return _draw_binary_for_chain(
                raw[:, column], predictors, types, train, target, options, rng,
            )
        if method == "2l.nominal":
            return _draw_nominal_for_chain(
                raw[:, column], predictors, types, train, target, levels[column], options, rng,
            )
        return _draw_for_chain(
            raw[:, column], predictors, types, train, target, method, options, rng,
        )
    design = _design(x, train)
    offset = 0
    if method in _MNAR_METHODS:
        if callable(options):
            offset = _callback_values(options, current, target, "MNAR offset callable", labels)
        else:
            offset = options[target] if options.ndim else options
    if method in ("logreg", "mnar.logreg"):
        return _logistic_draw(design, y, train, target, available & ~ignore, rng, offset)
    if method in _CATEGORICAL_METHODS:
        classes, probabilities = categorical_probabilities(
            method, design, y, train, target, available & ~ignore, levels[column],
        )
        cumulative = np.cumsum(probabilities, axis=1)
        return classes[(rng.random(len(probabilities))[:, None] > cumulative[:, :-1]).sum(axis=1)]
    return _continuous_draw(method, design, y, train, target, donors, match_type, rng, offset)


def mice_impute(
    data: ArrayLike,
    *,
    methods: Sequence[ImputationMethod] | None = None,
    category_levels: Mapping[int, Sequence[float | str]] | None = None,
    predictor_matrix: ArrayLike | None = None,
    two_level_options: Mapping[int, TwoLevelOptions | TwoLevelBinaryOptions | TwoLevelNominalOptions] | None = None,
    gaussian_blocks: Mapping[str, GaussianImputationBlock] | None = None,
    mixed_blocks: Mapping[str, MixedImputationBlock] | None = None,
    cluster_response_blocks: Mapping[str, ClusterResponseImputationBlock] | None = None,
    mnar_offsets: Mapping[int, ArrayLike | PassiveImputation] | None = None,
    visit_sequence: Sequence[int | str] | None = None,
    where: ArrayLike | None = None,
    ignore: ArrayLike | None = None,
    initial: ArrayLike | None = None,
    m: int = 5,
    iterations: int = 5,
    donors: int = 5,
    match_type: int = 1,
    seed: int | None = None,
) -> ChainedImputations:
    """Impute numeric and labelled categorical data through conditional sweeps.

    NaN marks missing values. Methods default to predictive mean matching.
    Specify ``"logreg"`` for binary 0/1 columns, ``"polyreg"`` for nominal
    outcomes, and ``"polr"`` for ordered outcomes. Categorical columns can use
    numeric or string labels. Supply their order in ``category_levels`` or
    use the ascending order inferred from observed labels. String outcomes
    default to logistic or polytomous regression according to level count.
    Category predictors use treatment contrasts or orthogonal polynomials for
    ``"polr"`` columns. A callable passive method receives the current data and
    returns one value per row. Predictor rows index outcomes and columns index
    input variables. Rows for ``"2l.pan"``, ``"2l.norm"``, ``"2l.bin"`` and ``"2l.nominal"`` require cluster code
    -2 and use the effect codes of ``impute_two_level_normal``. Inner sampler
    settings can be supplied per outcome in ``two_level_options``. For
    ``mnar.norm`` and ``mnar.logreg``, provide a sensitivity offset for the
    outcome in ``mnar_offsets``. Offsets can be a scalar, a row vector, or a
    callable of the current data. Column and visit indices are zero-based.
    ``gaussian_blocks``, ``mixed_blocks`` and ``cluster_response_blocks`` name joint updates. Visit them by
    name in ``visit_sequence`` alongside individual column indices. If methods
    are omitted, block outcomes only receive their joint updates.
    """
    raw, declared_levels, labels = _labelled_data(data, category_levels)
    n_rows, n_columns = raw.shape
    use_defaults = methods is None
    if use_defaults and labels:
        defaults = {1: "mean", 2: "logreg"}
        methods = [defaults.get(len(labels[column]), "polyreg") if column in labels else "pmm"
                   for column in range(n_columns)]
    methods = _methods(methods, n_columns)
    levels = _factor_levels(raw, methods, declared_levels)
    gaussian = _block_settings(raw, gaussian_blocks, levels, GaussianImputationBlock, "gaussian_blocks")
    mixed = _block_settings(raw, mixed_blocks, levels, MixedImputationBlock, "mixed_blocks")
    cluster_responses = _block_settings(raw, cluster_response_blocks, levels, ClusterResponseImputationBlock,
                                        "cluster_response_blocks")
    blocks = gaussian | mixed | cluster_responses
    if len(blocks) != len(gaussian) + len(mixed) + len(cluster_responses):
        raise ValueError("imputation block names must be distinct")
    if use_defaults and blocks:
        block_members = {j for block in blocks.values() for j in block.columns}
        methods = tuple(None if j in block_members else method for j, method in enumerate(methods))
    multilevel = _two_level_settings(methods, two_level_options)
    predictors = _predictor_codes(raw, predictor_matrix, multilevel)
    options = multilevel | _mnar_settings(methods, mnar_offsets, n_rows)
    contrasts = {
        column: _factor_contrasts(len(labels), ordered=methods[column] == "polr")
        for column, labels in levels.items() if len(labels)
    }
    m = _positive_integer(m, "m")
    iterations = _positive_integer(iterations, "iterations", minimum=0)
    donors = _positive_integer(donors, "donors")
    match_type = _positive_integer(match_type, "match_type", minimum=0)
    if match_type > 2:
        raise ValueError("match_type must be 0, 1, or 2")

    observed = ~np.isnan(raw)
    requested = ~observed if where is None else _mask(where, raw.shape, "where")
    excluded = np.zeros(n_rows, dtype=bool) if ignore is None else _mask(ignore, (n_rows,), "ignore")
    active = {j for j, method in enumerate(methods) if method is not None and requested[:, j].any()}
    active_blocks = {name for name, block in blocks.items() if requested[:, list(block.columns)].any()}
    if visit_sequence is None:
        visit = sorted(active) + [name for name in blocks if name in active_blocks]
    else:
        supplied = tuple(j if isinstance(j, str) else _positive_integer(j, "visit_sequence index", 0)
                         for j in visit_sequence)
        valid = set(range(n_columns)) | blocks.keys()
        if not set(supplied).issubset(valid) or not (active | active_blocks).issubset(supplied):
            raise ValueError("visit_sequence must visit every requested active column and block")
        visit = [j for j in supplied if j in active or j in active_blocks]
    initialize_columns = [column for visit_item in visit
                          for column in (blocks[visit_item].columns if isinstance(visit_item, str) else (visit_item,))
                          if requested[:, column].any()]

    start = None
    if initial is not None:
        start = _labelled_initial(initial, raw.shape, labels) if labels else _numeric_matrix(initial, "initial")
    if start is not None and start.shape != raw.shape:
        raise ValueError("initial must have the same shape as data")
    effective = requested & np.isin(np.arange(n_columns), initialize_columns)
    cluster_columns = (predictors == -2).any(axis=0)
    for block in blocks.values():
        cluster_columns |= np.asarray(block.predictor_types) == -2
    if np.any(effective[:, cluster_columns]):
        raise ValueError("cluster columns cannot be re-imputed")
    cluster_initializers = _cluster_initializers(raw, blocks, visit, active, requested, excluded) if cluster_responses else {}
    means = np.full((m, iterations, n_columns), np.nan)
    variances = np.full_like(means, np.nan)
    completed = np.empty((m, n_rows, n_columns))

    for chain, stream in enumerate(np.random.SeedSequence(seed).spawn(m)):
        rng = np.random.default_rng(stream)
        current, latest = _initialize(raw, methods, requested, initialize_columns, excluded, start, rng, labels,
                                      cluster_initializers)
        for column, categories in levels.items():
            if not np.isin(latest[effective[:, column], column], categories).all():
                raise ValueError(f"initial values in column {column} must use declared labels")
        for sweep in range(iterations):
            for visit_item in visit:
                try:
                    if isinstance(visit_item, str):
                        block = blocks[visit_item]
                        draw = _visit_block(raw, current, block, requested, excluded, levels, contrasts, rng)
                        updates = [(j, draw[requested[:, j], index]) for index, j in enumerate(block.columns)
                                   if requested[:, j].any()]
                    else:
                        column = visit_item
                        values = _visit_column(
                            raw, current, column, predictors[column], methods[column], requested[:, column],
                            excluded, levels, contrasts, options.get(column), donors, match_type, rng, labels,
                        )
                        updates = [(column, values)]
                    for column, values in updates:
                        if not np.isfinite(values).all():
                            raise ValueError("imputed values are not finite")
                        if column in levels and not np.isin(values, levels[column]).all():
                            raise ValueError("imputed values must use declared labels")
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
                    source = f"block {visit_item}" if isinstance(visit_item, str) else f"column {visit_item}"
                    raise ValueError(
                        f"chain {chain + 1}, sweep {sweep + 1}, {source}: {error}"
                    ) from error
                for column, values in updates:
                    target = requested[:, column]
                    latest[target, column] = values
                    in_chain = target & ~observed[:, column]
                    current[in_chain, column] = latest[in_chain, column]
                    means[chain, sweep, column] = values.mean() + (column in labels)
                    if len(values) > 1:
                        variances[chain, sweep, column] = values.var(ddof=1)
        completed[chain] = latest
    return ChainedImputations(_decode_labels(completed, labels), means, variances, effective, labels)
