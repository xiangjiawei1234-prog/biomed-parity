"""Balanced repeated replication and Fay factors for one-stage surveys."""

from __future__ import annotations

from math import isqrt
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg.blas import dsyrk

from ._survival_inputs import _encode_labels, _numeric_vector
from .survey_replicates import SurveyReplicateDesign, _scalar, svrepdesign


# Rows of Had.28.1 from Sloane's Hadamard matrix library, expressed as
# positive-sign bit masks. The 36-run Plackett–Burman design uses a cyclic seed.
_H28_ROWS = (
    0xFFFFFFF, 0x9C71C78, 0x83CD378, 0x83B2E66, 0x9A0F8D6, 0x952C5AE, 0x8CD239E,
    0x58AA7F0, 0x45B59D4, 0x46CBCAC, 0x561774A, 0x4B64E9A, 0x5959B26, 0x2D1EAE8,
    0x3666B34, 0x2B3B51C, 0x31D74B2, 0x32F89CA, 0x2CED646, 0xEA545E4, 0xF1632CC,
    0xF09CE1C, 0xE54AD52, 0xE6392B2, 0xE8A792A, 0xDFFE000, 0xBF81F80, 0x7F8007E,
)
_H36_SEED = "01011100011111011100100001010110010"
_BASE_SIZES = (4, 16, 28, 36)
_LAST_PALEY_PRIME = 7919


def _is_odd_prime(value):
    return value >= 3 and all(value % divisor for divisor in range(3, isqrt(value) + 1, 2))


def _paley_choice(strata, largest_order):
    """Find a Paley construction in survey's reference range of primes."""
    while strata <= _LAST_PALEY_PRIME:
        next_multiple = 4 * (strata // 4 + 1)
        if next_multiple % 8 == 0:
            reduced = next_multiple
            doubles = 0
            while reduced % 8 == 0:
                reduced //= 2
                doubles += 1
            if reduced - 1 <= _LAST_PALEY_PRIME and _is_odd_prime(reduced - 1):
                return reduced - 1, doubles
        low = strata + (3 - strata) % 4
        prime = next(
            (test for test in range(low, _LAST_PALEY_PRIME + 1, 4) if _is_odd_prime(test)), None,
        )
        if prime is None:
            return None
        if next_multiple + 4 < min(prime + 1, largest_order):
            strata = next_multiple + 3
            largest_order = 2 * strata
        else:
            return (prime, 0) if prime <= largest_order else None
    return None


def _double(matrix):
    return np.block([[matrix, matrix], [matrix, ~matrix]])


def _paley(prime):
    indices = np.arange(prime, dtype=np.int32)
    residues = np.zeros(prime, dtype=bool)
    roots = indices[:(prime + 1) // 2]
    residues[roots**2 % prime] = True
    pattern = np.ones((prime + 1, prime + 1), dtype=bool)
    pattern[1:, 1:] = ~residues[np.add.outer(indices, indices) % prime]
    return pattern


def _base_matrix(size):
    if size <= 16:
        matrix = np.ones((1, 1), dtype=bool)
        for _ in range(size.bit_length() - 1):
            matrix = _double(matrix)
        return matrix
    if size == 28:
        rows = np.asarray(_H28_ROWS, dtype=np.int64)
        return ((rows[:, None] >> np.arange(27, -1, -1)) & 1) != 0
    seed = np.fromiter((digit == "1" for digit in _H36_SEED), dtype=bool)
    index = np.arange(seed.size)
    pattern = np.zeros((size, size), dtype=bool)
    pattern[0] = True
    pattern[1:, :-1] = seed[np.add.outer(index, index) % seed.size]
    return pattern


def brr_hadamard(n_strata: int) -> NDArray[np.bool_]:
    """Generate the survey-style 0/1 Hadamard matrix for effective strata.

    The matrix has more rows than n_strata. Its first row is reserved.
    Subsequent rows select half-samples and columns enumerate replicates.
    """
    if (not isinstance(n_strata, Integral) or isinstance(n_strata, (bool, np.bool_))
            or n_strata < 1):
        raise ValueError("n_strata must be a positive integer")
    strata = int(n_strata)
    near = next((size for size in _BASE_SIZES if strata < size <= strata + 4), None)
    if near is not None:
        return _base_matrix(near)

    choices = [(size << (strata // size).bit_length(), size) for size in _BASE_SIZES]
    order, base = min(choices)
    paley = _paley_choice(strata, order) if order - strata > 4 else None
    if paley is None:
        matrix = _base_matrix(base)
        doubles = (order // base).bit_length() - 1
    else:
        prime, doubles = paley
        matrix = _paley(prime)
    for _ in range(doubles):
        matrix = _double(matrix)
    return matrix


def _provided_hadamard(matrix, n_strata):
    matrix = np.asarray(matrix)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] <= n_strata
            or matrix.dtype.kind not in "biuf" or not np.isfinite(matrix).all()):
        raise ValueError("hadamard_matrix must be a finite square matrix with more rows than effective strata")
    if np.unique(matrix).size != 2:
        raise ValueError("hadamard_matrix must have exactly two different values")
    high = matrix != matrix[0, 0]
    signed = np.where(high, 1., -1.)
    products = dsyrk(1.0, signed, lower=1)
    if any(np.any(row[:i]) for i, row in enumerate(products)):
        raise ValueError("hadamard_matrix must have mutually orthogonal rows")
    return high


def _sorted_psus(strata, psu, match, n, strata_order):
    levels, codes = _encode_labels(strata, strata_order, n, "strata")
    if strata_order is None:
        # The survey reference converts strata to character before ordering.
        order = sorted(range(len(levels)), key=lambda i: (
            levels[i] if isinstance(levels[i], str) else format(levels[i], ".15g")
        ))
    else:
        order = list(range(len(levels)))
    cluster = np.arange(n) if psu is None else _encode_labels(psu, None, n, "psu")[1]
    identifiers = {}
    first_rows = []
    observation_to_psu = np.empty(n, dtype=np.intp)
    for row, key in enumerate(zip(codes, cluster, strict=True)):
        if key not in identifiers:
            identifiers[key] = len(first_rows)
            first_rows.append(row)
        observation_to_psu[row] = identifiers[key]

    if match is None:
        ranking = np.arange(len(first_rows))
    else:
        values = np.asarray(match, dtype=object)
        if values.shape == (n,):
            values = values[first_rows]
        ranking = _encode_labels(values, None, len(first_rows), "match")[1]
    rank_order = np.argsort(ranking, kind="stable")
    psu_codes = codes[first_rows][rank_order]
    by_stratum = [rank_order[psu_codes == code] for code in order]
    return by_stratum, observation_to_psu, len(first_rows)


def _halves(by_stratum, n_psus, small, large):
    sizes = np.array([len(group) for group in by_stratum])
    if small == "fail" and np.any(sizes == 1):
        raise ValueError("some strata have fewer than two PSUs")
    if large == "fail" and np.any(sizes > 2):
        raise ValueError("some strata have more than two PSUs")
    group_index = np.empty(n_psus, dtype=np.intp)
    side = np.zeros(n_psus, dtype=bool)
    fixed = np.zeros(n_psus, dtype=bool)
    groups = 0

    lonely = np.array([group[0] for group in by_stratum if len(group) == 1], dtype=np.intp)
    if lonely.size:
        if small == "split":
            groups = lonely.size
            group_index[lonely] = np.arange(groups)
            fixed[lonely] = True
        else:
            groups = lonely.size // 2
            if not groups:
                raise ValueError("cannot merge a single stratum with only one PSU")
            # Survey's positional allocation pairs the two halves of the sorted
            # lonely list and puts any extra PSU in the first effective stratum.
            group_index[lonely] = np.r_[np.zeros(lonely.size % 2, dtype=int), np.tile(np.arange(groups), 2)]
            side[lonely[1::2]] = True

    oversized = [group for group in by_stratum if len(group) > 2]
    paired = [group for group in by_stratum if len(group) == 2]
    for group in oversized + paired:
        count = len(group)
        if large == "merge" and count > 2:
            group_index[group] = groups
            side[group[count // 2:]] = True
            groups += 1
        else:
            if count % 2:
                raise ValueError("cannot split a stratum with an odd number of PSUs")
            pairs = count // 2
            group_index[group] = groups + np.repeat(np.arange(pairs), 2)
            side[group[1::2]] = True
            groups += pairs
    return group_index, side, fixed, groups


def brr_replicate_design(
    weights: ArrayLike,
    *,
    strata: ArrayLike,
    psu: ArrayLike | None = None,
    rho: float = 0.0,
    match: ArrayLike | None = None,
    small: str = "fail",
    large: str = "split",
    hadamard_matrix: ArrayLike | None = None,
    strata_order: ArrayLike | None = None,
    fpc: ArrayLike | None = None,
    mse: bool = False,
) -> SurveyReplicateDesign:
    """Generate BRR factors at rho=0 and Fay factors at 0 < rho < 1.

    PSU labels are nested within strata. Omit psu when each row is an
    independent PSU. Order PSUs by first appearance or by match within
    each stratum. The match vector can be row-aligned or have one value
    per PSU. Use small and large to configure survey's half-stratum
    grouping. A supplied Hadamard matrix uses the first entry as zero.
    """
    weights = _numeric_vector(weights, "weights")
    if np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("weights must be nonnegative with at least one positive value")
    rho = _scalar(rho, "rho")
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1) for BRR and Fay")
    if small not in ("fail", "split", "merge") or large not in ("split", "merge", "fail"):
        raise ValueError("small and large must be 'split', 'merge' or 'fail'")
    if fpc is not None:
        raise ValueError("fpc cannot be used for BRR or Fay")
    ordered, index, n_psus = _sorted_psus(strata, psu, match, weights.size, strata_order)
    group, side, fixed, n_strata = _halves(ordered, n_psus, small, large)
    pattern = (brr_hadamard(n_strata) if hadamard_matrix is None
               else _provided_hadamard(hadamard_matrix, n_strata))
    selected = pattern[group[index] + 1] != side[index, None]
    factors = np.where(selected, 2 - rho, rho)
    factors[fixed[index]] = 1
    return svrepdesign(factors, weights, type="BRR" if rho == 0 else "Fay",
                       combined_weights=False, rho=rho, mse=mse)
