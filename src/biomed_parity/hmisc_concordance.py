"""Somers' D and paired concordance for complete or right-censored outcomes."""

from collections import Counter
from typing import NamedTuple

import numpy as np


class Concordance(NamedTuple):
    c_index: float
    dxy: float
    sd: float
    n: int
    missing: int
    uncensored: int
    relevant: int
    concordant: int
    uncertain: int


class PairedConcordance(NamedTuple):
    dxy: float
    sd: float
    first_more: float
    second_more: float
    n: int
    missing: int
    uncensored: int
    relevant: int
    uncertain: int
    c_first: float
    c_second: float
    dxy_first: float
    dxy_second: float


def _sweep(x, time, event, outx):
    # Sweep by time twice. Events precede censoring within a time point.
    # Delay insertion of simultaneous events until all have been queried.
    n = len(x)
    _, ranks, multiplicity = np.unique(x, return_inverse=True, return_counts=True)
    order = np.lexsort((~event, time)).tolist()
    ranks = (ranks+1).tolist()
    m = len(multiplicity)
    degree, margin, ties = np.zeros((3, n))
    possible = n*(n-1)
    if outx:
        possible -= int(multiplicity @ (multiplicity-1))
    for forward in (True, False):
        tree = [0]*(m+1)
        freq = [0]*(m+1)
        total = 0
        start = 0
        while start < n:
            i = order[start]
            stop = start+1
            while stop < n and event[order[stop]] == event[i] and time[order[stop]] == time[i]:
                stop += 1
            if forward or event[i]:
                for j in order[start:stop]:
                    k = ranks[j]-1
                    less = 0
                    while k:
                        less += tree[k]
                        k &= k-1
                    tied = freq[ranks[j]]
                    degree[j] += total-tied if outx else total
                    ties[j] += tied
                    signed = 2*less+tied-total
                    margin[j] += signed if forward else -signed
            if event[i] or not forward:
                total += stop-start
                for j in order[start:stop]:
                    k = ranks[j]
                    freq[k] += 1
                    while k <= m:
                        tree[k] += 1
                        k += k & -k
            if forward and event[i] and stop-start > 1:
                size = stop-start
                possible -= size*(size-1)
                if outx:
                    possible += sum(v*(v-1) for v in Counter(ranks[j] for j in order[start:stop]).values())
            start = stop
        order.reverse()
    return degree, margin, possible, ties


def _single(x, time, event, outx, counts):
    degree, margin, possible, _ = _sweep(x, time, event, outx)
    relevant, d, sd = _estimate(degree, margin)
    return Concordance((1+d)/2, d, sd, *counts, relevant, int((relevant+margin.sum())/2),
                       possible-relevant)


def _estimate(degree, margin):
    relevant = int(degree.sum())
    denominator = relevant or np.nan
    d = margin.sum() / denominator
    sd = 2 * np.linalg.norm(margin - d*degree) / denominator
    return relevant, d, sd


def _compare(x, time, event, z, outx, method):
    arrays = [np.asarray(v, dtype=float) for v in (x, time)]
    arrays.append(np.ones_like(arrays[0]) if event is None else np.asarray(event, dtype=float))
    if z is not None:
        arrays.append(np.asarray(z, dtype=float))
    if any(a.ndim != 1 or a.shape != arrays[0].shape or np.isinf(a).any() for a in arrays):
        raise ValueError("expected aligned numeric vectors without infinities")
    if not np.isin(arrays[2][~np.isnan(arrays[2])], [0, 1]).all():
        raise ValueError("event must be binary or missing")
    if not isinstance(outx, (bool, np.bool_)):
        raise ValueError("outx must be logical")
    keep = ~np.isnan(arrays).any(axis=0)
    x, time, event, *other = (a[keep] for a in arrays)
    event = event.astype(bool)
    n = len(x)
    if other and n < 2:
        raise ValueError("paired comparison requires two complete observations")
    counts = (n, len(keep)-n, int(event.sum()))
    if not other:
        return _single(x, time, event, outx, counts)
    z = other[0]
    if method == 2 and n >= 256:
        return _directional_sweep(x, z, time, event, outx, counts)
    if method == 1 and n >= 256:
        fast = _paired_sweep(x, z, time, event, outx, counts)
        if fast is not None:
            return fast
    return _direct(x, z, time, event, outx, method, counts)


def _within_ties(group, score, time, event):
    """Signed margins contributed by partners tied on the other score."""
    margin = np.zeros(len(group))
    _, inverse, sizes = np.unique(group, return_inverse=True, return_counts=True)
    order = np.argsort(inverse)
    ends = np.cumsum(sizes)
    for k in np.flatnonzero(sizes > 1):
        rows = order[ends[k]-sizes[k]:ends[k]]
        margin[rows] = _sweep(score[rows], time[rows], event[rows], False)[1]
    return margin


def _directional_pairs(x, z, time, event):
    """Count comparable pairs differing on x and reversed or tied on z."""
    xlevels, xr = np.unique(x, return_inverse=True)
    zlevels, zr = np.unique(z, return_inverse=True)
    size = len(zlevels)
    # At a fixed time, query events before inserting them, then query censors.
    observed = np.flatnonzero(event)
    rows = np.r_[np.arange(len(x)), observed]
    phase = np.r_[np.where(event, 0, 2), np.ones(len(observed), dtype=int)]
    order = np.lexsort((phase, time[rows]))
    stream = list(zip(xr[rows[order]].tolist(), (zr[rows[order]]+1).tolist(),
                      (phase[order] == 1).tolist()))

    def count(start, end, lo, hi):
        if hi-lo < 2 or end-start < 2:
            return 0
        mid = (lo+hi)//2
        left, right = [], []
        low, high = {}, {}
        total = 0
        for record in stream[start:end]:
            rank, k, insert = record
            smaller = rank < mid
            (left if smaller else right).append(record)
            if insert:
                tree = low if smaller else high
                if smaller:
                    k = size+1-k
                while k <= size:
                    tree[k] = tree.get(k, 0)+1
                    k += k & -k
            else:
                tree = high if smaller else low
                if not smaller:
                    k = size+1-k
                while k:
                    total += tree.get(k, 0)
                    k &= k-1
        # Each pair is counted only at the split separating its x ranks.
        split = start+len(left)
        stream[start:end] = left+right
        del low, high, left, right, tree
        return total + count(start, split, lo, mid) + count(split, end, mid, hi)

    return count(0, len(stream), 0, len(xlevels))


def _directional_sweep(x, z, time, event, outx, counts):
    degree, dx, possible, _ = _sweep(x, time, event, False)
    dz = _sweep(z, time, event, False)[1]
    # For untied scores the net win equals half the difference of signs.
    # Restore a full win/loss on z ties and zero out x ties.
    margin = (dx-dz + _within_ties(x, z, time, event) + _within_ties(z, x, time, event))/2
    decisive = 2*_directional_pairs(x, z, time, event)
    return _finish_pair(x, z, time, event, outx, counts, degree, margin, possible, decisive, dx, dz)


def _paired_sweep(x, z, time, event, outx, counts):
    # For separated scores, comparing changes equals ranking the difference.
    # Close gaps may change the sign when the subtractions are reassociated.
    bound = max(np.max(np.abs(x)), np.max(np.abs(z)))
    if bound > np.finfo(float).max/8:
        return None
    delta = x-z
    exact = bound <= 2**50 and np.all(x == np.trunc(x)) and np.all(z == np.trunc(z))
    degree, margin, possible, tied = _sweep(delta, time, event, False)
    decisive = (degree-tied).sum()
    if not exact and not np.array_equal(x, z):
        decisive += _correct_close_scores(x, z, delta, time, event, margin, bound)
    dx, dz = (_sweep(v, time, event, False)[1] for v in (x, z))
    return _finish_pair(x, z, time, event, outx, counts, degree, margin, possible, decisive, dx, dz)


def _correct_close_scores(x, z, delta, time, event, margin, bound):
    """Recompute only close gaps where floating-point reassociation can matter."""
    # Error-free TwoDiff: delta + residual is the exact real difference.
    # Equal exact contrasts imply x[j]-x[i] and z[j]-z[i] round identically.
    # This also avoids a quadratic scan for distinct scores shifted by a constant.
    reconstructed = x-delta
    residual = (x-(delta+reconstructed)) + (reconstructed-z)
    order = np.lexsort((residual, delta))
    sorted_delta = delta[order]
    gap = 16*np.finfo(float).eps*bound
    end = np.searchsorted(sorted_delta, sorted_delta+gap, side="right")
    changed = (np.diff(sorted_delta) != 0) | (np.diff(residual[order]) != 0)
    boundaries = np.r_[np.flatnonzero(changed)+1, len(order)]
    start = np.repeat(boundaries, np.diff(np.r_[0, boundaries]))
    adjustment = 0
    for pos in np.flatnonzero(start < end):
        i = order[pos]
        j = order[start[pos]:end[pos]]
        direct = np.sign((x[j]-x[i]) - (z[j]-z[i]))
        ranked = np.sign(delta[j]-delta[i])
        differs = direct != ranked
        if not differs.any():
            continue
        j = j[differs]
        earlier = event[i] & ((time[i] < time[j]) | ((time[i] == time[j]) & ~event[j]))
        later = event[j] & ((time[j] < time[i]) | ((time[i] == time[j]) & ~event[i]))
        correction = (direct-ranked)[differs] * (earlier.astype(int)-later)
        margin[i] += correction.sum()
        margin[j] += correction
        adjustment += 2*((np.abs(direct)-np.abs(ranked))[differs] * (earlier | later)).sum()
    return adjustment


def _finish_pair(x, z, time, event, outx, counts, degree, margin, possible, decisive, dx, dz):
    if outx:
        # Exclude joint ties only. Different scores may have the same delta.
        joint = np.unique(np.column_stack((x, z)), axis=0, return_inverse=True)[1].reshape(-1)
        degree, _, possible, _ = _sweep(joint, time, event, True)
    relevant, d, sd = _estimate(degree, margin)
    denominator = relevant or np.nan
    d1, d2 = dx.sum()/denominator, dz.sum()/denominator
    first = (decisive+margin.sum()) / (2*denominator)
    second = (decisive-margin.sum()) / (2*denominator)
    return PairedConcordance(d, sd, first, second, *counts, relevant, possible-relevant,
                             (1+d1)/2, (1+d2)/2, d1, d2)


def _direct(x, z, time, event, outx, method, counts):
    n = len(x)
    # Each unordered pair contributes to the influence of both participants.
    degree = np.zeros(n)
    margin = np.zeros(n)
    wins = losses = uncertain = first = second = 0
    for i in range(n-1):
        rest = slice(i+1, None)
        t, e = time[rest], event[rest]
        eligible = np.ones(len(t), dtype=bool)
        if outx:
            eligible = (x[rest] != x[i]) | (z[rest] != z[i])
        before = event[i] & ((time[i] < t) | ((time[i] == t) & ~e))
        after = e & ((time[i] > t) | ((time[i] == t) & ~event[i]))
        uncertain += int(np.count_nonzero(eligible & ~(before | after) & ~(event[i] & e)))
        j = np.flatnonzero(eligible & (before | after)) + i+1
        if not len(j):
            continue
        orientation = np.where(before[j-i-1], 1., -1.)
        a = orientation * (x[j] - x[i])
        first += int(np.sign(a).sum())
        b = orientation * (z[j] - z[i])
        second += int(np.sign(b).sum())
        if method == 1:
            contrast = np.sign(a-b)
        else:
            contrast = np.where(np.sign(a) == np.sign(b), 0., np.sign(a))
        wins += int(np.count_nonzero(contrast > 0))
        losses += int(np.count_nonzero(contrast < 0))
        degree[i] += len(j)
        degree[j] += 1
        margin[i] += contrast.sum()
        margin[j] += contrast
    relevant, d, sd = _estimate(degree, margin)
    denominator = relevant or np.nan
    d1, d2 = 2*first/denominator, 2*second/denominator
    return PairedConcordance(d, sd, 2*wins/denominator, 2*losses/denominator, *counts,
                             relevant, 2*uncertain, (1+d1)/2, (1+d2)/2, d1, d2)


def rcorr_cens(x, time, event=None, *, outx=False):
    """Higher scores predict longer survival. SD refers to Dxy, not the C index."""
    return _compare(x, time, event, None, outx, None)


def rcorrp_cens(x1, x2, time, event=None, *, outx=False, method=1):
    """Compare score margins (1) or directional wins (2) on the same subjects."""
    if x2 is None or isinstance(method, bool) or method not in (1, 2):
        raise ValueError("paired comparison requires a second score and method 1 or 2")
    return _compare(x1, time, event, x2, outx, method)
