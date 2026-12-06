"""Optional Matplotlib rendering of regression nomogram axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .nomogram import Nomogram, _pretty_ticks

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _tick_label(value):
    return value if isinstance(value, str) else format(value, ".6g")


def _visible_labels(positions, ticks, directions, points_per_coordinate):
    from matplotlib.textpath import TextPath

    available = dict.fromkeys(directions, -np.inf)
    for index in np.argsort(positions, kind="stable"):
        position, label = positions[index], _tick_label(ticks[index])
        if not label:
            continue
        half_width = (TextPath((0, 0), label, size=8).get_extents().width + 5) / (2 * points_per_coordinate)
        for direction in directions:
            if position - half_width > available[direction]:
                available[direction] = position + half_width
                yield position, label, direction
                break


def plot_nomogram(
    score: Nomogram,
    *,
    ax: Axes | None = None,
    predictor_labels: Mapping[str, str] | None = None,
    points_label: str = "Points",
    total_label: str = "Total Points",
    linear_label: str = "Linear Predictor",
    show_linear: bool = True,
    show_guides: bool = True,
    show_confidence: bool = True,
) -> tuple[Figure, Axes]:
    """Draw stacked scoring axes and return the Matplotlib figure and axes.

    Predictor rows share the per-variable point scale. The total points,
    linear predictor and outcome rows share the cumulative point scale.
    Existing axes may be supplied for a custom figure layout.
    """
    if not isinstance(score, Nomogram):
        raise TypeError("score must be a Nomogram result")
    try:
        from matplotlib.axes import Axes
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise ImportError("Matplotlib is required for plot_nomogram; install matplotlib") from error
        raise

    labels = {} if predictor_labels is None else predictor_labels
    point_max = max(axis.points.max() for axis in score.predictor_axes)
    points = score.points_ticks if score.points_ticks is not None else _pretty_ticks([0., point_max], 10)
    total = score.total_ticks if score.total_ticks is not None else _pretty_ticks([0., score.maximum_total_points], 10)
    cumulative_max = total.max()
    rows = [(points_label, points, points / point_max, None, point_max)]
    for axis in score.predictor_axes:
        title = labels.get(axis.predictor, axis.predictor)
        if axis.by:
            profile = ", ".join(f"{labels.get(name, name)}={_tick_label(value)}" for name, value in axis.by.items())
            title = f"{title} ({profile})"
        rows.append((title, axis.ticks, axis.points / point_max, axis.confidence, point_max))
    rows.append((total_label, total, total / cumulative_max, None, cumulative_max))
    if show_linear:
        rows.append((linear_label, score.linear_axis.ticks, score.linear_axis.points / cumulative_max,
                     score.linear_confidence, cumulative_max))
    rows.extend((name, axis.ticks, axis.points / cumulative_max, None, cumulative_max) for name, axis in score.outcome_axes.items())

    if ax is None:
        from matplotlib import pyplot as plt

        figure, ax = plt.subplots(figsize=(9, max(3, .57 * len(rows) + .6)), layout="constrained")
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib axes")
    else:
        figure = ax.get_figure()

    drawable = [positions for _, _, positions, _, _ in rows if len(positions)]
    shown_levels = None
    if show_confidence:
        for _, _, _, confidence, scale in rows:
            if confidence is not None:
                drawable.extend((confidence.lower / scale, confidence.upper / scale))
                shown_levels = confidence.levels
    left = min(positions.min() for positions in drawable)
    right = max(positions.max() for positions in drawable)
    margin = max(.025, .04 * (right - left))
    drawing_width = .85 * 72 * figure.get_figwidth() * ax.get_position().width / (right - left + 2 * margin)
    if show_guides:
        ax.vlines(points / point_max, len(rows) - len(score.predictor_axes) - 1, len(rows) - 1,
                  color="#d7dfe2", linewidth=.65, zorder=0)
    for index, (title, ticks, coordinates, confidence, scale) in enumerate(rows):
        height = len(rows) - index - 1
        ax.text(left - margin, height, title, ha="right", va="center", fontsize=9, color="#233840")
        if not len(coordinates):
            continue
        direction = 1 if index == 0 else -1
        directions = (-1, 1) if 0 < index <= len(score.predictor_axes) else (direction,)
        ax.hlines(height, coordinates.min(), coordinates.max(), color="#374c55", linewidth=.9)
        ax.vlines(coordinates, height, height + .11 * direction, color="#374c55", linewidth=.85)
        for position, label, side in _visible_labels(coordinates, ticks, directions, drawing_width):
            ax.text(position, height + .18 * side, label, ha="center",
                    va="bottom" if side > 0 else "top", fontsize=8, color="#263941")
        if show_confidence and confidence is not None:
            y = height + .36 + .035 * (np.arange(len(confidence.points)) % 4)
            lower, upper = confidence.lower / scale, confidence.upper / scale
            for column in np.argsort(-confidence.levels, kind="stable"):
                ax.hlines(y, lower[:, column], upper[:, column], color="#2e6858", alpha=.42, linewidth=1.35)
    ax.set_xlim(left - margin, right + margin)
    if shown_levels is not None:
        levels = ", ".join(f"{level:.3g}%" for level in np.sort(shown_levels) * 100)
        ax.text(left, -.60, f"Normal confidence intervals (inner to outer)  {levels}", ha="left", va="top",
                fontsize=8, color="#2e6858")
    ax.set_ylim(-.88 if shown_levels is not None else -.53, len(rows) - .55)
    ax.set_axis_off()
    return figure, ax
