"""Plot stored MLMC correction samples and convergence diagnostics.

The public functions in this module require results from a runner created
with ``store_qois=True``. Matplotlib is imported only when a new figure is
needed, so it remains an optional package dependency.
"""

from typing import Any

import numpy as np

from .mlmc_runner import MLMCResult


def _import_pyplot() -> Any:
    """Import pyplot with guidance for the optional dependency."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "MLMC plotting requires Matplotlib. Install the package "
            "with the 'plotting' optional dependency."
        ) from error

    return plt


def _get_axes(ax: Any | None) -> Any:
    """Return a supplied Matplotlib axes or create a new one."""
    if ax is not None:
        return ax

    plt = _import_pyplot()
    _, ax = plt.subplots()
    return ax


def _show_if_requested(show: bool) -> None:
    """Display all open Matplotlib figures when explicitly requested."""
    if show:
        _import_pyplot().show()


def _require_corrections(
    corrections: np.ndarray,
    correction_level: int,
) -> None:
    """Require stored correction samples before constructing a plot."""
    if corrections.size == 0:
        raise ValueError(
            f"No correction samples are stored for level "
            f"{correction_level}. Create MLMCRunner with "
            "store_qois=True."
        )


def _get_level_axes(
    axes: Any | None,
    number_of_levels: int,
) -> np.ndarray:
    """Return one supplied or newly created axes per correction level."""
    if axes is not None:
        level_axes = np.asarray(axes, dtype=object).reshape(-1)
        if level_axes.size != number_of_levels:
            raise ValueError(
                "axes must contain exactly one axes for each "
                f"of the {number_of_levels} correction levels."
            )
        return level_axes

    plt = _import_pyplot()
    figure, created_axes = plt.subplots(
        number_of_levels,
        1,
        figsize=(8, 3.5 * number_of_levels),
        squeeze=False,
        layout="constrained",
    )
    figure.get_layout_engine().set(
        h_pad=0.08,
        hspace=0.05,
    )
    return created_axes.reshape(-1)


def plot_sample_corrections(
    result: MLMCResult,
    correction_level: int,
    *,
    ax: Any | None = None,
    show: bool = False,
) -> Any:
    """Plot individual correction values against sample number.

    Parameters
    ----------
    result
        Completed MLMC result containing stored fine and coarse QoIs.
    correction_level
        Level whose correction samples are plotted. Level zero plots
        ``Y_0 = Q_0``; a positive level plots
        ``Y_level = Q_level - Q_(level - 1)``.
    ax
        Existing Matplotlib axes on which to draw. If omitted, a new
        figure and axes are created.
    show
        If True, call ``matplotlib.pyplot.show`` after constructing the
        plot. The default leaves display control to the caller or notebook.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the correction-sample plot.

    Raises
    ------
    ValueError
        If the correction level is unavailable or no QoIs were stored.
    ImportError
        If new axes are needed and Matplotlib is not installed.
    """
    corrections = result.sample_corrections_for_level(
        correction_level
    )
    _require_corrections(corrections, correction_level)

    level_result = result.level_results[int(correction_level)]
    ax = _get_axes(ax)
    ax.plot(
        level_result.sample_numbers,
        corrections,
        linestyle="none",
        marker="o",
        label=f"Level {correction_level}",
    )
    ax.set_xlabel("Sample number")
    ax.set_ylabel("Correction value")
    ax.set_title(
        f"Level-{correction_level} correction samples"
    )
    ax.grid(True, alpha=0.3)
    _show_if_requested(show)
    return ax


def plot_running_mean_corrections(
    result: MLMCResult,
    correction_level: int,
    *,
    ax: Any | None = None,
    show: bool = False,
) -> Any:
    """Plot one level's cumulative mean correction against sample count.

    After sample ``n``, the plotted value is the average of the first
    ``n`` correction observations. The curve therefore shows how the
    Monte Carlo estimate of the level mean stabilizes as samples are added.

    Parameters
    ----------
    result
        Completed MLMC result containing stored correction samples.
    correction_level
        Level whose cumulative correction mean is plotted.
    ax
        Existing Matplotlib axes on which to draw. If omitted, a new
        figure and axes are created.
    show
        If True, call ``matplotlib.pyplot.show`` after constructing the
        plot. The default leaves display control to the caller or notebook.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the running-mean plot.

    Raises
    ------
    ValueError
        If the correction level is unavailable or no QoIs were stored.
    ImportError
        If new axes are needed and Matplotlib is not installed.
    """
    running_means = result.running_mean_corrections_for_level(
        correction_level
    )
    _require_corrections(running_means, correction_level)

    level_result = result.level_results[int(correction_level)]
    ax = _get_axes(ax)
    ax.plot(
        level_result.sample_numbers,
        running_means,
        label=f"Level {correction_level}",
    )
    ax.set_xlabel("Number of samples")
    ax.set_ylabel("Running mean correction")
    ax.set_title(
        f"Convergence of the level-{correction_level} mean correction"
    )
    ax.grid(True, alpha=0.3)
    _show_if_requested(show)
    return ax


def plot_running_mean_corrections_by_level(
    result: MLMCResult,
    *,
    axes: Any | None = None,
    show: bool = False,
) -> np.ndarray:
    """Plot each level's cumulative mean in a separate subplot.

    Separate axes give every correction level its own y-scale. This is
    useful because correction magnitudes commonly decrease as the level
    increases.

    Parameters
    ----------
    result
        Completed MLMC result containing stored correction samples.
    axes
        Existing axes collection containing exactly one axes per completed
        correction level. If omitted, vertically stacked axes are created.
    show
        If True, call ``matplotlib.pyplot.show`` after constructing all
        subplots. The default leaves display control to the caller.

    Returns
    -------
    numpy.ndarray
        One-dimensional object array of Matplotlib axes ordered from level
        zero through ``result.finest_level``.

    Raises
    ------
    ValueError
        If no QoIs were stored or the supplied axes count is incorrect.
    ImportError
        If new axes are needed and Matplotlib is not installed.
    """
    running_means_by_level = (
        result.running_mean_corrections_by_level
    )
    if not any(values.size for values in running_means_by_level):
        raise ValueError(
            "No correction samples are stored. Create MLMCRunner "
            "with store_qois=True."
        )

    level_axes = _get_level_axes(
        axes,
        len(result.level_results),
    )
    for ax, level_result, running_means in zip(
        level_axes,
        result.level_results,
        running_means_by_level,
        strict=True,
    ):
        if running_means.size == 0:
            continue

        ax.plot(
            level_result.sample_numbers,
            running_means,
        )
        ax.set_xlabel("Number of samples")
        ax.set_ylabel("Running mean correction")
        ax.set_title(
            f"Level {level_result.level}: running mean correction"
        )
        ax.grid(True, alpha=0.3)

    _show_if_requested(show)
    return level_axes


def plot_correction_histogram(
    result: MLMCResult,
    correction_level: int,
    *,
    bins: Any = "auto",
    density: bool = False,
    ax: Any | None = None,
    show: bool = False,
) -> Any:
    """Plot a histogram of the stored corrections for one level.

    Parameters
    ----------
    result
        Completed MLMC result containing stored correction samples.
    correction_level
        Level whose correction distribution is plotted.
    bins
        Histogram bin specification passed to ``matplotlib.axes.Axes.hist``.
        An integer selects the number of equal-width bins; ``"auto"`` lets
        NumPy select bin widths from the data; an array supplies explicit
        bin edges.
    density
        If False, each bar height is the number of samples in that bin. If
        True, the bars are scaled so the total histogram area equals one,
        giving an estimate of the correction's probability density. Density
        bar heights do not generally sum to one because bin width also
        contributes to area.
    ax
        Existing Matplotlib axes on which to draw. If omitted, a new
        figure and axes are created.
    show
        If True, call ``matplotlib.pyplot.show`` after constructing the
        histogram. The default leaves display control to the caller.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the correction histogram.

    Raises
    ------
    ValueError
        If the correction level is unavailable or no QoIs were stored.
    ImportError
        If new axes are needed and Matplotlib is not installed.
    """
    corrections = result.sample_corrections_for_level(
        correction_level
    )
    _require_corrections(corrections, correction_level)

    ax = _get_axes(ax)
    ax.hist(
        corrections,
        bins=bins,
        density=density,
        edgecolor="black",
        alpha=0.75,
    )
    ax.set_xlabel("Correction value")
    ax.set_ylabel("Density" if density else "Sample count")
    ax.set_title(
        f"Distribution of level-{correction_level} corrections"
    )
    ax.grid(True, axis="y", alpha=0.3)
    _show_if_requested(show)
    return ax


def plot_correction_histograms_by_level(
    result: MLMCResult,
    *,
    bins: Any = "auto",
    density: bool = False,
    axes: Any | None = None,
    show: bool = False,
) -> np.ndarray:
    """Plot each correction level's histogram in a separate subplot.

    Parameters
    ----------
    result
        Completed MLMC result containing stored correction samples.
    bins
        Histogram bin specification used independently for every level.
        See :func:`plot_correction_histogram` for accepted values.
    density
        If False, bar heights are per-bin sample counts. If True, each
        level's histogram is normalized independently so its total area is
        one. Independent normalization makes distribution shapes easier to
        compare when levels contain different numbers of samples.
    axes
        Existing axes collection containing exactly one axes per completed
        correction level. If omitted, vertically stacked axes are created.
    show
        If True, call ``matplotlib.pyplot.show`` after constructing all
        histograms. The default leaves display control to the caller.

    Returns
    -------
    numpy.ndarray
        One-dimensional object array of Matplotlib axes ordered from level
        zero through ``result.finest_level``.

    Raises
    ------
    ValueError
        If no QoIs were stored or the supplied axes count is incorrect.
    ImportError
        If new axes are needed and Matplotlib is not installed.
    """
    corrections_by_level = result.sample_corrections_by_level
    if not any(values.size for values in corrections_by_level):
        raise ValueError(
            "No correction samples are stored. Create MLMCRunner "
            "with store_qois=True."
        )

    level_axes = _get_level_axes(
        axes,
        len(result.level_results),
    )
    for ax, level_result, corrections in zip(
        level_axes,
        result.level_results,
        corrections_by_level,
        strict=True,
    ):
        if corrections.size == 0:
            continue

        ax.hist(
            corrections,
            bins=bins,
            density=density,
            edgecolor="black",
            alpha=0.75,
        )
        ax.set_xlabel("Correction value")
        ax.set_ylabel("Density" if density else "Sample count")
        ax.set_title(
            f"Distribution of level-{level_result.level} corrections"
        )
        ax.grid(True, axis="y", alpha=0.3)

    _show_if_requested(show)
    return level_axes


def plot_mlmc_diagnostics(
    result: MLMCResult,
    *,
    bins: Any = "auto",
    density: bool = False,
    show: bool = False,
) -> tuple[Any, np.ndarray]:
    """Plot convergence and correction distributions for every level.

    The dashboard contains one row per correction level. Column zero shows
    the cumulative mean correction, and column one shows the histogram of
    individual correction samples.

    Parameters
    ----------
    result
        Completed MLMC result containing stored correction samples.
    bins
        Histogram bin specification used independently for each level. See
        :func:`plot_correction_histogram` for accepted values.
    density
        If False, histogram bars show sample counts. If True, each
        histogram is scaled independently so its total area equals one.
    show
        If True, call ``matplotlib.pyplot.show`` after the complete
        dashboard is constructed. The default leaves display control to
        the caller or notebook.

    Returns
    -------
    figure
        Matplotlib figure containing the complete dashboard.
    axes
        Two-dimensional Matplotlib axes array with shape
        ``(number_of_levels, 2)``. ``axes[level, 0]`` is the running-mean
        plot and ``axes[level, 1]`` is the correction histogram.

    Raises
    ------
    ValueError
        If the result does not contain stored QoIs.
    ImportError
        If Matplotlib is not installed.
    """
    corrections_by_level = result.sample_corrections_by_level
    if not any(values.size for values in corrections_by_level):
        raise ValueError(
            "No correction samples are stored. Create MLMCRunner "
            "with store_qois=True."
        )

    number_of_levels = len(result.level_results)
    plt = _import_pyplot()
    figure, axes = plt.subplots(
        number_of_levels,
        2,
        figsize=(12, 3.5 * number_of_levels),
        squeeze=False,
        layout="constrained",
    )
    figure.get_layout_engine().set(
        h_pad=0.08,
        hspace=0.05,
    )

    for row, level_result in enumerate(result.level_results):
        level = level_result.level
        plot_running_mean_corrections(
            result,
            level,
            ax=axes[row, 0],
        )
        plot_correction_histogram(
            result,
            level,
            bins=bins,
            density=density,
            ax=axes[row, 1],
        )

    _show_if_requested(show)
    return figure, axes
