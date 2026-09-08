"""Tests for MLMC correction plotting helpers."""

import numpy as np
import pytest

from mlmc_linear_systems.mlmc_plotting import (
    plot_correction_histogram,
    plot_correction_histograms_by_level,
    plot_mlmc_diagnostics,
    plot_running_mean_corrections,
    plot_running_mean_corrections_by_level,
    plot_sample_corrections,
)
from mlmc_linear_systems.mlmc_runner import LevelResult, MLMCResult


class RecordingAxes:
    """Small axes substitute that records plotting calls."""

    def __init__(self) -> None:
        self.lines: list[tuple[tuple, dict]] = []
        self.histograms: list[tuple[tuple, dict]] = []
        self.xlabel = ""
        self.ylabel = ""
        self.title = ""
        self.legend_called = False

    def plot(self, *args, **kwargs) -> None:
        self.lines.append((args, kwargs))

    def hist(self, *args, **kwargs) -> None:
        self.histograms.append((args, kwargs))

    def set_xlabel(self, label: str) -> None:
        self.xlabel = label

    def set_ylabel(self, label: str) -> None:
        self.ylabel = label

    def set_title(self, title: str) -> None:
        self.title = title

    def grid(self, *args, **kwargs) -> None:
        pass

    def legend(self) -> None:
        self.legend_called = True


def make_level_result(
    level: int,
    fine_qois: tuple[float, ...],
    coarse_qois: tuple[float, ...],
) -> LevelResult:
    """Create a lightweight level result for plotting tests."""
    corrections = np.asarray(fine_qois)
    if level > 0:
        corrections = corrections - np.asarray(coarse_qois)

    return LevelResult(
        level=level,
        sample_count=len(fine_qois),
        mean_correction=(
            float(np.mean(corrections))
            if corrections.size
            else 0.0
        ),
        sample_variance=0.0,
        variance_of_mean=0.0,
        mean_sample_cost=0.0,
        total_sample_cost=0.0,
        fine_qois=fine_qois,
        coarse_qois=coarse_qois,
    )


def make_result() -> MLMCResult:
    """Create a two-level result with unequal sample counts."""
    return MLMCResult(
        finest_level=1,
        level_results=(
            make_level_result(0, (1.0, 3.0, 2.0), ()),
            make_level_result(1, (4.0, 7.0), (3.0, 3.0)),
        ),
    )


def test_plot_sample_corrections_uses_sample_numbers():
    """Plot raw correction observations for the selected level."""
    axes = RecordingAxes()

    returned_axes = plot_sample_corrections(
        make_result(),
        1,
        ax=axes,
    )

    assert returned_axes is axes
    x_values, y_values = axes.lines[0][0]
    np.testing.assert_array_equal(x_values, np.array([1, 2]))
    np.testing.assert_array_equal(y_values, np.array([1.0, 4.0]))
    assert axes.xlabel == "Sample number"
    assert axes.ylabel == "Correction value"


def test_plot_running_mean_corrections_uses_cumulative_means():
    """Plot the selected level's cumulative correction mean."""
    axes = RecordingAxes()

    returned_axes = plot_running_mean_corrections(
        make_result(),
        1,
        ax=axes,
    )

    assert returned_axes is axes
    x_values, y_values = axes.lines[0][0]
    np.testing.assert_array_equal(x_values, np.array([1, 2]))
    np.testing.assert_array_equal(y_values, np.array([1.0, 2.5]))
    assert axes.xlabel == "Number of samples"
    assert axes.ylabel == "Running mean correction"


def test_plot_running_mean_corrections_by_level():
    """Plot each correction level on its own convergence axes."""
    supplied_axes = (RecordingAxes(), RecordingAxes())

    level_axes = plot_running_mean_corrections_by_level(
        make_result(),
        axes=supplied_axes,
    )

    assert tuple(level_axes) == supplied_axes
    assert len(supplied_axes[0].lines) == 1
    assert len(supplied_axes[1].lines) == 1
    np.testing.assert_array_equal(
        supplied_axes[0].lines[0][0][1],
        np.array([1.0, 2.0, 2.0]),
    )
    np.testing.assert_array_equal(
        supplied_axes[1].lines[0][0][1],
        np.array([1.0, 2.5]),
    )
    assert "Level 0" in supplied_axes[0].title
    assert "Level 1" in supplied_axes[1].title


def test_plot_by_level_requires_one_axes_per_level():
    """Reject a supplied subplot collection with the wrong length."""
    with pytest.raises(ValueError, match="exactly one axes"):
        plot_running_mean_corrections_by_level(
            make_result(),
            axes=(RecordingAxes(),),
        )


def test_plot_correction_histogram_uses_selected_level():
    """Plot the correction distribution for one requested level."""
    axes = RecordingAxes()

    returned_axes = plot_correction_histogram(
        make_result(),
        1,
        bins=5,
        density=True,
        ax=axes,
    )

    assert returned_axes is axes
    corrections = axes.histograms[0][0][0]
    options = axes.histograms[0][1]
    np.testing.assert_array_equal(
        corrections,
        np.array([1.0, 4.0]),
    )
    assert options["bins"] == 5
    assert options["density"] is True
    assert axes.xlabel == "Correction value"
    assert axes.ylabel == "Density"


def test_plot_correction_histograms_by_level():
    """Plot each correction distribution on its own axes."""
    supplied_axes = (RecordingAxes(), RecordingAxes())

    level_axes = plot_correction_histograms_by_level(
        make_result(),
        bins=4,
        axes=supplied_axes,
    )

    assert tuple(level_axes) == supplied_axes
    assert len(supplied_axes[0].histograms) == 1
    assert len(supplied_axes[1].histograms) == 1
    np.testing.assert_array_equal(
        supplied_axes[0].histograms[0][0][0],
        np.array([1.0, 3.0, 2.0]),
    )
    np.testing.assert_array_equal(
        supplied_axes[1].histograms[0][0][0],
        np.array([1.0, 4.0]),
    )
    assert supplied_axes[0].histograms[0][1]["bins"] == 4
    assert supplied_axes[1].histograms[0][1]["bins"] == 4


def test_plot_mlmc_diagnostics_creates_two_columns_per_level(
    monkeypatch,
):
    """Create a convergence and histogram subplot for every level."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show_calls: list[bool] = []
    monkeypatch.setattr(
        plt,
        "show",
        lambda: show_calls.append(True),
    )

    figure, axes = plot_mlmc_diagnostics(
        make_result(),
        bins=4,
        show=True,
    )

    assert axes.shape == (2, 2)
    assert len(axes[0, 0].lines) == 1
    assert len(axes[1, 0].lines) == 1
    assert len(axes[0, 1].patches) > 0
    assert len(axes[1, 1].patches) > 0
    assert show_calls == [True]
    plt.close(figure)


def test_plot_rejects_result_without_stored_qois():
    """Explain how to enable the data required by correction plots."""
    result = MLMCResult(
        finest_level=0,
        level_results=(
            make_level_result(0, (), ()),
        ),
    )

    with pytest.raises(ValueError, match="store_qois=True"):
        plot_running_mean_corrections(
            result,
            0,
            ax=RecordingAxes(),
        )
