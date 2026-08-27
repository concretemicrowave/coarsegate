"""Measure what a coarsening removes, before interpreting a resolution comparison.

A comparison between a fine and a coarse version of the same predictor field can
fail to test its own hypothesis. Over a small extent, block averaging barely
changes the predictors, the two models are fed nearly the same numbers, and the
comparison returns a null that means nothing. This package measures that
condition first, from the predictors alone, with no model fitted.

    >>> from coarsegate import precondition_report
    >>> print(precondition_report(df, features, cell_size=4000,
    ...                           x="x_m", y="y_m", time="year"))

Method and calibration: Wang, J. Measure what the coarsening removes.
EcoEvoRxiv, doi:10.32942/X2ZH5C
"""
from ._upscale import n_cells, upscale
from .calibration import INFORMATIVE_FLOOR, Power, calibration_table, power_at
from .diagnostics import correlation_retained, variance_removed
from .report import Precondition, precondition_report

__version__ = "0.1.0"
__all__ = [
    "INFORMATIVE_FLOOR", "Power", "Precondition", "calibration_table",
    "correlation_retained", "n_cells", "power_at", "precondition_report",
    "upscale", "variance_removed",
]
