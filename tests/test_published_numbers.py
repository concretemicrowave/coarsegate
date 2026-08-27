"""Reproduce the two fractions the preprint reports, from the panels themselves.

The panels are not redistributed with this package, so these skip unless
``COARSEGATE_PANELS`` points at a directory holding ``features.parquet`` and
``features_phase3b.parquet``. They exist so that a change to the generalised
API cannot silently move a published number: the values below are what
``src.pipeline.experiment.upscaling_diagnostics`` returned when the preprint
was written.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

from coarsegate import precondition_report

PANELS = Path(os.environ["COARSEGATE_PANELS"]) if os.environ.get("COARSEGATE_PANELS") else None

pytestmark = pytest.mark.skipif(
    PANELS is None or not PANELS.is_dir(),
    reason="set COARSEGATE_PANELS to the directory holding the analysis panels",
)

CLIMATE = ["CMD_sm", "CMD_sm_anom", "DD18_sm", "Eref_sm", "Eref_sm_anom",
           "PPT_sm", "PPT_sm_anom", "Rad_sm", "Tmax_sm", "Tmax_sm_anom",
           "Tmin_sm", "Tmin_sm_anom", "logPPT_sm", "novelty"]


@pytest.mark.parametrize("panel, cell_size, published, informative", [
    ("features.parquet", 4_000, 0.123, False),          # Surrey, 12.3%
    ("features_phase3b.parquet", 25_000, 0.484, True),  # transect, 48.4%
])
def test_the_published_fraction_reproduces(panel, cell_size, published, informative):
    df = pd.read_parquet(PANELS / panel).reset_index(drop=True)
    r = precondition_report(df, CLIMATE, cell_size=cell_size,
                            x="x_m", y="y_m", time="year")
    assert round(r.f, 3) == published
    assert r.passes is informative


def test_surrey_leaves_the_two_arms_all_but_identical():
    """The 0.998 median correlation the abstract reports."""
    df = pd.read_parquet(PANELS / "features.parquet").reset_index(drop=True)
    r = precondition_report(df, CLIMATE, cell_size=4_000,
                            x="x_m", y="y_m", time="year")
    assert round(float(r.correlations["r_fine_coarse"].median()), 3) == 0.998
