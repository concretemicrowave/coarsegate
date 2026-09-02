"""What a measured f buys you in detection power.

The tables shipped here are simulation output, not theory. The change-of-support
literature gives the variance decomposition analytically; what it does not give
is the probability that a resolution comparison at a given f returns a verdict.
That has to be measured, and these are the measurements.

Both tables come from Gaussian random fields sampled at 300 sites over four
time slices, upscaled to 25 km cells, with the two arms compared under
spatially-blocked cross-validation and a paired percentile bootstrap. A
"detection" is the paper's own signed criterion: the paired interval excludes
zero *in the direction of the fine arm*. Detecting the wrong direction is not a
detection.

Two limits worth stating before anyone reads a number off these:

* The f table is calibrated at five validation blocks and 300 sites. It is not a
  general power curve, and a design far from that one should re-run the
  simulation rather than read this table.
* The f table is calibrated at a domain spanning FOUR coarse cells (100 km at
  25 km). A five-geometry sweep shows the f-to-detection map is conditional on
  that count: near f = 0.42, detection runs from 0.20 at four cells across to
  0.75 at ten, and those intervals do not overlap. Absolute extent does not
  matter, only the count does. Pass ``cells_across`` so the mismatch is
  reported, and read ``calibration_table("geometry")`` when your design is far
  from four.
* Below f of about 0.4 the detection rate stops falling and drifts back up. Those
  are not detections in any useful sense, they are what a bootstrap does with two
  nearly identical predictor sets. This is why the floor is a floor rather than
  a point on a curve, and why ``power_at`` reports ``informative`` separately
  from the rate.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
from importlib.resources import files

import numpy as np
import pandas as pd

#: Below this fraction a null result carries no information about the hypothesis.
INFORMATIVE_FLOOR = 0.4

#: Domain-to-cell ratio the shipped f table was measured at. The f-to-detection
#: map is conditional on this; see the third limit in the module docstring.
CALIBRATED_CELLS_ACROSS = 4.0


@dataclass(frozen=True)
class Power:
    """An interpolated detection rate, with everything needed to distrust it."""

    f: float
    detection_rate: float
    ci_low: float
    ci_high: float
    informative: bool
    extrapolated: bool
    n_blocks: int
    cells_across: float
    basis: str

    def __str__(self) -> str:
        head = (f"f = {self.f:.3f} -> detection rate {self.detection_rate:.2f} "
                f"[{self.ci_low:.2f}, {self.ci_high:.2f}] at k = {self.n_blocks}")
        if abs(self.cells_across - CALIBRATED_CELLS_ACROSS) > 1.5:
            head += (f"\n  calibrated at {CALIBRATED_CELLS_ACROSS:g} cells across, "
                     f"asked for {self.cells_across:g}: the rate is not "
                     "transferable, see calibration_table('geometry').")
        if not self.informative:
            head += (f"\n  f is below the {INFORMATIVE_FLOOR:g} floor: a null here "
                     "says nothing about the hypothesis.")
        if self.extrapolated:
            head += "\n  f is outside the calibrated range; the rate is clamped."
        return head

    def as_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=None)
def calibration_table(axis: str = "f") -> pd.DataFrame:
    """The raw simulation output behind ``power_at``.

    ``axis="f"`` is the correlation-length sweep at five blocks; ``axis="blocks"``
    is the block-count sweep at the two highest-f levels. Read them directly
    rather than trusting an interpolation when your design is unusual.
    """
    names = {"f": "calibration_f.csv", "blocks": "calibration_blocks.csv",
             "geometry": "calibration_geometry.csv"}
    if axis not in names:
        raise ValueError(f"axis must be one of {sorted(names)}, got {axis!r}")
    with files("coarsegate.data").joinpath(names[axis]).open() as fh:
        return pd.read_csv(fh)


def power_at(f: float, *, n_blocks: int = 5,
             cells_across: float = CALIBRATED_CELLS_ACROSS) -> Power:
    """Detection rate at a measured variance-removed fraction.

    Linear interpolation over the shipped sweep. ``n_blocks`` is carried into
    the result and checked against the block-count table, but it does not move
    the rate: the sweep resolves f at k = 5, and the k axis was measured at only
    two f levels, which is not enough to interpolate a surface from.
    """
    if not np.isfinite(f):
        raise ValueError("f must be finite")
    tab = calibration_table("f").sort_values("f_mean")
    lo, hi = float(tab["f_mean"].iloc[0]), float(tab["f_mean"].iloc[-1])
    extrapolated = not (lo <= f <= hi)
    fc = float(np.clip(f, lo, hi))

    rate, ci_lo, ci_hi = (
        float(np.interp(fc, tab["f_mean"], tab[c]))
        for c in ("detection_rate", "det_lo", "det_hi")
    )
    basis = (f"{int(tab['n'].iloc[0])} simulated panels per level, "
             f"{len(tab)} levels, k = 5 blocks, n = 300 sites")
    if n_blocks != 5:
        basis += (f"; requested k = {n_blocks}, which the f sweep does not "
                  "resolve (see calibration_table('blocks'))")
    if abs(cells_across - CALIBRATED_CELLS_ACROSS) > 1.5:
        basis += (f"; measured at {CALIBRATED_CELLS_ACROSS:g} cells across, "
                  f"asked for {cells_across:g}, which the geometry sweep shows "
                  "moves the rate materially")
    return Power(f=float(f), detection_rate=rate, ci_low=ci_lo, ci_high=ci_hi,
                 informative=f >= INFORMATIVE_FLOOR, extrapolated=extrapolated,
                 n_blocks=n_blocks, cells_across=float(cells_across), basis=basis)
