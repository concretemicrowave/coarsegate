"""Block-average a predictor field onto a coarse grid."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def upscale(
    df: pd.DataFrame,
    features: list[str],
    *,
    cell_size: float,
    x: str = "x",
    y: str = "y",
    time: str | None = None,
) -> pd.DataFrame:
    """Replace each site's predictors with its coarse cell's mean.

    Averaging within (cell, time) rather than within cell alone keeps the
    temporal signal intact, so only the spatial detail is destroyed. That is the
    single thing a resolution comparison is allowed to vary: if the coarse arm
    also loses temporal detail, a difference between the two arms no longer
    isolates resolution.

    ``x``, ``y`` and ``cell_size`` must share units, and the coordinates must be
    projected. Averaging degrees gives cells whose ground area varies with
    latitude, which puts a spurious north-south gradient into ``f``.
    """
    _require_columns(df, [x, y] + list(features) + ([time] if time else []))
    if cell_size <= 0:
        raise ValueError(f"cell_size must be positive, got {cell_size}")

    out = df.copy()
    cell = (np.floor(out[x] / cell_size).astype("int64").astype(str) + "_"
            + np.floor(out[y] / cell_size).astype("int64").astype(str))
    by = [cell] if time is None else [cell, out[time]]
    out[features] = out.groupby(by, sort=False)[features].transform("mean")
    return out


def n_cells(df: pd.DataFrame, *, cell_size: float, x: str = "x", y: str = "y") -> int:
    """How many occupied coarse cells the sites fall into."""
    _require_columns(df, [x, y])
    cell = (np.floor(df[x] / cell_size).astype("int64").astype(str) + "_"
            + np.floor(df[y] / cell_size).astype("int64").astype(str))
    return int(cell.nunique())


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in the frame: {missing}")


def _warn_if_panel_without_time(df: pd.DataFrame, *, x: str, y: str,
                                time: str | None) -> None:
    """A panel measured without a time column inflates f. Say so, loudly.

    Repeated coordinates mean several observations per site. Averaging across
    them destroys the temporal signal along with the spatial detail, so the
    fraction removed counts variance the coarsening was never supposed to touch.
    """
    if time is not None:
        return
    n_sites = len(df.drop_duplicates([x, y]))
    if n_sites < len(df):
        warnings.warn(
            f"{len(df)} rows over {n_sites} distinct coordinates but no `time` "
            "column was given. On a panel this counts temporal variance as "
            "spatial and overstates the fraction removed. Pass time= to measure "
            "the spatial part alone.",
            UserWarning, stacklevel=3,
        )
