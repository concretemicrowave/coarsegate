"""How much spatial variance a coarsening actually removes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._upscale import upscale, _require_columns, _warn_if_panel_without_time


def variance_removed(
    df: pd.DataFrame,
    features: list[str],
    *,
    cell_size: float,
    x: str = "x",
    y: str = "y",
    time: str | None = None,
) -> pd.DataFrame:
    """Per feature, the fraction of spatial variance the coarsening destroys.

    Returns one row per feature with the spatial variance before and after
    block averaging and their ratio, sorted by the fraction removed.

    The reference point is the mean within each time slice, not the grand mean,
    so what is measured is variance *between sites* and interannual variation
    never enters it. With ``time=None`` the grand mean is used instead, which is
    correct for a single-slice frame and wrong for a panel: on a panel it counts
    temporal variance as spatial and *inflates* the fraction removed, which is
    the dangerous direction, since it makes an unanswerable comparison look
    answerable. Repeated coordinates with no ``time`` therefore raise a warning.

    A fraction near zero means the two predictor sets are nearly the same
    numbers. A comparison between them cannot come out either way, so its result
    is uninformative rather than negative, and that is worth being able to read
    off the data rather than argue about afterwards.
    """
    features = list(features)
    if not features:
        raise ValueError("no features given")
    _require_columns(df, features)

    _warn_if_panel_without_time(df, x=x, y=y, time=time)
    coarse = upscale(df, features, cell_size=cell_size, x=x, y=y, time=time)
    rows = []
    for f in features:
        ref = (df[f].mean() if time is None
               else df.groupby(time)[f].transform("mean"))
        var_fine = float(((df[f] - ref) ** 2).mean())
        var_coarse = float(((coarse[f] - ref) ** 2).mean())
        rows.append({
            "feature": f,
            "spatial_var_fine": var_fine,
            "spatial_var_coarse": var_coarse,
            "var_removed_frac": 1 - var_coarse / var_fine if var_fine > 0 else np.nan,
        })
    return (pd.DataFrame(rows)
            .sort_values("var_removed_frac", ascending=False)
            .reset_index(drop=True))


def correlation_retained(
    df: pd.DataFrame,
    features: list[str],
    *,
    cell_size: float,
    x: str = "x",
    y: str = "y",
    time: str | None = None,
) -> pd.DataFrame:
    """Per feature, the correlation between the fine and coarse arms.

    The companion to ``variance_removed`` and the more legible number of the
    two: a fraction removed of 0.12 is abstract, whereas r = 0.998 between the
    two arms says plainly that the models are being fed the same predictor.
    """
    features = list(features)
    _require_columns(df, features)
    coarse = upscale(df, features, cell_size=cell_size, x=x, y=y, time=time)
    rows = []
    for f in features:
        a, b = df[f].to_numpy(float), coarse[f].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        r = (np.corrcoef(a[ok], b[ok])[0, 1]
             if ok.sum() > 1 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan)
        rows.append({"feature": f, "r_fine_coarse": float(r)})
    return pd.DataFrame(rows).sort_values("r_fine_coarse").reset_index(drop=True)
