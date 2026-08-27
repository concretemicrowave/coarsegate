"""The precondition, run end to end and stated as a verdict."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ._upscale import n_cells
from .calibration import INFORMATIVE_FLOOR, Power, power_at
from .diagnostics import correlation_retained, variance_removed


@dataclass(frozen=True)
class Precondition:
    """Whether a resolution comparison at this design can answer its question."""

    f: float
    verdict: str
    power: Power
    n_cells: int
    n_sites: int
    cell_size: float
    per_feature: pd.DataFrame
    correlations: pd.DataFrame

    @property
    def passes(self) -> bool:
        return self.verdict == "informative"

    def __str__(self) -> str:
        med_r = float(self.correlations["r_fine_coarse"].median())
        lines = [
            f"coarsening {self.n_sites} sites to {self.n_cells} cells "
            f"of {self.cell_size:g} units",
            f"  spatial variance removed (median over "
            f"{len(self.per_feature)} features): f = {self.f:.3f}",
            f"  fine-coarse correlation (median):            r = {med_r:.3f}",
            f"  verdict: {self.verdict.upper()}",
            "",
            str(self.power),
        ]
        if not self.passes:
            lines += [
                "",
                "The two predictor sets are close to the same numbers, so a "
                "comparison between them",
                "cannot come out either way. Report this as unanswerable at this "
                "design, not as a null.",
            ]
        return "\n".join(lines)


def precondition_report(
    df: pd.DataFrame,
    features: list[str],
    *,
    cell_size: float,
    x: str = "x",
    y: str = "y",
    time: str | None = None,
    n_blocks: int = 5,
) -> Precondition:
    """Measure f, look up what it buys, and say whether the comparison is worth
    interpreting.

    Run this before fitting either model. The whole point of the diagnostic is
    that it needs no model: it is a property of the predictor field and the cell
    size, so it is available while the design can still be changed.

    ``f`` is summarised as the **median** over features rather than the mean, so
    one predictor that happens to be nearly flat in space cannot drag the
    verdict.
    """
    per_feature = variance_removed(df, features, cell_size=cell_size,
                                   x=x, y=y, time=time)
    corr = correlation_retained(df, features, cell_size=cell_size,
                                x=x, y=y, time=time)
    f = float(per_feature["var_removed_frac"].median())
    return Precondition(
        f=f,
        verdict="informative" if f >= INFORMATIVE_FLOOR else "uninformative",
        power=power_at(f, n_blocks=n_blocks),
        n_cells=n_cells(df, cell_size=cell_size, x=x, y=y),
        n_sites=int(len(df.drop_duplicates([x, y]))),
        cell_size=float(cell_size),
        per_feature=per_feature,
        correlations=corr,
    )
