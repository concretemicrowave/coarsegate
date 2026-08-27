import numpy as np
import pandas as pd

from coarsegate import precondition_report


def _panel(spacing, n=6, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing)
    return pd.concat([
        pd.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "year": t,
                      "p": rng.normal(size=n * n), "q": rng.normal(size=n * n)})
        for t in (2020, 2021)
    ], ignore_index=True)


def test_a_coarsening_that_changes_nothing_is_reported_as_unanswerable():
    r = precondition_report(_panel(10_000), ["p", "q"], cell_size=1000,
                            x="x", y="y", time="year")
    assert r.f < 0.4 and not r.passes and r.verdict == "uninformative"
    assert "unanswerable" in str(r)
    assert r.n_cells == r.n_sites == 36


def test_a_coarsening_that_destroys_the_field_passes():
    r = precondition_report(_panel(1000), ["p", "q"], cell_size=100_000,
                            x="x", y="y", time="year")
    assert r.f > 0.4 and r.passes
    assert "unanswerable" not in str(r)
    assert r.n_cells == 1


def test_the_report_carries_the_per_feature_detail_not_just_the_summary():
    r = precondition_report(_panel(1000), ["p", "q"], cell_size=2000,
                            x="x", y="y", time="year")
    assert list(r.per_feature["feature"]) and len(r.per_feature) == 2
    assert r.f == r.per_feature["var_removed_frac"].median()
    assert len(r.correlations) == 2
