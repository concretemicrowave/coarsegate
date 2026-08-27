import numpy as np
import pandas as pd
import pytest

from coarsegate import (correlation_retained, n_cells, upscale,
                        variance_removed)


@pytest.fixture
def panel():
    """Nine sites on a 3x3 grid at 1 km spacing, three time slices."""
    rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.arange(3) * 1000.0, np.arange(3) * 1000.0)
    rows = []
    for t in (2020, 2021, 2022):
        rows.append(pd.DataFrame({
            "x": xs.ravel(), "y": ys.ravel(), "year": t,
            "a": rng.normal(size=9) + t,      # a different mean per year
            "b": rng.normal(size=9) * 5,
        }))
    return pd.concat(rows, ignore_index=True)


def test_upscale_preserves_the_mean_within_each_time_slice(panel):
    coarse = upscale(panel, ["a", "b"], cell_size=5000, x="x", y="y", time="year")
    for col in ("a", "b"):
        pd.testing.assert_series_equal(
            panel.groupby("year")[col].mean(),
            coarse.groupby("year")[col].mean(),
        )


def test_upscale_leaves_other_columns_alone(panel):
    coarse = upscale(panel, ["a"], cell_size=5000, x="x", y="y", time="year")
    pd.testing.assert_series_equal(panel["b"], coarse["b"])
    assert "_cell" not in coarse.columns


def test_nothing_removed_when_every_site_owns_its_cell(panel):
    v = variance_removed(panel, ["a", "b"], cell_size=500,
                         x="x", y="y", time="year")
    assert n_cells(panel, cell_size=500) == 9
    assert v["var_removed_frac"].abs().max() < 1e-12


def test_everything_removed_when_one_cell_holds_them_all(panel):
    v = variance_removed(panel, ["a", "b"], cell_size=1e6,
                         x="x", y="y", time="year")
    assert n_cells(panel, cell_size=1e6) == 1
    assert np.allclose(v["var_removed_frac"], 1.0)


def test_f_rises_with_cell_size(panel):
    fs = [variance_removed(panel, ["a", "b"], cell_size=c,
                           x="x", y="y", time="year")["var_removed_frac"].median()
          for c in (500, 1500, 1e6)]
    assert fs[0] < fs[1] < fs[2]


def test_dropping_time_on_a_panel_inflates_f_in_the_dangerous_direction(panel):
    """Without `time`, the coarse arm loses the interannual signal too, so the
    fraction removed counts variance the coarsening should never have touched.
    It comes out HIGHER, which makes an unanswerable design look answerable."""
    with_time = variance_removed(panel, ["a"], cell_size=1500,
                                 x="x", y="y", time="year")
    with pytest.warns(UserWarning, match="overstates"):
        without = variance_removed(panel, ["a"], cell_size=1500, x="x", y="y")
    assert without["spatial_var_fine"][0] > with_time["spatial_var_fine"][0]
    assert without["var_removed_frac"][0] > with_time["var_removed_frac"][0]


def test_a_single_time_slice_needs_no_time_column_and_warns_about_nothing(panel):
    import warnings
    one = panel[panel["year"] == 2020]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = variance_removed(one, ["a"], cell_size=1500, x="x", y="y")
    assert 0.0 <= v["var_removed_frac"][0] <= 1.0


def test_correlation_is_one_when_nothing_is_removed(panel):
    c = correlation_retained(panel, ["a", "b"], cell_size=500,
                             x="x", y="y", time="year")
    assert np.allclose(c["r_fine_coarse"], 1.0)


def test_constant_feature_gives_nan_not_a_divide_by_zero(panel):
    panel = panel.assign(flat=1.0)
    v = variance_removed(panel, ["flat"], cell_size=1500,
                         x="x", y="y", time="year")
    assert np.isnan(v["var_removed_frac"][0])


@pytest.mark.parametrize("kwargs, exc", [
    (dict(features=["a"], cell_size=0), ValueError),
    (dict(features=["a"], cell_size=-1), ValueError),
    (dict(features=[], cell_size=1000), ValueError),
    (dict(features=["nope"], cell_size=1000), KeyError),
])
def test_bad_input_is_refused(panel, kwargs, exc):
    with pytest.raises(exc):
        variance_removed(panel, x="x", y="y", time="year", **kwargs)


def test_missing_coordinate_column_is_refused(panel):
    with pytest.raises(KeyError):
        variance_removed(panel, ["a"], cell_size=1000, x="easting", y="y")
