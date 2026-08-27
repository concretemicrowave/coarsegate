import numpy as np
import pytest

from coarsegate import INFORMATIVE_FLOOR, calibration_table, power_at


def test_both_tables_ship_and_carry_their_provenance():
    f = calibration_table("f")
    assert len(f) == 8 and (f["n"] == 100).all() and (f["n_blocks"] == 5).all()
    b = calibration_table("blocks")
    assert set(b["n_blocks"]) == {5, 10, 20}


def test_unknown_axis_is_refused():
    with pytest.raises(ValueError):
        calibration_table("elevation")


def test_detection_rises_with_f_across_the_informative_range():
    f = calibration_table("f").sort_values("f_mean")
    high = f[f["f_mean"] >= INFORMATIVE_FLOOR]["detection_rate"].tolist()
    assert all(b > a for a, b in zip(high, high[1:]))


def test_the_low_f_end_is_not_monotone_which_is_why_there_is_a_floor():
    """A rate at low f is bootstrap noise, not power. If this ever becomes
    monotone the floor's justification has changed and the docs must follow."""
    f = calibration_table("f").sort_values("f_mean")
    low = f[f["f_mean"] < INFORMATIVE_FLOOR]["detection_rate"].tolist()
    assert not all(b > a for a, b in zip(low, low[1:]))


def test_power_at_interpolates_between_measured_levels():
    f = calibration_table("f").sort_values("f_mean")
    lo, hi = f.iloc[-2], f.iloc[-1]
    mid = power_at((lo["f_mean"] + hi["f_mean"]) / 2)
    assert lo["detection_rate"] < mid.detection_rate < hi["detection_rate"]
    assert not mid.extrapolated and mid.informative


def test_power_at_reproduces_a_measured_level_exactly():
    row = calibration_table("f").iloc[0]
    p = power_at(float(row["f_mean"]))
    assert p.detection_rate == pytest.approx(row["detection_rate"])


def test_the_two_extents_from_the_paper_land_either_side_of_the_floor():
    surrey, transect = power_at(0.123), power_at(0.484)
    assert not surrey.informative
    assert transect.informative
    assert "floor" in str(surrey) and "floor" not in str(transect)


@pytest.mark.parametrize("f", [0.0, 1.0])
def test_outside_the_calibrated_range_the_rate_is_clamped_and_says_so(f):
    p = power_at(f)
    assert p.extrapolated and "clamped" in str(p)
    assert 0.0 <= p.detection_rate <= 1.0


def test_a_block_count_the_sweep_cannot_resolve_is_declared_not_silently_used():
    p = power_at(0.7, n_blocks=20)
    assert p.n_blocks == 20
    assert "does not" in p.basis
    assert p.detection_rate == power_at(0.7).detection_rate


def test_non_finite_f_is_refused():
    with pytest.raises(ValueError):
        power_at(np.nan)
