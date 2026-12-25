import math

import numpy as np
import pytest

import pk_model as pk

KA, KE, VOLUME, DOSE = 1.55, 0.08, 33.0, 315.0


# 2.01 and 7.137 hours do not fall on a 0.05-hour step.
@pytest.mark.parametrize("every, count, missed", [
    (8, 1, []), (8, 6, []), (8, 6, [3]), (8, 6, [1, 4, 5]), (2.01, 10, []), (7.137, 9, [2, 9])])
def test_rk4_matches_the_exact_formula(every, count, missed):
    times = pk.dose_times(every, count, 72, missed)
    visit, states = pk.simulate(KA, KE, DOSE, times, 72)
    formula = [pk.exact(t, KA, KE, DOSE, times) for t in visit]
    np.testing.assert_allclose(states, formula, atol=1e-3)  # mg, out of 315 mg a dose


@pytest.mark.parametrize("method, order", [(pk.rk4_step, 4), (pk.euler_step, 1)])
def test_error_shrinks_at_the_expected_rate(method, order):
    # Halving the step should divide the error by 2 to the power of the order.
    errors = []
    for step in (0.1, 0.05):
        visit, states = pk.simulate(KA, KE, DOSE, [0.0, 2.01], 12, step, method)
        errors.append(max(abs(s[1] - pk.exact(t, KA, KE, DOSE, [0.0, 2.01])[1])
                          for t, s in zip(visit, states)))
    assert math.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.15)


@pytest.mark.parametrize("method", [pk.rk4_step, pk.euler_step])
def test_nothing_is_lost(method):
    times = pk.dose_times(7.137, 6, 72, missed=[3])
    visit, states = pk.simulate(KA, KE, DOSE, times, 72, method=method)
    given = [DOSE * sum(taken <= t for taken in times) for t in visit]
    np.testing.assert_allclose(np.sum(states, axis=1), given, atol=1e-9)


def test_many_doses_reach_the_steady_level():
    every = 8
    times = pk.dose_times(every, 40, 320)
    visit, states = pk.simulate(KA, KE, DOSE, times, 320)
    for since in (0, 1, 2.5, 6):
        level = states[visit.index(times[-1] + since)][1] / VOLUME
        assert level == pytest.approx(pk.steady_level(since, KA, KE, VOLUME, DOSE, every), abs=1e-4)
    summary = pk.summarise(visit, states, times, KA, KE, VOLUME, DOSE, every)
    assert summary["steady_share"] == pytest.approx(1, abs=1e-4)


def test_steady_share_is_right_after_a_few_doses():
    # After n full intervals the slow part has covered 1 - exp(-ke * n * every).
    times = pk.dose_times(12, 3, 48)
    visit, states = pk.simulate(KA, KE, DOSE, times, 48)
    summary = pk.summarise(visit, states, times, KA, KE, VOLUME, DOSE, 12)
    assert summary["steady_share"] == pytest.approx(1 - math.exp(-KE * 24), abs=1e-4)


def test_a_missed_dose_changes_nothing_before_it():
    full = pk.simulate(KA, KE, DOSE, pk.dose_times(8, 6, 72), 72)
    missed = pk.simulate(KA, KE, DOSE, pk.dose_times(8, 6, 72, missed=[3]), 72)
    at = full[0].index(16)
    assert missed[1][:at] == full[1][:at]
    assert missed[1][at + 40][1] < full[1][at + 40][1]


def test_several_doses_can_be_skipped():
    assert pk.dose_times(8, 6, 72, missed=[1, 4]) == [8, 16, 32, 40]
    assert pk.dose_times(8, 2, 72, missed=[1, 2]) == []
    visit, states = pk.simulate(KA, KE, DOSE, [], 72)
    assert max(max(state) for state in states) == 0
    assert pk.summarise(visit, states, [], KA, KE, VOLUME, DOSE, 8)["highest"] == 0


def test_doses_at_or_after_the_end_are_left_out():
    assert pk.dose_times(8, 6, 24) == [0, 8, 16]


def test_equal_rates_do_not_divide_by_zero():
    near = pk.one_dose_exact(3, 0.5, 0.5001, 100)[1]
    assert pk.one_dose_exact(3, 0.5, 0.5, 100)[1] == pytest.approx(near, rel=1e-3)


def test_summary_of_one_dose():
    visit, states = pk.simulate(KA, KE, DOSE, [0.0], 24)
    summary = pk.summarise(visit, states, [0.0], KA, KE, VOLUME, DOSE, 8)
    # The peak of one dose has its own formula: ln(ka / ke) / (ka - ke).
    assert summary["highest_at"] == pytest.approx(math.log(KA / KE) / (KA - KE), abs=0.05)
    assert summary["before_last"] is None and summary["steady_share"] is None
