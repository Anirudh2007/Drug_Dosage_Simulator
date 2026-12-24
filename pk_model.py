"""One-compartment model of a medicine taken by mouth.

    gut --(ka)--> blood --(ke)--> gone

A state is a tuple of three amounts in mg: (gut, blood, gone).
docs/sim.js is the same model in JavaScript. tests/test_parity.py compares them.

For learning only. Not dosing advice.
"""

import math

STEP_HOURS = 0.05


def rates(state, ka, ke):
    """How fast each amount is changing, in mg per hour."""
    gut, blood, _ = state
    return (-ka * gut, ka * gut - ke * blood, ke * blood)


def move(state, slope, hours):
    """Follow a straight line with this slope for this many hours."""
    return tuple(amount + hours * rate for amount, rate in zip(state, slope))


def euler_step(state, hours, ka, ke):
    """Use only the slope at the start of the step."""
    return move(state, rates(state, ka, ke), hours)


def rk4_step(state, hours, ka, ke):
    """Look at the slope four times in one step and average them."""
    k1 = rates(state, ka, ke)
    k2 = rates(move(state, k1, hours / 2), ka, ke)
    k3 = rates(move(state, k2, hours / 2), ka, ke)
    k4 = rates(move(state, k3, hours), ka, ke)
    average = tuple((a + 2 * b + 2 * c + d) / 6 for a, b, c, d in zip(k1, k2, k3, k4))
    return move(state, average, hours)


def tidy(hours):
    """Round to 9 decimals, so 3 * 0.1 and 0.3 count as the same time."""
    return math.floor(hours * 1e9 + 0.5) / 1e9


def dose_times(every, count, end, missed=()):
    """Times of the doses that are taken before `end`.

    `missed` lists the doses that are skipped, counted from 1.
    """
    times = [tidy(i * every) for i in range(count) if i + 1 not in missed]
    return [t for t in times if t < end]


def simulate(ka, ke, dose, times, end, step=STEP_HOURS, method=rk4_step):
    """Step through time. Returns a list of times and a list of states.

    A dose can fall between two steps. So the dose times are added to the list
    of times to visit, and the step before a dose is made shorter to land on it.
    """
    grid = [tidy(i * step) for i in range(math.ceil(end / step))]
    visit = sorted(set(grid + list(times) + [tidy(end)]))
    due = set(times)

    state = (0.0, 0.0, 0.0)
    states = []
    now = 0.0
    for t in visit:
        if t > now:
            state = method(state, t - now, ka, ke)
            now = t
        if t in due:
            state = (state[0] + dose, state[1], state[2])
        states.append(state)
    return visit, states


def one_dose_exact(t, ka, ke, dose):
    """The textbook formula: the state t hours after a single dose."""
    if t < 0:
        return (0.0, 0.0, 0.0)
    gut = dose * math.exp(-ka * t)
    if abs(ka - ke) < 1e-6 * ka:
        # The usual formula divides by ka - ke. This is its limit when they are equal.
        blood = dose * ka * t * math.exp(-ka * t)
    else:
        blood = dose * ka / (ka - ke) * (math.exp(-ke * t) - math.exp(-ka * t))
    return (gut, blood, dose - gut - blood)


def exact(t, ka, ke, dose, times):
    """Doses do not affect each other in this model, so add up one curve per dose."""
    parts = [one_dose_exact(t - taken, ka, ke, dose) for taken in times]
    return tuple(sum(amounts) for amounts in zip(*parts)) if parts else (0.0, 0.0, 0.0)


def steady_level(since_dose, ka, ke, volume, dose, every):
    """Level `since_dose` hours after a dose, if doses had been going on forever."""
    slow = math.exp(-ke * since_dose) / (1 - math.exp(-ke * every))
    fast = math.exp(-ka * since_dose) / (1 - math.exp(-ka * every))
    return dose / volume * ka / (ka - ke) * (slow - fast)


def summarise(visit, states, times, ka, ke, volume, dose, every):
    """The numbers shown next to the chart. Levels are in mg per litre."""
    levels = [blood / volume for _, blood, _ in states]
    highest = max(levels)
    result = {"highest": highest, "highest_at": visit[levels.index(highest)],
              "before_last": None, "steady_share": None}
    if len(times) > 1:
        # A dose lands in the gut first, so the blood level at that moment
        # is still the level from just before the dose.
        before_last = levels[visit.index(times[-1])]
        settled = steady_level(every, ka, ke, volume, dose, every)
        result["before_last"] = before_last
        result["steady_share"] = before_last / settled
    return result
