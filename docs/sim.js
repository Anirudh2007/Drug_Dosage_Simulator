// One-compartment model of a medicine taken by mouth: gut -> blood -> gone.
// The same model as pk_model.py. tests/test_parity.py checks that they agree.
// A state is [gut, blood, gone], in mg.

const Sim = (() => {
  const STEP_HOURS = 0.05;

  // How fast each amount is changing, in mg per hour.
  const rates = ([gut, blood], ka, ke) => [-ka * gut, ka * gut - ke * blood, ke * blood];

  // Follow a straight line with this slope for this many hours.
  const move = (state, slope, hours) => state.map((amount, i) => amount + hours * slope[i]);

  // Euler uses only the slope at the start of the step.
  const eulerStep = (state, hours, ka, ke) => move(state, rates(state, ka, ke), hours);

  // RK4 looks at the slope four times in one step and averages them.
  // It is written out in plain numbers, because lists made the page slow on phones.
  // g, b and x are the slopes for gut, blood and gone.
  function rk4Step([gut, blood, gone], h, ka, ke) {
    const g1 = -ka * gut;
    const x1 = ke * blood;
    const b1 = -g1 - x1;

    const g2 = -ka * (gut + h / 2 * g1);
    const x2 = ke * (blood + h / 2 * b1);
    const b2 = -g2 - x2;

    const g3 = -ka * (gut + h / 2 * g2);
    const x3 = ke * (blood + h / 2 * b2);
    const b3 = -g3 - x3;

    const g4 = -ka * (gut + h * g3);
    const x4 = ke * (blood + h * b3);
    const b4 = -g4 - x4;

    return [
      gut + h / 6 * (g1 + 2 * g2 + 2 * g3 + g4),
      blood + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4),
      gone + h / 6 * (x1 + 2 * x2 + 2 * x3 + x4),
    ];
  }

  // Round to 9 decimals, so 3 * 0.1 and 0.3 count as the same time.
  const tidy = (hours) => Math.floor(hours * 1e9 + 0.5) / 1e9;

  // Times of the doses that are taken before `end`. `missed` lists the doses
  // that are skipped, counted from 1.
  function doseTimes(every, count, end, missed = []) {
    const times = [];
    for (let i = 0; i < count; i++) {
      if (!missed.includes(i + 1) && tidy(i * every) < end) times.push(tidy(i * every));
    }
    return times;
  }

  // A dose can fall between two steps. So the dose times are added to the list
  // of times to visit, and the step before a dose is made shorter to land on it.
  function visitTimes(times, end, step = STEP_HOURS) {
    const grid = Array.from({ length: Math.ceil(end / step) }, (_, i) => tidy(i * step));
    return [...new Set([...grid, ...times, tidy(end)])].sort((a, b) => a - b);
  }

  // Step through the times in `visit` and return the state at each one.
  function simulate(ka, ke, dose, times, visit, method = rk4Step) {
    const due = new Set(times);

    let state = [0, 0, 0];
    let now = 0;
    const states = [];
    for (const t of visit) {
      if (t > now) {
        state = method(state, t - now, ka, ke);
        now = t;
      }
      if (due.has(t)) state = [state[0] + dose, state[1], state[2]];
      states.push(state);
    }
    return states;
  }

  // The textbook formula: the state t hours after a single dose.
  function oneDoseExact(t, ka, ke, dose) {
    if (t < 0) return [0, 0, 0];
    const gut = dose * Math.exp(-ka * t);
    // The usual formula divides by ka - ke. The first line is its limit when they are equal.
    const blood = Math.abs(ka - ke) < 1e-6 * ka
      ? dose * ka * t * Math.exp(-ka * t)
      : dose * ka / (ka - ke) * (Math.exp(-ke * t) - Math.exp(-ka * t));
    return [gut, blood, dose - gut - blood];
  }

  // Doses do not affect each other in this model, so add up one curve per dose.
  function exact(t, ka, ke, dose, times) {
    const total = [0, 0, 0];
    for (const taken of times) {
      oneDoseExact(t - taken, ka, ke, dose).forEach((amount, i) => { total[i] += amount; });
    }
    return total;
  }

  // Level `sinceDose` hours after a dose, if doses had been going on forever.
  function steadyLevel(sinceDose, ka, ke, volume, dose, every) {
    const slow = Math.exp(-ke * sinceDose) / (1 - Math.exp(-ke * every));
    const fast = Math.exp(-ka * sinceDose) / (1 - Math.exp(-ka * every));
    return dose / volume * ka / (ka - ke) * (slow - fast);
  }

  // The numbers shown next to the chart. Levels are in mg per litre.
  function summarise(visit, states, times, ka, ke, volume, dose, every) {
    const levels = states.map((state) => state[1] / volume);
    const highest = Math.max(...levels);
    const result = { highest, highest_at: visit[levels.indexOf(highest)], before_last: null, steady_share: null };
    if (times.length > 1) {
      // A dose lands in the gut first, so the blood level at that moment
      // is still the level from just before the dose.
      result.before_last = levels[visit.indexOf(times[times.length - 1])];
      result.steady_share = result.before_last / steadyLevel(every, ka, ke, volume, dose, every);
    }
    return result;
  }

  return { STEP_HOURS, rk4Step, eulerStep, doseTimes, visitTimes, simulate, oneDoseExact, exact, steadyLevel, summarise };
})();

// Lets Node load this file for the tests. Browsers skip it.
if (typeof module !== 'undefined') module.exports = Sim;
