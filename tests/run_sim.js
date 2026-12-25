// Reads schedules as JSON from standard input, runs docs/sim.js on them, prints JSON.
const Sim = require('../docs/sim.js');

const schedules = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const answers = schedules.map(({ ka, ke, volume, dose, every, count, end, missed, step }) => {
  const times = Sim.doseTimes(every, count, end, missed);
  const visit = Sim.visitTimes(times, end, step);
  const rk4 = Sim.simulate(ka, ke, dose, times, visit);
  const euler = Sim.simulate(ka, ke, dose, times, visit, Sim.eulerStep);
  return {
    times, visit, rk4, euler,
    exact: visit.map((t) => Sim.exact(t, ka, ke, dose, times)),
    summary: Sim.summarise(visit, rk4, times, ka, ke, volume, dose, every),
  };
});
console.log(JSON.stringify(answers));
