// The second chart: RK4 and Euler against the exact formula, for one dose.

const STEPS = [1, 0.5, 0.25, 0.125, 0.0625];
const CHECK_HOURS = 12;

const stepRuns = STEPS.map((step) => {
  const { ka, ke, volume } = PARAMS.together;
  const dose = PARAMS.average_dose_mg;
  const exact = (t) => Sim.oneDoseExact(t, ka, ke, dose)[1] / volume;
  const run = (method) => {
    const visit = Sim.visitTimes([0], CHECK_HOURS, step);
    const levels = Sim.simulate(ka, ke, dose, [0], visit, method).map((state) => state[1] / volume);
    return { visit, levels, error: Math.max(...levels.map((level, i) => Math.abs(level - exact(visit[i])))) };
  };
  return { step, exact, rk4: run(Sim.rk4Step), euler: run(Sim.eulerStep) };
});

// The errors differ hugely in size, so show two significant digits of each.
const showError = (error) => error.toLocaleString('en', { minimumSignificantDigits: 2, maximumSignificantDigits: 2 });

function chosenRun() {
  // The slider runs from the smallest step on the left to the largest on the right.
  return stepRuns[STEPS.length - 1 - Number($('step').value)];
}

function drawSteps() {
  const { exact, rk4, euler } = chosenRun();
  const svg = $('step-chart');
  const top = 20;
  const scale = drawAxes(svg, CHECK_HOURS, top, 2, 36);
  const times = Array.from({ length: 241 }, (_, i) => i / 20);
  drawLine(svg, 'euler', euler.visit, euler.levels, scale);
  drawLine(svg, 'rk4', rk4.visit, rk4.levels, scale);
  drawLine(svg, 'exact', times, times.map(exact), scale);
  // Dots show where the steps land. With tiny steps they would hide the lines.
  if (rk4.visit.length > 25) return;
  euler.visit.forEach((t, i) => addShape(svg, 'rect', {
    class: 'euler-dot', x: scale.x(t) - 5, y: scale.y(euler.levels[i]) - 5, width: 10, height: 10 }));
  rk4.visit.forEach((t, i) => addShape(svg, 'circle', { cx: scale.x(t), cy: scale.y(rk4.levels[i]), r: 5 }));
}

function updateSteps() {
  const { step, rk4, euler } = chosenRun();
  const minutes = `${step * 60} minutes`;
  $('step-out').textContent = minutes;
  $('step').setAttribute('aria-valuetext', minutes);
  $('step-text').textContent = `With steps of ${minutes}, RK4 is wrong by at most ${showError(rk4.error)} mg/L and Euler by ${showError(euler.error)} mg/L.`;
  const smaller = (name, i) => (i === 0 ? '' : `${(stepRuns[i - 1][name].error / stepRuns[i][name].error).toFixed(1)}×`);
  fillTable('step-rows', stepRuns.map((run, i) => [
    `${run.step * 60} min`, showError(run.rk4.error), smaller('rk4', i), showError(run.euler.error), smaller('euler', i)]));
  $('step-rows').rows[STEPS.indexOf(step)].className = 'chosen';
  drawSteps();
}

$('step').addEventListener('input', updateSteps);
$('step').addEventListener('change', () => { $('live').textContent = $('step-text').textContent; });
updateSteps();
new ResizeObserver(drawSteps).observe($('step-chart'));
