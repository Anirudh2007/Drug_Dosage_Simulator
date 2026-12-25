// The simulator: reads the controls, runs the model, draws the chart and the pack.
// motion.js moves time and the capsule.

const $ = (id) => document.getElementById(id);
const oneDecimal = (value) => value.toFixed(1);

const SLIDER_ROOM = 76;   // space under the plot for the dose marks, the time slider and the hours
const SLIDER_MIDDLE = 36; // how far the slider's centre is below the plot. style.css uses the same number
const MOST_DOSES = 12;
const FULL_STOMACH = 1.5; // average doses. The largest single dose fills the stomach
const SAMPLES = 240;      // points per curve while one curve turns into the next

let count = 6;              // doses in the pack
const skipped = new Set();  // doses the visitor skips, counted from 1. Kept when the pack gets shorter
let now = {};               // what the model says for the current settings

function runModel(person, dose, times, every, visit) {
  const { ka, ke, volume } = person;
  const states = Sim.simulate(ka, ke, dose, times, visit);
  return {
    states,
    levels: states.map((state) => state[1] / volume),
    summary: Sim.summarise(visit, states, times, ka, ke, volume, dose, every),
  };
}

// Run the model for the current controls and show the result.
function update() {
  const before = now.scale && Motion.shownShapes();
  const size = Number($('size').value);
  const every = Number($('every').value);
  const end = Number($('hours').value);
  const missed = [...skipped].filter((dose) => dose <= count).sort((a, b) => a - b);
  const dose = size * PARAMS.average_dose_mg;
  const times = Sim.doseTimes(every, count, end, missed);
  const visit = Sim.visitTimes(Sim.doseTimes(every, count, end), end);  // the same for all runs, so build it once
  const together = runModel(PARAMS.together, dose, times, every, visit);
  const people = PARAMS.people.map((person) => runModel(person, dose, times, every, visit));
  const ghost = missed.length ? runModel(PARAMS.together, dose, Sim.doseTimes(every, count, end), every, visit) : null;
  now = { size, every, end, missed, dose, times, visit, together, people, ghost };

  $('size-out').textContent = `${size} × study average`;
  $('size').setAttribute('aria-valuetext', `${size} times the study's average dose`);
  $('every-out').textContent = every;
  $('hours-out').textContent = end;
  $('people-key').hidden = !$('people').checked;
  $('ghost-key').hidden = ghost === null;
  $('cursor').max = end;

  drawPack();
  showNote();
  placeArrow();
  showSummary();
  showDoseRows();
  drawChart();
  Motion.changed(before);
}

// ---------- The blister pack ----------

const FOIL_TURNS = ['', 'translate(84) scale(-1 1)', 'translate(0 112) scale(1 -1)', 'translate(84 112) scale(-1 -1)'];

function drawPack() {
  const pack = $('pack');
  pack.querySelectorAll('.waiting').forEach((cell) => cell.remove());
  while (pack.querySelectorAll('.cell').length > count) $('ends').previousElementSibling.remove();
  while (pack.querySelectorAll('.cell').length < count) $('ends').before(newCell(pack.querySelectorAll('.cell').length + 1));
  pack.querySelectorAll('.cell').forEach((cell, i) => {
    const hour = i * now.every;
    const isSkipped = skipped.has(i + 1);
    cell.setAttribute('aria-pressed', isSkipped);
    cell.setAttribute('aria-label', isSkipped ? `Dose ${i + 1}, ${hour} h, skipped` : `Skip dose ${i + 1}, ${hour} h`);
    cell.querySelector('.label').textContent = isSkipped ? 'skipped' : `${hour} h`;
  });
  $('more').disabled = count === MOST_DOSES;
  $('fewer').disabled = count === 1;
  pack.style.setProperty('--parts', count + 1);  // the cells and the end with the two buttons
}

function newCell(number) {
  const cell = document.createElement('button');
  cell.type = 'button';
  cell.className = 'cell';
  // Each cell turns the same piece of foil another way, and its capsule lies a little differently.
  cell.innerHTML = `<svg viewBox="0 0 84 112" aria-hidden="true">
    <use href="#foil" transform="${FOIL_TURNS[number % 4]}"/><use href="#dome"/><use class="torn" href="#torn"/>
    <g class="pill" transform="rotate(${[4, -5, 2, -3, 6][number % 5]} 42 56)"><use href="#capsule"/></g>
    <use href="#gloss"/><use class="dent" href="#dent"/></svg><span class="label"></span>`;
  cell.addEventListener('click', () => {
    if (!skipped.delete(number)) skipped.add(number);
    update();
    announce();
  });
  return cell;
}

// The handwritten line under the pack: first an invitation, then what the skip changed.
function showNote() {
  const { missed, end, visit, together, ghost, times } = now;
  $('arrow').style.display = missed.length ? 'none' : '';
  $('pack').classList.toggle('invites', missed.length === 0);
  if (missed.length === 0) {
    $('note').textContent = 'Skip a dose. See what happens.';
    return;
  }
  const instead = (a, b) => `${oneDecimal(a)} instead of ${oneDecimal(b)}`;
  const last = visit.indexOf(times[times.length - 1]);
  if (times.length > 1 && oneDecimal(together.levels[last]) !== oneDecimal(ghost.levels[last])) {
    $('note').textContent = `${instead(together.levels[last], ghost.levels[last])} before the last dose.`;
    return;
  }
  // Nothing changed before the last dose, so name the moment with the biggest gap.
  const gaps = ghost.levels.map((level, i) => level - together.levels[i]);
  const i = gaps.indexOf(Math.max(...gaps));
  $('note').textContent = gaps[i] < 0.05 ? `No change by hour ${end}.`
    : `${instead(together.levels[i], ghost.levels[i])} at hour ${oneDecimal(visit[i])}.`;
}

// The arrow points at the dented capsule, the fourth one. The words stand beside
// the arrow, or under it when there is no room.
function placeArrow() {
  const cell = document.querySelectorAll('.cell')[Math.min(3, count - 1)];
  const at = cell.offsetLeft + cell.offsetWidth / 2;
  const note = $('note');
  const space = note.parentElement.offsetWidth - note.offsetWidth;
  const beside = space > at + 20;
  $('arrow').style.left = `${at - 9}px`;
  note.parentElement.classList.toggle('under', !beside && now.missed.length === 0);
  note.style.left = now.missed.length ? 0 : `${beside ? at + 20 : Math.max(Math.min(at - note.offsetWidth / 2, space), 0)}px`;
}

// ---------- Text ----------

function showSummary() {
  const { together, people, times, size, every, end, missed } = now;
  const { highest, highest_at, before_last, steady_share } = together.summary;
  const amount = `at ${size === 1 ? '' : `${size} times `}the study's average`;
  const leftOut = count - missed.length - times.length;
  const list = missed.length > 1 ? `doses ${missed.slice(0, -1).join(', ')} and ${missed[missed.length - 1]}` : `dose ${missed[0]}`;
  const parts = [(times.length === 1 ? `1 dose, ${amount}` : `${times.length} doses, each ${amount}`)
    + (count > 1 ? `, ${every} hours apart` : '')
    + (missed.length ? `, with ${list} skipped.` : '.')];
  if (leftOut > 0) parts.push(`${leftOut} more would not fit before hour ${end}, so ${leftOut === 1 ? 'it is' : 'they are'} left out.`);
  if (times.length) parts.push(`The level is highest at hour ${oneDecimal(highest_at)}, at ${oneDecimal(highest)} mg/L.`);
  if (before_last !== null) parts.push(`Just before the last dose it is ${oneDecimal(before_last)} mg/L, ${Math.round(steady_share * 100)}% of the steady level of ${oneDecimal(before_last / steady_share)}.`);
  if (missed.length) parts.push(`Skipping changes this: ${$('note').textContent}`);
  if ($('people').checked && times.length) {
    const peaks = people.map((person) => person.summary.highest);
    parts.push(`With the same doses, the highest level runs from ${oneDecimal(Math.min(...peaks))} to ${oneDecimal(Math.max(...peaks))} mg/L across the 12 people.`);
  }
  $('summary').textContent = parts.join(' ');
}

// Tell screen readers once a control is released, not at every step of a drag.
const announce = () => { $('live').textContent = $('summary').textContent; };

function fillTable(id, rows) {
  $(id).replaceChildren(...rows.map((cells) => {
    const row = document.createElement('tr');
    cells.forEach((cell) => { row.insertCell().textContent = cell; });
    return row;
  }));
}

function showDoseRows() {
  const { visit, together: { levels } } = now;
  // Count from the time, so a skipped dose leaves a gap in the numbers.
  fillTable('dose-rows', now.times.map((t, i) => {
    const next = now.times[i + 1] ?? now.end;
    const after = levels.slice(visit.indexOf(t), visit.indexOf(next) + 1);
    return [Math.round(t / now.every) + 1, t, oneDecimal(levels[visit.indexOf(t)]), oneDecimal(Math.max(...after))];
  }));
}

// ---------- The chart ----------

function drawChart() {
  const svg = $('chart');
  const { visit, together, people, ghost, end, every, times, missed } = now;
  const shown = $('people').checked ? people : [];
  // The steady level can be higher than any curve on the chart, and it needs to fit too.
  const { before_last, steady_share } = together.summary;
  const steady = before_last === null ? 0 : before_last / steady_share;
  const runs = [together, ...shown, ...(ghost ? [ghost] : [])];
  const top = roundTop(Math.max(steady, ...runs.map((run) => run.summary.highest)));
  const scale = drawAxes(svg, end, top, end <= 72 ? 12 : 24, SLIDER_ROOM);
  Object.assign(now, { scale, top });

  // The area under the curve is a liquid: pale where time has not come yet,
  // full red up to the time line. `edge` is the moving front between them.
  const clip = addShape(addShape(svg, 'defs', {}), 'clipPath', { id: 'so-far' });
  now.edge = addShape(clip, 'path', {});
  now.pool = addShape(svg, 'path', { class: 'liquid later' });
  now.liquid = addShape(svg, 'path', { class: 'liquid', 'clip-path': 'url(#so-far)' });
  now.thin = shown.map(() => addShape(svg, 'path', { class: 'person' }));
  if (ghost) drawLine(svg, 'ghost', visit, ghost.levels, scale);
  now.main = addShape(svg, 'path', { class: 'main' });
  now.runs = [together, ...shown];

  // A filled triangle under the axis for each dose, an empty one for a skipped dose.
  const floor = scale.y(0) + 4;
  const mark = (t, name) => addShape(svg, 'path', { class: name, d: `M${scale.x(t)} ${floor}l5 8h-10z` });
  times.forEach((t) => mark(t, 'dose'));
  missed.map((dose) => (dose - 1) * every).filter((t) => t < end).forEach((t) => mark(t, 'dose missed'));

  now.line = addShape(svg, 'line', { class: 'now', y1: scale.y(top), y2: scale.y(0) + SLIDER_MIDDLE });
  now.notes = addShape(svg, 'g', {});
  if (times.length) labelCurve(now.notes, scale);
  now.dot = addShape(svg, 'circle', { r: 7 });
}

// Put curves on the chart: the shared one with the liquid under it, then the 12 people.
function setCurves([main, ...rest]) {
  const { x, y } = now.scale;
  const area = `${main}L${x(now.end)} ${y(0)}L${x(0)} ${y(0)}Z`;
  now.main.setAttribute('d', main);
  now.pool.setAttribute('d', area);
  now.liquid.setAttribute('d', area);
  rest.forEach((d, i) => now.thin[i].setAttribute('d', d));
}

const exactCurves = () => now.runs.map((run) => linePath(now.visit, run.levels, now.scale));

// Write the highest level, the level before the last dose and the steady level
// on the chart, next to the points they describe.
function labelCurve(svg, { x, y }) {
  const { highest, highest_at, before_last, steady_share } = now.together.summary;
  const { end, times } = now;
  const ring = (t, level) => addShape(svg, 'circle', { class: 'ring', cx: x(t), cy: y(level), r: 4 });
  const note = (id, text, place) => addShape(svg, 'text', { id, class: 'note', ...place }, text);

  ring(highest_at, highest);
  const top = note('note-highest', `Highest ${oneDecimal(highest)}`, { x: x(highest_at), y: y(highest) - 12, 'text-anchor': 'middle' });
  // A centred label could stick out at either side, so keep it inside the plot.
  const half = top.getBBox().width / 2;
  top.setAttribute('x', Math.min(Math.max(x(highest_at), x(0) + half), x(end) - half));
  if (before_last === null) return;

  const last = times[times.length - 1];
  // This label stands at the foot of the plot, where the curves leave room.
  addShape(svg, 'line', { class: 'leader', x1: x(last), x2: x(last), y1: y(before_last), y2: y(0) });
  ring(last, before_last);
  const words = x(end) < 400 ? 'Before last' : 'Before last dose';
  const foot = note('note-before', `${words} ${oneDecimal(before_last)}`, { x: x(last) + 8, y: y(0) - 8 });
  if (x(last) + 8 + foot.getBBox().width > x(end)) {
    foot.setAttribute('x', x(last) - 8);
    foot.setAttribute('text-anchor', 'end');
  }

  const steady = before_last / steady_share;
  addShape(svg, 'line', { class: 'steady', x1: x(0), x2: x(end), y1: y(steady), y2: y(steady) });
  const settle = note('note-steady', `Steady ${oneDecimal(steady)}`, {});
  // Try above the line, then under it, then the left end, until no other label is in the way.
  const places = [[x(end), -8, 'end'], [x(end), 20, 'end'], [x(0) + 4, -8, 'start']];
  for (const [left, down, anchor] of places) {
    settle.setAttribute('x', left);
    settle.setAttribute('y', y(steady) + down);
    settle.setAttribute('text-anchor', anchor);
    if (![top, foot].some((other) => overlap(settle.getBBox(), other.getBBox()))) break;
  }
}

function overlap(a, b) {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

// Text that depends on the fit.
function showFit() {
  const { together, people } = PARAMS;
  $('ka').textContent = together.ka.toFixed(2);
  $('ke').textContent = together.ke.toFixed(2);
  const halfLife = (person) => oneDecimal(Math.log(2) / person.ke);
  const worst = [...people].sort((a, b) => b.rmse - a.rmse).slice(0, 3);
  $('fit-text').textContent = `Fitted to all 12 people at once, ka is ${together.ka.toFixed(2)} per hour and half of what is in the blood leaves every ${halfLife(together)} hours. `
    + `That one curve misses the readings by about ${oneDecimal(together.rmse)} mg/L. A curve for each person does better, but still fits person ${worst[0].person}, person ${worst[1].person} and person ${worst[2].person} worst.`;
  fillTable('fit-rows', [...people.map((p) => [p.person, p]), ['All 12', together]].map(([name, p]) =>
    [name, p.ka.toFixed(2), halfLife(p), oneDecimal(p.volume), p.rmse.toFixed(2)]));
}

for (const id of ['size', 'every', 'hours', 'people']) {
  $(id).addEventListener('input', update);
  $(id).addEventListener('change', announce);
}
for (const [id, step] of [['more', 1], ['fewer', -1]]) {
  $(id).addEventListener('click', () => { count += step; update(); announce(); });
}
