// Everything that moves: time, the shapes that follow it, and the capsule on its way.
// One loop does it all. It runs only while something moves.

const Motion = (() => {
  const HOURS_PER_SECOND = 3;    // so 72 hours take about 24 seconds
  const START_MS = 400;          // time to reach full speed
  const STOP_MS = 180;           // time to come to rest after Pause
  const CHANGE_MS = 250;         // time for one curve to turn into the next
  const TEXT_MS = 200;           // numbers change five times a second, so they can be read
  const FLIGHT_MS = 1300;        // from the pack to the stomach
  const still = matchMedia('(prefers-reduced-motion: reduce)');

  let clock = 17;        // the hour on the chart. Not rounded. Below 0 while the first capsule is on its way
  let speed = 0;         // hours per second at this moment
  let playing = false;
  let flying = false;    // capsules fly after Play, not when time is moved by hand
  let frame = null;      // the next animation frame, or null when nothing moves
  let lastFrame = 0;
  let lastText = 0;
  let change = null;     // { from, started } while the curves are changing
  let part = 1;          // how far that change is, from 0 to 1

  const mix = (a, b, k) => a + (b - a) * k;
  const fullSpeed = () => HOURS_PER_SECOND * ($('fast').getAttribute('aria-pressed') === 'true' ? 3 : 1);
  // How many hours before its dose time a capsule leaves the pack.
  const flightHours = () => Math.min(fullSpeed() * FLIGHT_MS / 1000, now.every * 0.9);

  // What the model says at one moment: average doses in gut, blood and gone, and the level.
  function moment(hour) {
    const { visit, together, dose, size } = now;
    if (hour < 0) return { gut: 0, blood: 0, gone: 0, level: 0 };
    let i = 0;
    let high = visit.length - 1;
    while (i < high) {  // find the last model step at or before this hour
      const middle = Math.ceil((i + high) / 2);
      if (visit[middle] <= hour) i = middle; else high = middle - 1;
    }
    const next = Math.min(i + 1, visit.length - 1);
    const k = next === i ? 0 : (hour - visit[i]) / (visit[next] - visit[i]);
    const amount = (box) => mix(together.states[i][box], together.states[next][box], k) / dose * size;
    return { gut: amount(0), blood: amount(1), gone: amount(2), level: mix(together.levels[i], together.levels[next], k) };
  }

  // Heights of all curves at even steps, as a share of the plot. Used only during a change.
  function sampled() {
    const { visit, runs, top, end } = now;
    let i = 0;
    const at = Array.from({ length: SAMPLES + 1 }, (_, n) => {
      while (i < visit.length - 1 && visit[i + 1] <= n / SAMPLES * end) i += 1;
      return i;
    });
    return runs.map((run) => at.map((index) => run.levels[index] / top));
  }

  const mixCurves = (from, to) => to.map((curve, n) => (from[n] ? curve.map((v, i) => mix(from[n][i], v, part)) : curve));

  // What is on the screen now, also halfway through a change. The next change starts from here.
  function shownShapes() {
    const values = shownMoment();
    return { curves: change ? mixCurves(change.from.curves, change.to) : sampled(), values, dot: values.level / now.top };
  }

  function shownMoment() {
    const target = moment(clock);
    if (!change) return target;
    return Object.fromEntries(Object.entries(target).map(([name, value]) => [name, mix(change.from.values[name], value, part)]));
  }

  // page.js calls this after new settings. `from` is what was shown before.
  function changed(from) {
    clock = Math.min(clock, now.end);
    flying = flying && playing;
    if (!from || still.matches) {
      finishChange();
      show(true);
      return;
    }
    change = { from, to: sampled(), started: performance.now() };
    part = 0;
    now.notes.style.opacity = 0;
    drawChange();
    show(true);
    run();
  }

  function drawChange() {
    const { x, y } = now.scale;
    const { top, end } = now;
    setCurves(mixCurves(change.from.curves, change.to).map((curve) =>
      `M${curve.map((v, i) => `${x(i / SAMPLES * end).toFixed(1)} ${y(v * top).toFixed(1)}`).join('L')}`));
  }

  function finishChange() {
    change = null;
    part = 1;
    now.notes.style.opacity = 1;
    setCurves(exactCurves());
  }

  function run() {
    if (frame !== null) return;
    lastFrame = performance.now();
    frame = requestAnimationFrame(tick);
  }

  function tick(time) {
    // A slow frame must not make time jump, so one frame counts for 50 ms at most.
    const seconds = Math.min(Math.max(time - lastFrame, 0), 50) / 1000;
    lastFrame = time;

    if (change) {
      const k = Math.min(Math.max(time - change.started, 0) / CHANGE_MS, 1);
      part = 1 - (1 - k) ** 3;  // fast at first, then gentle
      if (k === 1) finishChange(); else drawChange();
    }
    if (playing) {
      // Slow down for the last stretch, so time does not hit a wall.
      const goal = Math.min(fullSpeed(), (now.end - clock) * 4 + 0.1);
      speed = Math.min(speed + fullSpeed() * seconds * 1000 / START_MS, goal);
    } else {
      speed = Math.max(speed - fullSpeed() * seconds * 1000 / STOP_MS, 0);
    }
    clock = Math.min(clock + speed * seconds, now.end);
    if (playing && clock >= now.end) {
      playing = false;
      speed = 0;
      $('play').textContent = 'Play';
    }
    const moving = playing || speed > 0 || change !== null;
    show(!moving || time - lastText >= TEXT_MS, time);
    frame = moving ? requestAnimationFrame(tick) : null;
  }

  // Draw this moment. Shapes follow every frame, the words only when `words` is true.
  function show(words, time = 0) {
    const { x, y } = now.scale;
    const hour = Math.max(clock, 0);
    const values = shownMoment();
    const height = change ? mix(change.from.dot, moment(clock).level / now.top, part) : values.level / now.top;

    $('cursor').value = hour;
    now.line.setAttribute('x1', x(hour));
    now.line.setAttribute('x2', x(hour));
    now.dot.setAttribute('cx', x(hour));
    now.dot.setAttribute('cy', y(height * now.top));
    drawFront(x(hour), time);

    const fill = (id, share) => { $(id).style.transform = `scaleY(${Math.min(share, 1)})`; };
    fill('gut-fill', values.gut / FULL_STOMACH);
    fill('gone-fill', values.gone / Math.max(now.size * now.times.length, 0.01));
    $('vessels').style.stroke = $('heart').style.fill = bloodColour(values.level);
    $('pulse').style.strokeDashoffset = -clock * 14;
    showCapsules();

    if (!words) return;
    lastText = time;
    $('hour').textContent = oneDecimal(hour);
    $('level').textContent = oneDecimal(values.level);
    ['gut', 'blood', 'gone'].forEach((name) => { $(name).textContent = values[name].toFixed(2); });
    $('cursor').setAttribute('aria-valuetext', `Hour ${oneDecimal(hour)}, ${oneDecimal(values.level)} milligrams per litre`);
    const given = now.size * now.times.filter((t) => t <= clock).length;
    const short = (amount) => Number(amount.toFixed(1));  // 3 * 1.1 is 3.3000000000000003 in JavaScript
    $('flow-text').textContent = `Counted in average doses. They add up to the ${short(given)} taken so far.`;
    $('flow').setAttribute('aria-label', `A person with ${values.gut.toFixed(2)} average doses in the gut, ${values.blood.toFixed(2)} in the blood and ${values.gone.toFixed(2)} gone`);
  }

  // The front of the red liquid. It ripples while time runs and stands straight at rest.
  function drawFront(at, time) {
    const { y } = now.scale;
    const ripple = 5 * speed / fullSpeed();
    let d = `M0 ${y(now.top)}V${y(0)}H${at}`;
    for (let down = y(0); down >= y(now.top); down -= 8) {
      d += `L${(at + ripple * Math.sin(down / 17 + time / 260)).toFixed(1)} ${down}`;
    }
    now.edge.setAttribute('d', `${d}Z`);
  }

  // From a dull green to blood red. It gets redder with every mg/L, but ever more slowly.
  function bloodColour(level) {
    const k = 1 - Math.exp(-level / 8);
    const [r, g, b] = [[62, 224], [104, 40], [90, 64]].map(([low, high]) => Math.round(mix(low, high, k)));
    return `rgb(${r} ${g} ${b})`;
  }

  // Empty the cells of doses that were taken, and move the capsule that is on its way.
  function showCapsules() {
    const lead = flying ? flightHours() : 0;
    const cells = document.querySelectorAll('.cell');
    cells.forEach((cell, i) => {
      const t = i * now.every;
      cell.classList.toggle('empty', !skipped.has(i + 1) && t < now.end && clock >= t - lead);
    });

    const next = now.times.find((t) => t > clock && t - lead <= clock);
    $('flyer').style.visibility = next === undefined ? 'hidden' : 'visible';
    if (next !== undefined) fly(cells[Math.round(next / now.every)], 1 - (next - clock) / lead);

    // The last capsule taken gets smaller at the rate at which the model empties the gut.
    const last = now.times.filter((t) => t <= clock).pop();
    const left = last === undefined ? 0 : Math.exp(-PARAMS.together.ka * (clock - last));
    const pill = $('dissolving');
    pill.setAttribute('visibility', left > 0.04 ? 'visible' : 'hidden');
    // It floats on the liquid, which is 178 units deep when the stomach is full.
    const depth = Math.min(shownMoment().gut / FULL_STOMACH, 1);
    pill.setAttribute('transform', `translate(${mix(256, 296, Math.min(depth * 1.5, 1))} ${602 - 178 * depth}) rotate(64) scale(${0.62 * Math.cbrt(left)}) translate(-42 -56)`);
  }

  // One flight, `k` from 0 to 1: up out of the pack, over to the mouth, down the gullet.
  function fly(cell, k) {
    const room = document.querySelector('.tool').getBoundingClientRect();
    const start = cell.getBoundingClientRect();
    const drawing = $('flow').getBoundingClientRect();
    const zoom = drawing.width / 480;  // the drawing is 480 units wide
    const inBody = (point) => [drawing.left - room.left + point.x * zoom, drawing.top - room.top + point.y * zoom];
    const gullet = $('gullet');
    const from = [start.left - room.left + start.width / 2, start.top - room.top + start.width * 0.67];
    const mouth = inBody(gullet.getPointAtLength(0));
    const small = 34 * zoom / 86;      // size of the capsule inside the body, against its drawing
    const big = start.width / 84;
    let at;
    let scale;
    let turn;
    if (k < 0.6) {
      const p = k / 0.6;
      const q = p * p * (3 - 2 * p);   // leaves gently, arrives gently
      const above = [mix(from[0], mouth[0], 0.45), Math.min(from[1], mouth[1]) - 90];
      at = [0, 1].map((n) => (1 - q) ** 2 * from[n] + 2 * q * (1 - q) * above[n] + q * q * mouth[n]);
      scale = mix(big * (1 + 0.5 * Math.sin(Math.PI * p)), small, q);
      turn = mix(0, 450, q);           // ends lying flat, ready for the mouth
    } else {
      const p = (k - 0.6) / 0.4;
      const length = gullet.getTotalLength();
      at = inBody(gullet.getPointAtLength(p * length));
      const ahead = inBody(gullet.getPointAtLength(Math.min(p * length + 4, length + 4)));
      turn = p > 0.97 ? 64 : Math.atan2(ahead[1] - at[1], ahead[0] - at[0]) * 180 / Math.PI + 90;
      scale = mix(small, 0.62 * zoom, p);
    }
    $('flyer').style.transform = `translate(${at[0]}px, ${at[1]}px) rotate(${turn}deg) scale(${scale}) translate(-50%, -50%)`;
  }

  function play() {
    if (clock >= now.end) clock = 0;
    flying = true;
    // From the very start, give the first capsule time to arrive.
    if (clock <= 0 && now.times[0] === 0) clock = -flightHours();
    playing = true;
    $('play').textContent = 'Pause';
    run();
  }

  function pause() {
    playing = false;  // the loop brings the speed down to zero
    $('play').textContent = 'Play';
  }

  // Move time by hand. It goes there at once.
  function goTo(hour) {
    pause();
    speed = 0;
    flying = false;
    clock = Math.min(Math.max(hour, 0), now.end);
    show(true);
  }

  $('play').addEventListener('click', () => (playing ? pause() : play()));
  $('fast').addEventListener('click', () => {
    $('fast').setAttribute('aria-pressed', $('fast').getAttribute('aria-pressed') !== 'true');
  });
  $('cursor').addEventListener('input', () => goTo(Number($('cursor').value)));
  $('cursor').addEventListener('keydown', (event) => {
    const step = { ArrowRight: 0.5, ArrowUp: 0.5, ArrowLeft: -0.5, ArrowDown: -0.5, PageUp: 6, PageDown: -6 }[event.key];
    if (!step) return;
    event.preventDefault();
    goTo(clock + step);
  });

  // Click the chart, or drag across it, to move time.
  function pointAt(event) {
    if (event.buttons === 0) return;
    const box = $('chart').getBoundingClientRect();
    goTo((event.clientX - box.left - MARGIN.left) / (box.width - MARGIN.left - MARGIN.right) * now.end);
  }
  $('chart').addEventListener('pointermove', pointAt);
  $('chart').addEventListener('pointerdown', pointAt);

  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  new IntersectionObserver(([tool]) => { if (!tool.isIntersecting) pause(); }).observe(document.querySelector('.tool'));

  return { shownShapes, changed };
})();

showFit();
update();
$('stuck').remove();
// The chart is drawn in real pixels, so draw it again when its size changes.
new ResizeObserver(() => { drawChart(); Motion.changed(null); placeArrow(); }).observe($('chart'));
