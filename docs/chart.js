// Small helpers that draw a line chart as SVG. Both charts use them.

const MARGIN = { left: 40, right: 12, top: 28 };

function addShape(parent, name, attributes, text) {
  const shape = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) shape.setAttribute(key, value);
  if (text !== undefined) shape.textContent = text;
  parent.append(shape);
  return shape;
}

// Pick a round top for the axis. The list is short on purpose: the axis stays
// put for small changes, so a bigger dose looks bigger.
function roundTop(value) {
  return [10, 20, 40, 80, 160, 320].find((top) => value <= top) || Math.ceil(value);
}

// Clear the drawing, draw the axes, and return functions that turn hours and
// levels into positions on the screen.
// `bottom` is the room under the plot for the hours, and for the slider if there is one.
function drawAxes(svg, hours, top, hourStep, bottom) {
  const { width, height } = svg.getBoundingClientRect();
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren();
  const x = (t) => MARGIN.left + (t / hours) * (width - MARGIN.left - MARGIN.right);
  const y = (level) => height - bottom - (level / top) * (height - MARGIN.top - bottom);

  addShape(svg, 'text', { x: 0, y: 14 }, 'Level in blood, mg/L');
  for (let level = 0; level <= top; level += top / 4) {
    addShape(svg, 'line', { class: 'grid', x1: x(0), x2: x(hours), y1: y(level), y2: y(level) });
    addShape(svg, 'text', { x: x(0) - 8, y: y(level) + 5, 'text-anchor': 'end' }, level);
  }
  // On a narrow screen the labels need more room, so use every second one.
  const spacing = x(hourStep) - x(0) < 34 ? hourStep * 2 : hourStep;
  for (let t = 0; t <= hours; t += spacing) {
    const last = t === hours;
    addShape(svg, 'text', { x: x(t) + (last ? MARGIN.right : 0), y: height - 4, 'text-anchor': last ? 'end' : 'middle' }, last ? `${t} h` : t);
  }
  return { x, y };
}

// Join points into the text of one path. Points closer than half a pixel are
// skipped, unless the level has turned, so peaks are never cut off.
function linePath(times, levels, { x, y }) {
  let path = '';
  let lastX = -1;
  times.forEach((t, i) => {
    const turning = i > 0 && i < levels.length - 1
      && (levels[i] - levels[i - 1]) * (levels[i + 1] - levels[i]) <= 0;
    if (x(t) - lastX < 0.5 && !turning && i < times.length - 1) return;
    lastX = x(t);
    path += `${path ? 'L' : 'M'}${lastX.toFixed(1)} ${y(levels[i]).toFixed(1)}`;
  });
  return path;
}

function drawLine(parent, name, times, levels, scale) {
  return addShape(parent, 'path', { class: name, d: linePath(times, levels, scale) });
}
