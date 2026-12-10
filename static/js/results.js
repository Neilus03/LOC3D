const results = document.querySelector('.rc-results');
const svgNS = 'http://www.w3.org/2000/svg';
const modelStyles = {
  LOC3D: ['LOC3D', 'loc3d'],
  'LitePT-S* (scratch)': ['Scratch (LitePT-S*)', 'scratch'],
  Sonata: ['Sonata', 'sonata'],
  Concerto: ['Concerto', 'concerto'],
  Utonia: ['Utonia', 'utonia'],
  Segment3D: ['Segment3D', 'segment3d'],
  PointINS: ['PointINS', 'pointins']
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function domain(values) {
  const first = values[0], last = values.at(-1);
  return value => (value - first) / (last - first) * 100;
}

function readSeries(table, names, columns, metric = 0) {
  const selected = new Map(names.map((name, i) => [name, i]));
  return [...table.tBodies[0].rows]
    .filter(row => selected.has(row.cells[0].textContent.trim()))
    .sort((a, b) => selected.get(a.cells[0].textContent.trim()) - selected.get(b.cells[0].textContent.trim()))
    .map(row => {
      const name = row.cells[0].textContent.trim();
      const [label, style] = modelStyles[name];
      const scores = columns.map(i => {
        const value = row.cells[i].textContent.split('/')[metric]?.trim();
        return /^\d+(?:\.\d+)?$/.test(value) ? value : null;
      });
      return {label, style, scores};
    });
}

// Plot only the measurements in the corresponding exact-values table.
function curve({metric, budgets, xTitle, ticks, series, defaultIndex, budgetLabel, onSelect}) {
  const node = el('div', 'rc-curve');
  const metricTitle = el('p', 'rc-metric', metric);
  const frame = el('div', 'rc-frame');
  const plot = el('div', 'rc-plot');
  const graphics = document.createElementNS(svgNS, 'svg');
  graphics.setAttribute('viewBox', '0 0 100 100');
  graphics.setAttribute('preserveAspectRatio', 'none');
  graphics.setAttribute('aria-hidden', 'true');
  const x = domain(budgets.map(b => parseFloat(b)));
  const y = domain(ticks);
  const xs = budgets.map(b => x(parseFloat(b)));
  const markers = [];

  for (const tick of ticks) {
    const line = el('div', 'rc-gridline');
    line.setAttribute('aria-hidden', 'true');
    line.style.top = (100 - y(tick)) + '%';
    line.append(el('span', '', String(tick)));
    plot.append(line);
  }
  plot.append(graphics);
  const guide = el('i', 'rc-guide');
  guide.setAttribute('aria-hidden', 'true');
  plot.append(guide);

  // Draw LOC3D last so it remains legible where measurements nearly coincide.
  for (const model of [...series].reverse()) {
    const path = document.createElementNS(svgNS, 'path');
    let commands = [], connected = false;
    model.scores.forEach((score, i) => {
      if (score === null) { connected = false; return; }
      const top = 100 - y(Number(score));
      commands.push((connected ? 'L' : 'M') + xs[i] + ' ' + top);
      connected = true;
      const point = el('i', 'rc-point rc-' + model.style);
      point.style.left = xs[i] + '%';
      point.style.top = top + '%';
      point.setAttribute('aria-hidden', 'true');
      markers.push({point, index: i});
      plot.append(point);
    });
    path.setAttribute('class', 'rc-line rc-' + model.style);
    path.setAttribute('d', commands.join(' '));
    path.setAttribute('vector-effect', 'non-scaling-stroke');
    graphics.append(path);
  }

  const readout = el('div', 'rc-readout');
  const currentBudget = el('strong', 'rc-budget');
  const scoreList = el('ul', 'rc-scores');
  const scoreLabels = series.map(model => {
    const row = el('li', 'rc-' + model.style);
    const swatch = el('i', 'rc-swatch');
    swatch.setAttribute('aria-hidden', 'true');
    const score = el('b', 'rc-score');
    row.append(swatch, el('span', 'rc-model-name', model.label), score);
    scoreList.append(row);
    return score;
  });
  readout.append(currentBudget, scoreList);

  function select(i) {
    guide.style.left = xs[i] + '%';
    currentBudget.textContent = budgetLabel(budgets[i]);
    markers.forEach(({point, index}) => point.classList.toggle('is-current', index === i));
    scoreLabels.forEach((label, j) => { label.textContent = series[j].scores[i] ?? '—'; });
  }

  budgets.forEach((budget, i) => {
    const tick = el('span', 'rc-xtick', budget);
    tick.style.left = xs[i] + '%';
    tick.setAttribute('aria-hidden', 'true');
    plot.append(tick);
    const hit = el('button', 'rc-hit');
    hit.type = 'button';
    const left = i === 0 ? 0 : (xs[i - 1] + xs[i]) / 2;
    const right = i === budgets.length - 1 ? 100 : (xs[i] + xs[i + 1]) / 2;
    hit.style.left = left + '%';
    hit.style.width = (right - left) + '%';
    const scores = series.map(model => model.label + ' ' + (model.scores[i] ?? 'unreported'));
    hit.setAttribute('aria-label', budgetLabel(budget) + ', ' + metric + ': ' + scores.join(', '));
    const activate = () => { if (onSelect) onSelect(i); else select(i); };
    hit.addEventListener('pointerenter', activate);
    hit.addEventListener('focus', activate);
    hit.addEventListener('click', activate);
    plot.append(hit);
  });
  frame.append(plot, el('p', 'rc-axis-title', xTitle));
  node.append(metricTitle, frame, readout);
  select(defaultIndex);
  return {node, select};
}

function openDetails() {
  const params = new URLSearchParams(location.search);
  for (const id of [location.hash.slice(1), params.get('result')]) {
    const details = id && document.getElementById(id)?.closest('.rc-detail, .rc-transfer-detail');
    if (details) details.open = true;
  }
}

if (results) {
  const controls = results.querySelector('[data-rc-controls]');
  const supervision = controls.querySelector('[name="supervision"]');
  const adaptation = controls.querySelector('[name="adaptation"]');
  const clicks = controls.querySelector('[name="clicks"]');
  const figure = results.querySelector('[data-rc-supervision]');
  const summary = results.querySelector('[data-rc-supervision-summary]');

  function updateSupervision() {
    const caseName = supervision.value + ' ' + adaptation.value;
    const table = results.querySelector('[data-budget-table="' + caseName + '"] table');
    const columns = [2, 3, 4, 5];
    const budgets = columns.map(i => table.tHead.rows[0].cells[i].textContent.trim());
    const sceneBudget = supervision.value === 'scenes';
    const frozen = adaptation.value === 'dec';
    const metricIndex = clicks.value === '5' ? 0 : 1;
    const metric = 'Multi-object IoU@' + clicks.value + ' (%)';
    const series = readSeries(table, ['LOC3D', 'LitePT-S* (scratch)', 'Sonata', 'Concerto', 'Utonia', 'Segment3D'], columns, metricIndex);

    const {node} = curve({
      metric, budgets, series, ticks: [30, 40, 50, 60, 70, 80, 90], defaultIndex: 0,
      xTitle: sceneBudget ? 'Fully labeled training scenes (%)' : 'Labeled points per training scene',
      budgetLabel: budget => sceneBudget ? budget + ' of training scenes' : budget + ' points per scene'
    });
    figure.querySelector('[data-rc-chart]').replaceChildren(node);
    node.querySelector('.rc-readout').append(el('p', 'rc-hint', 'Hover or tap a budget to compare scores.'));
    figure.querySelector('figcaption').textContent = 'ScanNet-v2 validation · AGILE3D · ' +
      (sceneBudget ? 'limited fully labeled training scenes' : 'sparse point labels per training scene') + ' · ' +
      (frozen ? 'frozen backbone with a trained decoder' : 'backbone and decoder fine-tuned together') + ' · Main paper, Table 2.';

    if (frozen) {
      summary.textContent = 'With a frozen backbone, LOC3D leads at all four ' + (sceneBudget ? 'scene budgets.' : 'point budgets.');
    } else if (sceneBudget) {
      const [loc, scratch] = series;
      const gain = index => (Number(loc.scores[index]) - Number(scratch.scores[index])).toFixed(1);
      summary.textContent = 'LOC3D leads Scratch by ' + gain(0) + ' IoU@' + clicks.value +
        ' points at 1% of the training scenes and ' + gain(3) + ' points at 20%.';
    } else {
      summary.textContent = 'Utonia leads at 20 points per scene, LOC3D at 50 and 100, and Scratch at 200.';
    }
  }

  function restoreSupervision() {
    supervision.value = 'scenes';
    adaptation.value = 'ft';
    clicks.value = '5';
    const params = new URLSearchParams(location.search);
    if (params.get('result') === 'interactive-results') {
      const [budget, method] = (params.get('case') || '').split(' ');
      if (['scenes', 'points'].includes(budget)) supervision.value = budget;
      if (['ft', 'dec'].includes(method)) adaptation.value = method;
      if (['5', '10'].includes(params.get('clicks'))) clicks.value = params.get('clicks');
    }
    updateSupervision();
    openDetails();
  }
  controls.addEventListener('change', updateSupervision);
  restoreSupervision();
  controls.hidden = figure.hidden = false;

  const retrieval = results.querySelector('[data-rc-retrieval]');
  const retrievalControls = results.querySelector('[data-rc-retrieval-controls]');
  const budgetButtons = [...retrievalControls.querySelectorAll('button')];
  const budgets = budgetButtons.map(b => b.textContent.trim());
  const panels = [];
  function selectAcross(index) {
    panels.forEach(panel => panel.select(index));
    budgetButtons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === index)));
  }
  budgetButtons.forEach((b, i) => b.addEventListener('click', () => selectAcross(i)));
  const datasets = [
    ['scannet', 'ScanNet', 'ScanNet-v2 validation'],
    ['s3dis', 'S3DIS', 'S3DIS Area 5'],
    ['scannetpp', 'ScanNet++', 'ScanNet++ validation']
  ];
  for (const [key, title, split] of datasets) {
    const table = results.querySelector('[data-retrieval-table="' + key + '"] table');
    const series = readSeries(table, ['LOC3D', 'Segment3D', 'PointINS'], [2, 3, 4]);
    const panel = curve({
      metric: 'Object-weighted retrieval AP (%)', budgets, xTitle: 'Positive clicks',
      ticks: [60, 70, 80, 90, 100], series, defaultIndex: 0,
      budgetLabel: n => n + ' clicks', onSelect: selectAcross
    });
    panels.push(panel);
    const card = el('figure', 'rc-figure rc-retrieval');
    card.append(el('h4', '', title), panel.node,
      el('figcaption', '', split + ' · Frozen full-scene point retrieval · Main paper, Table 1.'));
    retrieval.append(card);
  }
  retrievalControls.hidden = retrieval.hidden = false;
  window.addEventListener('hashchange', openDetails);
  window.addEventListener('popstate', restoreSupervision);
  for (const link of results.querySelectorAll('.rc-exact')) {
    const details = document.getElementById(link.hash.slice(1));
    if (details?.matches('.rc-detail')) link.addEventListener('click', () => { details.open = true; });
  }
}
