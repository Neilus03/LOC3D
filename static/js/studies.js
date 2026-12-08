// Paired views use the same camera for the input, prediction or reference.
const studiesURL = new URL('../studies/', import.meta.url);
const galleryURL = new URL('../gallery/', import.meta.url);
const asset = (base, name) => new URL(name, base).href;
const compact = () => window.matchMedia('(max-width: 640px)').matches;

function el(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function photo(url, alt, className) {
  const image = el('img', className);
  image.alt = alt;
  image.decoding = 'async';
  image.loading = 'lazy';
  image.src = url;
  return image;
}

function action(label, handler, className) {
  const button = el('button', className, label);
  button.type = 'button';
  button.addEventListener('click', handler);
  return button;
}

function group(label, className) {
  const node = el('div', className);
  node.setAttribute('role', 'group');
  node.setAttribute('aria-label', label);
  return node;
}

function choose(container, index) {
  [...container.querySelectorAll('button')].forEach((button, i) => {
    button.setAttribute('aria-pressed', String(index === i));
  });
}

function status(text = '') {
  const node = el('p', 'ls-description', text);
  node.setAttribute('aria-live', 'polite');
  return node;
}

function caption(text) {
  return el('p', 'ls-caption', text);
}

// Share the scientific selection. Each device uses its own split or swipe layout.
function exampleLink(anchor, selection) {
  const row = el('div', 'ls-share');
  const feedback = el('span', 'ls-caption');
  feedback.setAttribute('role', 'status');
  const field = el('input');
  field.type = 'text';
  field.readOnly = true;
  field.hidden = true;
  field.setAttribute('aria-label', 'Example URL');
  const button = action('Copy example link', async () => {
    const url = new URL(location.pathname, location.href);
    url.hash = anchor;
    url.search = new URLSearchParams(selection()).toString();
    field.hidden = true;
    try {
      await navigator.clipboard.writeText(url.href);
      feedback.textContent = 'Link copied';
    } catch {
      field.value = url.href;
      field.hidden = false;
      field.focus();
      field.select();
      feedback.textContent = 'Copy the selected link.';
    }
  }, 'ls-button');
  row.append(button, feedback, field);
  return row;
}

// History traversal can restore native selects after the images have been initialized.
function followExample(anchor, key, restore) {
  let frame;
  function replay() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (location.hash !== '#' + anchor) return;
      const params = new URLSearchParams(location.search);
      if (params.has(key)) restore(params);
    });
  }
  window.addEventListener('popstate', replay);
  window.addEventListener('pageshow', event => {
    if (event.persisted || performance.getEntriesByType('navigation')[0]?.type === 'back_forward') {
      replay();
    }
  });
  restore(new URLSearchParams(location.search));
}

function selectOption(select, value) {
  const option = [...select.options].find(option => option.value === value);
  select.selectedIndex = option?.index ?? 0;
}

function expandControl(root) {
  // A dialog preserves the current view on touch browsers without fullscreen support.
  const host = root.parentNode;
  const anchor = document.createComment('study position');
  host.insertBefore(anchor, root);
  const dialog = el('dialog', 'ls-dialog');
  dialog.setAttribute('aria-label', 'Expanded study');
  host.append(dialog);
  const button = action('Enlarge view', () => {
    if (dialog.open) {
      dialog.close();
    } else {
      dialog.append(root);
      dialog.showModal();
      button.textContent = 'Close expanded view';
      button.focus();
    }
  }, 'ls-expand');
  dialog.addEventListener('close', () => {
    anchor.after(root);
    button.textContent = 'Enlarge view';
    button.focus({preventScroll: true});
  });
  return button;
}

function comparison(label) {
  const node = group(label, 'ls-compare');
  const sides = ['left', 'right'].map(side => {
    const pane = el('figure', 'ls-pane ls-' + side);
    const tag = el('figcaption', 'ls-pane-label');
    const image = el('img', 'ls-pane-image');
    image.loading = 'lazy';
    image.decoding = 'async';
    pane.append(image, tag);
    node.append(pane);
    return {tag, image};
  });
  const line = el('div', 'ls-wipe-line');
  line.setAttribute('aria-hidden', 'true');
  line.append(el('span', '', '‹  ›'));
  const range = el('input', 'ls-wipe-range');
  range.type = 'range';
  range.min = '0'; range.max = '100'; range.value = '50';
  range.setAttribute('aria-label', 'Comparison divider, percentage from the left');
  range.addEventListener('input', () => node.style.setProperty('--ls-cut', range.value + '%'));
  const loading = el('span', 'ls-loading');
  loading.setAttribute('role', 'status');
  loading.hidden = true;
  node.append(line, range, loading);

  const layouts = group('Comparison layout', 'ls-segment ls-layout');
  let mode = compact() ? 1 : 0;
  function setMode(index) {
    mode = index;
    node.dataset.layout = mode ? 'wipe' : 'split';
    choose(layouts, index);
    range.hidden = !mode;
    line.hidden = !mode;
  }
  layouts.append(action('Side by side', () => setMode(0)), action('Wipe', () => setMode(1)));
  setMode(mode);
  let revision = 0, committed = false, started = false;
  function waitFor(image) {
    if (image.complete) return image.naturalWidth ? Promise.resolve() : Promise.reject(Error('Image unavailable'));
    return new Promise((resolve, reject) => {
      image.addEventListener('load', resolve, {once:true});
      image.addEventListener('error', () => reject(Error('Image unavailable')), {once:true});
    });
  }
  function preload(item) {
    const image = new Image();
    image.decoding = 'async';
    image.src = item.url;
    return image.decode().catch(() => waitFor(image));
  }
  const warming = new Map();
  return {
    node, layouts,
    warm(items) {
      if (navigator.connection?.saveData) return;
      for (const item of items) {
        if (warming.has(item.url)) continue;
        const pending = preload(item).catch(() => warming.delete(item.url));
        warming.set(item.url, pending);
      }
    },
    update(items) {
      const token = ++revision;
      node.setAttribute('aria-busy', 'true');
      loading.hidden = false;
      loading.textContent = 'Loading view…';
      const initial = !started;
      started = true;
      const ready = !initial ? Promise.all(items.map(preload)) : Promise.all(items.map((item, i) => {
        sides[i].tag.textContent = item.name;
        sides[i].image.alt = item.alt;
        sides[i].image.src = item.url;
        return waitFor(sides[i].image);
      }));
      return ready.then(() => {
        if (token !== revision) return false;
        if (!initial) items.forEach(({url, name, alt}, i) => {
          sides[i].tag.textContent = name;
          sides[i].image.alt = alt;
          sides[i].image.src = url;
        });
        committed = true;
        node.setAttribute('aria-busy', 'false');
        loading.hidden = true;
        return true;
      }).catch(() => {
        if (token !== revision) return false;
        node.setAttribute('aria-busy', 'false');
        loading.hidden = false;
        loading.textContent = committed ? 'View could not load. Previous view retained.' : 'View could not be loaded.';
        return false;
      });
    }
  };
}

const partExamples = [
  {id: 'office', name: 'Office chair', steps: [
    ['Whole chair', '1 click', 'The first positive click selects the whole office chair with both methods.'],
    ['Seat', '3 clicks', 'Two additional background clicks narrow the selection to the seat.'],
    ['Backrest', '2 clicks · new query', 'A fresh query starts on the backrest. A background click excludes the seat.']
  ]},
  {id: 'molded', name: 'Molded chairs', steps: [
    ['Left chair', '1 click', 'The positive query is on the left chair. The first LOC3D prediction also includes 31 foreground vertices outside this display crop.'],
    ['Upper region', '1 click · new query', 'Start a new query on the upper region. The Segment3D prediction extends to the neighboring backrest.'],
    ['Exclude seat', '2 clicks', 'A background click on the seat refines the upper-region selection.']
  ]},
  {id: 'pedestal', name: 'Pedestal table', steps: [
    ['Tabletop', '1 click', 'Start with one positive click on the tabletop.'],
    ['Exclude pedestal', '2 clicks', 'A background click on the support narrows the LOC3D selection to the tabletop.'],
    ['Add tabletop click', '3 clicks', 'A further positive click on the tabletop refines the same query.']
  ]}
];

function mountParts(root) {
  root.classList.add('ls-study', 'ls-parts');
  const exampleBar = group('Object examples', 'ls-object-list');
  const screen = comparison('Recorded predictions from identical clicks');
  const toolbar = el('div', 'ls-toolbar');
  const inputToggle = action('Show input', () => {
    inputShown = inputToggle.getAttribute('aria-pressed') !== 'true';
    render();
  }, 'ls-button');
  const options = el('div', 'ls-inline');
  options.append(inputToggle, screen.layouts);
  toolbar.append(options, expandControl(root));
  const timeline = group('Recorded click states', 'ls-steps');
  const legend = el('div', 'ls-legend');
  for (const [type, text] of [['mask', 'Predicted mask'], ['positive', 'Foreground click'], ['negative', 'Background click']]) {
    const key = el('span');
    key.append(el('i', 'ls-key-' + type), document.createTextNode(text));
    legend.append(key);
  }
  const note = status();
  let current = 0, step = 0, inputShown = false;
  let displayedExample = 0, shown, latest;
  function labelSteps(index) {
    displayedExample = index;
    [...timeline.children].forEach((button, i) => {
      button.querySelector('strong').textContent = partExamples[index].steps[i][0];
      button.querySelector('small').textContent = partExamples[index].steps[i][1];
    });
  }
  async function render() {
    const selection = {current, step, inputShown};
    const item = partExamples[current], [stepName,, description] = item.steps[step];
    const pending = screen.update((inputShown ? ['rgb', 'loc3d'] : ['loc3d', 'segment3d']).map(model => {
      const name = {rgb:'Input RGB', loc3d:'LOC3D', segment3d:'Segment3D'}[model];
      const file = model === 'rgb' ? 'input' : model + '-' + (step + 1);
      return {url:asset(studiesURL, item.id + '-' + file + '.webp'), name,
        alt:model === 'rgb' ? item.name + ', original RGB crop' : name + ' prediction for ' + item.name + ', ' + stepName.toLowerCase() + ', with recorded click markers'};
    }));
    latest = pending;
    const ready = await pending;
    if (latest !== pending) return;
    if (!ready) {
      if (shown) ({current, step, inputShown} = shown);
      return;
    }
    shown = selection;
    labelSteps(current);
    choose(exampleBar, current);
    choose(timeline, step);
    inputToggle.setAttribute('aria-pressed', String(inputShown));
    inputToggle.textContent = inputShown ? 'Hide input' : 'Show input';
    note.textContent = description;
  }
  partExamples.forEach((item, i) => {
    const button = action('', () => { current = i; step = 0; render(); });
    button.append(photo(asset(studiesURL, item.id + '-thumb.webp'), '', 'ls-object-thumb'), el('span', '', item.name));
    exampleBar.append(button);
  });
  for (let i = 0; i < 3; i++) {
    const button = action('', () => { current = displayedExample; step = i; render(); });
    button.append(el('strong'), el('small')); timeline.append(button);
  }
  root.append(exampleBar, toolbar, screen.node, legend, timeline, note,
    caption('Supplementary Fig. 2 · ScanNet. Saved AGILE3D predictions from frozen backbones with heads trained on the full ScanNet training set. Both methods receive the same clicks. Each new query clears the earlier clicks.'));
  labelSteps(current);
  render();
}

// Same original vertex IDs and projected markers as the published Fig. 1a.
// The raster is the original two-instance projection before the five dots were drawn.
const neighborClicks = [
  [0.223825,0.349128], [0.349034,0.159477], [0.188633,0.380735],
  [0.291317,0.399289], [0.395061,0.890595]
];

function neighborHistogram() {
  // Suppl. Fig. 1b, two_instance_probe_outputs_20261121/v5/per_target.csv.
  // The figure builder bins 100 × (LOC3D_ap5 − Segment3D_ap5).
  // Twelve visible 5 pp bins from the final figure builder. 38 targets lie outside.
  const counts = [11, 12, 39, 96, 250, 1245, 1854, 603, 247, 127, 59, 29];
  const axisMax = Math.max(...counts) * 1.05; // The paper plot's 5% upper margin.
  const tickText = n => String(n).replace('-', '−');
  const figure = el('figure', 'ls-histogram');
  const summary = el('figcaption');
  summary.append(el('h3', '', 'Per-target differences'),
    el('p', '', 'Each target contributes one five-click AP difference. Positive values favor LOC3D over Segment3D.'),
    el('p', 'ls-hist-range', 'The plot spans −30 to 30 percentage points. Table 4 also includes the 38 targets outside this range.'));

  const exact = el('details', 'ls-hist-details');
  exact.append(el('summary', '', 'Exact bin counts'));
  const table = el('table');
  table.append(el('caption', '', 'Five-click AP difference histogram counts'));
  const head = el('thead');
  const headRow = el('tr');
  const differenceHead = el('th', '', 'Difference (pp)');
  differenceHead.scope = 'col';
  const targetsHead = el('th', '', 'Targets');
  targetsHead.scope = 'col';
  headRow.append(differenceHead, targetsHead);
  head.append(headRow);
  const body = el('tbody');
  for (const [i, count] of counts.entries()) {
    const low = -30 + i * 5;
    const row = el('tr');
    const bin = el('th', '', tickText(low) + ' to ' + tickText(low + 5));
    bin.scope = 'row';
    row.append(bin, el('td', '', count.toLocaleString('en-US')));
    body.append(row);
  }
  const outsideRow = el('tr');
  const outside = el('th', '', 'Outside −30 to 30');
  outside.scope = 'row';
  outsideRow.append(outside, el('td', '', '38'));
  body.append(outsideRow);
  table.append(head, body);
  exact.append(table);
  summary.append(exact);

  const chart = el('div', 'ls-hist-chart');
  const plot = el('div', 'ls-hist-plot');
  const bars = el('div', 'ls-hist-bars');
  for (const [i, count] of counts.entries()) {
    const low = -30 + i * 5;
    const description = tickText(low) + ' to ' + tickText(low + 5) + ' pp: ' + count.toLocaleString('en-US') + ' targets';
    const bar = el('span', 'ls-hist-bar');
    bar.style.height = count / axisMax * 100 + '%';
    bar.title = description;
    bars.append(bar);
  }
  for (let count = 0; count <= 1750; count += 250) {
    const line = el('div', 'ls-hist-gridline');
    line.style.bottom = count / axisMax * 100 + '%';
    line.append(el('span', '', count.toLocaleString('en-US')));
    plot.append(line);
  }
  plot.append(bars, el('i', 'ls-hist-zero'));
  const ticks = el('div', 'ls-hist-xticks');
  for (let difference = -30; difference <= 30; difference += 10) {
    const tick = el('span', '', tickText(difference));
    tick.style.left = (difference + 30) / 60 * 100 + '%';
    ticks.append(tick);
  }
  chart.setAttribute('role', 'img');
  chart.setAttribute('aria-label', 'Histogram of five-click AP differences, LOC3D minus Segment3D. Open “Exact bin counts” to read the number of targets in each interval.');
  chart.append(el('div', 'ls-hist-ytitle', 'Targets'), plot, ticks,
    el('div', 'ls-hist-xtitle', 'LOC3D − Segment3D AP@5 (pp)'));
  figure.append(summary, chart);
  return figure;
}

function neighborResponses() {
  const screen = comparison('Fixed-camera chair pair, with LOC3D on the right');
  screen.node.classList.add('ls-response-compare');
  const images = [...screen.node.querySelectorAll('img')];
  const dots = images.map(image => {
    const mat = el('div', 'ls-response-mat');
    const frame = el('div', 'ls-response-frame');
    image.replaceWith(mat);
    mat.append(frame);
    frame.append(image);
    return neighborClicks.map(([x, y]) => {
      const dot = el('i', 'ls-click-dot ls-response-dot');
      dot.setAttribute('aria-hidden', 'true');
      dot.hidden = true;
      dot.style.left = x * 100 + '%';
      dot.style.top = y * 100 + '%';
      frame.append(dot);
      return dot;
    });
  });
  const legend = el('div', 'ls-response-legend');
  const scale = el('div', 'ls-response-scale');
  const ramp = el('i');
  ramp.setAttribute('aria-hidden', 'true');
  scale.append(ramp, el('span', '', '≤ 0'), el('span', '', '0.5'), el('span', '', '1'));
  const pointKey = el('span', 'ls-response-key', 'Positive click');
  legend.append(el('span', '', 'Maximum cosine similarity'), scale, pointKey);
  async function update(count, reference) {
    const clicks = count === 1 ? 'one positive click' : count + ' positive clicks';
    const left = reference === 'rgb'
      ? {name: 'Input RGB', url: asset(studiesURL, 'pair-fields/rgb.webp'),
         alt: 'Original scan colors of the two neighboring chairs, with saved click markers.'}
      : {name: 'Segment3D', url: asset(studiesURL, 'pair-fields/segment3d-' + count + '.webp'),
         alt: 'Segment3D cosine similarity to ' + clicks + ' on the target chair, with saved click markers.'};
    const committed = await screen.update([
      left, {name: 'LOC3D', url: asset(studiesURL, 'pair-fields/loc3d-' + count + '.webp'),
             alt: 'LOC3D cosine similarity to ' + clicks + ' on the target chair, with saved click markers.'}
    ]);
    if (committed) {
      for (const pane of dots) pane.forEach((dot, i) => { dot.hidden = i >= count; });
    }
    return committed;
  }
  return {screen, legend, update};
}

function mountNeighbors(root) {
  root.classList.add('ls-study', 'ls-neighbors');
  const responses = neighborResponses();
  const tabs = group('Neighboring chair views', 'ls-segment');
  const toolbar = el('div', 'ls-toolbar');
  toolbar.append(tabs, expandControl(root));
  const stage = el('div', 'ls-pair-stage');
  const pair = el('div', 'ls-original-pair');
  const pairImage = photo(asset(studiesURL, 'neighbors.webp'), 'ScanNet chair pair with the target in teal and its nearest same-category neighbor in orange.');
  pairImage.draggable = false;
  pair.append(pairImage);
  const markers = neighborClicks.map(([x,y]) => {
    const dot = el('i', 'ls-click-dot');
    dot.style.left = x*100 + '%'; dot.style.top = y*100 + '%';
    dot.setAttribute('aria-hidden', 'true'); pair.append(dot); return dot;
  });
  const hist = neighborHistogram();
  const legend = el('div', 'ls-legend');
  for (const [key,text] of [['target','Target'],['distractor','Nearest distractor'],['query','Saved clicks']]) {
    const item=el('span');item.append(el('i','ls-key-'+key),document.createTextNode(text));legend.append(item);
  }
  stage.append(pair, legend);
  const camera = group('Rotate the pair', 'ls-camera');
  const angle = el('input');
  angle.type = 'range'; angle.min = '-18'; angle.max = '17'; angle.value = '0';
  angle.setAttribute('aria-label', 'Angle from the paper camera');
  const angleLabel = el('span', '', '0°');
  const reset = action('Paper view', () => rotate(0), 'ls-button');
  camera.append(el('strong', '', 'Rotate'), angle, angleLabel, reset);
  camera.hidden = true;
  let positions, desired = 0;
  const frameURL = n => asset(studiesURL, n ? 'neighbors-' + String(n).padStart(2, '0') + '.webp' : 'neighbors.webp');
  const frames = new Map();
  function preload(n) {
    if (!frames.has(n)) {
      const frame = new Image();
      frame.src = frameURL(n);
      frames.set(n, frame);
    }
    return frames.get(n);
  }
  function rotate(value) {
    if (!positions) return;
    const idx = (value % 36 + 36) % 36;
    const signed = idx < 18 ? idx : idx - 36;
    desired = idx;
    angle.value = String(signed);
    angle.setAttribute('aria-valuetext', signed * 10 + ' degrees from the paper camera');
    angleLabel.textContent = signed * 10 + '°';
    const next = preload(idx);
    next.decode().then(() => {
      if (idx !== desired) return;
      pairImage.src = next.src;
      positions[idx].forEach(([x,y], j) => {
        markers[j].style.left = x * 100 + '%';
        markers[j].style.top = y * 100 + '%';
      });
      preload((idx + 1) % 36);
      preload((idx + 35) % 36);
    }).catch(() => { if (idx === desired && idx !== 0) rotate(0); });
  }
  angle.addEventListener('input', () => rotate(Number(angle.value)));
  let drag;
  pair.addEventListener('pointerdown', (event) => {
    if (!positions || event.button !== 0) return;
    drag = {id:event.pointerId, x:event.clientX, from:desired};
    pair.setPointerCapture(event.pointerId);
  });
  pair.addEventListener('pointermove', (event) => {
    if (!drag || drag.id !== event.pointerId) return;
    const step = Math.round(36 * (event.clientX - drag.x) / pair.clientWidth);
    if (desired !== ((drag.from + step) % 36 + 36) % 36) rotate(drag.from + step);
  });
  pair.addEventListener('lostpointercapture', () => { drag = null; });
  let cameraRequested = false;
  function loadCamera() {
    if (cameraRequested) return;
    cameraRequested = true;
    fetch(asset(studiesURL, 'neighbor-orbit.json')).then(res => {
      if (!res.ok) throw Error('Turntable projection unavailable');
      return res.json();
    }).then(data => {
      positions = data;
      camera.hidden = mode !== 'pair';
      pair.classList.add('ls-rotatable');
      angle.setAttribute('aria-valuetext', '0 degrees from the paper camera');
    }).catch(() => { cameraRequested = false; camera.hidden = true; });
  }
  const player = group('Replay positive point queries', 'ls-replay');
  const playerLabel = el('strong', '', 'Positive clicks');
  const clickBar = group('Number of positive clicks', 'ls-segment ls-counts');
  let count = 1, mode = 'responses', nearby = false;
  function setCount(i) {
    count = i;
    markers.forEach((dot,j) => {dot.hidden = j >= count; dot.classList.toggle('ls-most-recent', j === count - 1);});
    if (mode === 'responses' && nearby) updateResponse();
    else choose(clickBar, count-1);
  }
  for (let i = 1; i <= neighborClicks.length; i++) {
    const btn = action(String(i), () => setCount(i));
    btn.setAttribute('aria-label', 'Show ' + i + (i===1?' click':' clicks')); clickBar.append(btn);
  }
  player.append(playerLabel, clickBar);
  const pairText = 'Replay the saved positive clicks on the labeled target chair. The encoder sees the full scene. Among points on the two chairs, each point is ranked by its highest cosine similarity to a click.';
  const responseText = 'Each point on these two chairs is ranked by its highest cosine similarity to a selected positive click. Warm colors can occur on either chair. All five steps use the same scale.';
  const description = status();
  const pairCaption = 'Supplementary Fig. 1 · ScanNet-v2 validation. The ranking excludes clicked points. Table 4 covers all 4,610 directed targets in 311 scenes, averaging three shared click sequences per target.';
  const responseCaption = 'ScanNet-v2 validation · scene0575_01 · Chair pair from Supplementary Fig. 1a. Saved scores use full-dimensional, normalized features on the 2 cm evaluation grid. Clicked vertices are excluded from the retrieval ranking.';
  const source = caption(pairCaption);
  const controls = el('div', 'ls-pair-controls');
  controls.append(player, camera);
  const views = [['responses', 'Model responses'], ['pair', 'Pair and clicks'], ['cohort', 'Across targets']];
  for (const [key, label] of views) tabs.append(action(label, () => { nearby = true; setMode(key); }));
  const tools = el('div', 'ls-response-tools');
  const reference = selectField('Left view', [['segment3d', 'Segment3D'], ['rgb', 'Input RGB']], updateResponse);
  tools.append(reference.label, responses.screen.layouts);
  let shown, request, lastKey;
  const share = exampleLink('neighbors', () => ({
    neighbor: 'responses', reference: shown.reference, click: String(shown.count)
  }));
  const copy = share.querySelector('button');
  copy.disabled = true;
  root.append(toolbar, tools, responses.screen.node, responses.legend, stage, hist, controls, description, source, share);

  function responseDetails() {
    responses.legend.hidden = description.hidden = source.hidden = !shown;
    if (!shown) return;
    const context = shown.reference === 'rgb' ? 'LOC3D saw the full scan. ' : 'Both encoders saw the full scan. ';
    description.textContent = context + responseText;
    source.textContent = responseCaption;
    choose(clickBar, shown.count - 1);
  }

  async function updateResponse() {
    if (!nearby || mode !== 'responses') return;
    const next = {count, reference: reference.select.value};
    const key = next.reference + '/' + next.count;
    if (key === lastKey) return;
    lastKey = key;
    copy.disabled = true;
    const pending = responses.update(next.count, next.reference);
    request = pending;
    const committed = await pending;
    if (pending !== request) return;
    if (committed) shown = next;
    else {
      lastKey = null;
      if (shown && mode === 'responses') {
        count = shown.count;
        reference.select.value = shown.reference;
      }
    }
    copy.disabled = !shown;
    if (mode === 'responses') responseDetails();
  }

  function setMode(key) {
    mode = key;
    choose(tabs, views.findIndex(([id]) => id === key));
    stage.hidden = key !== 'pair';
    hist.hidden = key !== 'cohort';
    controls.hidden = key === 'cohort';
    camera.hidden = key !== 'pair' || !positions;
    const showing = key === 'responses';
    responses.screen.node.hidden = tools.hidden = share.hidden = !showing;
    if (showing) {
      responseDetails();
      updateResponse();
    } else {
      responses.legend.hidden = true;
      description.hidden = key === 'cohort';
      description.textContent = pairText;
      source.hidden = false;
      source.textContent = pairCaption;
      if (key === 'pair') { setCount(count); loadCamera(); }
    }
  }
  const address = new URL(location.href);
  if (!address.hash && views.some(([id]) => id === address.searchParams.get('neighbor'))) {
    address.hash = 'neighbors';
    history.replaceState(null, '', address);
    document.getElementById('neighbors')?.scrollIntoView();
  }
  followExample('neighbors', 'neighbor', params => {
    const requested = params.get('neighbor');
    const hasSelection = views.some(([id]) => id === requested);
    const saved = Number(params.get('click'));
    const validCount = Number.isInteger(saved) && saved >= 1 && saved <= neighborClicks.length;
    // Previously shared response links showed RGB and encoded a click count without a reference.
    const ref = params.get('reference') ?? (requested === 'responses' && validCount ? 'rgb' : 'segment3d');
    selectOption(reference.select, ref);
    setCount(hasSelection && validCount ? saved : 1);
    setMode(hasSelection ? requested : 'responses');
  });
  function reveal() {
    nearby = true;
    updateResponse();
  }
  if (address.hash === '#neighbors' || !('IntersectionObserver' in window)) reveal();
  else {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) { observer.disconnect(); reveal(); }
    }, {rootMargin: '200px'});
    observer.observe(root);
  }
}

const dataSets = [
  {key:'scannet', name:'ScanNet', split:'ScanNet-v2 validation', figure:3, foreground:'ScanNet200',
    scenes:['scene0187_01','scene0217_00','scene0355_00','scene0549_01','scene0575_01']},
  {key:'scannetpp', name:'ScanNet++', split:'ScanNet++ validation', figure:4, foreground:'ScanNet++',
    scenes:['21d970d8de','09c1414f1b','13c3e046d7','5ee7c22ba0','fb5a96b1a2']},
  {key:'s3dis', name:'S3DIS', split:'S3DIS Area 5', figure:5, foreground:'S3DIS',
    scenes:['lobby_1','office_4','office_25','office_36','office_41']}
];
const galleryModes = [
  {key:'pca', name:'Feature PCA', about:'The first three principal components color the frozen LOC3D features. PCA is fitted independently in each scene.'},
  {key:'similarity', name:'Query similarity', about:'Cosine similarity to the marked query point. The color scale maps negative values to its lowest color.'},
  {key:'clusters', name:'Spherical k-means', about:'K equals the ground-truth instance count. Colors are matched to instances after fitting. Gray points are outside the evaluation foreground.'}
];
function mountGallery(root) {
  root.classList.add('ls-study', 'ls-gallery');
  const datasetBar = group('Gallery dataset','ls-segment ls-datasets');
  const toolbar = el('div','ls-toolbar');
  toolbar.append(datasetBar,expandControl(root));
  const thumbnails = group('Gallery scenes','ls-filmstrip');
  const compare = comparison('Aligned input and feature renders');
  const readout = el('div','ls-readout');
  const modeBar = group('Feature display','ls-segment ls-modes');
  const choices = el('div','ls-toolbar ls-modebar');
  choices.append(modeBar,compare.layouts);
  let ds = 0, row = 0, mode = 0;
  const note = status();
  const simLegend = el('div','ls-sim-legend');
  simLegend.setAttribute('aria-label','Cosine similarity color scale from zero or lower to one');
  simLegend.append(el('span','','≤ 0'),el('i'),el('span','','1'));
  const source=caption('');
  let displayedDataset;
  function drawRows() {
    displayedDataset = ds;
    const d = dataSets[ds];
    [...thumbnails.children].forEach((button,j) => {
      const id = d.scenes[j];
      const label = d.key === 's3dis' ? id[0].toUpperCase() + id.slice(1).replace('_',' ') : id;
      button.querySelector('img').src = asset(galleryURL, d.key+'-'+(j+1)+'-thumb.webp');
      button.querySelector('span').textContent = label;
      button.setAttribute('aria-label', d.name+', '+label);
    });
  }
  const viewState = recordedView('rooms', state => ({
    view: 'gallery', sample: dataSets[state.ds].key + '-' + (state.row + 1), feature: galleryModes[state.mode].key
  }), state => {
    ({ds, row, mode} = state);
    const d = dataSets[ds], m = galleryModes[mode];
    if (displayedDataset !== ds) drawRows();
    choose(datasetBar,ds);choose(modeBar,mode);choose(thumbnails,row);
    readout.textContent=d.name+' · '+d.scenes[row];
    note.textContent=m.about;
    simLegend.hidden=m.key!=='similarity';
    source.textContent='Supplementary Fig. '+d.figure+', row '+(row+1)+' · '+d.split+'. Frozen LOC3D features at 5 cm. Spherical k-means is fitted only on the annotated '+d.foreground+' foreground.';
  });
  function draw() {
    const d=dataSets[ds],m=galleryModes[mode];
    const prefix=d.key+'-'+(row+1)+'-';
    const scene=d.name+' · '+d.scenes[row];
    viewState.update(compare.update([
      {url:asset(galleryURL,prefix+'rgb.webp'), name:'Input RGB', alt:scene+', input point cloud'},
      {url:asset(galleryURL,prefix+m.key+'.webp'), name:m.name, alt:scene+', '+m.name+' of frozen LOC3D features'}
    ]), {ds, row, mode});
  }
  dataSets.forEach((d,i)=>datasetBar.append(action(d.name,()=>{ds=i;row=0;draw();})));
  galleryModes.forEach((m,i)=>modeBar.append(action(m.name,()=>{mode=i;draw();})));
  for(let j=0;j<5;j++){
    const button=action('',()=>{ds=displayedDataset;row=j;draw();});
    const img=el('img');img.alt='';img.loading='lazy';img.decoding='async';
    button.append(img,el('span'));thumbnails.append(button);
  }
  simLegend.hidden = true;
  root.append(toolbar,thumbnails,choices,compare.node,readout,simLegend,note,source,viewState.share);
  followExample('rooms', 'sample', params => {
    const sample = /^(scannet|scannetpp|s3dis)-([1-5])$/.exec(params.get('sample'));
    ds = sample ? dataSets.findIndex(d => d.key === sample[1]) : 0;
    row = sample ? Number(sample[2]) - 1 : 0;
    mode = Math.max(0, galleryModes.findIndex(m => m.key === params.get('feature')));
    if (displayedDataset === undefined) drawRows();
    draw();
  });
}

function selectField(text, options, onChange) {
  const label = el('label', 'ft-field', text);
  const select = el('select');
  select.setAttribute('aria-label', text);
  for (const [value, name] of options) select.add(new Option(name, value));
  select.addEventListener('change', onChange);
  label.append(select);
  return {label, select};
}

function studyToolbar(root, screen, fields) {
  const toolbar = el('div', 'ls-toolbar');
  const inputs = el('div', 'ls-inline');
  inputs.append(...fields);
  const views = el('div', 'ls-inline');
  views.append(screen.layouts, expandControl(root));
  toolbar.append(inputs, views);
  return toolbar;
}

// Keep the controls and share link tied to the last pair of images that actually loaded.
function recordedView(anchor, parameters, reflect) {
  let shown, latest;
  const share = exampleLink(anchor, () => parameters(shown));
  const button = share.querySelector('button');
  button.disabled = true;
  async function update(pending, selection) {
    latest = pending;
    button.disabled = true;
    share.querySelector('input').hidden = true;
    share.querySelector('[role="status"]').textContent = '';
    const ready = await pending;
    if (pending !== latest) return;
    if (ready) shown = selection;
    if (shown) reflect(shown);
    button.disabled = !shown;
  }
  return {share, update};
}

function mountInstances(root) {
  root.classList.add('ls-study', 'ft-study');
  const base = new URL('../finetuned/instance/', import.meta.url);
  const screen = comparison('Class-agnostic Mask3D predictions');
  const scene = selectField('Scene', [
    ['scene0552_00', 'Adjacent tables and chairs'],
    ['scene0329_01', 'Facing sofas']
  ], render);
  const reference = selectField('Compare with', [
    ['rgb', 'Input RGB'], ['utonia', 'Utonia-S + Mask3D'], ['epochs', 'LOC3D · 50 vs 600 epochs']
  ], render);
  const camera = selectField('Camera', [['original', 'Original view'], ['opposite', 'Opposite view']], render);
  const checkpoints = [50, 600];
  let epoch = 600;
  const buttons = group('Mask3D fine-tuning checkpoint', 'ls-segment');
  for (const n of checkpoints) buttons.append(action(n + ' epochs', () => { epoch = n; render(); }));
  const timeline = el('div', 'ft-timeline');
  timeline.append(el('strong', '', 'Fine-tuning'), buttons);
  const note = status();
  const viewState = recordedView('finetuned-instances', state => {
    const params = {instance: state.id, compare: state.compare};
    if (state.compare !== 'epochs') params.epoch = state.epoch;
    if (state.camera === 'opposite') params.camera = state.camera;
    return params;
  }, state => {
    scene.select.value = state.id;
    reference.select.value = state.compare;
    camera.select.value = state.camera;
    camera.label.hidden = state.id !== 'scene0329_01';
    epoch = state.epoch;
    timeline.hidden = state.compare === 'epochs';
    choose(buttons, checkpoints.indexOf(epoch));
    const training = timeline.hidden ? 'LOC3D + Mask3D at 50 and 600 epochs' : epoch + ' epochs';
    note.textContent = 'ScanNet-v2 validation · ' + state.id + ' · ' + training + ' of full-supervision fine-tuning.';
  });
  timeline.hidden = reference.select.value === 'epochs';
  choose(buttons, -1);
  function render() {
    const id = scene.select.value, subject = scene.select.selectedOptions[0].text;
    camera.label.hidden = id !== 'scene0329_01';
    const angle = camera.label.hidden ? 'original' : camera.select.value;
    const directory = id + (angle === 'opposite' ? '/opposite/' : '/');
    const subjectView = angle === 'opposite' ? subject + ', opposite view' : subject;
    const compareEpochs = reference.select.value === 'epochs';
    const view = (file, name) => ({url: asset(base, directory + file + '.webp'), name, alt: subjectView + ' · ' + name});
    let panes;
    if (compareEpochs) {
      panes = [view('loc3d-50', 'LOC3D · 50 epochs'), view('loc3d-600', 'LOC3D · 600 epochs')];
    } else {
      const left = reference.select.value === 'rgb'
        ? view('rgb', 'Input RGB')
        : view('utonia-' + epoch, 'Utonia-S + Mask3D');
      panes = [left, view('loc3d-' + epoch, 'LOC3D + Mask3D')];
    }
    viewState.update(screen.update(panes), {id, compare: reference.select.value, epoch, camera: angle});
  }
  const details = el('details', 'ft-details');
  details.append(el('summary', '', 'How the masks are displayed'),
    el('p', '', 'These visualization replays use per-scene batch normalization. Masks with scores of at least 0.25 and at least 100 vertices are filtered by greedy non-maximum suppression at IoU 0.5. Up to 20 masks are shown, with the highest-scoring mask visible where predictions overlap.'));
  root.append(studyToolbar(root, screen, [scene.label, camera.label, reference.label]), screen.node,
    timeline, note, caption('Each color identifies a predicted instance. Colors are matched to annotated instances for display. Uncovered surfaces retain their input RGB.'), details, viewState.share);
  followExample('finetuned-instances', 'instance', params => {
    selectOption(scene.select, params.get('instance'));
    selectOption(reference.select, params.get('compare'));
    selectOption(camera.select, scene.select.value === 'scene0329_01' ? params.get('camera') : null);
    epoch = params.get('epoch') === '50' ? 50 : 600;
    render();
  });
}

async function mountTunedClicks(root) {
  root.classList.add('ls-study', 'ft-study');
  const manifest = new URL('../finetuned/interactive/manifest.json', import.meta.url);
  const response = await fetch(manifest);
  if (!response.ok) throw Error('Could not load the saved interactive segmentation examples.');
  const {examples, caption: protocol} = await response.json();
  const screen = comparison('Click-guided AGILE3D segmentation');
  let step = 0;
  const target = selectField('Target', examples.map(e => [e.id, e.label]), changeTarget);
  const reference = selectField('Compare with', [
    ['rgb', 'Input RGB'], ['previous', 'Before this click']
  ], render);
  const buttons = group('Recorded clicks', 'ls-segment');
  const timeline = el('div', 'ft-timeline');
  timeline.append(el('strong', '', 'Recorded clicks'), buttons);
  const note = status();
  const clickLabel = n => n + (n === 1 ? ' click' : ' clicks');
  const viewState = recordedView('finetuned-interactive', state => ({
    target: state.item.id, click: state.item.steps[state.step].clicks,
    ...(state.before ? {prior: '1'} : {})
  }), state => {
    target.select.value = state.item.id;
    reference.select.value = state.before ? 'previous' : 'rgb';
    step = state.step;
    const frame = state.item.steps[step];
    setButtons(state.item.steps);
    choose(buttons, step);
    const polarity = frame.polarity === 'positive' ? 'foreground' : 'background';
    note.textContent = state.item.scene + ' · ' + clickLabel(frame.clicks) + ' · Latest click on ' + polarity + '.';
  });
  function current() { return examples[target.select.selectedIndex]; }
  function changeTarget() {
    step = 0;
    render();
  }
  function setButtons(frames) {
    if (buttons.children.length === frames.length &&
        frames.every((frame, i) => buttons.children[i].textContent === String(frame.clicks))) return;
    buttons.replaceChildren(...frames.map((frame, index) => {
      const button = action(String(frame.clicks), () => { step = index; render(); });
      button.setAttribute('aria-label', 'Show mask after ' + clickLabel(frame.clicks));
      return button;
    }));
    choose(buttons, -1);
  }
  function render() {
    const item = current(), frame = item.steps[step];
    setButtons(item.steps);
    const clicks = clickLabel(frame.clicks);
    const before = reference.select.value === 'previous';
    const previous = before && item.steps[step - 1];
    const left = previous
      ? {url: asset(manifest, previous.image), name: 'After ' + clickLabel(previous.clicks),
         alt: item.label + ', previous predicted mask after ' + clickLabel(previous.clicks)}
      : {url: asset(manifest, item.rgb), name: before ? 'Before first click · RGB' : 'Input RGB',
         alt: item.label + ', original RGB scan'};
    const pending = screen.update([
      left,
      {url: asset(manifest, frame.image), name: before ? 'After ' + clicks : 'LOC3D + AGILE3D',
        alt: item.label + ', predicted mask after ' + clicks + ' with accumulated click markers'}
    ]);
    const next = item.steps[step + 1];
    if (next) pending.then(committed => {
      if (committed) screen.warm([{url: asset(manifest, next.image)}]);
    });
    viewState.update(pending, {item, step, before});
  }
  root.append(studyToolbar(root, screen, [target.label, reference.label]), screen.node, timeline, note, caption(protocol), viewState.share);
  followExample('finetuned-interactive', 'target', params => {
    selectOption(target.select, params.get('target'));
    reference.select.value = params.get('prior') === '1' ? 'previous' : 'rgb';
    step = Math.max(0, current().steps.findIndex(frame => String(frame.clicks) === params.get('click')));
    render();
  });
}

for (const [id,mount] of [['part-study',mountParts],['neighbor-study',mountNeighbors],['scene-gallery',mountGallery],['finetuned-instance-study',mountInstances]]) {
  const root=document.getElementById(id);
  if(root) mount(root);
}

const tunedClicks = document.getElementById('finetuned-click-study');
if (tunedClicks) mountTunedClicks(tunedClicks).catch(() => {
  tunedClicks.replaceChildren(el('p', 'ls-caption', 'The saved click examples could not be loaded. Reload the page to try again.'));
});
