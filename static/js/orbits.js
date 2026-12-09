// Benchmark orbits are published as image atlases. Replica keeps the free-camera renderer.
const root = document.querySelector('[data-orbit-browser]');
const panel = root.closest('[data-room-panel]');
const replica = document.querySelector('[data-replica-view]');
const directory = new URL('../orbits/', import.meta.url);
const layers = {
  pca: 'Feature PCA',
  query: 'Saved point similarity',
  clusters: 'Spherical k-means',
  mask3d: 'Fine-tuned Mask3D',
  agile3d: 'Fine-tuned AGILE3D',
  parts: 'Part masks'
};
const comparisonFilter = 'Mask3D comparisons';
const queryRooms = new Set(['lobby_1', 'office_25', '21d970d8de', '5ee7c22ba0']);
const replicaScene = {
  id: 'frl_apartment_1', name: 'Replica apartment', dataset: 'Replica',
  preview: new URL('../previews/replica-360.webp', import.meta.url).href
};

function el(tag, css, content) {
  const node = document.createElement(tag);
  if (css) node.className = css;
  if (content) node.textContent = content;
  return node;
}

function button(text, click, css) {
  const node = el('button', css, text);
  node.type = 'button';
  node.addEventListener('click', click);
  return node;
}

function group(label, css) {
  const node = el('div', css);
  node.setAttribute('role', 'group');
  node.setAttribute('aria-label', label);
  return node;
}

let mount;
function start() {
  if (panel.hidden) return;
  if (!mount) {
    mount = fetch(new URL('catalog.json', directory)).then(response => {
      if (!response.ok) throw Error('Scene catalog unavailable');
      return response.json();
    }).then(build).catch(() => {
      mount = undefined;
      root.replaceChildren(el('p', 'media-caption', 'The scene catalog could not load. Switch tabs and try again.'));
    });
  }
}

function build(catalog) {
  const records = [...catalog.scenes, replicaScene];
  const filters = group('Dataset', 'orbit-filters');
  const cards = group('Choose a scene', 'scene-cards orbit-cards');
  const header = el('div', 'orbit-heading');
  const title = el('h3');
  const subtitle = el('p');
  const roomTitle = el('div');
  roomTitle.append(title, subtitle);
  const imageLink = el('a', 'orbit-link', 'Query the fixed view');
  header.append(roomTitle, imageLink);
  const tools = group('Representation', 'orbit-tools');
  const steps = group('Recorded parts steps', 'orbit-tools');
  steps.hidden = true;
  const stage = group('Synchronized room views', 'orbit-stage');
  const figures = ['left', 'right'].map(side => {
    const figure = el('figure');
    const caption = el('figcaption');
    const canvas = el('canvas');
    canvas.width = catalog.width;
    canvas.height = catalog.height;
    canvas.role = 'img';
    figure.dataset.side = side;
    figure.append(canvas, caption);
    stage.append(figure);
    return {canvas, caption, context: canvas.getContext('2d')};
  });
  stage.tabIndex = 0;
  stage.setAttribute('aria-describedby', 'orbit-help');
  const controls = group('Rotate scene', 'orbit-controls');
  const readout = el('output', 'orbit-angle');
  const feedback = el('p', 'orbit-status');
  feedback.setAttribute('role', 'status');
  const info = el('p', 'media-caption');
  const instructions = el('p', 'media-caption', 'Drag left or right to rotate. Use the arrow keys or the angle buttons. Choose a higher view for a clearer look inside.');
  instructions.id = 'orbit-help';
  const frame = el('div', 'orbit-viewer');
  frame.append(header, tools, steps, stage, controls, feedback);
  root.replaceChildren(filters, cards, frame, instructions, info);

  let scene, mode, filter, angle = 0, upper = false, pair, revision = 0, lastAddress, partStep = 1;
  const turn = n => {
    angle = (angle + n + catalog.angles) % catalog.angles;
    render();
  };
  const orbitButtons = [
    button('Rotate left', () => turn(-1)),
    readout,
    button('Rotate right', () => turn(1)),
    button('Higher view', () => setUpper(!upper)),
    button('Reset view', () => { angle = 0; setUpper(false); })
  ];
  controls.append(...orbitButtons);

  function setUpper(value) {
    upper = value;
    orbitButtons[3].setAttribute('aria-pressed', String(upper));
    render();
  }

  function drawCards() {
    for (const filterButton of filters.children) {
      filterButton.setAttribute('aria-pressed', String(filterButton.dataset.dataset === filter));
    }
    if (cards.dataset.dataset !== filter) cards.replaceChildren(...records.filter(row => filter === comparisonFilter ? row.layers?.includes('mask3d') : row.dataset === filter).map(record => {
      const card = button('', () => navigate(record.id, filter === comparisonFilter), 'scene-card');
      const thumb = el('img');
      thumb.src = record.preview || new URL(record.id + '/preview.webp', directory).href;
      thumb.alt = '';
      thumb.loading = 'lazy';
      thumb.width = 210;
      thumb.height = 164;
      const body = el('span', 'scene-card-text');
      body.append(el('strong', '', record.name));
      if (record.layers?.includes('mask3d')) body.append(el('small', '', 'Mask3D comparison'));
      else if (record.id === replicaScene.id) body.append(el('small', '', 'Free camera'));
      else body.append(el('small', '', record.id));
      card.dataset.scene = record.id;
      card.setAttribute('aria-label', record.name + ' · ' + record.id);
      card.append(thumb, body);
      return card;
    }));
    cards.dataset.dataset = filter;
    for (const card of cards.children) {
      const active = card.dataset.scene === scene.id;
      card.setAttribute('aria-pressed', String(active));
      if (!active) continue;
      const bounds = cards.getBoundingClientRect();
      const tile = card.getBoundingClientRect();
      if (tile.right > bounds.right) cards.scrollLeft += tile.right - bounds.right + 4;
      else if (tile.left < bounds.left) cards.scrollLeft += tile.left - bounds.left - 4;
    }
  }

  for (const dataset of new Set(records.map(row => row.dataset))) {
    const tab = button(dataset, () => {
      if (filter === dataset) return;
      navigate(records.find(row => row.dataset === dataset).id);
    });
    tab.dataset.dataset = dataset;
    filters.append(tab);
  }

  const masks = button(comparisonFilter, () => navigate(records.find(row => row.layers?.includes('mask3d')).id, true));
  masks.dataset.dataset = comparisonFilter;
  filters.append(masks);

  function navigate(id, compare = false) {
    const url = new URL(location.href);
    url.searchParams.delete('readout');
    url.searchParams.delete('step');
    url.searchParams.set('view', 'orbit');
    url.searchParams.set('orbit', id);
    if (compare) url.searchParams.set('readout', 'mask3d');
    if (id === replicaScene.id) url.searchParams.set('scene', id);
    else url.searchParams.delete('scene');
    url.hash = 'rooms';
    if (url.href !== location.href) history.pushState(null, '', url);
    restore();
  }

  function restore() {
    if (lastAddress === location.search) return;
    lastAddress = location.search;
    const params = new URLSearchParams(lastAddress);
    const id = params.get('orbit') || params.get('scene');
    const next = records.find(row => row.id === id) || replicaScene;
    const requested = params.get('readout');
    const initial = next.layers?.includes(requested) && requested !== 'rgb' ? requested
      : next.partSteps ? 'parts' : next.layers?.includes('mask3d') ? 'mask3d' : 'pca';
    const requestedStep = Number(params.get('step'));
    const initialStep = Number.isInteger(requestedStep) && requestedStep > 0 && requestedStep <= next.partSteps?.length
      ? requestedStep : 1;
    const nextFilter = requested === 'mask3d' && next.layers?.includes('mask3d') ? comparisonFilter : next.dataset;
    if (scene?.id === next.id) {
      if (filter !== nextFilter) { filter = nextFilter; drawCards(); }
      if (next.layers && (mode !== initial || partStep !== initialStep)) selectMode(initial, initialStep);
      return;
    }
    scene = next;
    filter = nextFilter;
    angle = 0;
    upper = false;
    orbitButtons[3].setAttribute('aria-pressed', 'false');
    title.textContent = next.name;
    subtitle.textContent = next.dataset + ' · ' + (next.source || 'Supplementary video example');
    imageLink.hidden = !queryRooms.has(next.id);
    imageLink.href = '?view=image&qscene=' + encodeURIComponent(next.id) + '#rooms';
    drawCards();
    const free = next.id === replicaScene.id;
    frame.hidden = instructions.hidden = info.hidden = free;
    replica.hidden = !free;
    // The existing Replica viewer computes its size on visibility changes.
    if (free) window.dispatchEvent(new Event('resize'));
    if (free) { revision++; pair = undefined; return; }
    tools.hidden = Boolean(next.partSteps);
    steps.hidden = !next.partSteps;
    steps.replaceChildren(...(next.partSteps || []).map((label, i) => button(label, () => selectMode('parts', i + 1))));
    tools.replaceChildren(...next.layers.filter(key => key !== 'rgb').map(key => {
      const control = button(layers[key], () => selectMode(key));
      control.dataset.layer = key;
      return control;
    }));
    info.textContent = next.partSteps ?
      'Rendered camera angles of the original crop. LOC3D and Segment3D receive the same saved foreground and background clicks. Blue marks the predicted mask.' :
      'Rendered camera angles of the same scan. Frozen LOC3D features use the ' + next.gridCm +
      ' cm grid. Spherical k-means fits the annotated foreground (K = ' + next.k + ').' +
      (next.layers.includes('mask3d') ? ' Mask3D shows the class-agnostic prediction from the 600-epoch fine-tuned checkpoint. Colors identify regions within each view.' : '') +
      (next.clicks ? ' AGILE3D shows the saved prediction after ' + next.clicks + ' clicks. Violet marks the predicted object.' : '');
    pair = undefined;
    for (const {context, caption} of figures) {
      context.clearRect(0, 0, catalog.width, catalog.height);
      caption.textContent = '';
    }
    selectMode(initial, initialStep);
  }

  const bitmaps = new Map();
  function load(key) {
    const url = new URL(scene.id + '/' + key + '.webp', directory).href;
    let promise = bitmaps.get(url);
    bitmaps.delete(url);
    if (!promise) {
      const image = new Image();
      image.src = url;
      promise = image.decode().then(() => image).catch(error => { bitmaps.delete(url); throw error; });
    }
    bitmaps.set(url, promise);
    while (bitmaps.size > 4) bitmaps.delete(bitmaps.keys().next().value);
    return promise;
  }

  async function selectMode(next, step = 1) {
    const ticket = ++revision;
    const isPart = next === 'parts';
    const left = isPart ? 'parts-segment3d-' + step : next === 'mask3d' ? 'clusters' : 'rgb';
    const right = isPart ? 'parts-loc3d-' + step : next;
    stage.setAttribute('aria-busy', 'true');
    feedback.textContent = 'Loading ' + layers[next] + '…';
    try {
      const images = await Promise.all([load(left), load(right)]);
      if (ticket !== revision) return;
      pair = images;
      mode = next;
      partStep = step;
      figures.forEach(({caption, canvas}, i) => {
        const label = isPart ? (i ? 'LOC3D' : 'Segment3D') : i ? layers[next] : layers[left] || 'Input RGB';
        caption.textContent = label;
        canvas.setAttribute('aria-label', scene.name + ' · ' + label);
      });
      for (const control of tools.children) {
        control.setAttribute('aria-pressed', String(control.dataset.layer === mode));
      }
      [...steps.children].forEach((control, i) => control.setAttribute('aria-pressed', String(i + 1 === step)));
      feedback.textContent = '';
      render();
    } catch {
      if (ticket === revision) feedback.textContent = 'This view could not load. Select the view again to retry.';
    } finally {
      if (ticket === revision) stage.setAttribute('aria-busy', 'false');
    }
  }

  function render() {
    readout.textContent = String(angle * 360 / catalog.angles) + '°';
    if (!pair) return;
    const tile = angle + (upper ? catalog.angles : 0);
    const x = (tile % catalog.columns) * catalog.width;
    const y = Math.floor(tile / catalog.columns) * catalog.height;
    figures.forEach(({context}, i) => context.drawImage(
      pair[i], x, y, catalog.width, catalog.height, 0, 0, catalog.width, catalog.height
    ));
  }

  let pointer;
  stage.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !event.isPrimary) return;
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY, start: angle};
    stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener('pointermove', event => {
    if (pointer?.id !== event.pointerId) return;
    const dx = event.clientX - pointer.x;
    const step = Math.round(dx / Math.max(20, stage.clientWidth / catalog.angles));
    angle = ((pointer.start - step) % catalog.angles + catalog.angles) % catalog.angles;
    const dy = event.clientY - pointer.y;
    if (Math.abs(dy) > 55 && Math.abs(dy) > Math.abs(dx)) setUpper(dy < 0);
    else render();
  });
  stage.addEventListener('lostpointercapture', () => { pointer = undefined; });
  stage.addEventListener('keydown', event => {
    const action = {
      ArrowLeft: () => turn(-1), ArrowRight: () => turn(1),
      ArrowUp: () => setUpper(true), ArrowDown: () => setUpper(false),
      Home: () => { angle = 0; setUpper(false); }
    }[event.key];
    if (action) { event.preventDefault(); action(); }
  });
  window.addEventListener('popstate', () => { if (!panel.hidden) restore(); });
  window.addEventListener('resize', () => { if (!panel.hidden) restore(); });
  restore();
}

window.addEventListener('resize', start);
window.addEventListener('popstate', start);
start();
