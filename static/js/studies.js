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
  const screen = comparison('Segment3D and LOC3D predictions from identical clicks');
  const toolbar = el('div', 'ls-toolbar');
  const orbit = rotateLink('Explore this example in 3D');
  const partScenes = ['scene0378_00', 'scene0278_00', 'scene0316_00'];
  const inputToggle = action('Show input', () => {
    inputShown = inputToggle.getAttribute('aria-pressed') !== 'true';
    render();
  }, 'ls-button');
  const options = el('div', 'ls-inline');
  options.append(inputToggle, screen.layouts, orbit);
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
    const pending = screen.update((inputShown ? ['rgb', 'loc3d'] : ['segment3d', 'loc3d']).map(model => {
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
    setOrbit(orbit, partScenes[current], 'parts', step + 1);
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
    caption('Supplementary Fig. 10 · ScanNet. Both AGILE3D heads use frozen backbones and all 1,200 ScanNet training scenes. The figure uses epoch 1,100 for LOC3D and 1,024 for Segment3D. Both methods receive the same clicks. Each new query clears the earlier clicks.'));
  labelSteps(current);
  render();
}

const dataSets = [
  {key:'scannet', name:'ScanNet', split:'ScanNet-v2 validation', figure:13, foreground:'ScanNet200',
    scenes:['scene0187_01','scene0217_00','scene0355_00','scene0549_01','scene0575_01']},
  {key:'scannetpp', name:'ScanNet++', split:'ScanNet++ validation', figure:14, foreground:'ScanNet++',
    scenes:['21d970d8de','09c1414f1b','13c3e046d7','5ee7c22ba0','fb5a96b1a2']},
  {key:'s3dis', name:'S3DIS', split:'S3DIS Area 5', figure:15, foreground:'S3DIS',
    scenes:['lobby_1','office_4','office_25','office_36','office_41']}
];
const galleryModes = [
  {key:'pca', name:'Feature PCA', about:'The first three principal components color the frozen LOC3D features. PCA is fitted independently in each scene.'},
  {key:'similarity', name:'Query similarity', about:'Cosine similarity to the marked query point. The web gallery clips cosine values at 0.5 for contrast. The paper uses a lower limit of 0.'},
  {key:'clusters', name:'Spherical k-means', about:'K equals the ground-truth instance count. Colors are matched to instances after fitting. Gray points are outside the evaluation foreground.'}
];
function mountGallery(root) {
  root.classList.add('ls-study', 'ls-gallery');
  const datasetBar = group('Gallery dataset','ls-segment ls-datasets');
  const toolbar = el('div','ls-toolbar');
  const rotate = rotateLink();
  const actions = el('div', 'ls-inline');
  actions.append(rotate, expandControl(root));
  toolbar.append(datasetBar, actions);
  const thumbnails = group('Gallery scenes','ls-filmstrip');
  const compare = comparison('Aligned input and feature renders');
  const readout = el('div','ls-readout');
  const modeBar = group('Feature display','ls-segment ls-modes');
  const choices = el('div','ls-toolbar ls-modebar');
  choices.append(modeBar,compare.layouts);
  let ds = 0, row = 0, mode = 0;
  const note = status();
  const simLegend = el('div','ls-sim-legend');
  simLegend.setAttribute('aria-label','Cosine similarity color scale from 0.5 or lower to one');
  simLegend.append(el('span','','≤ 0.5'),el('i'),el('span','','1'));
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
  const viewState = recordedView(state => {
    ({ds, row, mode} = state);
    const d = dataSets[ds], m = galleryModes[mode];
    if (displayedDataset !== ds) drawRows();
    choose(datasetBar,ds);choose(modeBar,mode);choose(thumbnails,row);
    readout.textContent=d.name+' · '+d.scenes[row];
    setOrbit(rotate, d.scenes[row], m.key === 'similarity' ? 'query' : m.key);
    note.textContent=m.about;
    simLegend.hidden=m.key!=='similarity';
    source.textContent='Supplementary Fig. '+d.figure+', row '+(row+1)+' · '+d.split+'. Frozen LOC3D features at 5 cm. Spherical k-means is fitted only on the annotated '+d.foreground+' foreground.' + (d.key === 'scannet' ? ' The interactive 3D view uses 2 cm features and a subset of these objects.' : '');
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
  root.append(toolbar,thumbnails,choices,compare.node,readout,simLegend,note,source);
  followExample('rooms', 'sample', params => {
    const sample = /^(scannet|scannetpp|s3dis)-([1-5])$/.exec(params.get('sample'));
    ds = sample ? dataSets.findIndex(d => d.key === sample[1]) : 0;
    row = sample ? Number(sample[2]) - 1 : 0;
    mode = Math.max(0, galleryModes.findIndex(m => m.key === params.get('feature')));
    if (displayedDataset === undefined) drawRows();
    draw();
  });
}

function rotateLink(label = 'Explore this scene in 3D') {
  const link = el('a', 'orbit-link', label);
  link.dataset.orbitLink = '';
  link.hidden = true;
  return link;
}

// Opens the native 3D explorer on this exact scan, experiment and step.
function setOrbit(link, scene, mode, step) {
  const params = new URLSearchParams({scene, mode: {query: 'similarity', clusters: 'kmeans', mask3d: 'compare'}[mode] || mode});
  if (step) params.set('step', step);
  link.href = '?' + params + '#rooms';
  link.hidden = false;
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

// Keep the controls tied to the last pair of images that loaded.
function recordedView(reflect) {
  let shown, latest;
  async function update(pending, selection) {
    latest = pending;
    const ready = await pending;
    if (pending !== latest) return;
    if (ready) shown = selection;
    if (shown) reflect(shown);
  }
  return {update};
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
  const rotate = rotateLink('Compare k-means and Mask3D in 3D');
  const viewState = recordedView(state => {
    scene.select.value = state.id;
    reference.select.value = state.compare;
    camera.select.value = state.camera;
    camera.label.hidden = state.id !== 'scene0329_01';
    epoch = state.epoch;
    setOrbit(rotate, state.id, 'mask3d');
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
    timeline, rotate, note, caption('Each color identifies a predicted instance. Colors are matched to annotated instances for display. Uncovered surfaces retain their input RGB.'), details);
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
  const rotate = rotateLink('Explore these clicks in 3D');
  const clickLabel = n => n + (n === 1 ? ' click' : ' clicks');
  const viewState = recordedView(state => {
    target.select.value = state.item.id;
    setOrbit(rotate, state.item.scene, 'agile3d', state.step + 1);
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
  root.append(studyToolbar(root, screen, [target.label, reference.label]), screen.node, timeline, rotate, note, caption(protocol));
  followExample('finetuned-interactive', 'target', params => {
    selectOption(target.select, params.get('target'));
    reference.select.value = params.get('prior') === '1' ? 'previous' : 'rgb';
    step = Math.max(0, current().steps.findIndex(frame => String(frame.clicks) === params.get('click')));
    render();
  });
}

for (const [id,mount] of [['part-study',mountParts],['scene-gallery',mountGallery],['finetuned-instance-study',mountInstances]]) {
  const root=document.getElementById(id);
  if(root) mount(root);
}

const tunedClicks = document.getElementById('finetuned-click-study');
if (tunedClicks) mountTunedClicks(tunedClicks).catch(() => {
  tunedClicks.replaceChildren(el('p', 'ls-caption', 'The saved click examples could not be loaded. Reload the page to try again.'));
});
