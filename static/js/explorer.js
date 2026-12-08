import { Cloud, prepareGeometry } from './cloud.js';

const root = document.getElementById('loc3d-explorer');
if (root) createExplorer(root);

async function get(url, signal) {
  const response = await fetch(url, {signal});
  if (!response.ok) throw Error('Could not load ' + url.pathname.split('/').pop() + '.');
  return response;
}

function readHalfUnitVectors(bits, dims) {
  const unit = new Float32Array(bits.length);
  for (let start = 0; start < bits.length; start += dims) {
    let square = 0;
    for (let i = start; i < start + dims; i++) {
      const b = bits[i], exp = (b >> 10) & 31, mant = b & 1023;
      if (exp === 31) throw Error('Invalid feature value in the scene file.');
      const abs = exp === 0 ? mant * 2 ** -24 : (1024 + mant) * 2 ** (exp - 25);
      unit[i] = b & 0x8000 ? -abs : abs;
      square += abs * abs;
    }
    if (square > 0) {
      const norm = Math.sqrt(square);
      for (let i = start; i < start + dims; i++) unit[i] /= norm;
    }
  }
  return unit;
}

function clusterColors(labels) {
  const colors = new Uint8Array(3 * labels.length);
  const palette = new Map([[0, [149, 155, 162]]]);
  for (let i = 0; i < labels.length; i++) {
    const label = labels[i];
    if (!palette.has(label)) {
      const hue = (label * 137.508 + 27) / 360;
      const l = 0.65, s = 0.67;
      const channel = offset => {
        const k = (offset + hue * 12) % 12;
        return Math.round(255 * (l - s * Math.min(l, 1-l) * Math.max(-1, Math.min(k-3, 9-k, 1))));
      };
      palette.set(label, [channel(0), channel(8), channel(4)]);
    }
    colors.set(palette.get(label), 3 * i);
  }
  return colors;
}

const heat = [[35,57,94], [64,117,143], [116,177,183], [210,224,200], [250,222,137], [237,139,62], [173,45,45]];
function similarities(features, dims, queries) {
  const colors = new Uint8Array(3 * features.length / dims);
  const offsets = queries.map(i => i * dims);
  for (let i = 0; i < features.length; i += dims) {
    let cosine = -1;
    for (const offset of offsets) {
      let score = 0;
      for (let d = 0; d < dims; d++) score += features[i+d] * features[offset+d];
      cosine = Math.max(cosine, score);
    }
    const scaled = Math.max(0, Math.min(1, cosine)) * (heat.length - 1);
    const lo = Math.min(heat.length - 2, Math.floor(scaled)), t = scaled - lo;
    for (let c = 0; c < 3; c++) colors[3*i/dims+c] = heat[lo][c] * (1-t) + heat[lo+1][c] * t;
  }
  return colors;
}

// Bind display-point indices to the original position bytes before prepareGeometry normalizes them.
async function pointOrderId(points) {
  const bytes = new Uint8Array(points.buffer, points.byteOffset, points.byteLength);
  if (globalThis.crypto?.subtle) {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
  }
  // Unencrypted local previews may omit Web Crypto. Use the same SHA-256 digest.
  const { sha256 } = await import('./sha256.js');
  return sha256(bytes);
}

const MAX_QUERIES = 20;
function savedIndices(value, count) {
  if (!value || value.length > MAX_QUERIES * (String(count).length + 1)) return [];
  const fields = value.split(',');
  if (fields.length > MAX_QUERIES || !fields.every(field => /^(0|[1-9]\d*)$/.test(field))) return [];
  const indices = fields.map(Number);
  return indices.every(index => index < count) && new Set(indices).size === indices.length ? indices : [];
}

function createExplorer(root) {
  const initial = new URL(root.dataset.manifest, document.baseURI);
  let catalog, pending, active, nearby = false, followAddress = true;

  function getRooms() {
    if (!root.dataset.rooms) return [];
    if (!catalog) {
      const url = new URL(root.dataset.rooms, document.baseURI);
      catalog = get(url).then(r => r.json()).then(data => data.rooms.map(r =>
        ({...r, url: new URL(r.manifest, url)}))).catch(error => { catalog = null; throw error; });
    }
    return catalog;
  }

  async function load(id, navigate = false) {
    if (navigate) followAddress = false;
    pending?.abort();
    const controller = new AbortController();
    const {signal} = controller;
    pending = controller;
    root.setAttribute('aria-busy', 'true');
    const menu = root.querySelector('.xp-room-label select');
    menu?.setAttribute('aria-busy', 'true');
    try {
      const rooms = await getRooms();
      if (signal.aborted) return;
      const listed = rooms.find(r => r.id === id);
      const next = listed?.url || initial;
      const page = new URL(location.href);
      if (navigate) {
        for (const key of [...page.searchParams.keys()]) {
          if (key.startsWith('xp')) page.searchParams.delete(key);
        }
        page.searchParams.set('scene', id);
        page.searchParams.set('view', 'orbit');
        page.hash = 'rooms';
      }
      const params = page.searchParams;
      const viewKey = JSON.stringify([...params].filter(([key]) => key === 'scene' || key.startsWith('xp')));
      if (next.href !== active?.url) {
        const manifest = await (await get(next, signal)).json();
        if (![2,3].includes(manifest.version) || manifest.cluster_method !== 'foreground_spherical_native' ||
            manifest.background_label !== 0 || !manifest.instances || !manifest.models?.length ||
            !Number.isInteger(manifest.point_count) || manifest.point_count < 1 || manifest.point_count > 150000) {
          throw Error('This scene needs the foreground-aware export.');
        }
        const n = manifest.point_count;
        async function array(name, type, length) {
          const response = await (await get(new URL(name, next), signal)).arrayBuffer();
          if (response.byteLength !== length * type.BYTES_PER_ELEMENT) throw Error('Unexpected array length for ' + name);
          return new type(response);
        }
        const indexed = manifest.version === 3;
        if (indexed && (!manifest.feature_indices || !Number.isInteger(manifest.feature_count) || manifest.feature_count < 1)) {
          throw Error('Missing point-to-feature mapping.');
        }
        const [xyz, truth, cells] = await Promise.all([
          array(manifest.positions, Float32Array, n*3), array(manifest.instances, Uint16Array, n),
          indexed ? array(manifest.feature_indices, Uint32Array, n) : null
        ]);
        if (signal.aborted || (navigate && root.closest('[hidden]'))) return;
        if (cells?.some(cell => cell >= manifest.feature_count)) throw Error('Invalid point-to-feature mapping.');
        const order = await pointOrderId(xyz);
        if (signal.aborted || (navigate && root.closest('[hidden]'))) return;
        active?.dispose();
        const view = room(root, manifest, xyz, truth, cells, array, rooms, chosen => load(chosen, true), order);
        active = {url: next.href, id: manifest.scene_id, restore: view.restore, dispose() { controller.abort(); view.dispose(); }};
      }
      if (active.viewKey !== viewKey) {
        active.viewKey = viewKey;
        active.restore(params);
      }
      if (navigate && page.href !== location.href) history.pushState(null, '', page);
    } catch (error) {
      if (signal.aborted) return;
      controller.abort();
      const status = root.querySelector('.xp-status');
      if (status) status.textContent = error.message;
      else {
        const text = document.createElement('p');
        text.className = 'xp-error';
        text.setAttribute('role', 'status');
        text.textContent = 'The 3D scene could not be opened. ' + error.message;
        root.replaceChildren(text);
      }
    } finally {
      if (pending === controller) {
        pending = null;
        root.setAttribute('aria-busy', 'false');
        if (menu) {
          menu.removeAttribute('aria-busy');
          if (active) menu.value = active.id;
        }
      }
    }
  }

  function restore() {
    if (!followAddress || !nearby || root.closest('[hidden]')) return;
    followAddress = false;
    load(new URLSearchParams(location.search).get('scene'));
  }
  window.addEventListener('popstate', () => {
    pending?.abort();
    followAddress = true;
    requestAnimationFrame(restore);
  });
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      nearby = entries[entries.length - 1].isIntersecting;
      restore();
    }, {rootMargin: '150px'});
    observer.observe(root);
  } else {
    nearby = true;
    window.addEventListener('resize', restore);
    restore();
  }
}

function room(root, manifest, points, truth, cells, array, rooms, changeRoom, order) {
  const viewModes = {rgb:'Input RGB', pca:'Feature PCA', similarity:'Point query', clusters:'Spherical k-means', gt:'Ground truth'};
  const modeButtons = Object.entries(viewModes).map(([k,v]) => '<button type="button" data-mode="'+k+'" aria-pressed="false">'+v+'</button>').join('');
  const cameraIcon = '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M3 8V3h5m4 0h5v5M3 12v5h5m9-5v5h-5"/></svg>';
  const pane = side => '<div class="xp-pane" data-pane="'+side+'"><canvas tabindex="0" aria-label="'+(side===0?'Primary':'Comparison')+' interactive point cloud" aria-describedby="xp-help"></canvas><span class="xp-pane-name"></span><div class="xp-marks"></div></div>';
  root.innerHTML = `<div class="xp-panel">
    <div class="xp-toolbar"><div class="xp-scene"><span class="xp-scene-name"></span><label class="xp-room-label">Room <select aria-label="Room"></select></label><span class="xp-dataset"></span></div>
    <div class="xp-tools"><button type="button" class="xp-compare" aria-pressed="false">Compare</button><button type="button" class="xp-share">Copy 3D view link</button><button type="button" class="xp-expand" aria-label="Enter fullscreen">${cameraIcon}<span>Fullscreen</span></button></div></div>
    <div class="xp-stage"><div class="xp-panes">${pane(0)}${pane(1)}</div>
      <span class="xp-placeholder" hidden>placeholder — not a result</span>
      <div class="xp-legend" hidden><span>Cosine</span><span>≤ 0</span><i></i><span>1</span></div>
      <div class="xp-camera"><button type="button" data-action="out" aria-label="Zoom out">−</button><button type="button" data-action="in" aria-label="Zoom in">+</button><button type="button" data-action="reset">Reset view</button></div>
    </div>
    <div class="xp-controls"><div class="xp-modes" role="group" aria-label="Display mode">${modeButtons}</div>
      <div class="xp-selection"><label class="xp-model">Encoder <select aria-label="Primary encoder"></select></label><label class="xp-reference" hidden>Compare with <select aria-label="Comparison reference"></select></label><button type="button" class="xp-mobile-swap" hidden>Show comparison</button></div>
    </div>
    <div class="xp-query-tools"><span class="xp-status" role="status"></span><div class="xp-query-actions"><label class="xp-object-label">Query an object <select aria-label="Query an object"><option value="">Choose…</option></select></label><button type="button" data-action="add" aria-pressed="false" title="Accumulate clicks and show the maximum cosine similarity to any query">Add queries</button><button type="button" data-action="undo" disabled>Undo</button><button type="button" data-action="focus" disabled>Frame object</button></div><input class="xp-share-field" type="text" aria-label="Link to this 3D view" readonly hidden></div>
    <details class="xp-options"><summary>Scene controls</summary><div class="xp-options-row"><label>Height slice <input type="range" min="10" max="100" step="1" aria-label="Height slice"><output></output></label><label><input type="checkbox" class="xp-fg"> Foreground only</label><button type="button" data-action="top">Top view</button><button type="button" data-action="saved">Saved query</button></div></details>
  </div><p class="xp-caption"></p><details id="xp-help" class="xp-help"><summary>Keyboard and touch controls</summary><p>Drag or use the arrow keys to orbit. Tap any point to see its similarity field. Pinch or use + and − to zoom. Enter selects a visible point near the centre. Home resets the view. Add queries accumulates clicks using their maximum cosine similarity.</p></details>`;
  const $ = s => root.querySelector(s);
  const $$ = s => [...root.querySelectorAll(s)];
  const panel = $('.xp-panel'), stage = $('.xp-stage');
  const models = manifest.models.map(m => ({...m, cache:new Map()}));
  const primary = $('.xp-model select'), reference = $('.xp-reference select'), roomMenu = $('.xp-room-label select');
  const inputs = ['rgb','gt'];
  reference.add(new Option('RGB / feature pair', 'paired'));
  models.forEach((m,i) => { primary.add(new Option(m.name,i)); reference.add(new Option(m.name,i)); });
  for (const type of inputs) reference.add(new Option(viewModes[type],type));
  let model = 0, ref = 'paired', comparing = panel.clientWidth >= 660, mobileAlt = false;
  let mode = 'rgb', append = false, focusId = 0, queries = [], primaryColors = null, refColors = null;
  let focusSlice, fitRatio = 1, clipboardRequest = 0;
  let frameId = 0, revision = 0, disposed = false, moving = false, settleTimer = 0;
  const objectMenu = $('.xp-object-label select');
  const objectCounts = new Map();
  for (const [id, name] of Object.entries(manifest.object_names || {})) {
    const index = 1 + (objectCounts.get(name) || 0);
    objectCounts.set(name, index);
    objectMenu.add(new Option(name + ' · ' + index, id));
  }
  const helpers = new Map();
  const actualRooms = rooms.some(r => r.id === manifest.scene_id) ? rooms : [];
  actualRooms.forEach(r=>roomMenu.add(new Option(r.name, r.id)));
  roomMenu.value = manifest.scene_id;
  $('.xp-room-label').hidden = !actualRooms.length;
  $('.xp-scene-name').hidden = Boolean(actualRooms.length);
  $('.xp-scene-name').textContent = manifest.placeholder ? 'Synthetic room' : manifest.scene_id;
  $('.xp-dataset').textContent = manifest.placeholder ? '' : manifest.dataset + ' · ' + manifest.split;
  $('.xp-placeholder').hidden = !manifest.placeholder;
  $('.xp-model').hidden = models.length === 1;
  const action = id => root.querySelector('[data-action="'+id+'"]');
  const geometry = prepareGeometry(points, manifest.camera, cells ? manifest.display_voxel_m : 0);
  const clouds = $$('.xp-pane canvas').map(node => new Cloud(node, geometry, truth, manifest.camera));
  const num = manifest.point_count.toLocaleString('en-US');
  $('.xp-caption').textContent = (manifest.placeholder ? 'Synthetic room with simulated descriptors. ' : manifest.dataset+' · '+manifest.split+' · '+manifest.scene_id+'. ') +
    num+' display points. '+(cells ? 'Each scan point uses the frozen descriptor of its original '+(100 * manifest.source_grid_m)+' cm cell. ' : '')+'The browser computes cosine similarity on '+models[0].dimensions+'-dimensional PCA-reduced features. Spherical k-means fits native descriptors on '+(manifest.placeholder ? 'the synthetic objects' : 'the annotated foreground')+' (K = '+manifest.clusters+'). Cluster colours are matched to the ground-truth instances after fitting. Background is gray.';
  const slider = $('.xp-options input[type=range]'), output = $('.xp-options output');
  const updateSlider = () => { slider.value = Math.round(clouds[0].slice*100); output.value = slider.value+'%'; };
  roomMenu.onchange = () => changeRoom(roomMenu.value);
  const mobile = () => panel.clientWidth < 660;
  function visualMode(side) {
    if (side === 0) return mode;
    if (inputs.includes(ref)) return ref;
    if (mode === 'rgb') return 'pca';
    return ref === 'paired' ? 'rgb' : mode;
  }
  const sideModel = side => models[side === 0 || ref === 'paired' ? model : Number(ref)];
  const ownerName = side => sideModel(side)?.name || '';
  const paneName = side => { const m=visualMode(side); return ['gt','rgb'].includes(m) ? viewModes[m] : ownerName(side)+' · '+viewModes[m]; };
  function configure() {
    stage.classList.toggle('xp-dual', comparing);
    stage.classList.toggle('xp-one-pane', mobile());
    stage.classList.toggle('xp-show-alternate', comparing && mobileAlt);
    $('.xp-reference').hidden = !comparing;
    $('.xp-mobile-swap').hidden = !comparing || !mobile();
    $('.xp-mobile-swap').textContent = mobileAlt ? 'Show primary' : 'Show comparison';
    $('.xp-compare').setAttribute('aria-pressed', comparing);
    $('.xp-legend').hidden = mode !== 'similarity';
    $$('.xp-pane-name').forEach((el,i)=>el.textContent=paneName(i));
    $$('.xp-modes button').forEach(b=>b.setAttribute('aria-pressed', b.dataset.mode===mode));
    action('add').setAttribute('aria-pressed',append);
    action('undo').disabled = !queries.length;
    action('focus').disabled = !queries.length || !truth[queries.at(-1)];
  }
  function queueDraw() { if (!disposed && !frameId) frameId=requestAnimationFrame(draw); }
  function cameraChanged() {
    dismissShare();
    moving = true;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => { moving = false; queueDraw(); }, 110);
    queueDraw();
  }
  function draw() {
    frameId=0; if (!primaryColors) return;
    clouds.forEach((cloud,i)=>{
      if ((i && !comparing) || !cloud.canvas.clientWidth) return;
      const color = i ? refColors : primaryColors;
      if (!color) return;
      if (!cloud.gl && !cloud.ctx) activateCloud(cloud);
      cloud.draw(color, moving);
      const marks = cloud.canvas.parentNode.querySelector('.xp-marks');
      const marked = visualMode(i)==='similarity' ? queries.filter(q=>cloud.visible(q*3)) : [];
      while (marks.children.length<marked.length) marks.append(document.createElement('span'));
      while (marks.children.length>marked.length) marks.lastChild.remove();
      marked.forEach((q,j)=>{const [x,y]=cloud.project(q);Object.assign(marks.children[j].style,{left:x+'px',top:y+'px'});});
    });
  }
  function cached(cache,key,load) {
    if (!cache.has(key)) cache.set(key,load().catch(e=>{cache.delete(key);throw e;}));
    return cache.get(key);
  }
  function pointColors(cellColors) {
    if (!cells) return cellColors;
    const colors = new Uint8Array(3*cells.length);
    for (let i=0; i<cells.length; i++) {
      const offset = 3*cells[i];
      colors[3*i] = cellColors[offset];
      colors[3*i+1] = cellColors[offset+1];
      colors[3*i+2] = cellColors[offset+2];
    }
    return colors;
  }
  async function colors(side) {
    const m=visualMode(side), n=manifest.point_count;
    const featureCount=cells ? manifest.feature_count : n;
    if(m==='rgb') return cached(helpers,'rgb',()=>array(manifest.rgb,Uint8Array,n*3));
    if(m==='gt') return cached(helpers,'gt',async()=>clusterColors(truth));
    const entry=sideModel(side);
    if(m==='pca') return cached(entry.cache,'pca',async()=>pointColors(await array(entry.colors,Uint8Array,featureCount*3)));
    if(m==='clusters') return cached(entry.cache,'clusters', async()=>{
      const labels=await array(entry.labels,Uint16Array,n);
      if(labels.some((v,i)=>(truth[i]===0)!==(v===0) || v>manifest.clusters)) throw Error('Foreground labels disagree with the scene manifest.');
      return clusterColors(labels);
    });
    const features=await cached(entry.cache,'unit',async()=>readHalfUnitVectors(await array(entry.features,Uint16Array,featureCount*entry.dimensions),entry.dimensions));
    return pointColors(similarities(features,entry.dimensions,cells ? queries.map(i=>cells[i]) : queries));
  }
  function visibleCloud() { return clouds.find(c=>c.canvas.clientWidth>0) || clouds[0]; }
  function centrePoint() {
    const c=visibleCloud();c.frame();
    return c.pick(c.width/2,c.height/2,Math.hypot(c.width,c.height));
  }
  objectMenu.onchange = () => {
    const id = Number(objectMenu.value);
    if (!id) return;
    const c = visibleCloud();
    c.frame();
    const indices = [];
    const mean = [0,0,0];
    for (let i = 0; i < truth.length; i++) {
      if (truth[i] !== id || !c.visible(i*3)) continue;
      indices.push(i);
      for (let axis = 0; axis < 3; axis++) mean[axis] += c.points[3*i+axis];
    }
    if (!indices.length) {
      $('.xp-status').textContent = 'Raise the height slice to include this object.';
      objectMenu.value = '';
      return;
    }
    for (let axis = 0; axis < 3; axis++) mean[axis] /= indices.length;
    let best = indices[0], distance = Infinity;
    for (const i of indices) {
      const squared = mean.reduce((sum,v,axis) => sum + (v-c.points[3*i+axis])**2, 0);
      if (squared < distance) { distance = squared; best = i; }
    }
    const preset = manifest.object_queries?.[id];
    query(Number.isInteger(preset) && truth[preset] === id && c.visible(preset*3) ? preset : best);
  };
  function automaticPoint() {
    const saved=manifest.query_point;
    if(Number.isInteger(saved) && saved >= 0 && saved < truth.length && visibleCloud().visible(saved*3)) return saved;
    return centrePoint();
  }
  function dismissShare() {
    clipboardRequest++;
    $('.xp-share-field').hidden = true;
  }
  async function update(notice = '') {
    dismissShare();
    const token=++revision;
    if(mode==='similarity' && !queries.length) { const q=automaticPoint(); if(q>=0) queries=[q]; else mode='pca'; }
    configure();
    const status=$('.xp-status');
    panel.setAttribute('aria-busy','true');
    status.textContent='Loading '+paneName(0)+(comparing?' and '+paneName(1):'')+'…';
    try {
      const result=await Promise.all([colors(0),comparing?colors(1):null]);
      if(disposed || revision!==token)return;
      [primaryColors,refColors]=result;
      const id=truth[queries.at(-1)];
      const label=id ? (manifest.object_names?.[id] || 'Instance') : 'Background';
      objectMenu.value=mode==='similarity' && id ? String(id) : '';
      status.textContent=notice || (mode==='similarity' ? queries.length+' '+(queries.length===1?'query':'queries')+' · '+label : 'Drag to orbit · click a point to query');
      queueDraw();
    } catch(e) {
      if(!disposed && revision===token){primaryColors=refColors=null; status.textContent=e.message; clouds.forEach(c=>c.canvas.style.visibility='hidden');}
      return;
    } finally {
      if(!disposed && revision===token)panel.setAttribute('aria-busy','false');
    }
    clouds.forEach(c=>c.canvas.style.visibility='');
  }
  function sync(from) {
    for(const c of clouds) if(c!==from) {
      ['yaw','pitch','zoom','slice','foregroundOnly'].forEach(k=>c[k]=from[k]);
      c.target=[...from.target];
    }
  }
  function refit(keepRatio = false) {
    if (!keepRatio) fitRatio = 1;
    for (const c of clouds) {
      if (!c.canvas.clientWidth) continue;
      c.fitToCanvas(focusId);
      c.fit *= fitRatio;
      c.frame();
    }
    queueDraw();
  }
  function query(q) {
    if (q<0 || q>=truth.length) { $('.xp-status').textContent='Choose a visible point.';return; }
    if (!append) queries=[q];
    else if (!queries.includes(q)) { if(queries.length>=MAX_QUERIES) { $('.xp-status').textContent='20 queries selected. Undo a query to add another.';return; } queries=[...queries,q]; }
    mode='similarity';update();
  }
  const zoom = factor => {
    const c=visibleCloud(), limit=c.maxZoom();
    const minimum=.28*Math.min(1,limit);
    c.zoom=Math.min(limit, Math.max(minimum, Math.min(c.zoom,limit)*factor));
    sync(c);cameraChanged();
  };
  const orbit = (dx,dy) => {const c=visibleCloud();c.yaw-=dx*.007;c.pitch=Math.max(-1.5,Math.min(1.53,c.pitch+dy*.007));sync(c);cameraChanged();};
  function reset() {
    dismissShare();focusId=0; const c=visibleCloud();c.reset();sync(c);$('.xp-fg').checked=false;updateSlider();refit();
  }
  action('in').onclick=()=>zoom(1.25);action('out').onclick=()=>zoom(.8);action('reset').onclick=reset;
  action('top').onclick=()=>{dismissShare();const c=visibleCloud();c.pitch=1.50;sync(c);refit();};
  action('add').onclick=()=>{dismissShare();append=!append;configure();};
  action('undo').onclick=()=>{queries=queries.slice(0,-1);if(!queries.length)mode='rgb';update();};
  action('saved').onclick=()=>{reset();queries=[];query(automaticPoint());};
  action('focus').onclick=()=>{const c=visibleCloud();focusId=truth[queries.at(-1)];focusSlice=c.slice;c.centreVisible(focusId);c.zoom=0.54;sync(c);refit();};
  slider.oninput=()=>{dismissShare();const c=visibleCloud();c.slice=Number(slider.value)/100;sync(c);updateSlider();queueDraw();};
  $('.xp-fg').onchange=e=>{dismissShare();const c=visibleCloud();c.foregroundOnly=e.target.checked;sync(c);queueDraw();};
  $('.xp-mobile-swap').onclick=()=>{dismissShare();mobileAlt=!mobileAlt;configure();refit();};
  $('.xp-compare').onclick=()=>{comparing=!comparing;mobileAlt=false;update();refit();};
  function restore(params) {
    const sameScene = params.get('scene') === manifest.scene_id;
    const sameExport = sameScene && params.get('xporder') === order;
    let notice = params.has('scene') && !sameScene ? 'The linked room is unavailable here. Showing the available room.' : '';
    comparing = panel.clientWidth >= 660;
    model = Math.max(0, models.findIndex(m => m.id === params.get('xpmodel')));
    const requestedRef = params.get('xpref');
    const modelRef = models.findIndex(m => m.id === requestedRef);
    ref = ['paired','rgb','gt'].includes(requestedRef) ? requestedRef : modelRef < 0 ? 'paired' : String(modelRef);
    if (requestedRef === 'off') comparing = false;
    else if (ref === requestedRef || modelRef >= 0) comparing = true;
    primary.value = String(model);
    reference.value = ref;
    const requestedMode = params.get('xpmode');
    mode = Object.hasOwn(viewModes, requestedMode) ? requestedMode : 'rgb';
    queries = [];
    if (params.has('xpq') || mode === 'similarity') {
      const indices = savedIndices(params.get('xpq'), truth.length);
      if (sameExport && indices.length) {
        queries = indices;
      } else {
        if (mode === 'similarity') mode = 'rgb';
        notice = 'Saved points could not be matched to this room export. Select a point to begin a new query.';
      }
    }
    append = params.get('xpadd') === '1';
    mobileAlt = comparing && params.get('xpalt') === '1';
    focusId = 0;
    fitRatio = 1;
    configure();
    const c = visibleCloud();
    c.reset();
    const inRange = (n, low, high) => Number.isFinite(n) && n >= low && n <= high;
    const tuple = (key, size) => {
      const parts = (params.get(key) || '').split(',');
      return parts.length === size && parts.every(value => value.trim() !== '') ? parts.map(Number) : [];
    };
    const [object, clipAtFocus] = tuple('xpframe', 2);
    if (!notice && sameExport && Number.isInteger(object) && object > 0 && truth.includes(object) && inRange(clipAtFocus, .1, 1)) {
      focusId = object;
      focusSlice = c.slice = clipAtFocus;
      c.frame();
      c.centreVisible(object);
    }
    const [yaw, pitch, zoom, slice, ratio] = tuple('xpcam', 5);
    if (!notice && sameScene && inRange(yaw, -Math.PI, Math.PI) && inRange(pitch, -1.5, 1.53) &&
        inRange(zoom, .0001, 8) && inRange(slice, .1, 1) && inRange(ratio, .0001, 10000)) {
      Object.assign(c, {yaw, pitch, zoom, slice});
      fitRatio = ratio;
    }
    c.foregroundOnly = !notice && params.get('xpfg') === '1';
    $('.xp-fg').checked = c.foregroundOnly;
    sync(c);
    updateSlider();
    refit(true);
    update(notice);
  }
  $('.xp-share').onclick=async()=>{
    dismissShare();
    const ticket = clipboardRequest;
    const status=$('.xp-status'), field=$('.xp-share-field');
    const page=new URL(location.pathname,location.href);
    page.hash='rooms';
    page.searchParams.set('view','orbit');
    page.searchParams.set('scene',manifest.scene_id);
    page.searchParams.set('xpmode',mode);
    page.searchParams.set('xpmodel',models[model].id);
    page.searchParams.set('xpref',comparing ? (['paired','rgb','gt'].includes(ref) ? ref : models[Number(ref)].id) : 'off');
    if (queries.length || focusId) page.searchParams.set('xporder', order);
    if (queries.length) page.searchParams.set('xpq', queries.join(','));
    if (append) page.searchParams.set('xpadd', '1');
    if (comparing && mobileAlt && mobile()) page.searchParams.set('xpalt', '1');
    const c = visibleCloud();
    if (c.foregroundOnly) page.searchParams.set('xpfg','1');
    const decimal = n => Number(n.toFixed(8));
    if (focusId) page.searchParams.set('xpframe', [focusId, decimal(focusSlice)].join(','));
    // A user can orbit without refitting. Store its scale relative to a fit at the new angle.
    const fit = c.fit;
    c.fitToCanvas(focusId);
    const ratio = fit / c.fit;
    c.fit = fit;
    c.frame();
    const yaw = Math.atan2(Math.sin(c.yaw), Math.cos(c.yaw));
    page.searchParams.set('xpcam', [yaw, c.pitch, c.zoom, c.slice, ratio].map(decimal).join(','));
    try {
      await navigator.clipboard.writeText(page.href);
      if (!disposed && ticket === clipboardRequest) status.textContent='3D view link copied';
    } catch {
      if (disposed || ticket !== clipboardRequest) return;
      field.value=page.href;field.hidden=false;field.focus();field.select();
      status.textContent='Copy the selected 3D view link.';
    }
  };
  primary.onchange=()=>{model=Number(primary.value);update();};
  reference.onchange=()=>{ref=reference.value;update();};
  $$('.xp-modes button').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;update();});
  const expand=$('.xp-expand');
  expand.hidden=!panel.requestFullscreen;
  expand.onclick=async()=>{
    try { if(document.fullscreenElement===panel)await document.exitFullscreen(); else await panel.requestFullscreen(); }
    catch { $('.xp-status').textContent='Fullscreen is unavailable in this browser.'; }
  };
  function fullChanged(){const active=document.fullscreenElement===panel;expand.querySelector('span').textContent=active?'Exit fullscreen':'Fullscreen';expand.setAttribute('aria-label',active?'Exit fullscreen':'Enter fullscreen');}
  document.addEventListener('fullscreenchange',fullChanged);
  function activateCloud(c) {
    c.context();
    const el=c.canvas;let moved=false,travel=0;const pointers=new Map();
    const distance=()=>{const[a,b]=[...pointers.values()];return Math.hypot(a.x-b.x,a.y-b.y);};
    el.onpointerdown=e=>{
      if(e.button!==0)return;
      el.focus({preventScroll:true});el.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});moved=pointers.size>1;travel=0;
    };
    el.onpointermove=e=>{
      const p=pointers.get(e.pointerId);if(!p)return;
      const dx=e.clientX-p.x,dy=e.clientY-p.y,old=pointers.size===2?distance():0;
      p.x=e.clientX;p.y=e.clientY;travel+=Math.hypot(dx,dy);if(travel>5)moved=true;
      if(old>0)zoom(distance()/old);else if(moved&&pointers.size===1)orbit(dx,dy);
    };
    el.onpointerup=e=>{
      if(pointers.has(e.pointerId)&&!moved&&pointers.size===1){const r=el.getBoundingClientRect();query(c.pick(e.clientX-r.left,e.clientY-r.top));}
      pointers.delete(e.pointerId);
    };
    el.onpointercancel=el.onlostpointercapture=e=>pointers.delete(e.pointerId);
    el.onkeydown=e=>{
      const actions={ArrowLeft:()=>orbit(-12,0),ArrowRight:()=>orbit(12,0),ArrowUp:()=>orbit(0,-12),ArrowDown:()=>orbit(0,12),Home:reset,
        '+':()=>zoom(1.18),'=':()=>zoom(1.18),'-':()=>zoom(.85),Enter:()=>query(centrePoint())};
      if(actions[e.key]){e.preventDefault();actions[e.key]();}
    };
    el.addEventListener('wheel',e=>{
      if(document.activeElement!==el&&!e.ctrlKey)return;
      e.preventDefault();zoom(Math.exp(Math.max(-1,Math.min(1,-e.deltaY*.002))));
    },{passive:false});
    el.addEventListener('webglcontextlost',e=>{e.preventDefault();if(!disposed)$('.xp-status').textContent='Graphics paused. Restoring the view…';});
    el.addEventListener('webglcontextrestored',()=>{if(!disposed){c.context();update();}});
  }
  const size=new ResizeObserver(()=>{configure();refit(true);});
  $$('.xp-pane').forEach(pane=>size.observe(pane));
  return {
    restore,
    dispose() {
      disposed = true;
      size.disconnect();
      document.removeEventListener('fullscreenchange', fullChanged);
      cancelAnimationFrame(frameId);
      clearTimeout(settleTimer);
      for (const c of clouds) c.gl?.getExtension('WEBGL_lose_context')?.loseContext();
    }
  };
}
