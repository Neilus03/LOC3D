// Query the front visible cell in a published camera view. All data are in image space.
const root = document.querySelector('[data-query-view]');
if (root) {
  const canvas = root.querySelector('canvas');
  const source = root.querySelector('.q-source');
  const output = root.querySelector('.q-result');
  const pca = root.querySelector('.q-pca');
  const status = root.querySelector('.q-status');
  const sceneSelect = root.querySelector('.q-scene');
  const modeSelect = root.querySelector('.q-mode');
  const share = root.querySelector('.q-share');
  const shareStatus = root.querySelector('.q-share-status');
  const shareField = document.createElement('input');
  shareField.readOnly = true;
  shareField.hidden = true;
  shareField.setAttribute('aria-label', 'Link to this query view');
  shareStatus.after(shareField);
  share.disabled = true;
  const cursor = [...root.querySelectorAll('.q-pin')];
  const cache = new Map();
  let active, selected, ctx, pixels, scores, generation = 0;
  const initial = new URLSearchParams(location.search);
  const requestedScene = initial.get('qscene');
  const requestedMode = initial.get('qmode');
  if ([...sceneSelect.options].some(option => option.value === requestedScene)) sceneSelect.value = requestedScene;
  if ([...modeSelect.options].some(option => option.value === requestedMode)) modeSelect.value = requestedMode;
  const coordinates = [initial.get('qx'), initial.get('qy')];
  let savedPoint = coordinates.every(v => v !== null && /^\d+$/.test(v))
    ? coordinates.map(Number) : null;

  async function fetchOK(url) {
    const response = await fetch(url);
    if (!response.ok) throw Error('Scene asset unavailable');
    return response;
  }

  function loadImage(url) {
    const img = new Image();
    img.src = url;
    return img.decode().then(() => img);
  }

  function unpack(buffer, count, dim) {
    if (buffer.byteLength !== count * dim * 2) throw Error('Unexpected feature dimensions');
    const bits = new DataView(buffer);
    const unit = new Float32Array(count * dim);
    for (let offset = 0; offset < unit.length; offset += dim) {
      let sum = 0;
      for (let k = 0; k < dim; k++) {
        const h = bits.getUint16(2 * (offset + k), true);
        const e = (h >> 10) & 31, m = h & 1023;
        if (e === 31) throw Error('Invalid descriptor');
        const v = ((h & 32768) ? -1 : 1) * (e ? (1024 + m) * 2 ** (e - 25) : m * 2 ** -24);
        unit[offset + k] = v;
        sum += v * v;
      }
      if (sum > 0) {
        const scale = 1 / Math.sqrt(sum);
        for (let k = 0; k < dim; k++) unit[offset + k] *= scale;
      }
    }
    return unit;
  }

  async function loadScene(id) {
    const url = new URL('static/query/' + id + '/view.json', document.baseURI);
    const m = await (await fetchOK(url)).json();
    const [rgb, pick, featureBuffer, pcaImage] = await Promise.all([
      loadImage(new URL(m.rgb, url)), loadImage(new URL(m.pick, url)),
      fetchOK(new URL(m.features, url)).then(r => r.arrayBuffer()), loadImage(new URL(m.pca, url))
    ]);
    const tmp = document.createElement('canvas');
    tmp.width = rgb.naturalWidth;
    tmp.height = rgb.naturalHeight;
    if (tmp.width !== m.width || tmp.height !== m.height || pick.width !== m.width || pick.height !== m.height) throw Error('Image dimensions differ');
    const read = tmp.getContext('2d', {willReadFrequently: true});
    read.drawImage(pick, 0, 0);
    const bytes = read.getImageData(0, 0, m.width, m.height).data;
    const indices = new Uint32Array(m.width * m.height);
    for (let i = 0; i < indices.length; i++) {
      const j = i * 4;
      indices[i] = bytes[j] + 256 * bytes[j+1] + 65536 * bytes[j+2];
      if (indices[i] > m.visible_cells) throw Error('Image and point index differ');
    }
    read.drawImage(rgb, 0, 0);
    const base = read.getImageData(0, 0, m.width, m.height).data;
    return {m, indices, base, rgb, pcaImage, features: unpack(featureBuffer, m.visible_cells, m.dimensions)};
  }

  const stops = [[17,35,63], [49,102,123], [155,197,185], [252,219,133], [234,131,65], [161,36,35]];
  const ramp = Array.from({length: 256}, (_, i) => {
    const v = i / 255 * (stops.length - 1), a = Math.min(stops.length-2, Math.floor(v));
    return stops[a].map((x, k) => Math.round(x + (stops[a+1][k] - x) * (v-a)));
  });

  function drawQuery() {
    const {m, features, indices, base} = active;
    const key = indices[selected.y * m.width + selected.x] - 1;
    if (key < 0) return;
    const d = m.dimensions, ref = key * d;
    for (let row = 0; row < m.visible_cells; row++) {
      let score = 0;
      for (let k = 0; k < d; k++) score += features[row*d+k] * features[ref+k];
      scores[row+1] = Math.round(255 * Math.max(0, Math.min(1, score)));
    }
    const rgba = pixels.data;
    for (let i = 0; i < indices.length; i++) {
      const j = i * 4, idx = indices[i];
      if (!idx) continue;
      const color = ramp[scores[idx]];
      // A little luminance preserves surface cues; the scalar color scale stays fixed.
      const light = (base[j] * .213 + base[j+1] * .715 + base[j+2] * .072) / 255;
      const shade = .88 + .12 * light;
      rgba[j] = color[0] * shade;
      rgba[j+1] = color[1] * shade;
      rgba[j+2] = color[2] * shade;
    }
    ctx.putImageData(pixels, 0, 0);
    for (const pin of cursor) {
      pin.style.left = (selected.x + .5) * 100 / m.width + '%';
      pin.style.top = (selected.y + .5) * 100 / m.height + '%';
    }
  }

  function showMode() {
    const similarity = modeSelect.value === 'similarity';
    canvas.hidden = !similarity;
    pca.hidden = similarity;
    cursor.forEach(pin => { pin.hidden = !similarity; });
    root.querySelector('.q-legend').hidden = !similarity;
    root.querySelector('.q-output-label').textContent = similarity ? 'Cosine similarity' : 'Feature PCA';
  }

  function shareURL() {
    const url = new URL(location.pathname, location.href);
    url.hash = 'rooms';
    url.searchParams.set('view', 'image');
    url.searchParams.set('qscene', sceneSelect.value);
    url.searchParams.set('qmode', modeSelect.value);
    if (selected && active) {
      url.searchParams.set('qx', String(selected.x));
      url.searchParams.set('qy', String(selected.y));
    }
    return url;
  }

  function clearShare() {
    shareStatus.textContent = '';
    shareField.hidden = true;
  }

  function choosePoint(x, y) {
    if (!active) return;
    const {m, indices} = active;
    if (x < 0 || y < 0 || x >= m.width || y >= m.height || !indices[y*m.width+x]) {
      status.textContent = 'Choose a visible surface inside the room.';
      return;
    }
    clearShare();
    selected = {x, y};
    modeSelect.value = 'similarity';
    drawQuery();
    showMode();
    status.textContent = 'Query updated. Choose another surface to compare.';
  }

  for (const pane of [source, output]) {
    pane.addEventListener('click', ev => {
      if (!active) return;
      const rect = pane.getBoundingClientRect(), {m} = active;
      choosePoint(Math.floor((ev.clientX - rect.left) * m.width / rect.width),
                  Math.floor((ev.clientY - rect.top) * m.height / rect.height));
    });
    pane.addEventListener('keydown', ev => {
      const dir = {ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1]}[ev.key];
      if (!active || !dir) return;
      ev.preventDefault();
      const {m, indices} = active;
      for (let step = 9; step < Math.max(m.width,m.height); step++) {
        const x = selected.x + dir[0]*step, y = selected.y + dir[1]*step;
        if (x < 0 || y < 0 || x >= m.width || y >= m.height) break;
        if (indices[y*m.width+x]) { choosePoint(x,y); break; }
      }
    });
  }

  async function changeScene() {
    const id = sceneSelect.value, version = ++generation;
    active = null;
    clearShare();
    share.disabled = true;
    root.setAttribute('aria-busy', 'true');
    status.textContent = 'Loading room features…';
    // Keep the current and most recently used room decoded for quick comparisons.
    const request = cache.get(id) || loadScene(id);
    cache.delete(id);
    cache.set(id, request);
    if (cache.size > 2) cache.delete(cache.keys().next().value);
    try {
      const data = await request;
      if (version !== generation) return;
      active = data;
      const {m} = data;
      canvas.width = m.width;
      canvas.height = m.height;
      ctx = canvas.getContext('2d');
      pixels = ctx.createImageData(m.width, m.height);
      pixels.data.fill(255);
      scores = new Uint8Array(m.visible_cells + 1);
      source.querySelector('img').src = data.rgb.src;
      pca.src = data.pcaImage.src;
      for (const pane of [source,output]) {
        pane.style.aspectRatio = m.width + ' / ' + m.height;
        pane.style.setProperty('--q-aspect', String(m.width / m.height));
      }
      selected = {x: m.query_pixel[0], y: m.query_pixel[1]};
      if (savedPoint && id === requestedScene) {
        const [x, y] = savedPoint;
        if (x < m.width && y < m.height && data.indices[y*m.width+x]) selected = {x, y};
      }
      savedPoint = null;
      drawQuery();
      showMode();
      share.disabled = false;
      status.textContent = 'Click a surface in either view. Arrow keys move the query.';
    } catch {
      if (cache.get(id) === request) cache.delete(id);
      if (version === generation) status.textContent = 'The room data could not be loaded. Reopen this view or choose another room.';
    } finally {
      if (version === generation) root.setAttribute('aria-busy','false');
    }
  }
  sceneSelect.addEventListener('change', () => {
    savedPoint = null;
    changeScene();
  });
  modeSelect.addEventListener('change', () => { clearShare(); showMode(); });
  share.addEventListener('click', async () => {
    const href = shareURL().href;
    clearShare();
    try {
      await navigator.clipboard.writeText(href);
      if (active && shareURL().href === href) shareStatus.textContent = 'Link copied';
    } catch {
      if (!active || shareURL().href !== href) return;
      shareField.value = href;
      shareField.hidden = false;
      shareField.focus();
      shareField.select();
      shareStatus.textContent = 'Copy the selected link.';
    }
  });
  root.querySelector('.q-reset').addEventListener('click', () => {
    savedPoint = null;
    if (active) choosePoint(...active.m.query_pixel);
    else { modeSelect.value = 'similarity'; showMode(); }
  });
  // Only the initial load may use coordinates from the address.
  const start = () => { if (generation === 0) changeScene(); };
  // Fetch feature data on first use, including when this is a secondary room tab.
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) { observer.disconnect(); start(); }
    }, {rootMargin: '150px'});
    observer.observe(root);
  } else start();
}
