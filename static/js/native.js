// LOC3D native 3D viewer: measured points drawn with WebGL, GPU picking, one camera shared by every pane.
// The scene catalog tells the viewer whether geometry is available or needs a local file.

const ROOT = 'static/native/';
const GRAY = [150, 154, 160];
const MASK = [52, 140, 182];
const CAMERA_HINT = 'Drag to orbit · right-drag to pan · scroll to zoom';
const CAMERA_LABEL = 'Native 3D scene. Drag to orbit, right-drag or Shift-drag to pan, scroll or pinch to zoom. Arrow keys orbit, plus and minus zoom, 0 resets the view.';
const LUT = (() => {
  const hex = '233a5e243c60243c60263e62273f632741642842652943662946682946682a486a2b496b2c4a6c2b4c6d2c4d6e2d4f702e51712f52722f5272315575315575335777325878335a79345b7a345d7b355f7c365f7d37617e36627f3864813865823a68843a69853b6a863b6b873b6d883c6e893e708b3e708b3f728d40738e3f758f417790427890437991447a92467c94477d95487e96497f974b81974c83984d86994e879a50879b518a9d518a9d548c9d548d9e568fa05790a15891a25992a35b95a35c96a45d97a55f99a75f99a7619ba7629ca8649eaa659fab66a0ac67a1ac68a2ad6aa4af6aa4af6ca7b26ca8b26eaab46fabb471adb572aeb673afb674b1b676b2b679b4b879b4b87bb6b97db7b981b9ba82baba84baba88bbba8abcbb8ebdbd91bfbc92c0bc94c1bd95c2bd9ac3bf9cc4bf9dc5bda1c6bea3c7bfa5c8c1a7c8c0aacbc2aaccc2accdc0aecec1b0cec2b3d0c4b5d1c3b7d3c4b9d3c4bdd5c5bed5c4c0d7c5c2d8c5c5d9c6c7dac6c8dbc6caddc7cbdec8cfdfc9d0dfc8d3dfc7d4e0c6d6e0c5d6dfc1d6dfbfd8dfbedae0bfdae0bddae0bbdae0b8dbe0b8dddfb7dddfb6dedfb3dfdfb2e0dfb1e1dfafe1dfade4dfade5dface5e0a9e7dfa9e8dea8e8dfa4e9dfa4e9dfa3e9dfa2eddfa0eedf9eeedf9cf0df9aefdf9af1df97f4de93f4de93f4de92f4de92f5de8ef7de8ef9de8df8de8bf8de89f9dd87f9dc86f8d984f9d783fad581f8d480f7d17cf7d07bf7cf7af8cc79f7ca77f7c876f5c773f5c470f7c370f4c16ef6be6df5bc6bf4ba69f3b967f4b666f4b565f4b363f3b261f4ae5ef4ad5df2ab5bf2a95af0a758f2a557f1a456efa153efa051f09d4df09c4cef9a4aee9949f09648ef9547ed9345ef9043ef8f42ed8c3fec8b3eec883deb873de9843ee8833ee5803ce47d3be37c3ae1793be0783bde7539db7038d96e37d76c38d56a39d46839d46538d36438d06136cf6036cd5c36cc5a35ca5834c95733c95433c75233c65034c34d33c34c33c04931c04830be4532bc4332ba4031b93e30b83c30b63a2fb5392fb2372eb2352eb1312eb0302ead2d2c';
  return Uint8Array.from(hex.match(/../g), h => parseInt(h, 16));
})();

const MODES = {
  similarity: {label: 'Point similarity', panes: ['rgb', 'similarity']},
  pca: {label: 'Feature PCA', panes: ['rgb', 'pca']},
  kmeans: {label: 'K-means clusters', panes: ['rgb', 'kmeans']},
  mask3d: {label: 'Fine-tuned Mask3D', panes: ['rgb', 'mask3d'], needs: 'mask3d'},
  compare: {label: 'K-means vs Mask3D', panes: ['kmeans', 'mask3d'], needs: 'mask3d'},
  agile3d: {label: 'AGILE3D clicks', panes: ['rgb', 'agile3d'], needs: 'agile3d'},
  parts: {label: 'Objects to parts', panes: ['segment3d', 'loc3dpart'], needs: 'parts'},
  neighbor: {label: 'Neighboring chairs', panes: ['rgb', 'neighbor'], needs: 'neighbor'}
};
// Older link vocabulary (readout=query/clusters/rgb); new links name the mode directly.
const LEGACY = {query: 'similarity', clusters: 'kmeans', rgb: 'similarity'};
const DATASETS = ['ScanNet', 'ScanNet++', 'S3DIS', 'Replica'];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, cls) {
  const node = el('button', cls, text);
  node.type = 'button';
  return node;
}

// ------------------------------------------------------------------ math (column-major 4x4)

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}

function lookAt(eye, center, up) {
  let z = [eye[0] - center[0], eye[1] - center[1], eye[2] - center[2]];
  const zl = Math.hypot(...z); z = z.map(v => v / zl);
  let x = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]];
  const xl = Math.hypot(...x) || 1; x = x.map(v => v / xl);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}

function multiply(a, b) {
  const out = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return out;
}

const RAD = Math.PI / 180;

class Camera {
  constructor() { this.fov = 40 * RAD; this.target = [0, 0, 0]; this.yaw = 135; this.elevation = 50; this.distance = 5; this.radius = 1; }
  direction() {
    const y = this.yaw * RAD, e = this.elevation * RAD;
    return [Math.cos(y) * Math.cos(e), Math.sin(y) * Math.cos(e), Math.sin(e)];
  }
  eye() { const d = this.direction(); return this.target.map((t, i) => t + this.distance * d[i]); }
  // Right and up vectors of the image plane (paper convention: right = (-sin yaw, cos yaw, 0)).
  basis() {
    const y = this.yaw * RAD, d = this.direction();
    const right = [-Math.sin(y), Math.cos(y), 0];
    const up = [d[1] * right[2] - d[2] * right[1], d[2] * right[0] - d[0] * right[2], d[0] * right[1] - d[1] * right[0]];
    return {right, up};
  }
  matrix(aspect) {
    const near = Math.max(this.distance * 0.03, this.radius * 0.002), far = this.distance + this.radius * 3;
    const {up} = this.basis();
    return multiply(perspective(this.fov, aspect, near, far), lookAt(this.eye(), this.target, up));
  }
  fit(lo, hi, aspect) {
    this.target = lo.map((v, i) => (v + hi[i]) / 2);
    this.radius = Math.max(1e-3, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
    const half = Math.min(this.fov / 2, Math.atan(Math.tan(this.fov / 2) * aspect));
    this.distance = this.radius / Math.sin(half) * 0.98;
  }
  orbit(dx, dy) {
    this.yaw = ((this.yaw - dx * 0.4) % 360 + 360) % 360;
    this.elevation = Math.max(-89.5, Math.min(89.5, this.elevation + dy * 0.35));
  }
  pan(dx, dy, paneHeight) {
    const scale = 2 * this.distance * Math.tan(this.fov / 2) / paneHeight;
    const {right, up} = this.basis();
    for (let i = 0; i < 3; i++) this.target[i] += (-dx * right[i] + dy * up[i]) * scale;
  }
  zoom(factor) { this.distance = Math.max(this.radius * 0.03, Math.min(this.radius * 8, this.distance * factor)); }
  state() { return {target: [...this.target], yaw: this.yaw, elevation: this.elevation, distance: this.distance, radius: this.radius}; }
  restore(s) { Object.assign(this, {target: [...s.target], yaw: s.yaw, elevation: s.elevation, distance: s.distance, radius: s.radius}); }
}

// ------------------------------------------------------------------ WebGL renderer

const POINT_VS = `
attribute vec3 a_pos; attribute vec3 a_col;
uniform mat4 u_mvp; uniform vec3 u_lo; uniform vec3 u_span; uniform vec3 u_clipLo; uniform vec3 u_clipHi;
uniform float u_size; uniform float u_focal; uniform float u_maxSize;
varying vec3 v_col;
void main() {
  vec3 p = u_lo + a_pos * u_span;
  v_col = a_col;
  if (any(lessThan(p, u_clipLo)) || any(greaterThan(p, u_clipHi))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
  vec4 c = u_mvp * vec4(p, 1.0);
  gl_Position = c;
  gl_PointSize = clamp(u_size * u_focal / max(c.w, 1e-4), 1.0, u_maxSize);
}`;
const POINT_FS = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec3 v_col; uniform float u_pick;
void main() {
  vec2 d = gl_PointCoord - 0.5; float r = dot(d, d);
  if (r > 0.25) discard;
  gl_FragColor = vec4(v_col, 1.0);
}`;
const MARK_VS = `
attribute vec3 a_pos; attribute vec3 a_col; attribute float a_size;
uniform mat4 u_mvp; varying vec3 v_col;
void main() { vec4 c = u_mvp * vec4(a_pos, 1.0); c.z -= 0.002 * c.w; gl_Position = c; gl_PointSize = a_size; v_col = a_col; }`;
const MARK_FS = `
precision mediump float; varying vec3 v_col; uniform float u_alpha;
void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  vec3 c = r > 0.8 ? vec3(0.08) : (r > 0.56 ? vec3(1.0) : v_col);
  gl_FragColor = vec4(c, u_alpha);
}`;

class Renderer {
  constructor(canvas) {
    const options = {antialias: true, alpha: false, depth: true, stencil: true, preserveDrawingBuffer: false};
    const gl = canvas.getContext('webgl', options) || canvas.getContext('experimental-webgl', options);
    if (!gl) throw new Error('This browser cannot create a WebGL context.');
    this.gl = gl;
    this.canvas = canvas;
    this.points = this.program(POINT_VS, POINT_FS);
    this.marks = this.program(MARK_VS, MARK_FS);
    this.buffers = {pos: gl.createBuffer(), ids: gl.createBuffer(), a: gl.createBuffer(), b: gl.createBuffer(),
                    markPos: gl.createBuffer(), markCol: gl.createBuffer(), markSize: gl.createBuffer()};
    this.maxSize = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
    this.count = 0;
    this.fbo = null;
  }
  program(vs, fs) {
    const gl = this.gl;
    const shader = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const loc = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; loc[name] = gl.getUniformLocation(p, name); }
    for (const name of ['a_pos', 'a_col', 'a_size']) loc[name] = gl.getAttribLocation(p, name);
    return {p, loc};
  }
  setGeometry(positions, count) {
    const gl = this.gl;
    this.count = count;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.pos);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    const ids = new Uint8Array(3 * count);
    for (let i = 0; i < count; i++) { const id = i + 1; ids[3 * i] = id & 255; ids[3 * i + 1] = (id >> 8) & 255; ids[3 * i + 2] = (id >> 16) & 255; }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.ids);
    gl.bufferData(gl.ARRAY_BUFFER, ids, gl.STATIC_DRAW);
  }
  setColors(slot, colors) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[slot]);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
  }
  drawPoints(colorBuffer, pane, frame, pick) {
    const gl = this.gl, {p, loc} = this.points;
    gl.useProgram(p);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers.pos);
    gl.enableVertexAttribArray(loc.a_pos);
    gl.vertexAttribPointer(loc.a_pos, 3, gl.UNSIGNED_SHORT, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    gl.enableVertexAttribArray(loc.a_col);
    gl.vertexAttribPointer(loc.a_col, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.uniformMatrix4fv(loc.u_mvp, false, new Float32Array(pane.mvp));
    gl.uniform3fv(loc.u_lo, frame.lo);
    gl.uniform3fv(loc.u_span, frame.span);
    gl.uniform3fv(loc.u_clipLo, frame.clipLo);
    gl.uniform3fv(loc.u_clipHi, frame.clipHi);
    gl.uniform1f(loc.u_size, frame.size);
    gl.uniform1f(loc.u_focal, pane.focal);
    gl.uniform1f(loc.u_maxSize, Math.min(64, this.maxSize));
    gl.uniform1f(loc.u_pick, pick ? 1 : 0);
    gl.drawArrays(gl.POINTS, 0, this.count);
    gl.disableVertexAttribArray(loc.a_col);
  }
  drawMarks(pane, marks) {
    if (!marks.length) return;
    const gl = this.gl, {p, loc} = this.marks;
    const pos = new Float32Array(marks.flatMap(m => m.p));
    const col = new Float32Array(marks.flatMap(m => m.color.map(v => v / 255)));
    const size = new Float32Array(marks.map(m => m.size));
    gl.useProgram(p);
    const attr = (buffer, data, name, n) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(loc[name]);
      gl.vertexAttribPointer(loc[name], n, gl.FLOAT, false, 0, 0);
    };
    attr(this.buffers.markPos, pos, 'a_pos', 3);
    attr(this.buffers.markCol, col, 'a_col', 3);
    attr(this.buffers.markSize, size, 'a_size', 1);
    gl.uniformMatrix4fv(loc.u_mvp, false, new Float32Array(pane.mvp));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    // Hidden markers stay faintly visible; the visible part is drawn with the depth test.
    gl.disable(gl.DEPTH_TEST);
    gl.uniform1f(loc.u_alpha, 0.35);
    gl.drawArrays(gl.POINTS, 0, marks.length);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.uniform1f(loc.u_alpha, 1);
    gl.drawArrays(gl.POINTS, 0, marks.length);
    gl.disable(gl.BLEND);
    gl.disableVertexAttribArray(loc.a_size);
  }
  render(frame) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(...frame.background, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.enable(gl.SCISSOR_TEST);
    for (const pane of frame.panes) {
      gl.viewport(pane.x, pane.y, pane.w, pane.h);
      const s = pane.scissor || pane;
      gl.scissor(s.x, s.y, s.w, s.h);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      this.drawPoints(this.buffers[pane.slot], pane, frame, false);
      gl.depthFunc(gl.LESS);
      this.drawMarks(pane, frame.marks);
      gl.depthFunc(gl.LESS);
    }
    gl.disable(gl.SCISSOR_TEST);
  }
  ensureTarget() {
    const gl = this.gl, w = this.canvas.width, h = this.canvas.height;
    if (this.fbo && this.fbo.w === w && this.fbo.h === h) return this.fbo;
    if (this.fbo) { gl.deleteFramebuffer(this.fbo.fb); gl.deleteTexture(this.fbo.tex); gl.deleteRenderbuffer(this.fbo.depth); }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    const depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    // DEPTH_STENCIL is 24-bit depth on WebGL 1 implementations, matching the visible framebuffer's precision.
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_STENCIL, w, h);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, depth);
    this.fbo = {fb, tex, depth, w, h};
    return this.fbo;
  }
  // Frontmost point under (x, y) in device pixels (GL origin bottom-left): the id pass uses the same camera,
  // point sizes, clipping and depth test as the visible pass, so the closest id pixel is the visible point.
  pick(frame, pane, x, y, radius) {
    const gl = this.gl, target = this.ensureTarget();
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb);
    gl.viewport(0, 0, target.w, target.h);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.viewport(pane.x, pane.y, pane.w, pane.h);
    this.drawPoints(this.buffers.ids, pane, frame, true);
    const x0 = Math.max(pane.x, Math.round(x) - radius), y0 = Math.max(pane.y, Math.round(y) - radius);
    const x1 = Math.min(pane.x + pane.w - 1, Math.round(x) + radius), y1 = Math.min(pane.y + pane.h - 1, Math.round(y) + radius);
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    let best = -1, bestDistance = Infinity;
    if (w > 0 && h > 0) {
      const data = new Uint8Array(4 * w * h);
      gl.readPixels(x0, y0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const o = 4 * (j * w + i), id = data[o] | (data[o + 1] << 8) | (data[o + 2] << 16);
        if (!id) continue;
        const d = (x0 + i - x) ** 2 + (y0 + j - y) ** 2;
        if (d < bestDistance) { bestDistance = d; best = id - 1; }
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return best;
  }
}

// ------------------------------------------------------------------ data

const store = {catalog: null, manifests: new Map(), layers: new Map(), licensed: new Map(), listeners: new Set()};

async function fetchBuffer(url, bytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url + ': HTTP ' + response.status);
  const buffer = await response.arrayBuffer();
  if (bytes !== undefined && buffer.byteLength !== bytes) throw new Error(url + ' has ' + buffer.byteLength + ' bytes, expected ' + bytes);
  return buffer;
}

async function loadCatalog() {
  if (!store.catalog) {
    store.catalog = fetch(ROOT + 'catalog.json', {cache: 'no-cache'}).then(r => {
      if (!r.ok) throw new Error('Scene catalog: HTTP ' + r.status);
      return r.json();
    });
  }
  return store.catalog;
}

async function loadManifest(scan) {
  if (!store.manifests.has(scan)) {
    store.manifests.set(scan, fetch(ROOT + scan + '/manifest.json', {cache: 'no-cache'}).then(r => {
      if (!r.ok) throw new Error(scan + ' manifest: HTTP ' + r.status);
      return r.json();
    }).then(m => {
      if (m.format !== 'loc3d-native-1' || m.scan !== scan) throw new Error('Unexpected scene package for ' + scan);
      return m;
    }));
  }
  return store.manifests.get(scan);
}

function checkPalette(palette, name) {
  // Palettes are 8-bit display colors; a 0-1 palette read as 0-255 renders black, so refuse it.
  const flat = palette.flat();
  if (!flat.every(v => Number.isInteger(v) && v >= 0 && v <= 255) || Math.max(...flat) <= 1) {
    throw new Error(name + ' palette is not in 8-bit units');
  }
  return Uint8Array.from(flat);
}

async function loadLayers(scan) {
  if (store.layers.has(scan)) return store.layers.get(scan);
  const task = (async () => {
    const m = await loadManifest(scan);
    const base = ROOT + scan + '/', n = m.points, cells = m.cells, dims = m.features.dimensions;
    const get = (file, bytes) => fetchBuffer(base + file.file, bytes ?? file.bytes);
    const jobs = {
      vertices: get(m.files.vertices, 4 * n), cells: get(m.files.cells, 4 * n), features: get(m.files.features, cells * dims),
      pca: get(m.files.pca, 3 * cells), kmeans: get(m.files.kmeans, 2 * n),
      queries: Promise.all(m.queries.map(q => get(q.scores, cells)))
    };
    for (const key of ['mask3d', 'agile3d', 'parts', 'neighbor']) if (m[key]) jobs[key] = get(m[key].file);
    const keys = Object.keys(jobs), values = await Promise.all(Object.values(jobs));
    const raw = Object.fromEntries(keys.map((k, i) => [k, values[i]]));
    // Reduced descriptors: int8 codes x per-dimension scale, renormalized so dot products are cosines.
    const codes = new Int8Array(raw.features), feats = new Float32Array(cells * dims), scale = m.features.scale;
    for (let c = 0; c < cells; c++) {
      let norm = 0;
      for (let d = 0; d < dims; d++) { const v = codes[c * dims + d] * scale[d]; feats[c * dims + d] = v; norm += v * v; }
      norm = 1 / Math.sqrt(norm || 1);
      for (let d = 0; d < dims; d++) feats[c * dims + d] *= norm;
    }
    const layer = {
      m, n, cellCount: cells, dims, feats, vertices: new Uint32Array(raw.vertices), cells: new Uint32Array(raw.cells),
      pca: new Uint8Array(raw.pca), kmeans: new Uint16Array(raw.kmeans), queries: raw.queries.map(b => new Uint8Array(b)),
      kmeansPalette: checkPalette(m.kmeans.palette, 'K-means')
    };
    if (raw.mask3d) { layer.mask3d = new Uint8Array(raw.mask3d); layer.maskPalette = checkPalette(m.mask3d.palette, 'Mask3D'); }
    if (raw.agile3d) layer.agile3d = new Uint8Array(raw.agile3d);
    if (raw.parts) layer.parts = new Uint8Array(raw.parts);
    if (raw.neighbor) layer.neighbor = new Uint8Array(raw.neighbor);
    for (const [name, array] of [['mask3d', layer.mask3d], ['agile3d', layer.agile3d], ['parts', layer.parts]]) {
      if (array && array.length !== n) throw new Error(name + ' layer does not match the display points');
    }
    if (layer.neighbor && layer.neighbor.length !== m.neighbor.clicks.length * cells) throw new Error('Neighbor layer size mismatch');
    for (let i = 0; i < n; i++) if (layer.cells[i] >= cells) throw new Error('Cell index out of range');
    return layer;
  })();
  store.layers.set(scan, task);
  task.catch(() => store.layers.delete(scan));
  return task;
}

async function loadGeometry(scan) {
  const m = await loadManifest(scan);
  if (store.licensed.has(scan)) return store.licensed.get(scan);
  if (!m.files.positions || !m.files.rgb) return null;
  const [pos, rgb] = await Promise.all([fetchBuffer(ROOT + scan + '/' + m.files.positions.file, 6 * m.points),
                                       fetchBuffer(ROOT + scan + '/' + m.files.rgb.file, 3 * m.points)]);
  return {positions: new Uint16Array(pos), rgb: new Uint8Array(rgb), source: 'package'};
}

// ---- licensed copies: official PLY files read and verified in the browser, never uploaded

const PLY = {float: 'Float32', float32: 'Float32', double: 'Float64', uchar: 'Uint8', uint8: 'Uint8', char: 'Int8', int8: 'Int8',
             ushort: 'Uint16', uint16: 'Uint16', short: 'Int16', int16: 'Int16', int: 'Int32', int32: 'Int32', uint: 'Uint32', uint32: 'Uint32'};
const SIZE = {Float32: 4, Float64: 8, Uint8: 1, Int8: 1, Uint16: 2, Int16: 2, Int32: 4, Uint32: 4};

async function plyHeader(file) {
  const head = new Uint8Array(await file.slice(0, 65536).arrayBuffer());
  const text = new TextDecoder('ascii').decode(head);
  const end = text.indexOf('end_header');
  if (!text.startsWith('ply') || end < 0) throw new Error(file.name + ' is not a PLY file');
  const offset = end + 'end_header'.length + (text[end + 10] === '\r' ? 2 : 1);
  const lines = text.slice(0, end).split(/\r?\n/).map(s => s.trim().split(/\s+/));
  if (!lines.some(l => l[0] === 'format' && l[1] === 'binary_little_endian')) throw new Error(file.name + ' is not a binary little-endian PLY');
  const first = lines.find(l => l[0] === 'element');
  if (!first || first[1] !== 'vertex') throw new Error(file.name + ' does not start with vertices');
  const props = [];
  let current = null, stride = 0;
  for (const l of lines) {
    if (l[0] === 'element') current = l[1];
    else if (l[0] === 'property' && current === 'vertex') {
      if (l[1] === 'list') throw new Error('List property in the vertex element');
      const type = PLY[l[1]];
      props.push({name: l[2], type, offset: stride});
      stride += SIZE[type];
    }
  }
  return {count: Number(first[2]), props, stride, offset};
}

async function plyVertices(file, header) {
  const bytes = await file.slice(header.offset, header.offset + header.count * header.stride).arrayBuffer();
  if (bytes.byteLength !== header.count * header.stride) throw new Error(file.name + ' is truncated');
  const view = new DataView(bytes), prop = name => header.props.find(p => p.name === name);
  const read = p => (i => view['get' + p.type](i * header.stride + p.offset, true));
  const [x, y, z] = ['x', 'y', 'z'].map(k => read(prop(k)));
  const xyz = new Float32Array(3 * header.count);
  for (let i = 0; i < header.count; i++) { xyz[3 * i] = x(i); xyz[3 * i + 1] = y(i); xyz[3 * i + 2] = z(i); }
  let rgb = null;
  if (prop('red') && prop('green') && prop('blue')) {
    const [r, g, b] = ['red', 'green', 'blue'].map(k => read(prop(k)));
    rgb = new Uint8Array(3 * header.count);
    for (let i = 0; i < header.count; i++) { rgb[3 * i] = r(i); rgb[3 * i + 1] = g(i); rgb[3 * i + 2] = b(i); }
  }
  return {xyz, rgb};
}

async function sha256(buffer) {
  if (!crypto.subtle) throw new Error('Verification needs a secure (https) page');
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join('');
}

async function loadLicensedFiles(files, wanted) {
  const catalog = await loadCatalog();
  const locked = catalog.scans.filter(s => !s.public && s.official);
  const results = [];
  for (const file of files) {
    try {
      const header = await plyHeader(file);
      const named = locked.filter(s => file.name === s.official.file && s.official.vertices === header.count);
      const candidates = named.length ? named : locked.filter(s => s.official.vertices === header.count);
      if (!candidates.length) { results.push({file: file.name, ok: false, message: 'no scene on this page has ' + header.count.toLocaleString() + ' vertices'}); continue; }
      const {xyz, rgb} = await plyVertices(file, header);
      const digest = await sha256(xyz.buffer);
      const match = candidates.find(s => s.xyz_sha256 === digest);
      if (!match) { results.push({file: file.name, ok: false, message: 'the vertex coordinates do not match the scan used in the paper'}); continue; }
      const m = await loadManifest(match.scan), layer = await loadLayers(match.scan);
      const lo = m.bounds[0], span = m.bounds[1].map((v, i) => Math.max(v - lo[i], 1e-9));
      const positions = new Uint16Array(3 * m.points), colors = new Uint8Array(3 * m.points);
      for (let i = 0; i < m.points; i++) {
        const v = layer.vertices[i];
        for (let k = 0; k < 3; k++) {
          positions[3 * i + k] = Math.max(0, Math.min(65535, Math.round((xyz[3 * v + k] - lo[k]) / span[k] * 65535)));
          colors[3 * i + k] = rgb ? rgb[3 * v + k] : 180;
        }
      }
      store.licensed.set(match.scan, {positions, rgb: colors, source: 'licensed', file: file.name});
      results.push({file: file.name, ok: true, scan: match.scan, name: match.name});
    } catch (error) {
      results.push({file: file.name, ok: false, message: error.message});
    }
  }
  for (const listener of store.listeners) listener(results, wanted);
  return results;
}

// ------------------------------------------------------------------ viewer

const LABELS = {
  rgb: () => 'Input RGB', pca: () => 'LOC3D · Feature PCA', similarity: v => 'LOC3D · ' + (v.query && v.query.live ? 'Cosine similarity (live)' : 'Cosine similarity'),
  kmeans: v => 'LOC3D · Spherical k-means (K = ' + v.layer.m.kmeans.k + ')', mask3d: () => 'Fine-tuned Mask3D (LOC3D backbone)',
  agile3d: v => 'LOC3D + AGILE3D · ' + v.layer.m.agile3d.steps[v.step].label, segment3d: () => 'Segment3D', loc3dpart: () => 'LOC3D',
  neighbor: v => 'LOC3D · max cosine to ' + (v.step + 1) + (v.step ? ' clicks' : ' click')
};

export class NativeViewer {
  constructor(host, options = {}) {
    this.host = host;
    this.options = options;
    this.layout = options.layout || 'side';
    this.wipe = 0.5;
    this.camera = new Camera();
    this.mode = 'similarity';
    this.step = 0;
    this.query = null;
    this.colorCache = new Map();
    this.slots = {a: null, b: null};
    this.pending = false;
    this.token = 0;
    this.build();
    store.listeners.add(results => this.onLicensed(results));
  }

  build() {
    const stage = this.stage = el('div', 'nx-stage');
    this.canvas = el('canvas', 'nx-canvas');
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('role', 'application');
    this.canvas.setAttribute('aria-label', CAMERA_LABEL + ' Click or tap a surface to query it, or press Enter to query the center.');
    this.labels = [el('span', 'nx-label'), el('span', 'nx-label')];
    const labels = el('div', 'nx-labels');
    labels.append(...this.labels);
    this.divider = el('div', 'nx-divider');
    this.divider.innerHTML = '<span aria-hidden="true"><svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m7 6-4 4 4 4m6-8 4 4-4 4"/></svg></span>';
    this.range = el('input', 'nx-range');
    Object.assign(this.range, {type: 'range', min: 0, max: 100, value: 50});
    this.range.setAttribute('aria-label', 'Divider between the two readouts');
    this.divider.hidden = this.range.hidden = this.layout !== 'wipe';
    this.overlay = el('div', 'nx-overlay');
    this.overlay.hidden = true;
    this.hint = el('div', 'nx-hint', CAMERA_HINT + ' · click a surface to query');
    stage.append(this.canvas, labels, this.divider, this.range, this.overlay, this.hint);
    this.host.append(stage);
    try {
      this.renderer = new Renderer(this.canvas);
    } catch (error) {
      this.renderer = null;
      this.showMessage('Native 3D needs WebGL', error.message);
    }
    this.bindInput();
    new ResizeObserver(() => this.resize()).observe(stage);
    new MutationObserver(() => this.requestRender()).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    this.range.addEventListener('input', () => { this.wipe = this.range.value / 100; this.placeDivider(); this.requestRender(); });
  }

  emit(type, detail) { this.host.dispatchEvent(new CustomEvent('nx:' + type, {detail, bubbles: true})); }

  showMessage(title, text, extra) {
    this.overlay.replaceChildren();
    const card = el('div', 'nx-message');
    card.append(el('strong', '', title));
    if (text) card.append(el('p', '', text));
    if (extra) card.append(extra);
    this.overlay.append(card);
    this.overlay.hidden = false;
  }

  async open(scan, state = {}) {
    const token = ++this.token;
    this.requestedState = state;
    this.scan = scan;
    if (!this.renderer) { this.showMessage('Native 3D needs WebGL', 'This browser could not create a WebGL context, so the scan cannot be drawn.'); return; }
    this.layer = null;
    this.geometry = null;
    this.colorCache.clear();
    this.slots = {a: null, b: null};
    this.overlay.hidden = true;
    this.stage.setAttribute('aria-busy', 'true');
    this.emit('loading', {scan});
    try {
      const m = await loadManifest(scan);
      if (token !== this.token) return;
      this.manifest = m;
      const geometry = await loadGeometry(scan);
      if (token !== this.token) return;
      if (!geometry) {
        this.stage.removeAttribute('aria-busy');
        this.emit('locked', {scan, manifest: m});
        this.showLock(m);
        this.requestRender();
        return;
      }
      const started = performance.now();
      const layer = await loadLayers(scan);
      if (token !== this.token) return;
      this.layer = layer;
      this.geometry = geometry;
      if (this.renderer) this.renderer.setGeometry(geometry.positions, m.points);
      this.setState(state, true);
      this.loadMs = performance.now() - started;
      this.stage.removeAttribute('aria-busy');
      this.emit('ready', {scan, manifest: m, loadMs: this.loadMs, source: geometry.source});
    } catch (error) {
      if (token !== this.token) return;
      this.stage.removeAttribute('aria-busy');
      this.showMessage('This scene could not be loaded', error.message);
      this.emit('error', {scan, error});
    }
  }

  available(mode) { return !!(this.layer && MODES[mode] && (!MODES[mode].needs || this.layer[MODES[mode].needs])); }
  modes() { return Object.keys(MODES).filter(k => this.available(k)); }

  setState(state, reset) {
    const mode = LEGACY[state.mode] || state.mode;
    this.mode = mode && this.available(mode) ? mode : (this.available(this.options.mode) ? this.options.mode : 'similarity');
    const steps = this.stepCount();
    this.step = Math.max(0, Math.min(steps - 1, Number.isFinite(state.step) ? state.step : steps - 1));
    if (reset || state.query !== undefined) this.query = {saved: 0};
    if (reset) this.resetView(); else this.frameFor();
    this.refresh();
  }

  stepCount() {
    const m = this.layer && this.layer.m;
    if (!m) return 1;
    if (this.mode === 'agile3d') return m.agile3d.steps.length;
    if (this.mode === 'parts') return m.parts.states.length;
    if (this.mode === 'neighbor') return m.neighbor.clicks.length;
    return 1;
  }

  setMode(mode, startAtFirstStep = false) {
    if (!this.available(mode) || mode === this.mode) return;
    const before = this.mode;
    this.mode = mode;
    this.step = startAtFirstStep ? 0 : this.stepCount() - 1;
    if (['parts', 'neighbor', 'agile3d'].includes(mode) || ['parts', 'neighbor', 'agile3d'].includes(before)) this.frameFor();
    this.refresh();
  }

  setStep(step) { this.step = Math.max(0, Math.min(this.stepCount() - 1, step)); this.refresh(); }

  // Use an experiment's display crop when supplied, otherwise use the scene crop.
  clip() {
    const m = this.manifest, cam = m.camera || {};
    if (this.mode === 'parts' && m.parts) return {lo: m.parts.crop[0], hi: m.parts.crop[1]};
    if (this.mode === 'agile3d' && m.agile3d?.crop) return {lo: m.agile3d.crop[0], hi: m.agile3d.crop[1]};
    const lo = [-1e9, -1e9, -1e9], hi = [1e9, 1e9, 1e9];
    if (cam.zmax != null) hi[2] = cam.zmax;
    // The paper crop can be stored per axis ([[xlo, xhi], [ylo, yhi], [zlo, zhi]]).
    const crop = cam.crop && (cam.crop.length === 3 ? [cam.crop.map(r => r[0]), cam.crop.map(r => r[1])] : cam.crop);
    if (crop) for (let k = 0; k < 3; k++) { lo[k] = Math.max(lo[k], crop[0][k]); hi[k] = Math.min(hi[k], crop[1][k]); }
    return {lo, hi};
  }

  visibleBounds() {
    const {lo: clo, hi: chi} = this.clip(), m = this.manifest, pos = this.geometry.positions;
    const lo = m.bounds[0], span = m.bounds[1].map((v, i) => v - lo[i]);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    const step = Math.max(1, Math.floor(m.points / 60000));
    for (let i = 0; i < m.points; i += step) {
      const p = [0, 1, 2].map(k => lo[k] + pos[3 * i + k] / 65535 * span[k]);
      if (p.some((v, k) => v < clo[k] || v > chi[k])) continue;
      for (let k = 0; k < 3; k++) { if (p[k] < min[k]) min[k] = p[k]; if (p[k] > max[k]) max[k] = p[k]; }
    }
    return min[0] === Infinity ? m.bounds : [min, max];
  }

  frameFor() {
    if (!this.geometry) return;
    const m = this.manifest, aspect = this.paneAspect();
    this.needsFit = !(aspect > 0 && Number.isFinite(aspect));
    if (this.needsFit) return;
    const cam = m.camera || {};
    let bounds = this.visibleBounds(), yaw = cam.yaw ?? 135, elevation = cam.elevation ?? 50;
    if (this.mode === 'neighbor' && m.neighbor) {
      bounds = m.neighbor.focus || bounds;
      yaw = m.neighbor.camera.azimuth_deg; elevation = m.neighbor.camera.elevation_deg;
    } else if (this.mode === 'agile3d' && m.agile3d?.crop) {
      bounds = m.agile3d.crop;
      yaw = m.agile3d.camera?.yaw ?? yaw;
      elevation = m.agile3d.camera?.elevation ?? elevation;
    } else if (this.mode === 'agile3d' && m.agile3d && m.agile3d.focus) {
      const f = m.agile3d.focus, pad = f[1].map((v, i) => Math.max(0.6, (v - f[0][i]) * 0.9));
      bounds = [f[0].map((v, i) => v - pad[i]), f[1].map((v, i) => v + pad[i])];
    }
    this.camera.yaw = yaw;
    this.camera.elevation = elevation;
    this.camera.fit(bounds[0], bounds[1], aspect);
    this.home = this.camera.state();
    this.requestRender();
  }

  resetView() { this.frameFor(); this.emit('camera', this.camera.state()); }

  // ---------------------------------------------------------------- colors

  colors(content) {
    const key = content === 'similarity' ? 'similarity:' + this.queryKey()
      : ['agile3d', 'segment3d', 'loc3dpart', 'neighbor'].includes(content) ? content + ':' + this.step : content;
    if (this.colorCache.has(key)) return this.colorCache.get(key);
    const L = this.layer, n = L.n, rgb = this.geometry.rgb, out = new Uint8Array(3 * n);
    const paint = (palette, labels) => { for (let i = 0; i < n; i++) { const c = 3 * labels[i]; out[3 * i] = palette[c]; out[3 * i + 1] = palette[c + 1]; out[3 * i + 2] = palette[c + 2]; } };
    const heat = (score) => {   // score(i) in 0..255; a little luminance keeps surface cues (as in the paper figures)
      for (let i = 0; i < n; i++) {
        const s = score(i), light = (rgb[3 * i] * 0.213 + rgb[3 * i + 1] * 0.715 + rgb[3 * i + 2] * 0.072) / 255, shade = 0.88 + 0.12 * light;
        out[3 * i] = LUT[3 * s] * shade; out[3 * i + 1] = LUT[3 * s + 1] * shade; out[3 * i + 2] = LUT[3 * s + 2] * shade;
      }
    };
    const highlight = (on) => {
      for (let i = 0; i < n; i++) {
        if (on(i)) { for (let k = 0; k < 3; k++) out[3 * i + k] = MASK[k] * 0.85 + rgb[3 * i + k] * 0.15; }
        else { const g = (rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) / 3; for (let k = 0; k < 3; k++) out[3 * i + k] = 120 + 0.45 * (0.4 * rgb[3 * i + k] + 0.6 * g); }
      }
    };
    if (content === 'rgb') out.set(rgb);
    else if (content === 'pca') for (let i = 0; i < n; i++) { const c = 3 * L.cells[i]; out[3 * i] = L.pca[c]; out[3 * i + 1] = L.pca[c + 1]; out[3 * i + 2] = L.pca[c + 2]; }
    else if (content === 'kmeans') paint(L.kmeansPalette, L.kmeans);
    else if (content === 'mask3d') paint(L.maskPalette, L.mask3d);
    else if (content === 'similarity') {
      // Point similarity spans cosine SIM_FLOOR..1: everything at or below the floor takes the bottom (blue) color.
      const scores = this.scores(), ramp = simRamp();
      heat(i => ramp[scores[L.cells[i]]]);
    } else if (content === 'agile3d') highlight(i => (L.agile3d[i] >> this.step) & 1);
    else if (content === 'segment3d') highlight(i => (L.parts[i] >> this.step) & 1);
    else if (content === 'loc3dpart') highlight(i => (L.parts[i] >> (3 + this.step)) & 1);
    else if (content === 'neighbor') { const row = L.neighbor.subarray(this.step * L.cellCount, (this.step + 1) * L.cellCount), ramp = simRamp(); heat(i => ramp[row[L.cells[i]]]); }
    if (this.colorCache.size > 12) this.colorCache.delete(this.colorCache.keys().next().value);
    this.colorCache.set(key, out);
    return out;
  }

  queryKey() { return this.query.live ? 'p' + this.query.point : 's' + this.query.saved; }

  // Cosine to the query cell for every cell, as 0..255. Saved paper queries use the full 72-D scores.
  scores() {
    const L = this.layer;
    if (!this.query.live) return L.queries[this.query.saved];
    if (this.query.cache) return this.query.cache;
    const dims = L.dims, f = L.feats, q = L.cells[this.query.point] * dims, out = new Uint8Array(L.cellCount);
    const started = performance.now();
    for (let c = 0; c < L.cellCount; c++) {
      let s = 0;
      const o = c * dims;
      for (let d = 0; d < dims; d++) s += f[o + d] * f[q + d];
      out[c] = s <= 0 ? 0 : s >= 1 ? 255 : Math.round(255 * s);
    }
    this.query.ms = performance.now() - started;
    this.query.cache = out;
    return out;
  }

  queryPoint() { return this.query.live ? this.query.point : this.layer.m.queries[this.query.saved].point; }

  pointXYZ(i) {
    const m = this.manifest, p = this.geometry.positions, lo = m.bounds[0];
    return [0, 1, 2].map(k => lo[k] + p[3 * i + k] / 65535 * (m.bounds[1][k] - lo[k]));
  }

  marks() {
    const m = this.layer.m, dpr = this.dpr, out = [];
    const click = (point, sign, size = 15) => out.push({p: this.pointXYZ(point), color: sign === 'negative' ? [224, 49, 49] : [47, 158, 68], size: size * dpr});
    if (this.mode === 'agile3d') m.agile3d.steps[this.step].clicks.forEach(([p, s], i, clicks) => click(p, s, i === clicks.length - 1 ? 19 : 15));
    else if (this.mode === 'parts') m.parts.states[this.step].clicks.forEach(([p, s]) => click(p, s));
    else if (this.mode === 'neighbor') m.neighbor.clicks.slice(0, this.step + 1).forEach(([p, s]) => click(p, s));
    else if (this.mode === 'similarity') out.push({p: this.pointXYZ(this.queryPoint()), color: [20, 20, 20], size: 19 * dpr});
    return out;
  }

  refresh() {
    if (!this.layer) return;
    const [a, b] = MODES[this.mode].panes;
    for (const [slot, content] of [['a', a], ['b', b]]) {
      const colors = this.colors(content);
      if (this.slots[slot] !== colors && this.renderer) { this.renderer.setColors(slot, colors); this.slots[slot] = colors; }
    }
    this.labels[0].textContent = LABELS[a](this);
    this.labels[1].textContent = LABELS[b](this);
    const replay = this.mode === 'agile3d';
    this.canvas.setAttribute('aria-label', CAMERA_LABEL + (replay ? ' Use the recorded click controls to step through the masks.' : ' Click or tap a surface to query it, or press Enter to query the center.'));
    this.hint.textContent = CAMERA_HINT + (replay ? '' : ' · click a surface to query');
    this.requestRender();
    this.emit('state', this.describe());
  }

  describe() {
    const m = this.layer.m;
    return {scan: this.scan, mode: this.mode, step: this.step, steps: this.stepCount(), modes: this.modes(), manifest: m,
            query: this.query && {live: !!this.query.live, point: this.queryPoint(), ms: this.query.ms, saved: this.query.saved}};
  }

  // ---------------------------------------------------------------- layout and drawing

  get dpr() { return Math.min(2, window.devicePixelRatio || 1); }

  paneRects() {
    const W = this.canvas.width, H = this.canvas.height, gap = Math.round(2 * this.dpr);
    if (this.layout === 'wipe') {
      const cut = Math.round(W * this.wipe);
      return [{x: 0, y: 0, w: W, h: H, slot: 'a', scissor: {x: 0, y: 0, w: cut, h: H}},
              {x: 0, y: 0, w: W, h: H, slot: 'b', scissor: {x: cut, y: 0, w: W - cut, h: H}}];
    }
    if (this.stacked) {
      const h = Math.floor((H - gap) / 2);
      return [{x: 0, y: H - h, w: W, h, slot: 'a'}, {x: 0, y: 0, w: W, h, slot: 'b'}];
    }
    const w = Math.floor((W - gap) / 2);
    return [{x: 0, y: 0, w, h: H, slot: 'a'}, {x: W - w, y: 0, w, h: H, slot: 'b'}];
  }

  paneAspect() {
    const r = this.stage.getBoundingClientRect();
    if (this.layout === 'wipe') return r.width / Math.max(1, r.height);
    return this.stacked ? r.width / Math.max(1, r.height / 2) : (r.width / 2) / Math.max(1, r.height);
  }

  resize() {
    const r = this.stage.getBoundingClientRect();
    this.stacked = this.layout !== 'wipe' && r.width < 640;
    this.stage.classList.toggle('is-stacked', !!this.stacked);
    this.stage.classList.toggle('is-wipe', this.layout === 'wipe');
    const w = Math.max(1, Math.round(r.width * this.dpr)), h = Math.max(1, Math.round(r.height * this.dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.placeDivider();
    if (this.needsFit && r.width > 0 && r.height > 0) this.frameFor();
    this.requestRender();
  }

  setLayout(layout) {
    this.layout = layout;
    this.divider.hidden = this.range.hidden = layout !== 'wipe';
    this.resize();
  }

  placeDivider() { this.stage.style.setProperty('--wipe', (this.wipe * 100) + '%'); }

  frame() {
    const m = this.manifest, lo = m.bounds[0], span = m.bounds[1].map((v, i) => v - lo[i]);
    const {lo: clipLo, hi: clipHi} = this.clip();
    const dark = document.documentElement.dataset.theme === 'dark';
    const panes = this.paneRects().map(p => {
      const aspect = p.w / p.h;
      return {...p, mvp: this.camera.matrix(aspect), focal: p.h / (2 * Math.tan(this.camera.fov / 2))};
    });
    // Use less overlap in the close-up so the splats preserve the mask boundary.
    const overlap = this.mode === 'agile3d' && m.agile3d?.crop ? 1.9 : 3.2;
    const size = (m.spacing_m || m.display_voxel_m || m.grid_m || 0.02) * overlap;
    return {panes, lo, span, clipLo, clipHi, size, background: dark ? [0.09, 0.09, 0.09] : [1, 1, 1], marks: this.marks()};
  }

  requestRender() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      if (!this.renderer || !this.layer || !this.geometry) return;
      const started = performance.now();
      this.renderer.render(this.frame());
      this.lastFrameMs = performance.now() - started;
      this.frames = (this.frames || 0) + 1;
    });
  }

  // ---------------------------------------------------------------- input

  paneAt(clientX, clientY) {
    const r = this.canvas.getBoundingClientRect(), s = this.canvas.width / r.width;
    const x = (clientX - r.left) * s, y = (r.bottom - clientY) * s;
    const frame = this.frame();
    const pane = frame.panes.find(p => { const q = p.scissor || p; return x >= q.x && x < q.x + q.w && y >= q.y && y < q.y + q.h; });
    return {frame, pane, x, y};
  }

  pickAt(clientX, clientY) {
    if (!this.renderer || !this.layer) return -1;
    const {frame, pane, x, y} = this.paneAt(clientX, clientY);
    if (!pane) return -1;
    return this.renderer.pick(frame, pane, x, y, Math.round(6 * this.dpr));
  }

  queryAt(clientX, clientY) {
    if (this.mode === 'agile3d') return -1;
    const point = this.pickAt(clientX, clientY);
    if (point < 0) { this.emit('miss', {}); return -1; }
    this.setQuery(point);
    return point;
  }

  setQuery(point) {
    this.query = {live: true, point};
    if (this.mode !== 'similarity') this.mode = 'similarity';
    this.refresh();
  }

  useSavedQuery(index = 0) { this.query = {saved: index}; if (this.mode !== 'similarity') this.mode = 'similarity'; this.refresh(); }

  bindInput() {
    const c = this.canvas, pointers = new Map();
    let gesture = null;
    const paneHeight = () => this.paneRects()[0].h / this.dpr;
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => {
      if (!this.layer) return;
      c.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
      this.hint.hidden = true;
      if (pointers.size === 1) gesture = {x: e.clientX, y: e.clientY, moved: 0, pan: e.button === 2 || e.shiftKey || e.ctrlKey || e.metaKey, t: performance.now()};
      else gesture = {pinch: this.pinchState(pointers), moved: 99};
    });
    c.addEventListener('pointermove', e => {
      const prev = pointers.get(e.pointerId);
      if (!prev || !gesture) return;
      const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
      pointers.set(e.pointerId, {x: e.clientX, y: e.clientY});
      if (pointers.size >= 2 && gesture.pinch) {
        const now = this.pinchState(pointers);
        this.camera.zoom(gesture.pinch.d / Math.max(1, now.d));
        this.camera.pan(now.x - gesture.pinch.x, now.y - gesture.pinch.y, paneHeight());
        gesture.pinch = now;
      } else if (pointers.size === 1) {
        gesture.moved += Math.abs(dx) + Math.abs(dy);
        if (gesture.moved < 4) return;
        if (gesture.pan) this.camera.pan(dx, dy, paneHeight()); else this.camera.orbit(dx, dy);
      }
      this.requestRender();
    });
    const end = e => {
      if (!pointers.has(e.pointerId)) return;
      pointers.delete(e.pointerId);
      if (gesture && !gesture.pinch && gesture.moved < 4 && e.type === 'pointerup' && (e.button === 0 || e.pointerType !== 'mouse')) {
        this.queryAt(e.clientX, e.clientY);
      }
      if (pointers.size === 0) { gesture = null; this.emit('camera', this.camera.state()); }
      else if (pointers.size === 1) gesture = {moved: 99, pan: false};
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', e => {
      if (!this.layer) return;
      e.preventDefault();
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      this.camera.zoom(Math.exp(delta * 0.0015));
      this.hint.hidden = true;
      this.requestRender();
    }, {passive: false});
    c.addEventListener('dblclick', e => {
      const point = this.pickAt(e.clientX, e.clientY);
      if (point >= 0) { this.camera.target = this.pointXYZ(point); this.requestRender(); }
    });
    c.addEventListener('keydown', e => {
      if (!this.layer) return;
      const k = e.key;
      if (k.startsWith('Arrow')) {
        const dx = k === 'ArrowLeft' ? -12 : k === 'ArrowRight' ? 12 : 0, dy = k === 'ArrowUp' ? -12 : k === 'ArrowDown' ? 12 : 0;
        if (e.shiftKey) this.camera.pan(dx * 2, dy * 2, paneHeight()); else this.camera.orbit(dx, dy);
      } else if (k === '+' || k === '=') this.camera.zoom(0.85);
      else if (k === '-' || k === '_') this.camera.zoom(1 / 0.85);
      else if (k === '0' || k === 'Home') this.resetView();
      else if (k === 'Enter' || k === ' ') {
        const r = c.getBoundingClientRect(), pane = this.paneRects()[this.layout === 'wipe' ? 0 : 1];
        const s = r.width / c.width;
        this.queryAt(r.left + (pane.x + pane.w / 2) * s, r.bottom - (pane.y + pane.h / 2) * s);
      } else return;
      e.preventDefault();
      this.requestRender();
    });
    // Wipe divider: a handle drag moves the divider; anywhere else orbits.
    let dragging = null;
    this.divider.addEventListener('pointerdown', e => { dragging = e.pointerId; this.divider.setPointerCapture(e.pointerId); e.preventDefault(); });
    this.divider.addEventListener('pointermove', e => {
      if (dragging !== e.pointerId) return;
      const r = this.stage.getBoundingClientRect();
      this.wipe = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      this.range.value = Math.round(this.wipe * 100);
      this.placeDivider();
      this.requestRender();
    });
    const release = () => { dragging = null; };
    this.divider.addEventListener('pointerup', release);
    this.divider.addEventListener('pointercancel', release);
  }

  pinchState(pointers) {
    const [a, b] = [...pointers.values()];
    return {d: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2};
  }

  // ---------------------------------------------------------------- licensed copies

  showLock(m) {
    const g = m.geometry, lic = g.license, official = g.official_file;
    const box = el('div', 'nx-lock-body');
    box.append(el('p', '', lic.terms + ' do not allow this page to redistribute the scan. ' + lic.restriction));
    if (official) {
      const p = el('p');
      p.append('To explore it natively, load your own licensed copy of ');
      p.append(el('code', '', official.relative_path));
      p.append('. The file is read and checked in your browser (SHA-256 of its ' + official.vertices.toLocaleString() + ' vertex coordinates) and is never uploaded.');
      const label = el('label', 'nx-file');
      const input = el('input');
      Object.assign(input, {type: 'file', accept: '.ply', multiple: true});
      label.append(el('span', '', 'Load licensed ' + m.dataset + ' file…'), input);
      input.addEventListener('change', async () => {
        if (!input.files.length) return;
        label.classList.add('is-busy');
        status.textContent = 'Reading and verifying ' + [...input.files].map(f => f.name).join(', ') + '…';
        const results = await loadLicensedFiles([...input.files], m.scan);
        label.classList.remove('is-busy');
        status.textContent = results.map(r => r.ok ? '✓ ' + r.file + ': ' + r.name : '✗ ' + r.file + ': ' + r.message).join(' · ');
      });
      const status = el('p', 'nx-lock-status');
      status.setAttribute('role', 'status');
      box.append(p, label, status);
    } else {
      box.append(el('p', '', 'There is no verified route to load a licensed copy of this scan in the browser yet.'));
    }
    const route = el('p', 'nx-lock-route');
    route.append(el('strong', '', 'To publish it here: '), lic.route);
    box.append(route);
    this.showMessage(m.name + ' · ' + m.dataset + ' scan not redistributable', '', box);
  }

  onLicensed(results) {
    if (this.scan && !this.layer && results.some(r => r.ok && r.scan === this.scan)) this.open(this.scan, this.requestedState);
    this.emit('licensed', results);
  }
}

// ------------------------------------------------------------------ explorer (scene cards + controls)

const GROUPS = [
  ['teaser', 'Teaser'], ['query', 'Point queries'], ['gallery', 'Scene gallery'], ['mask3d', 'Fine-tuned Mask3D'],
  ['agile3d', 'AGILE3D clicks'], ['parts', 'Objects to parts'], ['replica', 'Replica']
];

function readParams() {
  const p = new URLSearchParams(location.search);
  const scan = p.get('scene') || p.get('orbit');
  const mode = p.get('mode') || p.get('readout');
  const step = p.has('step') ? Number(p.get('step')) - 1 : undefined;
  return {scan, mode, step: Number.isFinite(step) ? step : undefined};
}

function stepLabels(viewer) {
  const m = viewer.layer.m;
  if (viewer.mode === 'agile3d') return m.agile3d.steps.map(s => s.label);
  if (viewer.mode === 'parts') return m.parts.states.map(s => s.label);
  if (viewer.mode === 'neighbor') return m.neighbor.clicks.map((_, i) => (i + 1) + (i ? ' clicks' : ' click'));
  return [];
}

const SIM_FLOOR = 0.5;
// Cosine scores (0..255 for 0..1) to ramp positions: at or below SIM_FLOOR takes the bottom (blue) color.
function simRamp() {
  const ramp = new Uint8Array(256), lo = SIM_FLOOR * 255;
  for (let s = 0; s < 256; s++) ramp[s] = Math.round(255 * Math.max(0, Math.min(1, (s - lo) / (255 - lo))));
  return ramp;
}

function legend(viewer) {
  const node = el('span', 'nx-legend');
  const mode = viewer.mode, m = viewer.layer.m;
  if (mode === 'similarity' || mode === 'neighbor') {
    const bar = el('i', 'nx-ramp');
    bar.style.background = 'linear-gradient(90deg,' + [0, 64, 128, 191, 255].map((s, i) => 'rgb(' + LUT[3 * s] + ',' + LUT[3 * s + 1] + ',' + LUT[3 * s + 2] + ') ' + (i * 25) + '%').join(',') + ')';
    node.append(el('span', '', 'Cosine ≤ ' + SIM_FLOOR), bar, el('span', '', '1'));
  } else if (mode === 'kmeans' || mode === 'compare' || mode === 'mask3d') {
    const sw = el('span', 'nx-swatches');
    const palette = mode === 'mask3d' ? m.mask3d.palette : m.kmeans.palette;
    palette.slice(1, 9).forEach(c => { const i = el('i'); i.style.background = 'rgb(' + c.join(',') + ')'; sw.append(i); });
    node.append(sw, el('span', '', mode === 'mask3d' ? m.mask3d.masks + ' masks · gray = no mask' : 'K = ' + m.kmeans.k + ' · gray = background, excluded from the fit'));
  } else if (mode === 'agile3d' || mode === 'parts') {
    const i = el('i', 'nx-mask'), p = el('i', 'nx-click'), n = el('i', 'nx-click is-negative');
    node.append(i, el('span', '', 'Predicted mask'), p, el('span', '', 'Positive click'), n, el('span', '', 'Negative click'));
  }
  return node;
}

// Keep figure numbering in the UI. The packaged scenes use the original supplement labels.
function sourceLabel(entry) {
  if (entry.layers.includes('parts')) return 'Supplementary Fig. 10 · objects to parts';
  const gallery = {'ScanNet': 13, 'ScanNet++': 14, 'S3DIS': 15}[entry.dataset];
  const source = entry.source || '';
  if (gallery && source.startsWith('Point queries')) return 'Point queries · Supplementary Fig. ' + gallery;
  if (gallery && source.startsWith('Supplementary scene gallery')) {
    return entry.dataset === 'ScanNet' ? 'Fig. 13 scene · 2 cm viewer' : 'Supplementary scene gallery · Fig. ' + gallery;
  }
  return source;
}

function note(viewer) {
  const m = viewer.layer.m, mode = viewer.mode, f = m.features;
  const fid = f.fidelity;
  const reduced = 'Live queries use ' + f.dimensions + ' of ' + f.native_dimensions + ' LOC3D dimensions (int8, ' +
    'uncentered projection; on this scan r = ' + fid.pearson.toFixed(4) + ' and top-5% overlap ' + fid.top5_percent_overlap.toFixed(2) +
    ' against the full ' + f.native_dimensions + '-D cosine). This is a qualitative readout; the paper\'s metrics use full-dimensional descriptors.';
  if (mode === 'similarity') {
    const q = viewer.query.live ? 'Cosine to the point you picked.' : m.queries[viewer.query.saved].label + ': full ' + f.native_dimensions + '-D cosine, as in the paper.';
    return q + ' ' + reduced;
  }
  if (m.dataset === 'ScanNet' && m.grid_m === 0.02 && m.pca.protocol.startsWith('paper gallery')) {
    if (mode === 'pca') return 'The viewer shows the first three principal components of all 2 cm cells with a shared color scale. Figure 13 uses 5 cm cells.';
    if (mode === 'kmeans') return 'The viewer uses 2 cm cells for a subset of ScanNet200 objects. We fit spherical k-means on foreground cells with one cluster per retained object. We select the highest mean cosine across five runs and match colors after fitting. Figure 13 uses 5 cm cells.';
  }
  if (mode === 'pca') return 'Feature PCA: ' + m.pca.protocol + '.';
  if (mode === 'kmeans') return m.kmeans.protocol;
  if (mode === 'mask3d' || mode === 'compare') {
    const k = m.mask3d;
    return (mode === 'compare' ? 'Left: frozen LOC3D features clustered by spherical k-means. Right: ' : '') + k.model + ', ' + k.transfer +
      '. Checkpoint ' + k.checkpoint + ' (sha256 ' + k.checkpoint_sha256.slice(0, 12) + '…). Display: ' + k.display + '. Colors: ' + k.colors + '. Vertex order verified against this scan.';
  }
  if (mode === 'agile3d') return m.agile3d.model + '. Recorded clicks from the ' + m.agile3d.simulator + '; ' + m.agile3d.replay + '.';
  if (mode === 'parts') return 'Supplementary Fig. 10. We trained both AGILE3D heads on all 1,200 ScanNet training scenes with frozen backbones. Left: Segment3D (epoch 1,024). Right: LOC3D (epoch 1,100). The heads receive the same clicks. Each query clears the previous clicks.';
  if (mode === 'neighbor') return 'Left: input RGB. Right: ' + m.neighbor.score + '.';
  return '';
}

class Explorer {
  constructor(root) {
    this.root = root;
    root.classList.add('nx');
    root.replaceChildren();
    const picker = this.picker = el('div', 'nx-picker');
    this.filters = el('div', 'nx-filters');
    this.filters.setAttribute('role', 'group');
    this.filters.setAttribute('aria-label', 'Filter rooms');
    this.cards = el('div', 'nx-cards');
    this.cards.setAttribute('role', 'group');
    this.cards.setAttribute('aria-label', 'Choose a room');
    const pickerHead = el('div', 'nx-picker-head');
    this.count = el('span', 'nx-count');
    this.count.setAttribute('role', 'status');
    pickerHead.append(el('h3', '', 'Scenes'), this.count);
    picker.append(pickerHead, this.filters, this.cards);
    const view = this.view = el('div', 'nx-view');
    const head = el('div', 'nx-head');
    this.title = el('div', 'nx-title');
    this.tools = el('div', 'nx-tools');
    this.modeBar = el('div', 'nx-modes');
    this.modeBar.setAttribute('role', 'group');
    this.modeBar.setAttribute('aria-label', 'Readout');
    const layoutBar = el('div', 'nx-layout');
    layoutBar.setAttribute('role', 'group');
    layoutBar.setAttribute('aria-label', 'Comparison layout');
    for (const [layout, label] of [['side', 'Side by side'], ['wipe', 'Wipe']]) {
      const b = button(label, 'nx-tool');
      b.setAttribute('aria-pressed', String(layout === 'side'));
      b.addEventListener('click', () => {
        this.viewer.setLayout(layout);
        for (const control of layoutBar.children) control.setAttribute('aria-pressed', String(control === b));
      });
      layoutBar.append(b);
    }
    head.append(this.title, layoutBar, this.modeBar);
    this.stepsBar = el('div', 'nx-steps');
    this.stepsBar.setAttribute('role', 'group');
    const body = el('div', 'nx-body');
    view.append(head, this.stepsBar, body);
    this.viewer = new NativeViewer(body, {layout: 'side'});
    this.viewer.hint.hidden = true;
    const foot = el('div', 'nx-foot');
    this.status = el('span', 'nx-status');
    this.status.setAttribute('role', 'status');
    this.legendSlot = el('div', 'nx-legend-slot');
    foot.append(this.status, this.legendSlot, this.tools);
    this.protocol = el('details', 'nx-protocol');
    this.protocol.hidden = true;
    this.note = el('p', 'nx-note');
    this.protocol.append(el('summary', '', 'Scene and protocol'), this.note);
    const info = el('div', 'nx-info');
    info.append(el('span', '', CAMERA_HINT), this.protocol);
    view.append(foot, info);
    root.append(picker, view);
    this.buildTools();
    body.addEventListener('nx:state', e => this.sync(e.detail));
    body.addEventListener('nx:locked', e => this.locked(e.detail));
    body.addEventListener('nx:miss', () => { this.status.textContent = 'No surface under the pointer. Click a point of the scan.'; });
    body.addEventListener('nx:loading', e => { this.status.textContent = 'Loading ' + (this.entry(e.detail.scan)?.name || e.detail.scan) + '…'; });
    body.addEventListener('nx:error', e => { this.status.textContent = e.detail.error.message; });
    body.addEventListener('nx:licensed', () => this.renderCards());
    this.init();
  }

  entry(scan) { return this.catalog && this.catalog.scans.find(s => s.scan === scan); }

  buildTools() {
    const zoom = el('div', 'nx-zoom');
    zoom.setAttribute('role', 'group');
    zoom.setAttribute('aria-label', 'Zoom');
    for (const [label, symbol, factor] of [['Zoom out', '−', 1 / 0.85], ['Zoom in', '+', 0.85]]) {
      const b = button(symbol, 'nx-tool');
      b.title = label;
      b.setAttribute('aria-label', label);
      b.addEventListener('click', () => {
        this.viewer.camera.zoom(factor);
        this.viewer.requestRender();
      });
      zoom.append(b);
    }
    const top = button('Top view', 'nx-tool');
    top.addEventListener('click', () => {
      this.viewer.camera.elevation = 89.5;
      this.viewer.requestRender();
    });
    const reset = button('Reset view', 'nx-tool');
    reset.addEventListener('click', () => this.viewer.resetView());
    this.paper = button('Paper query', 'nx-tool');
    this.paper.title = 'Restore the saved point query';
    this.paper.hidden = true;
    this.paper.addEventListener('click', () => this.viewer.useSavedQuery(0));
    const full = this.fullButton = button('Fullscreen', 'nx-tool');
    full.addEventListener('click', () => this.toggleFullscreen());
    document.addEventListener('fullscreenchange', () => this.reflectFullscreen());
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && this.root.classList.contains('is-expanded')) this.toggleFullscreen(); });
    this.tools.append(this.paper, zoom, top, reset, full);
  }

  async toggleFullscreen() {
    const target = this.view;
    if (target.classList.contains('is-expanded')) { target.classList.remove('is-expanded'); this.root.classList.remove('is-expanded'); document.body.style.overflow = ''; return this.reflectFullscreen(); }
    if (document.fullscreenElement === target) return document.exitFullscreen();
    if (target.requestFullscreen) { try { await target.requestFullscreen(); return; } catch { /* fall back to an in-page overlay */ } }
    target.classList.add('is-expanded');
    this.root.classList.add('is-expanded');
    document.body.style.overflow = 'hidden';
    this.reflectFullscreen();
  }

  reflectFullscreen() {
    const on = document.fullscreenElement === this.view || this.view.classList.contains('is-expanded');
    this.fullButton.textContent = on ? 'Exit fullscreen' : 'Fullscreen';
    this.fullButton.setAttribute('aria-pressed', String(on));
  }

  async init() {
    try {
      this.catalog = await loadCatalog();
    } catch (error) {
      this.status.textContent = 'The scene catalog could not be loaded: ' + error.message;
      return;
    }
    this.buildFilters();
    this.renderCards();
    const params = readParams();
    const start = params.scan && this.entry(params.scan) ? params.scan
      : (this.catalog.scans.find(s => s.geometry) || this.catalog.scans.find(s => s.public) || this.catalog.scans[0]).scan;
    this.select(start, params);
    window.addEventListener('popstate', () => this.follow());
    window.addEventListener('loc3d:navigate', () => this.follow());
  }

  follow() {
    const params = readParams();
    if (!params.scan || !this.entry(params.scan)) return;
    if (params.scan === this.viewer.scan && this.viewer.layer) this.viewer.setState(params, false);
    else this.select(params.scan, params);
  }

  buildFilters() {
    this.search = el('input', 'nx-search');
    Object.assign(this.search, {type: 'search', placeholder: 'Search scenes…', autocomplete: 'off'});
    this.search.setAttribute('aria-label', 'Search scenes');
    this.search.addEventListener('input', () => this.renderCards());

    this.dataset = el('select', 'nx-dataset');
    this.dataset.setAttribute('aria-label', 'Dataset');
    this.dataset.add(new Option('All datasets', ''));
    for (const name of DATASETS) {
      if (this.catalog.scans.some(s => s.dataset === name)) this.dataset.add(new Option(name, name));
    }
    this.dataset.addEventListener('change', () => this.renderCards());

    const mask = el('label', 'nx-mask-filter');
    this.maskOnly = el('input');
    this.maskOnly.type = 'checkbox';
    this.maskOnly.addEventListener('change', () => this.renderCards());
    mask.append(this.maskOnly, 'Mask3D only');

    this.filters.append(this.search, this.dataset, mask);
  }

  renderCards() {
    const query = this.search.value.trim().toLowerCase();
    const terms = query ? query.split(/\s+/) : [];
    const scans = this.catalog.scans.filter(s => {
      if (this.dataset.value && s.dataset !== this.dataset.value) return false;
      if (this.maskOnly.checked && !s.mask3d) return false;
      const group = GROUPS.find(([key]) => key === s.groups?.[0])?.[1];
      const searchable = [s.name, s.dataset, group, ...(s.tags || [])].join(' ').toLowerCase();
      return terms.every(term => searchable.includes(term)) || s.scan.toLowerCase().includes(query);
    });
    this.count.textContent = scans.length + (scans.length === 1 ? ' scene' : ' scenes');
    const nodes = [];
    for (const [group, title] of GROUPS) {
      const members = scans.filter(s => s.groups?.[0] === group);
      if (!members.length) continue;
      nodes.push(el('h4', 'nx-group', title));
      for (const s of members) nodes.push(this.card(s));
    }
    if (!scans.length) {
      const empty = el('div', 'nx-empty');
      const clear = button('Clear filters', 'nx-tool');
      clear.addEventListener('click', () => {
        this.search.value = this.dataset.value = '';
        this.maskOnly.checked = false;
        this.renderCards();
        this.search.focus();
      });
      empty.append(el('p', '', 'No matching scenes.'), clear);
      nodes.push(empty);
    }
    this.cards.replaceChildren(...nodes);
    this.cards.scrollTop = this.cards.scrollLeft = 0;
    if (!terms.length) this.revealScene();
  }

  revealScene() {
    const card = this.cards.querySelector('.nx-card[aria-pressed=true]');
    if (!card) return;
    const list = this.cards.getBoundingClientRect(), item = card.getBoundingClientRect();
    if (item.top < list.top || item.bottom > list.bottom) {
      this.cards.scrollTop += item.top - list.top - (list.height - item.height) / 2;
    }
    if (item.left < list.left || item.right > list.right) {
      this.cards.scrollLeft += item.left - list.left - (list.width - item.width) / 2;
    }
  }

  card(s) {
    const b = button('', 'nx-card');
    b.dataset.scan = s.scan;
    b.setAttribute('aria-pressed', String(s.scan === this.viewer.scan));
    const img = el('img');
    Object.assign(img, {src: s.thumb, alt: '', loading: 'lazy', decoding: 'async', width: 160, height: 112});
    const text = el('span', 'nx-card-text');
    text.append(el('strong', '', s.name));
    const meta = el('small', '', s.dataset);
    text.append(meta);
    const tags = el('span', 'nx-tags');
    if (s.mask3d) tags.append(el('span', 'nx-tag is-mask', s.mask3d.startsWith('zero-shot') ? 'Mask3D · zero-shot' : 'Mask3D'));
    for (const t of s.tags || []) tags.append(el('span', 'nx-tag', t));
    if (!s.geometry && !store.licensed.has(s.scan)) tags.append(el('span', 'nx-tag is-lock', s.official ? 'Your licensed file' : 'Restricted'));
    if (tags.childNodes.length) text.append(tags);
    const check = el('span', 'nx-selected', '✓');
    check.setAttribute('aria-hidden', 'true');
    b.append(img, text, check);
    b.addEventListener('click', () => this.select(s.scan, {}));
    return b;
  }

  select(scan, state) {
    for (const c of this.cards.querySelectorAll('.nx-card')) c.setAttribute('aria-pressed', String(c.dataset.scan === scan));
    this.revealScene();
    const e = this.entry(scan);
    const source = sourceLabel(e);
    this.title.replaceChildren(el('strong', '', e.name), el('span', '', e.dataset + (source ? ' · ' + source : '')));
    this.modeBar.replaceChildren();
    this.stepsBar.replaceChildren();
    this.legendSlot.replaceChildren();
    this.protocol.hidden = true;
    this.protocol.open = false;
    this.paper.hidden = true;
    this.viewer.open(scan, state.mode ? state : {...state, mode: e.mode || undefined});
  }

  locked(detail) {
    this.signature = null;
    this.modeBar.replaceChildren();
    this.stepsBar.replaceChildren();
    this.legendSlot.replaceChildren();
    this.status.textContent = detail.manifest.geometry.official_file
      ? 'Load a licensed copy to explore this scan.'
      : 'See the paper gallery for S3DIS examples.';
    this.protocol.hidden = true;
  }

  sync(d) {
    const v = this.viewer;
    const signature = d.scan + '|' + d.modes.join() + '|' + d.mode + '|' + stepLabels(v).join();
    if (signature === this.signature) {
      for (const b of this.modeBar.children) b.setAttribute('aria-pressed', String(b.dataset.mode === d.mode));
      [...this.stepsBar.querySelectorAll('.nx-step')].forEach((b, i) => b.setAttribute('aria-pressed', String(i === d.step)));
      return this.describeState(d);
    }
    const focused = document.activeElement && (this.modeBar.contains(document.activeElement) || this.stepsBar.contains(document.activeElement))
      ? document.activeElement.textContent : null;
    this.signature = signature;
    this.modeBar.replaceChildren(...d.modes.map(mode => {
      const b = button(MODES[mode].label, 'nx-mode');
      if (MODES[mode].needs === 'mask3d') b.classList.add('is-mask');
      b.dataset.mode = mode;
      b.setAttribute('aria-pressed', String(mode === d.mode));
      b.addEventListener('click', () => v.setMode(mode));
      return b;
    }));
    const labels = stepLabels(v);
    this.stepsBar.hidden = !labels.length;
    this.stepsBar.setAttribute('aria-label', d.mode === 'parts' ? 'Saved part queries' : 'Recorded clicks');
    this.stepsBar.replaceChildren(...(labels.length ? [el('span', 'nx-steps-title', d.mode === 'parts' ? 'Saved clicks' : 'Recorded clicks')] : []),
      ...labels.map((label, i) => {
        const b = button(label, 'nx-step');
        b.setAttribute('aria-pressed', String(i === d.step));
        b.addEventListener('click', () => v.setStep(i));
        return b;
      }));
    if (focused) [...this.modeBar.children, ...this.stepsBar.querySelectorAll('.nx-step')].find(b => b.textContent === focused)?.focus();
    this.describeState(d);
  }

  describeState(d) {
    const v = this.viewer;
    [...this.stepsBar.querySelectorAll('.nx-step')].forEach((b, i) => b.setAttribute('aria-pressed', String(i === d.step)));
    this.paper.hidden = !(d.mode === 'similarity' && d.query.live);
    this.legendSlot.replaceChildren(legend(v));
    const description = note(v);
    this.note.textContent = d.manifest.points.toLocaleString() + ' points. ' + description;
    this.protocol.hidden = !description;
    const replay = ['agile3d', 'parts', 'neighbor'].includes(d.mode);
    if (replay) this.status.textContent = 'Choose a recorded click to replay.';
    else if (d.mode === 'similarity' && d.query.live) this.status.textContent = 'Query updated. Click another surface to compare.';
    else this.status.textContent = 'Click a surface to query similarity.';
  }
}

// ------------------------------------------------------------------ teaser

class Teaser {
  constructor(figure) {
    this.figure = figure;
    this.scan = figure.dataset.nativeScan;
    this.wipe = figure.querySelector('.hero-wipe');
    this.modes = figure.querySelector('.hero-modes');
    this.note = figure.querySelector('#teaser-note');
    this.readout = figure.querySelector('#teaser-readout');
    this.leftLabel = figure.querySelector('.field-labels > span').lastChild;
    this.link = figure.querySelector('[data-orbit-link]');
    this.replayBar = el('div', 'nx-steps nx-teaser-replay');
    this.replayBar.hidden = true;
    this.replayBar.setAttribute('role', 'group');
    this.replayBar.setAttribute('aria-label', 'Recorded segmentation clicks');
    this.toggle = button('Native 3D', 'nx-native-toggle');
    this.toggle.setAttribute('aria-pressed', 'false');
    const meta = figure.querySelector('.hero-figure-meta');
    meta.append(this.toggle);
    meta.after(this.replayBar);
    this.toggle.addEventListener('click', () => this.native ? this.leave() : this.enter(true));
    store.listeners.add(results => { if (results.some(r => r.ok && r.scan === this.scan)) this.enter(false); });
    this.probe();
  }

  async probe() {
    try {
      const m = await loadManifest(this.scan);
      this.manifest = m;
      if (m.files.positions || store.licensed.has(this.scan)) this.enter(false);
    } catch (error) {
      this.toggle.hidden = true;
    }
  }

  enter(explicit) {
    if (this.native) return;
    this.savedFallback = {
      note: this.note.textContent, readout: this.readout.textContent, left: this.leftLabel.textContent,
      link: this.link?.getAttribute('href')
    };
    this.native = true;
    this.toggle.setAttribute('aria-pressed', 'true');
    this.wipe.classList.add('is-native');
    if (!this.host) {
      this.host = el('div', 'nx-hero');
      this.wipe.append(this.host);
      this.viewer = new NativeViewer(this.host, {layout: 'wipe', mode: 'pca'});
      this.host.addEventListener('nx:state', e => this.sync(e.detail));
      this.host.addEventListener('nx:locked', () => { this.order = null; this.replayBar.hidden = true; this.modes.replaceChildren(...this.savedModes); });
      this.savedModes = [...this.modes.children];
      this.viewer.open(this.scan, {mode: 'pca'});
    }
    this.host.hidden = false;
    if (this.viewer.layer) this.sync(this.viewer.describe());
    this.viewer.resize();
    if (explicit) this.viewer.canvas.focus({preventScroll: true});
  }

  leave() {
    this.native = false;
    this.toggle.setAttribute('aria-pressed', 'false');
    this.wipe.classList.remove('is-native');
    this.host.hidden = true;
    this.replayBar.hidden = true;
    this.order = null;
    this.modes.replaceChildren(...this.savedModes);
    this.note.textContent = this.savedFallback.note;
    this.readout.textContent = this.savedFallback.readout;
    this.leftLabel.textContent = this.savedFallback.left;
    if (this.link) this.link.setAttribute('href', this.savedFallback.link);
  }

  sync(d) {
    if (!this.native) return;
    const v = this.viewer;
    const order = ['pca', 'similarity', 'kmeans', 'mask3d', 'compare', 'agile3d'].filter(m => d.modes.includes(m));
    if (order.join() !== this.order) {
      this.order = order.join();
      this.modes.replaceChildren(...order.map(mode => {
        const b = button(mode === 'agile3d' ? 'Interactive segmentation' : MODES[mode].label, MODES[mode].needs === 'mask3d' ? 'is-mask' : '');
        b.dataset.mode = mode;
        b.addEventListener('click', () => v.setMode(mode, mode === 'agile3d'));
        return b;
      }));
    }
    for (const b of this.modes.children) b.setAttribute('aria-pressed', String(b.dataset.mode === d.mode));
    const [a, b] = MODES[d.mode].panes;
    this.leftLabel.textContent = LABELS[a](v);
    this.readout.textContent = LABELS[b](v).replace(/^LOC3D (?:·|\+) /, '');
    const replay = d.mode === 'agile3d';
    this.replayBar.hidden = !replay;
    if (replay) {
      if (!this.replayBar.childElementCount) {
        this.replayBar.append(el('span', 'nx-steps-title', 'Recorded clicks · ' + d.manifest.agile3d.label),
          ...stepLabels(v).map((label, i) => {
            const step = button(label, 'nx-step');
            step.addEventListener('click', () => v.setStep(i));
            return step;
          }), legend(v));
      }
      [...this.replayBar.querySelectorAll('.nx-step')].forEach((step, i) => step.setAttribute('aria-pressed', String(i === d.step)));
    }
    this.note.textContent = replay ? 'Recorded clicks · ' + d.manifest.agile3d.model + '.' : note(v);
    if (this.link) this.link.href = '?scene=' + this.scan + '&mode=' + d.mode + (replay ? '&step=' + (d.step + 1) : '') + '#rooms';
  }
}

function mount() {
  for (const root of document.querySelectorAll('[data-native-explorer]')) {
    try { root.explorer = new Explorer(root); } catch (error) { root.textContent = 'The 3D explorer could not start: ' + error.message; }
  }
  for (const figure of document.querySelectorAll('[data-native-scan]')) {
    try { figure.teaser = new Teaser(figure); } catch (error) { /* the image comparison stays in place */ }
  }
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount); else mount();

// Test hook (read-only views of live state; used by the browser checks in tools/).
window.loc3dNative = {store, MODES, LUT};
