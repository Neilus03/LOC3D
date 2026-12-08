// Both renderers and the point picker share an orthographic camera.
const VOXEL_DIAMETER = 1.9;
// Beyond this magnification a single measured sample fills a large part of a pane.
const MAX_SAMPLE_DIAMETER_PX = 192;

const MOTION_POINT_BUDGET = 16000;

function sampleMotionVoxels(points, instances, voxelSpacing) {
  const count = instances.length;
  if (!(voxelSpacing > 0) || count <= MOTION_POINT_BUDGET) return null;
  // A scanned surface has roughly quadratic sample density in the voxel width.
  const ratio = Math.sqrt(count / MOTION_POINT_BUDGET);
  const spacing = voxelSpacing * ratio;
  const width = Math.ceil(1 / spacing) + 1;
  const nearest = new Map();
  const distances = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const x = (points[3*i] + .5) / spacing;
    const y = (points[3*i + 1] + .5) / spacing;
    const z = (points[3*i + 2] + .5) / spacing;
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    const dx = x - ix - .5, dy = y - iy - .5, dz = z - iz - .5;
    // Keep both surfaces where foreground and background share a coarse voxel.
    const foreground = Number(instances[i] > 0);
    const key = width <= 160000 ? 2 * ((ix * width + iy) * width + iz) + foreground
                                : [ix, iy, iz, foreground].join(',');
    const previous = nearest.get(key);
    distances[i] = dx*dx + dy*dy + dz*dz;
    if (previous === undefined || distances[i] < distances[previous]) nearest.set(key, i);
  }
  return {indices: Uint32Array.from(nearest.values()), diameterRatio: ratio};
}

// Positions belong to this room. Both panes can read one normalized array.
export function prepareGeometry(points, camera = {}, displayVoxel = 0) {
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i++) {
    const axis = i % 3;
    minimum[axis] = Math.min(minimum[axis], points[i]);
    maximum[axis] = Math.max(maximum[axis], points[i]);
  }
  const extent = Math.max(0.001, ...maximum.map((v, i) => v - minimum[i]));
  const mid = maximum.map((v, i) => (v + minimum[i]) / 2);
  for (let i = 0; i < points.length; i++) points[i] = (points[i] - mid[i % 3]) / extent;
  const voxelSpacing = displayVoxel / extent;
  let samples;
  return {
    points, voxelSpacing,
    // Software panes share this once. The WebGL renderer draws all points.
    getMotionSamples(instances) {
      if (samples === undefined) samples = sampleMotionVoxels(points, instances, voxelSpacing);
      return samples;
    },
    minZ: (minimum[2] - mid[2]) / extent, maxZ: (maximum[2] - mid[2]) / extent,
    initialClip: Number.isFinite(camera.ceiling_m)
      ? Math.max(0.1, Math.min(1, (camera.ceiling_m - minimum[2]) / (maximum[2] - minimum[2] || 1))) : 1
  };
}

export class Cloud {
  constructor(canvas, geometry, instances, camera = {}) {
    Object.assign(this, geometry);
    this.canvas = canvas;
    this.instances = instances;
    this.camera = camera;
    this.foregroundOnly = false;
    this.target = [0, 0, 0];
    this.count = geometry.points.length / 3;
    this.yaw = -0.5;
    this.pitch = 0.85;
    this.zoom = 1;
    this.slice = this.initialClip;
  }
  context() {
    let gl = this.canvas.getContext('webgl', {alpha: true, antialias: true, failIfMajorPerformanceCaveat: true, powerPreference: 'low-power'});
    // Software WebGL can cost much more per frame than drawing these small clouds directly.
    const rendererInfo = gl?.getExtension('WEBGL_debug_renderer_info');
    if (rendererInfo && /swiftshader|llvmpipe|softpipe|basic render driver|software rasterizer/i.test(
      gl.getParameter(rendererInfo.UNMASKED_RENDERER_WEBGL))) {
      const fallback = this.canvas.cloneNode(false);
      this.canvas.replaceWith(fallback);
      this.canvas = fallback;
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      gl = null;
    }
    this.gl = gl;
    if (!gl) {
      this.motionSamples = this.getMotionSamples(this.instances);
      this.ctx = this.canvas.getContext('2d', {alpha: true, willReadFrequently: true});
      return;
    }
    const program = gl.createProgram();
    const shaders = [
      [gl.VERTEX_SHADER, `attribute vec3 aPosition, aColor; attribute float aForeground;
        uniform vec3 right, up, front, target; uniform float zMax, fgOnly;
        uniform vec2 scale;
        uniform float pointSize;
        varying lowp vec3 color;
        void main() {
          vec3 pos = aPosition - target;
          float depth = dot(pos, front);
          gl_Position = (aPosition.z > zMax || aForeground < fgOnly) ? vec4(2.,2.,2.,1.) : vec4(dot(pos,right)*scale.x, dot(pos,up)*scale.y, -depth * 0.5, 1.);
          gl_PointSize = pointSize;
          color = aColor;
        }`],
      [gl.FRAGMENT_SHADER, `precision mediump float;
        varying lowp vec3 color;
        void main() {
          if (distance(gl_PointCoord, vec2(.5)) > .5) discard;
          gl_FragColor = vec4(color, 1.);
        }`]
    ];
    for (const [type, source] of shaders) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error('The graphics shader could not start.');
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error('The graphics program could not start.');
    gl.useProgram(program);
    this.uniforms = Object.fromEntries(['right','up','front','target','zMax','fgOnly','scale','pointSize'].map(key => [key, gl.getUniformLocation(program, key)]));
    this.aColor = gl.getAttribLocation(program, 'aColor');
    const aPosition = gl.getAttribLocation(program, 'aPosition');
    const pointsBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pointsBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.points, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(aPosition);
    gl.vertexAttribPointer(aPosition, 3, gl.FLOAT, false, 0, 0);
    const fg = gl.getAttribLocation(program, 'aForeground');
    this.fgBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.fgBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, Uint8Array.from(this.instances, n => n > 0), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(fg);
    gl.vertexAttribPointer(fg, 1, gl.UNSIGNED_BYTE, false, 0, 0);
    gl.enableVertexAttribArray(this.aColor);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clearColor(0, 0, 0, 0);
    this.colorBuffer = gl.createBuffer();
    this.uploaded = null;
  }
  frame() {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    this.right = [cy, sy, 0];
    this.up = [-sy * sp, cy * sp, cp];
    this.front = [sy * cp, -cy * cp, sp];
    this.cutZ = this.minZ + this.slice * (this.maxZ - this.minZ) + 1e-6;
    this.width = this.canvas.clientWidth;
    this.height = this.canvas.clientHeight;
    this.scale = this.fit * Math.min(this.zoom, this.maxZoom());
  }
  maxZoom() {
    return this.voxelSpacing > 0 && this.fit > 0
      ? Math.min(8, MAX_SAMPLE_DIAMETER_PX / (VOXEL_DIAMETER * this.voxelSpacing * this.fit)) : 8;
  }
  reset() {
    this.yaw = this.camera.yaw ?? -0.48;
    this.pitch = this.camera.pitch ?? 0.85;
    this.zoom = 1;
    this.slice = this.initialClip;
    this.foregroundOnly = false;
    this.frame();
    this.centreVisible();
    this.fitToCanvas();
  }
  visible(i) {
    return this.points[i+2] <= this.cutZ && (!this.foregroundOnly || this.instances[i/3] > 0);
  }
  centreVisible(object) {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity,-Infinity,-Infinity];
    for (let i = 0; i < this.points.length; i += 3) {
      if (!this.visible(i) || (object && this.instances[i/3] !== object)) continue;
      for (let axis = 0; axis < 3; axis++) {
        min[axis] = Math.min(min[axis], this.points[i+axis]);
        max[axis] = Math.max(max[axis], this.points[i+axis]);
      }
    }
    if (Number.isFinite(min[0])) this.target = max.map((n,i) => (n + min[i])/2);
  }
  fitToCanvas(object) {
    this.frame();
    let maxX = 0.001, maxY = 0.001;
    for (let i = 0; i < this.points.length; i += 3) {
      if (!this.visible(i) || (object && this.instances[i/3] !== object)) continue;
      maxX = Math.max(maxX, Math.abs(this.dot(i, this.right)));
      maxY = Math.max(maxY, Math.abs(this.dot(i, this.up)));
    }
    this.fit = 0.46 * Math.min(this.width / maxX, this.height / maxY);
    this.frame();
  }
  dot(i, v) {
    const p = this.points, t = this.target;
    return (p[i]-t[0])*v[0] + (p[i+1]-t[1])*v[1] + (p[i+2]-t[2])*v[2];
  }
  project(index) {
    const i = index * 3;
    return [this.width / 2 + this.scale * this.dot(i, this.right),
            this.height / 2 - this.scale * this.dot(i, this.up)];
  }
  pick(x, y, radius = 13) {
    this.frame();
    const size = this.cssPointSize();
    const footprint = size / 2;
    let best = -1, bestScore = Infinity;
    for (let i = 0; i < this.points.length; i += 3) {
      if (!this.visible(i)) continue;
      const dx = this.width / 2 + this.scale * this.dot(i, this.right) - x;
      const dy = this.height / 2 - this.scale * this.dot(i, this.up) - y;
      const squared = dx * dx + dy * dy;
      if (squared > Math.max(radius, footprint)**2) continue;
      // Prefer the front surface among points covering the same screen pixel.
      const depth = this.dot(i, this.front);
      const score = squared <= footprint**2 ? -depth : 2 + Math.sqrt(squared) / size - depth;
      if (score < bestScore) { best = i / 3; bestScore = score; }
    }
    return best;
  }
  cssPointSize() {
    // Dense display voxels lie on measured surfaces. Their projected spacing
    // scales with the camera and is independent of a room's total point count.
    if (this.voxelSpacing > 0) return Math.max(1.5, VOXEL_DIAMETER * this.voxelSpacing * this.scale);
    return Math.min(10, Math.max(2, 1.65 * this.scale / Math.sqrt(this.count)));
  }
  draw(colors, moving) {
    this.frame();
    if (!this.width || !this.height) return;
    const gl = this.gl;
    const softwareRatio = moving && this.voxelSpacing > 0 ? Math.min(1, 360 / Math.max(this.width, this.height)) : 1;
    const ratio = gl ? Math.min(window.devicePixelRatio || 1, 2) : softwareRatio;
    const w = Math.round(this.width * ratio), h = Math.round(this.height * ratio);
    if (w !== this.canvas.width || h !== this.canvas.height) {
      this.canvas.width = w; this.canvas.height = h;
    }
    if (!gl) {
      this.drawPixels(colors, moving);
      return;
    }
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform1f(this.uniforms.zMax, this.cutZ);
    gl.uniform1f(this.uniforms.fgOnly, this.foregroundOnly ? 0.5 : 0);
    for (const key of ['right', 'up', 'front', 'target']) gl.uniform3fv(this.uniforms[key], this[key]);
    gl.uniform2f(this.uniforms.scale, this.scale * 2 / this.width, this.scale * 2 / this.height);
    gl.uniform1f(this.uniforms.pointSize, this.cssPointSize() * ratio);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer);
    if (this.uploaded !== colors) {
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
      this.uploaded = colors;
    }
    gl.vertexAttribPointer(this.aColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, this.count);
  }
  drawPixels(colors, moving) {
    const ctx = this.ctx, w = this.canvas.width, h = this.canvas.height;
    if (!this.pixels || this.pixels.width !== w || this.pixels.height !== h) {
      this.pixels = ctx.createImageData(w, h);
      this.rgba = new Uint32Array(this.pixels.data.buffer);
      this.depth = new Float32Array(w * h);
    }
    this.rgba.fill(0);
    this.depth.fill(-Infinity);
    // Limit software rasterization cost while orbiting. The settled view draws every point.
    const samples = moving ? this.motionSamples : null;
    const length = samples ? samples.indices.length : this.count;
    const stride = samples ? Math.max(1, Math.round(length / MOTION_POINT_BUDGET))
                           : moving ? Math.max(1, Math.ceil(length / MOTION_POINT_BUDGET)) : 1;
    const pixelRatio = w / this.width, pixelScale = this.scale * pixelRatio;
    const size = this.cssPointSize() * pixelRatio;
    const spacingRatio = (samples?.diameterRatio || 1) * Math.sqrt(stride);
    const motionSize = this.voxelSpacing > 0
      ? Math.min(size * spacingRatio, MAX_SAMPLE_DIAMETER_PX * pixelRatio) : Math.min(size, 7);
    const radius = Math.max(0, Math.round(((moving ? motionSize : size) - 1) / 2));
    const rowRadius = Array.from({length: 2*radius + 1}, (_, row) =>
      Math.floor(Math.sqrt((radius + .5)**2 - (row - radius)**2)));
    for (let j = 0; j < length; j += stride) {
      const i = 3 * (samples ? samples.indices[j] : j);
      if (!this.visible(i)) continue;
      const x = Math.round(w / 2 + pixelScale * this.dot(i, this.right));
      const y = Math.round(h / 2 - pixelScale * this.dot(i, this.up));
      if (x < -radius || x >= w+radius || y < -radius || y >= h+radius) continue;
      const z = this.dot(i, this.front);
      const rgba = 0xff000000 | colors[i] | (colors[i+1] << 8) | (colors[i+2] << 16);
      for (let yy = Math.max(0, y - radius); yy <= Math.min(h - 1, y + radius); yy++) {
        const reach = rowRadius[yy - y + radius];
        for (let xx = Math.max(0, x - reach); xx <= Math.min(w - 1, x + reach); xx++) {
          const k = yy * w + xx;
          if (z < this.depth[k]) continue;
          this.depth[k] = z;
          this.rgba[k] = rgba;
        }
      }
    }
    ctx.putImageData(this.pixels, 0, 0);
  }
}
