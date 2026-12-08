// Animated overview of LOC3D pretraining (paper Figs. 3 and 4).
// Panels (a) and (b) replay the paper's Fig. 3 example, Structured3D scene_00473,
// view 771567:1. The view, its depth, the frozen SAM 2 proposals and the lifted
// groups are images rendered from the real data (static/method); the positions
// below are pixel coordinates in those images. Panel (d) shows frozen LOC3D
// features on a ScanNet scene. The feature vectors and the sphere are schematic.
(() => {
'use strict';
const fig = document.getElementById('lm-flow');
if (!fig) return;
const NS = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const svg = $('lm-svg'), scroller = $('lm-canvas');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const mk = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const f1 = v => v.toFixed(1);
let seed = 20261;
const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;

/* ---------------- The real example ---------------- */
// SAM 2 proposals drawn on the crop, larger first: 22 is the whole chair (ℳ₂),
// 39 the seat (ℳ₁), 19 the backrest, 7 the other chair.
const MASKS = [16, 22, 7, 19, 29, 12, 39, 44];
const TAGS = { m2: [82.9, 153.0], m1: [78, 294] };       // crop pixels, 472×316; ℳ₁ sits just below the seat
const RAY_A = [141.8, 265.1];                              // A in crop pixels
const HERO = { A: [198.0, 266.7], B: [85.1, 261.3], C: [72.9, 180.5], D: [407.9, 85.9], seat: [149.4, 260.6] }; // hero pixels, 496×356
const PAL = { R: '#e08400', Q: '#5e3f98', M: '#5b8fd6', P: '#1c9b91', known: '#b4bbc6', unknown: '#dfe2e6' };
const inCrop = ([x, y]) => [432 + x / 2, 60 + y / 2];
const inHero = ([x, y]) => [750 + x / 2, 60 + y / 2];

/* ---------------- Build ---------------- */
let built = false, building = null;
const COL = { A: '#1f8fd6', B: '#16a34a', C: '#d9369a', D: '#ef4f14' };
const zVals = {};
const build = () => building || (building = doBuild());
const load = url => new Promise(r => { const im = new Image(); im.onload = im.onerror = () => r(); im.src = url; });
async function doBuild() {
  const mg = $('lm-masks'), tags = $('lm-tags');
  for (const m of MASKS) mk('image', { class: 'lm-mask', 'data-src': `static/method/mask-${m}.png`, x: 432, y: 60, width: 236, height: 158, preserveAspectRatio: 'none' }, mg);
  const tag = (key, label, [x, y], fill) => { const g = mk('g', { class: 'lm-tag', 'data-m': key }, tags); mk('rect', { x: f1(x - 15), y: f1(y - 10), width: 30, height: 18, rx: 4, fill, stroke: '#fff', 'stroke-width': 1 }, g); const t = mk('text', { class: 'lm-tag-t', x: f1(x), y: f1(y + 3.5), 'text-anchor': 'middle' }, g); t.innerHTML = `<tspan class="m">ℳ</tspan><tspan class="sb" dy="2.5">${label}</tspan>`; };
  tag('m2', '2', inCrop(TAGS.m2), PAL.Q);
  tag('m1', '1', inCrop(TAGS.m1), PAL.R);

  // A, B, C, D on the lifted groups
  const P = Object.fromEntries(Object.entries(HERO).map(([k, v]) => [k, inHero(v)]));
  const mg2 = mk('g', { id: 'lm-marks' }, $('lm-groups').parentNode);
  const off = { A: [13, -6], B: [-13, -6], C: [-14, -6], D: [12, -8] };
  for (const k of 'ABCD') {
    const [x, y] = P[k], g = mk('g', { class: 'lm-mark', 'data-k': k }, mg2);
    mk('circle', { cx: f1(x), cy: f1(y), r: 4.6, fill: COL[k] }, g);
    const t = mk('text', { x: f1(x + off[k][0]), y: f1(y + off[k][1] + 5), 'text-anchor': 'middle', fill: COL[k] }, g); t.textContent = k;
  }
  // relation links between the marked points
  const lg = mk('g', { id: 'lm-links' }); mg2.parentNode.insertBefore(lg, mg2);
  const link = (a, b, cls, id, bend) => { const [x1, y1] = P[a], [x2, y2] = P[b]; mk('path', { id, class: 'lm-link ' + cls, d: `M${f1(x1)} ${f1(y1)}Q${f1((x1 + x2) / 2)} ${f1((y1 + y2) / 2 + bend)} ${f1(x2)} ${f1(y2)}` }, lg); };
  link('A', 'B', 'pos', 'lm-l-ab', 16); link('A', 'C', 'neg', 'lm-l-ac', -14); link('A', 'C', 'pos', 'lm-l-ac2', -14); link('A', 'D', 'neg', 'lm-l-ad', -22);

  // depth check for A: its pixel in the view and its point in 3D
  {
    const [ix, iy] = inCrop(RAY_A), [x, y] = P.A, g = mk('g', { id: 'lm-ray-a' }, $('lm-rays'));
    const c1 = [ix + 60, iy + 32], c2 = [x - 60, y + 47];
    mk('path', { class: 'lm-ray ok', pathLength: 1, d: `M${f1(ix)} ${f1(iy)}C${f1(c1[0])} ${f1(c1[1])} ${f1(c2[0])} ${f1(c2[1])} ${f1(x)} ${f1(y)}` }, g);
    const bz = (t, a0, a1, a2, a3) => (1 - t) ** 3 * a0 + 3 * (1 - t) ** 2 * t * a1 + 3 * (1 - t) * t * t * a2 + t ** 3 * a3;
    let lo = 0, hi = 1;
    for (let it = 0; it < 30; it++) { const m = (lo + hi) / 2; if (bz(m, ix, c1[0], c2[0], x) < 709) lo = m; else hi = m; }
    const e = mk('g', { class: 'lm-ray-end' }, g);
    mk('circle', { cx: f1(ix), cy: f1(iy), r: 3.4, fill: COL.A, stroke: '#fff', 'stroke-width': 1.3 }, e);
    const t = mk('text', { class: 'lm-ray-t ok', x: 709, y: f1(bz(lo, iy, c1[1], c2[1], y) - 8), 'text-anchor': 'middle' }, e); t.textContent = 'depth matches';
  }

  // arrows from the groups to the relation boxes
  $('lm-a7').setAttribute('d', `M${f1(P.A[0] + 5)} ${f1(P.A[1] + 4)}C${f1(P.A[0] + 100)} ${f1(P.A[1] + 8)} 970 255 970 331`);
  $('lm-a8').setAttribute('d', `M${f1(P.C[0] - 9)} ${f1(P.C[1] + 6)}C${f1(P.C[0] - 40)} ${f1(P.C[1] + 18)} 734 200 734 240V300Q734 312 722 312H652Q640 312 640 324V449Q640 457 649 457`);

  // z rows
  const zg = $('lm-z');
  mk('circle', { class: 'lm-zdot', cx: 494, cy: 380, r: 2.6 }, zg); mk('circle', { class: 'lm-zdot', cx: 494, cy: 487, r: 2.6 }, zg);
  const HUE = { A: 205, B: 142, C: 325, D: 16 };
  const base = Array.from({ length: 10 }, rnd), other = Array.from({ length: 10 }, rnd), part = Array.from({ length: 10 }, rnd);
  'ABCD'.split('').forEach((k, r) => {
    const y = 396 + r * 24, row = mk('g', { class: 'lm-zrow', 'data-k': k }, zg);
    mk('circle', { cx: 494, cy: y, r: 4.2, fill: COL[k] }, row);
    const t = mk('text', { class: 'lm-zlab', x: 503, y: y + 4.5 }, row); t.innerHTML = `<tspan class="m" fill="${COL[k]}">z</tspan><tspan class="sb" dy="3" fill="${COL[k]}">${k}</tspan>`;
    const init = Array.from({ length: 10 }, rnd), fin = k === 'D' ? other : base.map((v, i) => k === 'A' ? v : k === 'B' ? v + (rnd() - .5) * .12 : v * .72 + part[i] * .28);
    zVals[k] = { init, fin, cells: [], hue: HUE[k] };
    for (let i = 0; i < 10; i++) zVals[k].cells.push(mk('rect', { class: 'lm-zcell', x: 526 + i * 9.2, y: y - 6, width: 8.2, height: 12, rx: 1.5 }, row));
  });

  // embedding sketch
  const eg = $('lm-emb'), el = $('lm-elines');
  for (const a of [70, 96, 124, 205, 236, 266, 298, 322]) { const r = a * Math.PI / 180; mk('circle', { class: 'lm-emb-n', cx: f1(EC[0] + ER * Math.cos(r)), cy: f1(EC[1] - ER * Math.sin(r)), r: 3 }, eg); }
  for (const k of 'BCD') emb.lines[k] = mk('line', { class: 'lm-eline' }, el);
  for (const k of 'ABCD') { const g = mk('g', {}, eg); emb.dots[k] = mk('circle', { r: 6, fill: COL[k] }, g); emb.labs[k] = mk('text', { 'text-anchor': 'middle', fill: COL[k] }, g); emb.labs[k].textContent = k; }

  // the rendered images: fetch them all before the first step plays
  const imgs = [...svg.querySelectorAll('image[data-src]')];
  await Promise.race([Promise.all(imgs.map(e => load(e.dataset.src))), new Promise(r => setTimeout(r, 6000))]);
  imgs.forEach(e => e.setAttribute('href', e.dataset.src));
  built = true;
  setHero('rgb'); setZ(0); setEmb(ANG.init);
}

/* ---------------- State painters ---------------- */
let heroMode = '', heroTok = 0;
function setHero(mode, dur) {
  if (!built || mode === heroMode) return;
  heroMode = mode; legend(mode);
  const t = ++heroTok, el = $('lm-hero-' + mode), others = [...svg.querySelectorAll('.lm-hero.on')].filter(e => e !== el);
  const instant = svg.classList.contains('lm-instant') || motion.matches;
  // the new layer fades in on top of the old one; both show the same points
  if (!el.classList.contains('on')) { el.parentNode.appendChild(el); el.getBoundingClientRect(); }
  el.style.transitionDuration = dur ? `${dur}ms` : '';
  el.classList.add('on');
  const done = () => { if (t === heroTok) others.forEach(e => e.classList.remove('on')); };
  if (instant) done(); else setTimeout(done, (dur || 500) + 40);
}
function legend(mode) {
  const g = $('lm-legend'); g.textContent = '';
  if (mode === 'rgb') return;
  const items = mode === 'member'
    ? [[PAL.R, 'seat ℳ₁ (also in ℳ₂)'], [PAL.Q, 'chair ℳ₂'], [PAL.M, 'other proposals'], [PAL.unknown, 'unknown']]
    : [[mode === 'sel1' ? PAL.R : PAL.Q, mode === 'sel1' ? 'positives: inside R = ℳ₁' : 'positives: inside R = ℳ₂'], [PAL.known, 'negative candidates: Kᵥ ∖ R'], [PAL.unknown, 'unknown: never sampled']];
  items.forEach(([c, t], i) => {
    const x = mode === 'member' ? (i % 2 ? 870 : 752) : 752, y = mode === 'member' ? 258 + Math.floor(i / 2) * 15 : 250 + i * 13;
    mk('circle', { class: 'lm-sw', cx: x + 4, cy: y - 3.5, r: 4, fill: c }, g);
    const tx = mk('text', { x: x + 12, y }, g); tx.textContent = t;
  });
}
function setZ(f) {
  for (const k in zVals) { const z = zVals[k]; z.cells.forEach((c, i) => { const v = z.init[i] * (1 - f) + z.fin[i] * f; c.style.fill = `hsl(${z.hue} 70% ${Math.round(90 - 52 * v)}%)`; }); }
}
const EC = [1178, 146], ER = 80;
const ANG = { init: { A: 22, B: 140, C: 250, D: 56 }, m1: { A: 22, B: 36, C: 214, D: 112 }, m2: { A: 22, B: 34, C: 352, D: 168 } };
const emb = { dots: {}, labs: {}, lines: {}, rel: {} };
function setEmb(ang, rel) {
  if (rel) emb.rel = rel;
  const pos = {};
  for (const k of 'ABCD') {
    const r = ang[k] * Math.PI / 180, x = EC[0] + ER * Math.cos(r), y = EC[1] - ER * Math.sin(r);
    pos[k] = [x, y];
    if (!emb.dots[k]) continue;
    emb.dots[k].setAttribute('cx', f1(x)); emb.dots[k].setAttribute('cy', f1(y));
    emb.labs[k].setAttribute('x', f1(EC[0] + (ER + 15) * Math.cos(r))); emb.labs[k].setAttribute('y', f1(EC[1] - (ER + 15) * Math.sin(r) + 5));
  }
  for (const k of 'BCD') {
    const l = emb.lines[k]; if (!l) continue;
    l.setAttribute('x1', f1(pos.A[0])); l.setAttribute('y1', f1(pos.A[1])); l.setAttribute('x2', f1(pos[k][0])); l.setAttribute('y2', f1(pos[k][1]));
    const r = emb.rel[k];
    l.classList.toggle('on', !!r); l.classList.toggle('pos', r === '+'); l.classList.toggle('neg', r === '-');
  }
}

/* ---------------- Steps ---------------- */
const STEPS = [
  ['Render views', 'LOC3D pretrains on 2,930 synthetic Structured3D scenes. Each comes with rendered RGB-D views and known cameras, so every pixel maps exactly to a scene point, without depth or pose estimation errors and without 3D annotations. Shown here: scene_00473, the example of the paper’s Fig. 3.'],
  ['SAM 2 proposals', 'A frozen SAM 2 segments each rendered view into class-agnostic mask proposals <i>ℳ</i><sub><i>v,k</i></sub>, here 61 for this view (shown zoomed on the two armchairs). They overlap and come at different granularities: the seat proposal <i>ℳ</i><sub>1</sub> lies inside the whole-chair proposal <i>ℳ</i><sub>2</sub>, and the backrest has a proposal of its own.'],
  ['Lift to 3D', 'Scene points are projected into the view and kept only if their depth matches the rendered depth: 84,317 of the scene’s 214,048 points pass here, and 49,476 of them fall inside at least one proposal. Each proposal becomes a 3D group <i>R</i><sub><i>v,k</i></sub>; point A lies in both <i>ℳ</i><sub>1</sub> and <i>ℳ</i><sub>2</sub>, so it joins both groups. Occluded points and visible points without a mask stay unknown for this view.'],
  ['Encode points', 'LitePT-S* encodes the whole scene from XYZ, RGB and surface normals into 72-dimensional voxel features <i>h</i><sub><i>i</i></sub>. A shared MLP head <i>g</i><sub>φ</sub> (72 → 128 → 128, GELU) maps them to ℓ<sub>2</sub>-normalized embeddings <i>z</i><sub><i>i</i></sub> ∈ ℝ<sup>128</sup>.'],
  ['Sample pairs per proposal', 'Positives and negatives are relative to one selected proposal <i>R</i>. Selecting the seat <i>ℳ</i><sub>1</sub> makes A and B a positive pair, with backrest C and the neighboring chair’s D as negatives. Selecting the whole chair <i>ℳ</i><sub>2</sub> makes A and C positive, with D outside. Each scene visit samples up to 16 proposals and 64 positive pairs per proposal.'],
  ['Pull together, push apart', 'A symmetric InfoNCE loss trains each endpoint of a positive pair to pick its partner out of 256 uniform, 128 spatially hard and 128 feature-hard negatives. Repeated over nested proposals, a seat point ends closest to its seat, then to its chair, and far from the next chair. The loss asks only for relations, so a mask that is wrong as a whole still yields mostly correct pairs.'],
  ['Reuse the encoder', 'After pretraining, the projection head is discarded and the backbone’s native 72-dimensional features are kept. They are used frozen for point retrieval and clustering, or as the initialization for Mask3D instance segmentation and AGILE3D interactive segmentation. Shown: cosine similarity of frozen LOC3D features to the marked point on a ScanNet scene.']
];
const N = STEPS.length;
const groups = [...svg.querySelectorAll('[data-step]')], buttons = [...fig.querySelectorAll('[data-go]')];
const tok = $('lm-token'), cap = $('lm-caption'), playBtn = $('lm-play'), prev = $('lm-prev'), next = $('lm-next');
const all = sel => [...svg.querySelectorAll(sel)];
const on = (els, v) => (Array.isArray(els) ? els : [els]).forEach(e => e && e.classList.toggle('on', v));
const hot = (id, v) => $(id).classList.toggle('is-hot', v);
const cool = () => all('.is-hot').forEach(n => n.classList.remove('is-hot'));
const maskEls = () => all('.lm-mask'), tagEls = () => all('.lm-tag'), zrows = () => all('.lm-zrow'), chips = () => all('.lm-chip');
function links(mode) {
  on($('lm-l-ab'), mode === 'sel1'); on($('lm-l-ac'), mode === 'sel1'); on($('lm-l-ac2'), mode === 'sel2'); on($('lm-l-ad'), !!mode);
}
function through(n) {
  if (!built) return;
  $('lm-wipe').classList.toggle('off', n >= 1); on($('lm-depth-g'), n >= 1); on($('lm-input'), n >= 1);
  on(maskEls(), n >= 2); on(tagEls(), n >= 2);
  on(all('.lm-ray'), n >= 3); on(all('.lm-ray-end'), n >= 3);
  setHero(n >= 3 ? (n === 5 ? 'sel2' : 'member') : 'rgb');
  on(all('.lm-mark'), n >= 3);
  on(zrows(), n >= 4); zrows().forEach(r => r.classList.remove('hl'));
  links(n === 5 ? 'sel2' : null);
  setZ(n >= 6 ? 1 : 0);
  setEmb(n >= 6 ? ANG.m2 : ANG.init, n >= 6 ? { B: '+', C: '+', D: '-' } : {});
  on([$('lm-phase1'), $('lm-phase2')], false);
  $('lm-sphere-t').style.opacity = n >= 6 ? 0 : 1;
  $('lm-mlp').classList.toggle('is-dropped', n >= 7); on($('lm-strike'), n >= 7);
  on($('lm-reuse'), n >= 7); on(chips(), n >= 7);
  tok.classList.remove('on'); cool();
}
let cur = 0, playing = false, run = 0;
const focusX = [0, 140, 420, 790, 420, 820, 1175, 1175];
function show(n) {
  cur = n;
  groups.forEach(g => { const s = +g.dataset.step; g.classList.toggle('is-future', s > n); g.classList.toggle('is-current', s === n); });
  buttons.forEach(b => { const s = +b.dataset.go; if (s === n) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); b.classList.toggle('is-done', s < n); });
  cap.innerHTML = `<strong>${n}. ${STEPS[n - 1][0]}</strong> ${STEPS[n - 1][1]}`;
  prev.disabled = n <= 1; next.disabled = n >= N; label();
  if (scroller.scrollWidth > scroller.clientWidth + 2) { const k = svg.getBoundingClientRect().width / 1340; scroller.scrollTo({ left: Math.max(0, focusX[n] * k - scroller.clientWidth / 2), behavior: motion.matches ? 'auto' : 'smooth' }); }
}
const wait = (ms, id) => new Promise(r => setTimeout(() => r(id === run), ms));
const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
const ease = u => (u < .5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2);
function tween(dur, id, fn) {
  return new Promise(res => { const t0 = performance.now(); const step = now => { if (id !== run) { res(false); return; } const u = Math.min(1, (now - t0) / dur); fn(ease(u)); if (u < 1) requestAnimationFrame(step); else res(true); }; requestAnimationFrame(step); });
}
function along(p, dur, id) {
  return new Promise(res => { const L = p.getTotalLength(), t0 = performance.now();
    const step = now => { if (id !== run) { tok.classList.remove('on'); res(false); return; } const u = Math.min(1, (now - t0) / dur), q = p.getPointAtLength(ease(u) * L);
      tok.setAttribute('cx', f1(q.x)); tok.setAttribute('cy', f1(q.y)); tok.classList.add('on'); if (u < 1) requestAnimationFrame(step); else { tok.classList.remove('on'); res(true); } };
    requestAnimationFrame(step); });
}
const lerpAng = (a, b, e) => Object.fromEntries(Object.keys(a).map(k => [k, a[k] + (b[k] - a[k]) * e]));
const A = {
  1: async id => { $('lm-wipe').classList.add('off'); on($('lm-input'), true);
    if (!await wait(1250, id)) return false; on($('lm-depth-g'), true); return wait(900, id); },
  2: async id => {
    if (!await along($('lm-a1'), 520, id)) return false; hot('lm-sam', true); if (!await wait(420, id)) return false;
    if (!await along($('lm-a2'), 520, id)) return false; hot('lm-sam', false);
    for (const e of maskEls()) { e.classList.add('on'); if (!await wait(190, id)) return false; }
    on(tagEls(), true); return wait(700, id); },
  3: async id => {
    if (!await along($('lm-a3'), 520, id)) return false;
    const ra = $('lm-ray-a');
    ra.querySelector('.lm-ray').classList.add('on'); if (!await wait(650, id)) return false; on(ra.querySelector('.lm-ray-end'), true);
    if (!await wait(450, id)) return false; setHero('member', 1000); if (!await wait(1150, id)) return false;
    for (const e of all('.lm-mark')) { e.classList.add('on'); if (!await wait(130, id)) return false; }
    return wait(500, id); },
  4: async id => {
    if (!await along($('lm-a4'), 450, id)) return false; hot('lm-enc', true); if (!await wait(380, id)) return false;
    if (!await along($('lm-a5'), 380, id)) return false; hot('lm-enc', false); hot('lm-mlp', true); if (!await wait(320, id)) return false;
    if (!await along($('lm-a6'), 320, id)) return false; hot('lm-mlp', false);
    for (const r of zrows()) { r.classList.add('on'); if (!await wait(170, id)) return false; }
    return wait(500, id); },
  5: async id => {
    setHero('sel1'); hot('lm-r1', true); if (!await wait(500, id)) return false;
    links('sel1'); zrows().forEach(r => r.classList.toggle('hl', 'ABCD'.includes(r.dataset.k)));
    if (!await along($('lm-a7'), 700, id)) return false; if (!await wait(1500, id)) return false;
    hot('lm-r1', false); setHero('sel2'); hot('lm-r2', true); links(null); if (!await wait(500, id)) return false;
    links('sel2'); zrows().forEach(r => r.classList.toggle('hl', 'ACD'.includes(r.dataset.k)));
    if (!await along($('lm-a8'), 900, id)) return false; return wait(1100, id); },
  6: async id => {
    $('lm-sphere-t').style.opacity = 0;
    setHero('sel1'); links('sel1'); on($('lm-phase1'), true); hot('lm-r1', true); setEmb(ANG.init, { B: '+', C: '-', D: '-' }); if (!await wait(500, id)) return false;
    if (!await tween(1300, id, e => { setEmb(lerpAng(ANG.init, ANG.m1, e)); setZ(e * .5); })) return false;
    if (!await wait(600, id)) return false;
    on($('lm-phase1'), false); hot('lm-r1', false); setHero('sel2'); links('sel2'); on($('lm-phase2'), true); hot('lm-r2', true); setEmb(ANG.m1, { C: '+', D: '-' }); if (!await wait(500, id)) return false;
    if (!await tween(1500, id, e => { setEmb(lerpAng(ANG.m1, ANG.m2, e)); setZ(.5 + e * .5); })) return false;
    if (!await wait(700, id)) return false; on($('lm-phase2'), false); hot('lm-r2', false); setHero('member'); links(null); setEmb(ANG.m2, { B: '+', C: '+', D: '-' }); return wait(600, id); },
  7: async id => {
    $('lm-mlp').classList.add('is-dropped'); on($('lm-strike'), true); if (!await wait(500, id)) return false;
    if (!await along($('lm-a9'), 1500, id)) return false;
    on($('lm-reuse'), true); if (!await wait(1000, id)) return false;
    for (const c of chips()) { c.classList.add('on'); if (!await wait(260, id)) return false; }
    return wait(600, id); }
};
const HOLD = [0, 1500, 2600, 3000, 2600, 2400, 3000, 3600];
async function go(n, animate = true) {
  const id = ++run; await build(); if (id !== run) return false;
  svg.classList.add('lm-instant'); through(n - 1); show(n); svg.getBoundingClientRect(); svg.classList.remove('lm-instant');
  if (!animate || motion.matches) { svg.classList.add('lm-instant'); through(n); svg.getBoundingClientRect(); svg.classList.remove('lm-instant'); return true; }
  await frame(); if (id !== run) return false;
  return A[n](id);
}
function label() { playBtn.textContent = playing ? 'Pause' : (cur >= N ? 'Replay' : 'Play'); playBtn.setAttribute('aria-pressed', String(playing)); }
function stopPlay() { playing = false; label(); }
async function play(from) { playing = true; label(); for (let n = from; n <= N; n++) { if (!await go(n) || !playing) return; if (n < N && !await wait(HOLD[n], run)) return; } stopPlay(); }
function pause() { if (!playing) return; run++; svg.classList.add('lm-instant'); through(cur); svg.getBoundingClientRect(); svg.classList.remove('lm-instant'); stopPlay(); }
function jump(n) { if (n < 1 || n > N) return; stopPlay(); go(n, !motion.matches); }
playBtn.addEventListener('click', () => { if (playing) { pause(); return; } play(cur < 1 || cur >= N ? 1 : cur + 1); });
buttons.forEach(b => b.addEventListener('click', () => jump(+b.dataset.go)));
prev.addEventListener('click', () => jump(cur - 1));
next.addEventListener('click', () => jump(cur + 1));
scroller.addEventListener('keydown', e => { if (e.key === 'ArrowRight') { e.preventDefault(); next.click(); } else if (e.key === 'ArrowLeft') { e.preventDefault(); prev.click(); } });

// Fetch the images shortly before the figure scrolls into view; autoplay once it is visible.
const start = () => build().then(() => { if (playing || run) return; svg.classList.add('lm-instant'); through(1); show(1); svg.getBoundingClientRect(); svg.classList.remove('lm-instant'); });
svg.classList.add('lm-instant'); groups.forEach(g => g.classList.toggle('is-future', +g.dataset.step > 1)); svg.getBoundingClientRect(); svg.classList.remove('lm-instant');
cur = 1; cap.innerHTML = `<strong>1. ${STEPS[0][0]}</strong> ${STEPS[0][1]}`; buttons[0].setAttribute('aria-current', 'step'); prev.disabled = true;
if ('IntersectionObserver' in window) {
  const pre = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { pre.disconnect(); if (!built) start(); } }, { rootMargin: '800px 0px' });
  pre.observe(fig);
  if (!motion.matches) { const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); if (cur === 1 && !playing) play(1); } }, { threshold: .45 }); io.observe(fig); }
} else start();
})();
