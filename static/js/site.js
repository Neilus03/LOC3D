'use strict';

const modes = document.querySelector('.room-switch');
const rooms = [...modes.querySelectorAll('[data-room]')];
function showRoom(id) {
  rooms.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.room === id)));
  document.querySelectorAll('[data-room-panel]').forEach(panel => { panel.hidden = panel.dataset.roomPanel !== id; });
  window.dispatchEvent(new Event('resize'));
}
function restoreRoomTab() {
  const search = new URLSearchParams(location.search);
  const view = search.get('view') === 'orbit' ? 'native' : search.get('view');
  const fallback = search.has('scene') || search.has('orbit') ? 'native' : modes.dataset.default;
  showRoom(rooms.some(button => button.dataset.room === view) ? view : fallback);
}
restoreRoomTab();
const roomLink = new URL(location.href);
if (!roomLink.hash && (roomLink.searchParams.get('scene') || roomLink.searchParams.get('orbit') ||
    rooms.some(button => button.dataset.room === roomLink.searchParams.get('view')))) {
  roomLink.hash = 'rooms';
  history.replaceState(null, '', roomLink);
  document.getElementById('rooms').scrollIntoView();
}
window.addEventListener('popstate', restoreRoomTab);
document.addEventListener('click', event => {
  const link = event.target.closest('a[data-orbit-link]');
  if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
  event.preventDefault();
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  link.closest('dialog[open]')?.close();
  link.closest('.is-expanded')?.querySelector('[data-expand]')?.click();
  history.pushState(null, '', link.href);
  restoreRoomTab();
  window.dispatchEvent(new Event('loc3d:navigate'));
  const roomsHeading = document.getElementById('rooms');
  roomsHeading.setAttribute('tabindex', '-1');
  roomsHeading.focus({preventScroll: true});
  roomsHeading.scrollIntoView();
});

rooms.forEach(button => button.addEventListener('click', () => {
  if (button.getAttribute('aria-pressed') === 'true') return;
  const url = new URL(location.href);
  url.searchParams.set('view', button.dataset.room);
  url.hash = 'rooms';
  history.pushState(null, '', url);
  showRoom(button.dataset.room);
}));

// The browser moves range thumbs on touch-down, before deciding that a vertical swipe scrolls.
const touchedDividers = new Map();
document.addEventListener('pointerdown', event => {
  if (event.pointerType === 'touch' && event.isPrimary &&
      event.target.matches('#teaser-divider, .ls-wipe-range')) {
    touchedDividers.set(event.pointerId, {input: event.target, value: event.target.value});
  }
}, true);
document.addEventListener('pointerup', event => touchedDividers.delete(event.pointerId), true);
document.addEventListener('pointercancel', event => {
  const saved = touchedDividers.get(event.pointerId);
  touchedDividers.delete(event.pointerId);
  if (saved && saved.input.value !== saved.value) {
    saved.input.value = saved.value;
    saved.input.dispatchEvent(new Event('input', {bubbles: true}));
  }
}, true);

// Slider teaser (kept for pages that still carry it).
{
  const wipe = document.querySelector('.hero-wipe');
  const divider = document.getElementById('teaser-divider');
  if (wipe && divider) {
    const representations = {
      pca: ['Feature PCA', 'Colors show the first three principal components of the frozen point features.'],
      similarity: ['Point similarity', 'Color shows cosine similarity to the marked query point.'],
      clusters: ['Predicted clusters', 'Spherical k-means is fitted on annotated foreground features. The annotations set K and align the cluster colors. Background is gray.']
    };
    const heroModes = [...document.querySelectorAll('[data-hero-mode]')];
    const outputs = document.querySelectorAll('[data-teaser-output]');
    const readout = document.getElementById('teaser-readout');
    const note = document.getElementById('teaser-note');

    function moveDivider() {
      wipe.style.setProperty('--wipe', divider.value + '%');
      divider.setAttribute('aria-valuetext', divider.value + '% RGB, ' + (100 - divider.value) + '% ' + readout.textContent);
    }
    divider.addEventListener('input', moveDivider);
    moveDivider();

    heroModes.forEach(button => button.addEventListener('click', () => {
      const mode = button.dataset.heroMode;
      for (const output of outputs) output.hidden = output.dataset.teaserOutput !== mode;
      for (const option of heroModes) option.setAttribute('aria-pressed', String(option === button));
      const [label, description] = representations[mode];
      const orbit = wipe.closest('figure').querySelector('[data-orbit-link]');
      orbit.href = '?scene=scene0616_00&mode=' + (mode === 'clusters' ? 'kmeans' : mode) + '#rooms';
      readout.textContent = label;
      note.textContent = description;
      moveDivider();
    }));
  }
}

document.querySelectorAll('[data-expand]').forEach(button => {
  const panel = button.closest(button.dataset.expand);
  const name = button.dataset.expandName || 'query views';
  let restoreOverflow = '';
  function reflect() {
    const active = document.fullscreenElement === panel || panel.classList.contains('is-expanded');
    button.textContent = active ? 'Exit expanded view' : 'Expand';
    button.setAttribute('aria-expanded', String(active));
    button.setAttribute('aria-label', active ? 'Exit expanded ' + name : 'Expand ' + name);
  }
  function fallback(on) {
    panel.classList.toggle('is-expanded', on);
    if (on) { restoreOverflow = document.body.style.overflow; document.body.style.overflow = 'hidden'; }
    else { document.body.style.overflow = restoreOverflow; button.focus(); }
    reflect();
  }
  button.addEventListener('click', async () => {
    if (panel.classList.contains('is-expanded')) return fallback(false);
    if (document.fullscreenElement === panel) return document.exitFullscreen();
    if (panel.requestFullscreen) { try { await panel.requestFullscreen(); return; } catch { /* Use the same panel in the document. */ } }
    fallback(true);
  });
  document.addEventListener('fullscreenchange', reflect);
  document.addEventListener('keydown', event => { if (event.key === 'Escape' && panel.classList.contains('is-expanded')) fallback(false); });
  reflect();
});

document.getElementById('copy').addEventListener('click', async () => {
  const field = document.getElementById('citation-text');
  const status = document.getElementById('copy-status');
  try {
    if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(field.textContent);
    else {
      const range = document.createRange();
      range.selectNodeContents(field);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      if (!document.execCommand('copy')) throw Error();
      selection.removeAllRanges();
    }
    status.textContent = 'Copied to clipboard';
  } catch { status.textContent = 'Select the citation text to copy it.'; }
});

const movie = document.getElementById('supplementary-film');
const filmTrack = movie.querySelector('track[kind="chapters"]');
const chapterControls = document.querySelector('.film-chapters');
const filmStatus = document.querySelector('.film-status');
const chapters = [];
let localCopy = null;
let latestSeek = 0;

function filmTime(seconds) {
  return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
}

function waitForMetadata() {
  return new Promise((resolve, reject) => {
    function finish(event) {
      movie.removeEventListener('loadedmetadata', finish);
      movie.removeEventListener('error', finish);
      if (event.type === 'error') reject(Error('Video unavailable'));
      else resolve();
    }
    movie.addEventListener('loadedmetadata', finish);
    movie.addEventListener('error', finish);
  });
}

async function prepareLocalMovie() {
  // Simple static servers can return the whole MP4 without supporting byte-range seeks.
  const response = await fetch(movie.querySelector('source').src);
  if (!response.ok) throw Error('Video unavailable');
  const url = URL.createObjectURL(await response.blob());
  const playing = !movie.paused && !movie.ended;
  const rate = movie.playbackRate;
  const ready = waitForMetadata();
  movie.src = url;
  await ready;
  movie.playbackRate = rate;
  return playing;
}

async function seekFilm(seconds) {
  const request = ++latestSeek;
  filmStatus.textContent = '';
  try {
    if (movie.error) throw Error('Video unavailable');
    if (!localCopy && movie.readyState === 0) await waitForMetadata();
    if (request !== latestSeek) return;
    let seekable = seconds === 0;
    for (let i = 0; i < movie.seekable.length; i++) {
      if (seconds >= movie.seekable.start(i) && seconds <= movie.seekable.end(i)) seekable = true;
    }
    let resume = false;
    if (localCopy || !seekable) {
      if (!localCopy) localCopy = prepareLocalMovie().finally(() => { localCopy = null; });
      resume = await localCopy;
    }
    if (request !== latestSeek) return;
    movie.currentTime = seconds;
    if (resume) await movie.play();
  } catch {
    if (request === latestSeek) filmStatus.textContent = 'Use the video controls to go to ' + filmTime(seconds) + '.';
  }
}

function updateChapter() {
  for (const {cue, button} of chapters) {
    if (movie.currentTime >= cue.startTime && movie.currentTime < cue.endTime) {
      button.setAttribute('aria-current', 'time');
    } else {
      button.removeAttribute('aria-current');
    }
  }
}

function showChapters() {
  if (chapters.length) return;
  const buttons = chapterControls.querySelector('div');
  for (const cue of Array.from(filmTrack.track.cues || [])) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-controls', movie.id);
    const time = document.createElement('span');
    time.textContent = filmTime(cue.startTime);
    button.append(time, document.createTextNode(cue.text));
    button.addEventListener('click', () => seekFilm(cue.startTime));
    buttons.append(button);
    chapters.push({cue, button});
  }
  chapterControls.hidden = !chapters.length;
  updateChapter();
}

filmTrack.addEventListener('load', showChapters);
filmTrack.track.mode = 'hidden';
showChapters();
movie.addEventListener('timeupdate', updateChapter);
document.getElementById('replica-cue').addEventListener('click', () => seekFilm(138));

// Teaser clips: muted loops play only while on screen; reduced motion shows controls instead.
{
  const clips = [...document.querySelectorAll('video[data-loop]')];
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const onScreen = new Map();
  function sync(video) {
    if (still.matches) { video.pause(); video.controls = true; return; }
    video.controls = false;
    if (onScreen.get(video) && !document.hidden) {
      if (video.preload === 'none') video.preload = 'auto';
      const started = video.play();
      if (started) started.catch(() => {});
    } else video.pause();
  }
  if (clips.length && 'IntersectionObserver' in window) {
    const watch = new IntersectionObserver(entries => {
      for (const entry of entries) { onScreen.set(entry.target, entry.isIntersecting); sync(entry.target); }
    }, {rootMargin: '160px 0px'});
    clips.forEach(video => watch.observe(video));
    document.addEventListener('visibilitychange', () => clips.forEach(sync));
    still.addEventListener?.('change', () => clips.forEach(sync));
  }
}
