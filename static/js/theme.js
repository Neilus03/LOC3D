(() => {
  'use strict';

  const key = 'loc3d-theme';
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  const themeColor = document.querySelector('meta[name="theme-color"]');
  let choice;
  let button;

  function valid(value) {
    return value === 'light' || value === 'dark';
  }

  function apply() {
    const theme = valid(choice) ? choice : (system.matches ? 'dark' : 'light');
    const dark = theme === 'dark';
    root.dataset.theme = theme;
    themeColor.content = dark ? '#171717' : '#ffffff';
    if (button) {
      const label = dark ? 'Light mode' : 'Dark mode';
      button.querySelector('.theme-label').textContent = label;
      button.setAttribute('aria-label', 'Switch to ' + label.toLowerCase());
      button.title = button.getAttribute('aria-label');
    }
  }

  try { choice = localStorage.getItem(key); } catch { /* Use system appearance when storage is unavailable. */ }
  apply();
  system.addEventListener('change', apply);
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) {
      choice = event.newValue;
      apply();
    }
  });

  document.addEventListener('DOMContentLoaded', () => {
    button = document.getElementById('theme-toggle');
    button.addEventListener('click', () => {
      choice = root.dataset.theme === 'dark' ? 'light' : 'dark';
      apply();
      try { localStorage.setItem(key, choice); } catch { /* The choice still applies to this page. */ }
    });
    apply();
    button.hidden = false;
  });
})();
