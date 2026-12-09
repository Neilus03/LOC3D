#!/usr/bin/env python3
"""Load and orbit timing of the native explorer on this machine's GPU (system Chrome).

usage: gpu_timing.py URL [scan ...]   (CHROME=/path/to/chrome to use a given binary instead of system Chrome)
"""
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright

V = "document.querySelector('[data-native-explorer]').explorer.viewer"
base, scans = sys.argv[1], sys.argv[2:] or ["frl_apartment_1"]
out = []
with sync_playwright() as p:
    launch = {"executable_path": os.environ["CHROME"]} if os.environ.get("CHROME") else {"channel": "chrome"}
    browser = p.chromium.launch(headless=True, args=["--enable-gpu", "--ignore-gpu-blocklist"], **launch)
    for scan in scans:
        context = browser.new_context(viewport=dict(width=1440, height=900), device_scale_factor=2)
        page = context.new_page()
        t0 = time.time()
        page.goto(f"{base}?scene={scan}#rooms", wait_until="domcontentloaded")
        page.wait_for_function(f"() => {{ const v = {V}; return v && v.scan === '{scan}' && v.layer && v.frames > 0; }}", timeout=120000)
        first = (time.time() - t0) * 1000
        page.locator(".nx-view").scroll_into_view_if_needed()
        r = page.evaluate("""() => { const v = %s, gl = v.renderer.gl, ext = gl.getExtension('WEBGL_debug_renderer_info');
          const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
          const frame = []; for (let i = 0; i < 120; i++) { v.camera.orbit(2, 0.1); const s = performance.now(); v.renderer.render(v.frame());
            gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); frame.push(performance.now() - s); }
          frame.sort((a, b) => a - b);
          const rect = v.canvas.getBoundingClientRect(), picks = [];
          for (let i = 0; i < 20; i++) { const s = performance.now(); v.pickAt(rect.left + rect.width * (0.55 + 0.02 * i), rect.top + rect.height * 0.5); picks.push(performance.now() - s); }
          picks.sort((a, b) => a - b);
          return {renderer, points: v.manifest.points, canvas: [v.canvas.width, v.canvas.height], layersMs: v.loadMs,
                  frameMedian: frame[60], frameP90: frame[108], pickMedian: picks[10]}; }""" % V)
        # rAF-paced drag: frames actually presented while orbiting
        box = page.locator(".nx-canvas").bounding_box()
        page.evaluate("() => { window.__f = 0; const tick = () => { window.__f++; if (window.__run) requestAnimationFrame(tick); }; window.__run = true; requestAnimationFrame(tick); }")
        start = time.time()
        page.mouse.move(box["x"] + box["width"] * 0.75, box["y"] + box["height"] / 2)
        page.mouse.down()
        for i in range(60):
            page.mouse.move(box["x"] + box["width"] * 0.75 - i * 6, box["y"] + box["height"] / 2)
        page.mouse.up()
        seconds = time.time() - start
        fps = page.evaluate("() => { window.__run = false; return window.__f; }") / seconds
        r.update(scan=scan, first_frame_ms=first, drag_fps=fps)
        out.append(r)
        print(json.dumps(r))
        context.close()
    browser.close()
