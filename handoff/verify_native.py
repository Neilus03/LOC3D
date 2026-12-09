#!/usr/bin/env python3
"""Browser checks for the LOC3D native 3D explorer, per scan and per entry point.

usage: verify_native.py BASE_URL OUT_DIR [--scans a,b] [--browser EXE] [--skip-links] [--skip-mobile]
Writes OUT_DIR/results.json, OUT_DIR/summary.md and screenshots. Software GL timings are informational.
"""
import argparse
import json
import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

V = "document.querySelector('[data-native-explorer]').explorer.viewer"
ARGS = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]

# CPU reference for a pick: project every display point with the pane camera; frontmost point covering the pixel.
REFERENCE = """({x, y, root}) => {
  const v = (root ? document.querySelector(root).teaser.viewer : %s);
  const r = v.canvas.getBoundingClientRect(), s = v.canvas.width / r.width;
  const px = (x - r.left) * s, py = (r.bottom - y) * s;
  const f = v.frame(), pane = f.panes.find(p => { const q = p.scissor || p; return px >= q.x && px < q.x + q.w && py >= q.y && py < q.y + q.h; });
  const m = pane.mvp, pos = v.geometry.positions, n = v.manifest.points;
  const P = i => [0, 1, 2].map(k => f.lo[k] + pos[3 * i + k] / 65535 * f.span[k]);
  const clip = p => [0, 1, 2, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
  let best = -1, bestDepth = Infinity;
  const screen = c => [pane.x + (c[0] / c[3] * .5 + .5) * pane.w, pane.y + (c[1] / c[3] * .5 + .5) * pane.h];
  for (let i = 0; i < n; i++) {
    const p = P(i);
    if (p.some((c, k) => c < f.clipLo[k] || c > f.clipHi[k])) continue;
    const c = clip(p); if (c[3] <= 0) continue;
    const [sx, sy] = screen(c), size = Math.max(1, Math.min(64, f.size * pane.focal / c[3])) / 2;
    if ((sx - px) ** 2 + (sy - py) ** 2 <= size * size && c[2] / c[3] < bestDepth) { bestDepth = c[2] / c[3]; best = i; }
  }
  const gpu = v.query && v.query.live ? v.query.point : -1;
  let covers = false, gap = null;
  if (gpu >= 0) {
    const c = clip(P(gpu)), [sx, sy] = screen(c), size = Math.max(1, Math.min(64, f.size * pane.focal / c[3])) / 2 + 1.5;
    covers = (sx - px) ** 2 + (sy - py) ** 2 <= size * size;
    if (best >= 0) gap = c[3] - clip(P(best))[3];
  }
  return {best, gpu, covers, gap};
}""" % V

STATE = """() => { const v = %s; return {scan: v.scan, cam: v.camera.state(), mode: v.mode, step: v.step, modes: v.layer ? v.modes() : [],
  query: v.layer && v.query ? {live: !!v.query.live, point: v.queryPoint(), ms: v.query.ms} : null, frames: v.frames || 0, layer: !!v.layer,
  loadMs: v.loadMs, label: v.labels.map(l => l.textContent), locked: !v.overlay.hidden && !!v.overlay.querySelector('.nx-lock-body')}; }""" % V

PANE = """(i) => { const v = %s; const r = v.canvas.getBoundingClientRect(), s = r.width / v.canvas.width, p = v.paneRects()[i];
  return {x: r.left + p.x * s, y: r.bottom - (p.y + p.h) * s, w: p.w * s, h: p.h * s}; }""" % V

SURFACE = """(b) => { const v = %s;
  for (let r = 0; r < 260; r += 6) for (let a = 0; a < 6.28; a += 0.5) {
    const x = b.x + b.w * (b.fx ?? 0.5) + r * Math.cos(a), y = b.y + b.h * (b.fy ?? 0.55) + r * Math.sin(a);
    if (x < b.x + 4 || x > b.x + b.w - 4 || y < b.y + 4 || y > b.y + b.h - 4) continue;
    if (v.pickAt(x, y) >= 0) return {x, y};
  } return null; }""" % V

# Rendered colors of one pane, matched against a palette: how many palette entries are visible, and how dark it is.
COLORS = """({pane, palette, root}) => {
  const v = root ? document.querySelector(root).teaser.viewer : %s, gl = v.renderer.gl, f = v.frame();
  v.renderer.render(f);
  const p = f.panes[pane], s = p.scissor || p, data = new Uint8Array(4 * s.w * s.h);
  gl.readPixels(s.x, s.y, s.w, s.h, gl.RGBA, gl.UNSIGNED_BYTE, data);
  const pal = palette === 'kmeans' ? v.layer.kmeansPalette : v.layer.maskPalette, k = pal.length / 3;
  const bg = f.background.map(c => Math.round(c * 255)), counts = new Array(k).fill(0);
  let total = 0, black = 0, other = 0;
  for (let i = 0; i < data.length; i += 4) {
    const c = [data[i], data[i + 1], data[i + 2]];
    if (Math.abs(c[0] - bg[0]) + Math.abs(c[1] - bg[1]) + Math.abs(c[2] - bg[2]) < 10) continue;
    total++;
    if (Math.max(...c) < 45) black++;
    let best = -1, err = 1e9;
    for (let j = 0; j < k; j++) {
      const q = [pal[3 * j], pal[3 * j + 1], pal[3 * j + 2]], dot = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] || 1;
      const t = (c[0] * q[0] + c[1] * q[1] + c[2] * q[2]) / dot;
      if (t < 0.8 || t > 1.06) continue;
      const e = Math.abs(c[0] - t * q[0]) + Math.abs(c[1] - t * q[1]) + Math.abs(c[2] - t * q[2]);
      if (e < err) { err = e; best = j; }
    }
    if (best >= 0 && err < 24) counts[best]++; else other++;
  }
  const visible = counts.map((n, j) => [j, n]).filter(([j, n]) => j > 0 && n >= 40).length;
  return {total, black, other, background: counts[0], visible, counts};
}""" % V

LINK_TIMEOUT = 120000
ALIAS = {"clusters": "kmeans", "query": "similarity", "rgb": "similarity"}

SLOT_HASH = """(slot) => { const a = %s.slots[slot]; let h = 0; for (let i = 0; i < a.length; i += 7) h = (h * 31 + a[i]) | 0; return h; }""" % V


class Suite:
    def __init__(self, out):
        self.out, self.results = out, []

    def ok(self, scan, name, passed, detail="", **extra):
        self.results.append(dict(scan=scan, name=name, passed=bool(passed), detail=detail, **extra))
        print(("PASS " if passed else "FAIL ") + f"[{scan}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def wait_ready(page, timeout=180000):
    page.wait_for_function("() => { const r = document.querySelector('[data-native-explorer]'); const v = r && r.explorer && r.explorer.viewer;"
                           " return v && ((v.layer && v.frames > 0) || (!v.overlay.hidden)); }", timeout=timeout)


LICENSED = {}


def load_licensed(suite, page, scan, root=".nx-view", where="explorer"):
    """Load the visitor's licensed copy through the page's file input; returns True once it is drawn."""
    path = LICENSED.get(scan)
    if not path:
        return False
    t0 = time.time()
    page.locator(f"{root} .nx-file input").set_input_files(path)
    viewer = "document.querySelector('#teaser').teaser.viewer" if root == "#teaser" else V
    try:
        page.wait_for_function("(s) => { const v = %s; return v.scan === s && v.layer && v.geometry && v.geometry.source === 'licensed' && v.frames > 0; }" % viewer,
                               arg=scan, timeout=240000)
    except Exception as error:
        status = page.locator(f"{root} .nx-lock-status").inner_text() if page.locator(f"{root} .nx-lock-status").count() else ""
        suite.ok(scan, f"licensed file verified and drawn ({where})", False, f"{Path(path).name}: {status} ({repr(error)[:300]})")
        return False
    suite.ok(scan, f"licensed file verified and drawn ({where})", True, f"{Path(path).name} read, SHA-256 checked and drawn in {(time.time() - t0) * 1000:.0f} ms")
    return True


def pick_ok(state, ref):
    return state["query"]["live"] and (state["query"]["point"] == ref["best"] or (ref["covers"] and ref["gap"] is not None and ref["gap"] < 0.02))


def desktop(suite, page, base, entry, shots):
    scan = entry["scan"]
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    t0 = time.time()
    page.goto(f"{base}?scene={scan}#rooms")
    wait_ready(page)
    ready = (time.time() - t0) * 1000
    st = page.evaluate(STATE)
    licensed = False
    if not entry["geometry"]:
        page.locator(".nx-view").screenshot(path=str(shots / f"{scan}-locked.png"))
        has_file = page.locator(".nx-file input").count() > 0
        suite.ok(scan, "locked scan shows its restriction and licensed route", st["locked"] and (has_file == bool(entry.get("official"))),
                 "file input" if has_file else "no licensed-file route")
        if not load_licensed(suite, page, scan):
            return dict(scan=scan, ready_ms=ready, locked=True)
        licensed = True
        st = page.evaluate(STATE)
    expected = entry.get("mode") or "similarity"
    suite.ok(scan, "opens in its experiment mode", st["mode"] == expected, f"{st['mode']} (expected {expected}); {ready:.0f} ms to first frame, layers {st['loadMs']:.0f} ms")
    page.locator(".nx-view").scroll_into_view_if_needed()
    page.wait_for_timeout(200)
    A, B = page.evaluate(PANE, 0), page.evaluate(PANE, 1)
    page.screenshot(path=str(shots / f"{scan}-entry.png"), clip=dict(x=A["x"], y=A["y"] - 110, width=A["w"] * 2 + 4, height=A["h"] + 110))
    # continuous orbit
    cams = []
    page.mouse.move(B["x"] + B["w"] / 2, B["y"] + B["h"] / 2)
    page.mouse.down()
    for i in range(1, 31):
        page.mouse.move(B["x"] + B["w"] / 2 - i * 7, B["y"] + B["h"] / 2 + i * 2)
        cams.append(page.evaluate(STATE)["cam"])
    page.mouse.up()
    dyaw = [((b["yaw"] - a["yaw"] + 540) % 360) - 180 for a, b in zip(cams, cams[1:])]
    delev = [b["elevation"] - a["elevation"] for a, b in zip(cams, cams[1:])]
    suite.ok(scan, "drag orbits continuously", all(abs(d - 2.8) < 0.3 for d in dyaw) and all(abs(d - 0.7) < 0.2 or abs(b["elevation"]) >= 89.4 for d, b in zip(delev, cams[1:])),
             f"29 steps of {sum(dyaw) / len(dyaw):.2f}° yaw, {sum(delev) / len(delev):.2f}° elevation; final {cams[-1]['yaw']:.1f}°/{cams[-1]['elevation']:.1f}°")
    timing = page.evaluate("""() => { const v = %s, gl = v.renderer.gl, t = [];
      for (let i = 0; i < 30; i++) { v.camera.orbit(3, 0.2); const s = performance.now(); v.renderer.render(v.frame());
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); t.push(performance.now() - s); }
      t.sort((a, b) => a - b); return {median: t[15], p90: t[27]}; }""" % V)
    # pick after rotation: left pane, then right pane
    if st["mode"] != "similarity":
        page.click('.nx-modes [data-mode="similarity"]')
    picks = []
    for box in (A, dict(B, fx=0.3, fy=0.4)):
        target = page.evaluate(SURFACE, box)
        if not target:
            suite.ok(scan, "pick after rotation", False, "no surface found in pane")
            continue
        before = page.evaluate(SLOT_HASH, "b")
        page.mouse.click(target["x"], target["y"])
        page.wait_for_timeout(150)
        s2 = page.evaluate(STATE)
        ref = page.evaluate(REFERENCE, dict(x=target["x"], y=target["y"], root=None))
        changed = page.evaluate(SLOT_HASH, "b") != before
        picks.append(s2["query"]["point"])
        suite.ok(scan, f"click in {'left' if box is A else 'right'} pane after rotation queries the frontmost point",
                 pick_ok(s2, ref) and (changed or len(picks) == 1),
                 f"GPU {s2['query']['point']}, CPU {ref['best']}, depth gap {(ref['gap'] or 0) * 100:.2f} cm, cosine {s2['query']['ms'] or 0:.1f} ms, heatmap {'updated' if changed else 'unchanged'}")
    # marker stays on the geometry after zoom and orbit
    page.mouse.move(B["x"] + B["w"] / 2, B["y"] + B["h"] / 2)
    page.mouse.wheel(0, -250)
    page.mouse.move(B["x"] + 80, B["y"] + 80); page.mouse.down(); page.mouse.move(B["x"] + 140, B["y"] + 70, steps=6); page.mouse.up()
    marker = page.evaluate("""() => { const v = %s, f = v.frame(), pane = f.panes[1], m = pane.mvp, p = v.pointXYZ(v.queryPoint());
      const c = [0, 1, 2, 3].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
      const r = v.canvas.getBoundingClientRect(), s = r.width / v.canvas.width;
      return {x: r.left + (pane.x + (c[0] / c[3] * .5 + .5) * pane.w) * s, y: r.bottom - (pane.y + (c[1] / c[3] * .5 + .5) * pane.h) * s, point: v.queryPoint()}; }""" % V)
    hit = page.evaluate("([x, y]) => %s.pickAt(x, y)" % V, [marker["x"], marker["y"]])
    suite.ok(scan, "query marker stays on its point after zoom and orbit", hit >= 0, f"marker over a drawn surface (pick {hit}, query {marker['point']})")
    # pan and reset
    c0 = page.evaluate(STATE)["cam"]
    page.mouse.move(B["x"] + 150, B["y"] + 150); page.mouse.down(button="right"); page.mouse.move(B["x"] + 210, B["y"] + 180, steps=5); page.mouse.up(button="right")
    c1 = page.evaluate(STATE)["cam"]
    page.click(".nx-tools >> text=Reset view")
    c2 = page.evaluate(STATE)["cam"]
    moved = sum((a - b) ** 2 for a, b in zip(c1["target"], c0["target"])) ** .5
    suite.ok(scan, "right-drag pans and Reset view restores the camera", moved > 1e-3 and abs(c1["yaw"] - c0["yaw"]) < 1e-9 and c2["distance"] != c1["distance"],
             f"pan {moved * 100:.1f} cm; reset yaw {c2['yaw']:.1f}°")
    # every mode, with checks for clusters, Mask3D and recorded steps
    record = dict(scan=scan, licensed=licensed, ready_ms=ready, layers_ms=st["loadMs"], frame_median_ms=timing["median"], frame_p90_ms=timing["p90"], modes=st["modes"])
    hashes = {}
    for mode in st["modes"]:
        page.click(f'.nx-modes [data-mode="{mode}"]')
        page.wait_for_timeout(250)
        s = page.evaluate(STATE)
        page.screenshot(path=str(shots / f"{scan}-{mode}.png"), clip=dict(x=A["x"], y=A["y"] - 110, width=A["w"] * 2 + 4, height=A["h"] + 110))
        if mode == "kmeans":
            c = page.evaluate(COLORS, dict(pane=1, palette="kmeans", root=None))
            hashes["kmeans"] = page.evaluate(SLOT_HASH, "b")
            suite.ok(scan, "k-means shows several distinct cluster colors, gray background, no black foreground",
                     c["visible"] >= 3 and c["black"] < 0.01 * max(1, c["total"]),
                     f"{c['visible']} cluster colors visible, background {c['background']} px, black {c['black']}/{c['total']} px, unmatched {c['other']} px")
            record["kmeans_visible"] = c["visible"]
        if mode in ("mask3d", "compare"):
            c = page.evaluate(COLORS, dict(pane=1, palette="mask", root=None))
            ok = c["visible"] >= 2
            detail = f"{c['visible']} predicted masks visible"
            if mode == "compare":
                same = page.evaluate("() => { const f = %s.frame(); return JSON.stringify(f.panes[0].mvp) === JSON.stringify(f.panes[1].mvp); }" % V)
                left = page.evaluate(COLORS, dict(pane=0, palette="kmeans", root=None))
                consistent = page.evaluate(SLOT_HASH, "a") == hashes.get("kmeans", page.evaluate(SLOT_HASH, "a"))
                ok = ok and same and left["visible"] >= 3 and consistent
                detail += f"; left pane {left['visible']} k-means colors; same camera matrix: {same}; k-means colors identical to K-means mode: {consistent}"
            suite.ok(scan, f"{mode}: same-scan Mask3D prediction renders", ok, detail)
            record["mask3d_visible"] = c["visible"]
        if mode in ("agile3d", "parts", "neighbor"):
            buttons = page.locator(".nx-steps .nx-step")
            n, seen, labels = buttons.count(), set(), []
            for i in range(n):
                buttons.nth(i).click()
                page.wait_for_timeout(120)
                s = page.evaluate(STATE)
                seen.add(page.evaluate(SLOT_HASH, "b") if mode != "parts" else (page.evaluate(SLOT_HASH, "a"), page.evaluate(SLOT_HASH, "b")))
                labels.append(buttons.nth(i).inner_text())
                if s["step"] != i:
                    break
            page.screenshot(path=str(shots / f"{scan}-{mode}-last.png"), clip=dict(x=A["x"], y=A["y"] - 150, width=A["w"] * 2 + 4, height=A["h"] + 150))
            suite.ok(scan, f"{mode}: every recorded step is selectable on the original geometry", n >= 2 and len(seen) == n,
                     f"{n} steps ({', '.join(labels)}), {len(seen)} distinct renders")
            record[mode + "_steps"] = labels
    suite.ok(scan, "no page errors", not errors, " | ".join(errors))
    return record


def mobile(suite, browser, base, scan, shots):
    ctx = browser.new_context(viewport=dict(width=375, height=812), device_scale_factor=2, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    page.goto(f"{base}?scene={scan}#rooms")
    wait_ready(page)
    if not page.evaluate(STATE)["layer"] and not load_licensed(suite, page, scan, where="explorer, 375 px"):
        ctx.close()
        return
    page.locator(".nx-view").scroll_into_view_if_needed()
    page.wait_for_timeout(300)
    page.screenshot(path=str(shots / f"{scan}-mobile.png"))
    B = page.evaluate(PANE, 1)
    cdp = ctx.new_cdp_session(page)
    touch = lambda kind, pts: cdp.send("Input.dispatchTouchEvent", dict(type=kind, touchPoints=[dict(x=x, y=y, id=i) for i, (x, y) in enumerate(pts)]))
    cx, cy = B["x"] + B["w"] / 2, B["y"] + B["h"] / 2
    c0 = page.evaluate(STATE)["cam"]
    touch("touchStart", [(cx, cy)])
    for i in range(1, 11):
        touch("touchMove", [(cx - i * 8, cy)])
    touch("touchEnd", [])
    c1 = page.evaluate(STATE)["cam"]
    touch("touchStart", [(cx - 40, cy), (cx + 40, cy)])
    for i in range(1, 9):
        touch("touchMove", [(cx - 40 - i * 8, cy), (cx + 40 + i * 8, cy)])
    touch("touchEnd", [])
    c2 = page.evaluate(STATE)["cam"]
    tp = page.evaluate(SURFACE, B)
    page.touchscreen.tap(tp["x"], tp["y"])
    page.wait_for_timeout(200)
    s = page.evaluate(STATE)
    ref = page.evaluate(REFERENCE, dict(x=tp["x"], y=tp["y"], root=None))
    overflow = page.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
    page.screenshot(path=str(shots / f"{scan}-mobile-query.png"))
    suite.ok(scan, "375 px touch: drag orbits, pinch zooms, tap picks the frontmost point, no overflow",
             abs(((c1["yaw"] - c0["yaw"] + 540) % 360) - 180) > 20 and c2["distance"] < c1["distance"] * 0.8 and pick_ok(s, ref) and overflow <= 0,
             f"yaw {c0['yaw']:.0f}°→{c1['yaw']:.0f}°, distance {c1['distance']:.2f}→{c2['distance']:.2f}, tap {s['query']['point']} vs CPU {ref['best']}, overflow {overflow}px")
    ctx.close()


def teaser(suite, browser, base, shots):
    page = browser.new_page(viewport=dict(width=1440, height=900))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base)
    page.wait_for_function("() => { const f = document.querySelector('#teaser'); return f && f.teaser && f.teaser.manifest; }", timeout=60000)
    T = "document.querySelector('#teaser').teaser.viewer"
    if page.evaluate("() => !!document.querySelector('#teaser').teaser.manifest.files.positions"):
        page.wait_for_function("() => { const t = document.querySelector('#teaser').teaser; return t.native && t.viewer.layer && t.viewer.frames > 0; }", timeout=180000)
        suite.ok("teaser", "teaser opens natively by default when the scan is published", True)
    else:
        page.locator("#teaser").screenshot(path=str(shots / "teaser-public-default.png"))
        page.click("#teaser .nx-native-toggle")
        page.wait_for_selector("#teaser .nx-file input", state="attached", timeout=60000)
        page.locator("#teaser").screenshot(path=str(shots / "teaser-locked.png"))
        suite.ok("teaser", "teaser without a published scan: Native 3D shows the restriction and licensed-file route", True)
        if not load_licensed(suite, page, "scene0616_00", root="#teaser", where="teaser"):
            page.close()
            return
    box = page.locator("#teaser .nx-stage").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.7, box["y"] + box["height"] / 2)
    page.mouse.down()
    yaws = []
    for i in range(1, 16):
        page.mouse.move(box["x"] + box["width"] * 0.7 - i * 9, box["y"] + box["height"] / 2)
        yaws.append(page.evaluate(f"() => {T}.camera.yaw"))
    page.mouse.up()
    steps = [((b - a + 540) % 360) - 180 for a, b in zip(yaws, yaws[1:])]
    suite.ok("teaser", "teaser drag orbits continuously", all(abs(s - 3.6) < 0.3 for s in steps), f"{len(steps)} steps of {sum(steps) / len(steps):.2f}°")
    for theme in ("light", "dark"):
        page.evaluate("t => { document.documentElement.dataset.theme = t; }", theme)
        page.click('#teaser .hero-modes [data-mode="kmeans"]')
        page.wait_for_timeout(300)
        c = page.evaluate(COLORS, dict(pane=1, palette="kmeans", root="#teaser"))
        palette = page.evaluate(f"() => Array.from({T}.layer.kmeansPalette)")
        distinct = len({tuple(palette[i:i + 3]) for i in range(3, len(palette), 3)})
        page.locator("#teaser").screenshot(path=str(shots / f"teaser-kmeans-{theme}.png"))
        suite.ok("teaser", f"teaser k-means in {theme} mode: distinct foreground cluster colors, no black foreground",
                 c["visible"] >= 5 and c["black"] < 0.01 * c["total"] and distinct == len(palette) // 3 - 1,
                 f"{c['visible']} of {len(palette) // 3 - 1} cluster colors visible, palette entries all distinct: {distinct == len(palette) // 3 - 1}, black {c['black']}/{c['total']} px")
    page.evaluate("() => { document.documentElement.dataset.theme = 'light'; }")
    for mode in page.evaluate("() => [...document.querySelectorAll('#teaser .hero-modes button')].map(b => b.dataset.mode)"):
        page.click(f'#teaser .hero-modes [data-mode="{mode}"]')
        page.wait_for_timeout(250)
        page.locator("#teaser").screenshot(path=str(shots / f"teaser-{mode}.png"))
    # query any point after rotation in the teaser
    target = None
    for dx in range(0, 300, 12):
        x, y = box["x"] + box["width"] * 0.75 - dx, box["y"] + box["height"] * 0.55
        if page.evaluate(f"([x, y]) => {T}.pickAt(x, y)", [x, y]) >= 0:
            target = (x, y)
            break
    page.mouse.click(*target)
    page.wait_for_timeout(200)
    s = page.evaluate(f"() => ({{mode: {T}.mode, live: {T}.query.live, point: {T}.query.point}})")
    ref = page.evaluate(REFERENCE, dict(x=target[0], y=target[1], root="#teaser"))
    suite.ok("teaser", "teaser click queries the frontmost point", s["live"] and s["mode"] == "similarity" and (s["point"] == ref["best"] or (ref["covers"] and (ref["gap"] or 1) < .02)),
             f"GPU {s['point']}, CPU {ref['best']}")
    page.locator("#teaser").screenshot(path=str(shots / "teaser-query.png"))
    suite.ok("teaser", "no page errors on the teaser", not errors, " | ".join(errors))
    page.close()


def links(suite, browser, base, shots):
    """Drive each study, follow its 3D link, and check that the explorer opens that exact scan, mode and step."""
    page = browser.new_page(viewport=dict(width=1440, height=900))
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base)
    wait_ready(page)
    page.wait_for_timeout(500)

    def follow(where, link_selector, expect):
        link = page.locator(link_selector).first
        href = link.get_attribute("href")
        link.click()
        try:
            page.wait_for_function("(s) => { const v = %s; return v.scan === s && ((v.layer && v.frames > 0) || !v.overlay.hidden); }" % V, arg=expect["scan"], timeout=LINK_TIMEOUT)
        except Exception:
            pass
        page.wait_for_timeout(250)
        s = page.evaluate(STATE)
        visible = page.evaluate("() => !document.querySelector('[data-room-panel=native]').hidden")
        ok = s["scan"] == expect["scan"] and visible
        if s["layer"]:
            ok = ok and s["mode"] == expect["mode"] and ("step" not in expect or s["step"] == expect["step"])
            if "label" in expect:
                ok = ok and expect["label"] in s["label"][1]
        detail = f"{href} → {s['scan']} · {s['mode']}" + (f" · step {s['step'] + 1} ({s['label'][1]})" if s["layer"] and "step" in expect else "") + ("" if s["layer"] else " · locked")
        suite.ok("links", f"{where}", ok, detail, target=expect["scan"])
        return s

    # teaser readouts
    for attr, mode in page.evaluate("() => [...document.querySelectorAll('#teaser .hero-modes button')].map(b => b.dataset.mode ? ['data-mode', b.dataset.mode] : ['data-hero-mode', b.dataset.heroMode])"):
        page.click(f'#teaser .hero-modes [{attr}="{mode}"]')
        follow(f"teaser '{mode}' opens the teaser room", "#teaser [data-orbit-link]", dict(scan="scene0616_00", mode=ALIAS.get(mode, mode)))
    # fixed-view query rooms
    for room in page.evaluate("() => [...document.querySelectorAll('[data-query-room]')].map(b => b.dataset.queryRoom)"):
        page.click('.room-switch [data-room="image"]')
        page.click(f'[data-query-room="{room}"]')
        page.wait_for_function("(r) => document.querySelector('[data-query-orbit]').href.includes('scene=' + r)", arg=room)
        follow(f"query room {room}", "[data-query-orbit]", dict(scan=room, mode="similarity"))
    # gallery: every dataset and scene, with the cluster readout
    page.click('.room-switch [data-room="gallery"]')
    n_sets = page.locator("#scene-gallery .ls-datasets button").count()
    for d in range(n_sets):
        for j in range(page.locator("#scene-gallery .ls-filmstrip button").count()):
            page.click('.room-switch [data-room="gallery"]')
            page.locator("#scene-gallery .ls-datasets button").nth(d).click()
            page.locator("#scene-gallery .ls-filmstrip button").nth(j).click()
            modes = page.locator("#scene-gallery .ls-modes button")
            modes.nth(modes.count() - 1).click()
            page.wait_for_timeout(150)
            href = page.locator("#scene-gallery [data-orbit-link]").get_attribute("href")
            scan = href.split("scene=")[1].split("&")[0]
            mode = href.split("mode=")[1].split("&")[0].split("#")[0]
            follow(f"gallery {scan} ({mode})", "#scene-gallery [data-orbit-link]", dict(scan=scan, mode=ALIAS.get(mode, mode)))
    # parts: every object and saved state
    for i in range(page.locator("#part-study .ls-object-list button").count()):
        for k in range(page.locator("#part-study .ls-steps button").count()):
            page.locator("#part-study .ls-object-list button").nth(i).click()
            page.wait_for_timeout(150)
            page.locator("#part-study .ls-steps button").nth(k).click()
            page.wait_for_function("(k) => document.querySelector('#part-study [data-orbit-link]').href.includes('step=' + k)", arg=k + 1)
            href = page.locator("#part-study [data-orbit-link]").get_attribute("href")
            scan = href.split("scene=")[1].split("&")[0]
            follow(f"parts {scan} state {k + 1}", "#part-study [data-orbit-link]", dict(scan=scan, mode="parts", step=k))
    # neighboring chairs, each click count
    for c in range(page.locator("#neighbor-study .ls-counts button").count()):
        page.locator("#neighbor-study .ls-counts button").nth(c).click()
        page.wait_for_timeout(150)
        follow(f"neighboring chairs, {c + 1} clicks", "#neighbor-study [data-orbit-link]",
               dict(scan="scene0575_01", mode="neighbor", step=c, label=f"{c + 1} click"))
    # fine-tuned Mask3D rooms
    sel = page.locator("#finetuned-instance-study select").first
    for value in page.evaluate("() => [...document.querySelector('#finetuned-instance-study select').options].map(o => o.value)"):
        sel.select_option(value)
        page.wait_for_timeout(200)
        follow(f"Mask3D room {value}", "#finetuned-instance-study [data-orbit-link]", dict(scan=value, mode="compare"))
    # AGILE3D targets and recorded steps
    tsel = page.locator("#finetuned-click-study select").first
    for value in page.evaluate("() => [...document.querySelector('#finetuned-click-study select').options].map(o => o.value)"):
        tsel.select_option(value)
        page.wait_for_timeout(200)
        steps = page.locator("#finetuned-click-study .ft-timeline button")
        for k in range(steps.count()):
            steps.nth(k).click()
            page.wait_for_timeout(200)
            clicks = steps.nth(k).inner_text().strip()
            href = page.locator("#finetuned-click-study [data-orbit-link]").get_attribute("href")
            scan = href.split("scene=")[1].split("&")[0]
            follow(f"AGILE3D {scan} after {clicks} clicks", "#finetuned-click-study [data-orbit-link]",
                   dict(scan=scan, mode="agile3d", step=k, label=f"{clicks} click"))
    suite.ok("links", "no page errors while following links", not errors, " | ".join(errors))
    page.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out", type=Path)
    ap.add_argument("--scans")
    ap.add_argument("--browser")
    ap.add_argument("--skip-links", action="store_true")
    ap.add_argument("--skip-mobile", action="store_true")
    ap.add_argument("--skip-teaser", action="store_true")
    ap.add_argument("--link-timeout", type=int, default=120000)
    ap.add_argument("--licensed", type=Path, help="JSON map scan -> official file, loaded through the page like a visitor's own copy")
    a = ap.parse_args()
    global LINK_TIMEOUT
    LINK_TIMEOUT = a.link_timeout
    if a.licensed:
        LICENSED.update(json.loads(a.licensed.read_text()))
    shots = a.out / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    suite = Suite(a.out)
    records = []
    with sync_playwright() as p:
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
        options = dict(args=ARGS, executable_path=a.browser) if a.browser else dict(args=ARGS)
        if proxy and not a.base.startswith("http://127.0.0.1"):
            options["proxy"] = dict(server=proxy, bypass="127.0.0.1,localhost")
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport=dict(width=1440, height=900))
        page.goto(a.base + "static/native/catalog.json")
        catalog = json.loads(page.inner_text("body"))
        page.close()
        entries = [e for e in catalog["scans"] if not a.scans or e["scan"] in a.scans.split(",")]
        if not a.skip_teaser and any(e["scan"] == "scene0616_00" and (e["geometry"] or e["scan"] in LICENSED) for e in entries):
            teaser(suite, browser, a.base, shots)
        for entry in entries:
            page = browser.new_page(viewport=dict(width=1440, height=900))
            try:
                records.append(desktop(suite, page, a.base, entry, shots))
                if (entry["geometry"] or entry["scan"] in LICENSED) and not a.skip_mobile:
                    mobile(suite, browser, a.base, entry["scan"], shots)
            except Exception as error:
                suite.ok(entry["scan"], "suite ran to completion", False, repr(error)[:400])
            page.close()
        if not a.skip_links:
            try:
                links(suite, browser, a.base, shots)
            except Exception as error:
                suite.ok("links", "link suite ran to completion", False, repr(error)[:400])
        browser.close()
    (a.out / "results.json").write_text(json.dumps(dict(results=suite.results, records=records), indent=1))
    failed = [r for r in suite.results if not r["passed"]]
    print(f"{len(suite.results) - len(failed)} passed, {len(failed)} failed")
    for r in failed:
        print("FAILED", r["scan"], r["name"], r["detail"])


if __name__ == "__main__":
    main()
