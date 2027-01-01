// The 77 community areas as blocks: height = crimes per day, color = level against the area's own average.
const SIN = 0.56, COS = 0.83, STOPS = [[0.55, [79, 148, 245]], [1, [88, 102, 145]], [1.45, [240, 106, 70]]];
const live = new WeakMap();

function shade(level, light) {
  const x = Math.min(Math.max(level, STOPS[0][0]), STOPS[2][0]);
  const [lo, hi] = x < 1 ? [STOPS[0], STOPS[1]] : [STOPS[1], STOPS[2]];
  const f = (x - lo[0]) / (hi[0] - lo[0]);
  return `rgb(${lo[1].map((v, i) => Math.round((v + (hi[1][i] - v) * f) * light)).join()})`;
}

export default function ({ data, parentElement, setTriggerValue }) {
  if (live.has(parentElement)) return live.get(parentElement);
  const $ = (q) => parentElement.querySelector(q);
  const box = $(".city"), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const slider = $("input"), play = $(".play"), pick = $("select"), plate = $(".plate");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const areas = data.areas.map((a) => ({ ...a, mean: a.series.reduce((s, v) => s + v, 0) / a.series.length }));
  const last = data.months.length - 1, tallest = Math.max(...areas.flatMap((a) => a.series));
  let w = 0, h = 0, scale = 1, cy = 0, angle = null, t = data.start, rise = still ? 1 : 0, playing = false;
  let hover = null, chosen = null, frame = 0, before = 0, drag = null, seen = true;

  const at = (s) => { const i = Math.min(Math.floor(t), last), j = Math.min(i + 1, last); return s[i] + (s[j] - s[i]) * (t - i); };
  const ask = () => { if (!frame) frame = requestAnimationFrame(draw); };

  function size() {
    const r = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    if (!r.width) return;
    w = r.width; h = r.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (angle === null) angle = w > 620 ? -1.08 : -0.42;      // wide screens lie the city down, phones stand it up
    scale = Math.min(w / (w > 620 ? 2.25 : 1.75), h / (w > 620 ? 1.5 : 1.75));
    cy = h * (w > 620 ? 0.56 : 0.55);
    ask();
  }

  function draw(now) {
    frame = 0;
    const dt = Math.min(now - before, 60); before = now;
    if (rise < 1) { rise = Math.min(rise + dt / 900, 1); ask(); }
    if (playing && seen) {
      t = Math.min(t + dt / 420, last);
      slider.value = Math.round(t); label();
      if (t >= last) toggle(false); else ask();
    }
    const c = Math.cos(angle), s = Math.sin(angle), grow = 1 - (1 - rise) ** 3;
    const X = (x, y) => w / 2 + (x * c - y * s) * scale, Y = (x, y) => cy - (x * s + y * c) * scale * SIN;
    ctx.clearRect(0, 0, w, h);
    areas.sort((a, b) => (b.cx * s + b.cy * c) - (a.cx * s + a.cy * c));
    for (const a of areas) {
      a.now = at(a.series);
      const up = (a.now / tallest) * 0.62 * scale * COS * grow, level = a.now / a.mean, on = a === hover || a === chosen;
      const left = new Path2D(), right = new Path2D(), roof = new Path2D();
      for (const ring of a.rings) {
        for (let i = 0; i < ring.length; i++) {
          const [px, py] = ring[i], [qx, qy] = ring[(i + 1) % ring.length], x = X(px, py), y = Y(px, py);
          i ? roof.lineTo(x, y - up) : roof.moveTo(x, y - up);
          const nx = qy - py, ny = px - qx;                     // outward normal of a counterclockwise ring
          if (nx * s + ny * c >= 0) continue;                   // faces away from the viewer
          const side = nx * c - ny * s < 0 ? left : right, x2 = X(qx, qy), y2 = Y(qx, qy);
          side.moveTo(x, y); side.lineTo(x2, y2); side.lineTo(x2, y2 - up); side.lineTo(x, y - up); side.closePath();
        }
        roof.closePath();
      }
      ctx.fillStyle = shade(level, 0.42); ctx.fill(left);
      ctx.fillStyle = shade(level, 0.6); ctx.fill(right);
      ctx.fillStyle = shade(level, on ? 1.25 : 0.95); ctx.fill(roof);
      ctx.strokeStyle = on ? "#f6b91f" : "rgba(214,226,255,.34)"; ctx.lineWidth = on ? 2 : 0.8; ctx.stroke(roof);
      a.shape = [roof, left, right]; a.pin = [X(a.cx, a.cy), Y(a.cx, a.cy) - up];
    }
    const top = [...areas].sort((a, b) => b.now - a.now).slice(0, w > 620 ? 3 : 1);
    const pins = [...new Set([...top, hover, chosen].filter(Boolean))].sort((a, b) => a.pin[0] - b.pin[0]);
    const placed = [], tags = [];
    for (const a of pins) {
      const text = `${a.name}, ${a.now.toFixed(a.now < 10 ? 1 : 0)} a day`, [x, y] = a.pin, on = a === hover || a === chosen;
      ctx.font = `600 13px Barlow, sans-serif`;
      const tw = ctx.measureText(text).width + 16, lx = Math.min(Math.max(x - tw / 2, 6), w - tw - 6);
      let ly = y - 56;
      while (placed.some((p) => Math.abs(p[1] - ly) < 28 && lx < p[0] + p[2] + 6 && p[0] < lx + tw + 6)) ly -= 30;
      ly = Math.max(ly, 8); placed.push([lx, ly, tw]);
      ctx.strokeStyle = "#e2483d"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, ly + 24); ctx.stroke();
      ctx.fillStyle = "#e2483d"; ctx.beginPath(); ctx.arc(x, y, 4, 0, 7); ctx.fill();
      tags.push([text, lx, ly, tw, on]);
    }
    for (const [text, lx, ly, tw, on] of tags) {                // after all strings, so that none crosses a name
      ctx.fillStyle = on ? "#f6b91f" : "#ead9ae"; ctx.fillRect(lx, ly, tw, 24);
      ctx.fillStyle = "#1b2036"; ctx.textBaseline = "middle"; ctx.fillText(text, lx + 8, ly + 12.5);
    }
  }

  function label() {
    const i = Math.round(t), city = Math.round(data.city[i]);
    $(".when").textContent = data.months[i];
    $(".deg").textContent = `${Math.round(data.temps[i])} °F`;
    $(".bulb").style.setProperty("--level", `${Math.min(Math.max((data.temps[i] - 10) / 75, 0.04), 1) * 100}%`);
    $(".sum").textContent = `${city.toLocaleString("en-US")} crimes a day`;
    slider.setAttribute("aria-valuetext", `${data.months[i]}: ${city} crimes a day, ${Math.round(data.temps[i])} degrees Fahrenheit`);
    if (chosen) card();
  }
  function card() {
    const now = chosen.series[Math.round(t)], off = Math.round(100 * (now / chosen.mean - 1));
    plate.hidden = false;
    plate.querySelector("h3").textContent = chosen.name;
    plate.querySelector(".a").textContent = `${now.toFixed(1)} crimes a day, ${Math.abs(off)}% ${off < 0 ? "below" : "above"} its own average`;
    plate.querySelector(".b").textContent = `${chosen.change > 0 ? "+" : ""}${Math.round(chosen.change)}% from 2021 to 2025`;
  }
  function choose(a) { chosen = a; pick.value = a ? a.id : ""; if (a) card(); else plate.hidden = true; ask(); }
  function toggle(on) {
    if (on && t >= last) t = 0;
    playing = on; before = performance.now();
    play.textContent = on ? "Pause" : "Play"; plate.ariaLive = on ? "off" : "polite"; ask();
  }
  function find(e) {
    const r = canvas.getBoundingClientRect(), k = canvas.width / r.width, x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k;
    for (let i = areas.length - 1; i >= 0; i--) if (areas[i].shape?.some((p) => ctx.isPointInPath(p, x, y))) return areas[i];
    return null;
  }

  slider.max = last; slider.value = t;
  for (const a of [...areas].sort((x, y) => x.name.localeCompare(y.name))) pick.add(new Option(a.name, a.id));
  const off = new AbortController(), on = (el, ev, f) => el.addEventListener(ev, f, { signal: off.signal });
  on(slider, "input", () => { toggle(false); t = +slider.value; label(); ask(); });
  on(play, "click", () => toggle(!playing));
  on(pick, "change", () => choose(areas.find((a) => a.id === +pick.value) || null));
  on($(".open"), "click", () => setTriggerValue("open", chosen.id));
  on($(".close"), "click", () => { choose(null); pick.focus(); });
  on(canvas, "pointerdown", (e) => { drag = { x: e.clientX, angle, moved: false }; });
  on(window, "pointermove", (e) => {
    if (drag) {
      if (Math.abs(e.clientX - drag.x) > 5) drag.moved = true;
      if (drag.moved) { angle = drag.angle - (e.clientX - drag.x) / 260; ask(); }
    } else if (e.pointerType === "mouse" && e.composedPath()[0] === canvas) {
      const a = find(e);
      if (a !== hover) { hover = a; canvas.style.cursor = a ? "pointer" : "grab"; ask(); }
    } else if (hover) { hover = null; ask(); }
  });
  on(window, "pointerup", (e) => { if (drag && !drag.moved && e.composedPath()[0] === canvas) choose(find(e)); drag = null; });
  on(window, "pointercancel", () => { drag = null; });
  const watch = new ResizeObserver(size), view = new IntersectionObserver(([e]) => { seen = e.isIntersecting; before = performance.now(); if (seen) ask(); });
  watch.observe(canvas); view.observe(box);
  document.fonts?.ready.then(ask);
  label(); before = performance.now(); size();

  const stop = () => { off.abort(); watch.disconnect(); view.disconnect(); cancelAnimationFrame(frame); live.delete(parentElement); };
  live.set(parentElement, stop);
  return stop;
}
