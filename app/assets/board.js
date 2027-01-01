// Evidence board: each card opens its page. On wide screens cards can be dragged, and the strings follow.
const live = new WeakMap();
const SVG = "http://www.w3.org/2000/svg";

function sketch(kind, v) {
  const svg = document.createElementNS(SVG, "svg"), lo = kind === "bars" ? Math.min(0, ...v) : Math.min(...v), hi = Math.max(...v);
  svg.setAttribute("viewBox", "0 0 200 56"); svg.setAttribute("preserveAspectRatio", "none"); svg.setAttribute("aria-hidden", "true");
  const y = (n) => 53 - ((n - lo) / (hi - lo || 1)) * 50, step = 200 / v.length;
  const path = document.createElementNS(SVG, "path");
  path.setAttribute("d", kind === "bars" ? v.map((n, i) => `M${i * step + step * 0.12} ${y(0)}V${y(n)}h${step * 0.76}V${y(0)}z`).join("")
    : v.map((n, i) => `${i ? "L" : "M"}${(i * 200) / (v.length - 1)} ${y(n)}`).join(""));
  path.setAttribute("class", kind); svg.append(path);
  return svg;
}

export default function ({ data, parentElement, setTriggerValue }) {
  if (live.has(parentElement)) return live.get(parentElement);
  const board = parentElement.querySelector(".board"), strings = board.querySelector(".strings"), core = board.querySelector(".core");
  const off = new AbortController(), on = (el, ev, f) => el.addEventListener(ev, f, { signal: off.signal });
  core.querySelector("h3").textContent = data.question; core.querySelector("p").textContent = data.answer;
  let front = 1;

  const cards = data.cards.map((c) => {
    const el = document.createElement("button");
    el.className = `card ${c.tone}`; el.style.cssText = `--x:${c.x}%;--y:${c.y}%;--r:${c.r}deg`;
    for (const [tag, text] of [["strong", c.figure], ["span", c.text], ["em", c.link]]) el.append(Object.assign(document.createElement(tag), { textContent: text }));
    if (c.sketch) el.prepend(sketch(...c.sketch));
    const line = document.createElementNS(SVG, "path"); strings.append(line); board.append(el);
    const card = { el, line, dx: 0, dy: 0, moved: false };
    on(el, "click", (e) => { if (card.moved) { card.moved = false; e.preventDefault(); } else setTriggerValue("open", c.page); });
    on(el, "pointerdown", (e) => {
      if (getComputedStyle(el).position !== "absolute" || e.button) return;
      const from = { x: e.clientX - card.dx, y: e.clientY - card.dy }, start = { x: e.clientX, y: e.clientY };
      const box = board.getBoundingClientRect(), me = el.getBoundingClientRect(), ox = card.dx, oy = card.dy;
      card.moved = false; el.setPointerCapture(e.pointerId); el.style.zIndex = ++front;
      const move = (m) => {
        if (Math.hypot(m.clientX - start.x, m.clientY - start.y) > 5) card.moved = true;
        if (!card.moved) return;
        card.dx = Math.min(Math.max(m.clientX - from.x, ox + box.left - me.left), ox + box.right - me.right);
        card.dy = Math.min(Math.max(m.clientY - from.y, oy + box.top - me.top), oy + box.bottom - me.bottom);
        el.style.translate = `${card.dx}px ${card.dy}px`; tie();
      };
      const up = () => { el.removeEventListener("pointermove", move); };
      el.addEventListener("pointermove", move, { signal: off.signal });
      el.addEventListener("pointerup", up, { once: true }); el.addEventListener("pointercancel", up, { once: true });
    });
    return card;
  });

  function tie() {
    const box = board.getBoundingClientRect(), pin = (el, deg = 0) => {
      const r = el.getBoundingClientRect(), a = (deg * Math.PI) / 180, arm = el.offsetHeight / 2 - 9;      // the pin sits at the top center and turns with the card
      return [r.left + r.width / 2 + arm * Math.sin(a) - box.left - board.clientLeft, r.top + r.height / 2 - arm * Math.cos(a) - box.top - board.clientTop];
    };
    const [cx, cy] = pin(core);
    for (const { el, line } of cards) {
      const [x, y] = pin(el, parseFloat(getComputedStyle(el).rotate) || 0);
      line.setAttribute("d", `M${cx} ${cy}Q${(cx + x) / 2} ${(cy + y) / 2 + Math.hypot(x - cx, y - cy) * 0.07} ${x} ${y}`);
    }
  }
  const watch = new ResizeObserver(tie); watch.observe(board); document.fonts?.ready.then(tie);
  const stop = () => { off.abort(); watch.disconnect(); cards.forEach((c) => { c.el.remove(); c.line.remove(); }); live.delete(parentElement); };
  live.set(parentElement, stop);
  return stop;
}
