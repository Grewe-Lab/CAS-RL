// Grid view: draws a gridworld as SVG. Python sets what to show; clicks and timer ticks go back to Python.
const NS = "http://www.w3.org/2000/svg";
const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];   // N E S W as (dx, dy)

function mk(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// low (bad) -> high (good): red, yellow, green, lightened so text stays readable
function colour(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [[215, 48, 39], [254, 224, 139], [26, 152, 80]];
  const [a, b, u] = t < 0.5 ? [stops[0], stops[1], t * 2] : [stops[1], stops[2], (t - 0.5) * 2];
  const c = a.map((x, i) => Math.round((x + (b[i] - x) * u) * 0.55 + 255 * 0.45));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// visits: white -> deep blue
function blues(t) {
  t = Math.max(0, Math.min(1, t));
  const a = [255, 255, 255], b = [8, 69, 148];
  const c = a.map((x, i) => Math.round(x + (b[i] - x) * Math.pow(t, 0.6)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "";
  if (Math.abs(v - Math.round(v)) < 1e-6) return String(Math.round(v)).replace("-", "−");
  const a = Math.abs(v);
  const s = a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : v.toFixed(2);
  return s.replace("-", "−");
}

function render({ model, el }) {
  el.style.display = "inline-block";
  const wrap = document.createElement("div");
  wrap.style.cssText = "font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;";
  el.appendChild(wrap);

  function draw() {
    const L = model.get("layout");
    const n = L.size, px = model.get("cell_px"), pad = 4;
    const Wd = n * px + 2 * pad;
    wrap.innerHTML = "";
    const title = model.get("title");
    if (title) {
      const t = document.createElement("div");
      t.textContent = title;
      t.style.cssText = "font-weight:600;font-size:14px;margin:0 0 4px 2px;color:#1f2933;";
      wrap.appendChild(t);
    }
    const svg = mk("svg", { width: Wd, height: Wd, viewBox: `0 0 ${Wd} ${Wd}` }, wrap);
    svg.style.cursor = model.get("clickable") ? "pointer" : "default";
    const walls = new Set(L.walls), goals = new Set(L.goals), pits = new Set(L.pits);
    const vals = model.get("values"), qv = model.get("qvalues"), labels = model.get("labels");
    const hl = model.get("highlight") || {}, arrows = model.get("arrows");
    const fog = model.get("fog"), agent = model.get("agent");
    let vmin = model.get("vmin"), vmax = model.get("vmax");
    const pool = [];
    if (vals) vals.forEach((v, s) => { if (v !== null && !walls.has(s)) pool.push(v); });
    if (qv) qv.forEach((q, s) => { if (q && !walls.has(s) && !goals.has(s) && !pits.has(s)) pool.push(...q); });
    if (vmin === null && pool.length) vmin = Math.min(...pool);
    if (vmax === null && pool.length) vmax = Math.max(...pool);
    const norm = v => (vmax > vmin ? (v - vmin) / (vmax - vmin) : 0.5);
    const visible = s => {
      if (!fog || agent < 0) return true;
      const [ar, ac] = [Math.floor(agent / n), agent % n], [r, c] = [Math.floor(s / n), s % n];
      return Math.abs(ar - r) + Math.abs(ac - c) <= 1;
    };

    for (let s = 0; s < n * n; s++) {
      const r = Math.floor(s / n), c = s % n, x = pad + c * px, y = pad + r * px;
      const g = mk("g", {}, svg);
      let fill = "#ffffff";
      if (walls.has(s)) fill = "#52606d";
      else if (goals.has(s)) fill = "#b7e4c7";
      else if (pits.has(s)) fill = "#f3c4c4";
      else if (vals && vals[s] !== null) fill = model.get("cmap") === "visits" ? blues(norm(vals[s])) : colour(norm(vals[s]));
      if (hl[s]) fill = hl[s];
      mk("rect", { x, y, width: px, height: px, fill, stroke: "#9aa5b1", "stroke-width": 1 }, g);

      if (walls.has(s)) {
        for (let k = 1; k < 3; k++) mk("line", { x1: x, y1: y + k * px / 3, x2: x + px, y2: y + k * px / 3, stroke: "#3e4c59" }, g);
      }
      // Q-value triangles
      if (qv && qv[s] && !walls.has(s) && !goals.has(s) && !pits.has(s)) {
        const cx = x + px / 2, cy = y + px / 2;
        const corners = [[x, y], [x + px, y], [x + px, y + px], [x, y + px]];
        const tri = [[0, 1], [1, 2], [2, 3], [3, 0]];  // N E S W
        qv[s].forEach((q, a) => {
          const [p1, p2] = [corners[tri[a][0]], corners[tri[a][1]]];
          mk("polygon", { points: `${cx},${cy} ${p1[0]},${p1[1]} ${p2[0]},${p2[1]}`, fill: colour(norm(q)),
                          stroke: "#ffffff", "stroke-width": 1 }, g);
          if (model.get("show_q_numbers") && px >= 70) {
            const [dx, dy] = DIRS[a];
            const tx = mk("text", { x: cx + dx * px * 0.34, y: cy + dy * px * 0.36 + 4, "text-anchor": "middle",
                                    "font-size": 10, fill: "#1f2933" }, g);
            tx.textContent = fmt(q);
          }
        });
      }
      // goal / pit / start markings
      if (goals.has(s)) {
        mk("line", { x1: x + px * 0.42, y1: y + px * 0.25, x2: x + px * 0.42, y2: y + px * 0.75, stroke: "#1b4332", "stroke-width": 3 }, g);
        mk("polygon", { points: `${x + px * 0.42},${y + px * 0.25} ${x + px * 0.72},${y + px * 0.35} ${x + px * 0.42},${y + px * 0.45}`, fill: "#2d6a4f" }, g);
      }
      if (pits.has(s)) mk("ellipse", { cx: x + px / 2, cy: y + px / 2, rx: px * 0.3, ry: px * 0.2, fill: "#3b0d0d" }, g);
      if (s === L.start) {
        const t = mk("text", { x: x + px - 5, y: y + px - 5, "text-anchor": "end", "font-size": 13, "font-weight": 700, fill: "#9c4221" }, g);
        t.textContent = "S";
      }
      if (model.get("show_ids")) {
        const t = mk("text", { x: x + 4, y: y + 12, "font-size": 10, fill: "#7b8794" }, g);
        t.textContent = s;
      }
      // value label (or custom label)
      const terminal = goals.has(s) || pits.has(s);
      const lab = terminal ? "" : labels && labels[s] ? labels[s] :
        (vals && vals[s] !== null && model.get("show_values") && !walls.has(s) ? fmt(vals[s]) : "");
      if (lab) {
        const t = mk("text", { x: x + px / 2, y: y + (arrows && arrows[s] && arrows[s].length ? px * 0.86 : px / 2 + 5),
                               "text-anchor": "middle", "font-size": Math.max(11, px / 6), "font-weight": 600, fill: "#1f2933" }, g);
        t.textContent = lab;
      }
      // policy arrows
      if (arrows && arrows[s] && arrows[s].length && !walls.has(s)) {
        const cx = x + px / 2, cy = y + px / 2 - (lab ? px * 0.08 : 0);
        const small = qv && qv[s];
        const one = arrows[s].length === 1, len = px * (small ? 0.16 : one ? 0.3 : 0.26);
        arrows[s].forEach(a => {
          const [dx, dy] = DIRS[a];
          const x1 = one ? cx - dx * len * 0.6 : cx, y1 = one ? cy - dy * len * 0.6 : cy;
          const x2 = cx + dx * len, y2 = cy + dy * len;
          mk("line", { x1, y1, x2, y2, stroke: "#1f2933", "stroke-width": small ? 1.8 : 2.2 }, g);
          const hx = -dx, hy = -dy, w = 5;
          mk("polygon", { points: `${x2},${y2} ${x2 + hx * 7 - dy * w},${y2 + hy * 7 + dx * w} ${x2 + hx * 7 + dy * w},${y2 + hy * 7 - dx * w}`,
                          fill: "#1f2933" }, g);
        });
      }
      if (!visible(s)) mk("rect", { x, y, width: px, height: px, fill: "#cbd2d9" }, g);
      if (model.get("clickable")) {
        g.addEventListener("click", () => model.send({ type: "click", cell: s }));
      }
    }
    // path
    const path = model.get("path");
    if (path && path.length > 1) {
      const pts = path.map(s => `${pad + (s % n) * px + px / 2},${pad + Math.floor(s / n) * px + px / 2}`).join(" ");
      mk("polyline", { points: pts, fill: "none", stroke: model.get("path_color"), "stroke-width": 4,
                       "stroke-linejoin": "round", "stroke-linecap": "round", opacity: 0.85 }, svg);
    }
    // many paths (e.g. 100 episodes), drawn faintly
    const paths = model.get("paths") || [];
    paths.forEach(p => {
      if (p.length < 2) return;
      const pts = p.map(s => `${pad + (s % n) * px + px / 2},${pad + Math.floor(s / n) * px + px / 2}`).join(" ");
      mk("polyline", { points: pts, fill: "none", stroke: model.get("path_color"), "stroke-width": Math.max(1, px / 14),
                       "stroke-linejoin": "round", opacity: 0.12 }, svg);
    });
    // markers: reward labels on goals, coins
    (model.get("markers") || []).forEach(m => {
      const x = pad + (m.cell % n) * px, y = pad + Math.floor(m.cell / n) * px;
      if (m.kind === "coin" || m.kind === "coin_spot") {
        const on = m.kind === "coin";
        mk("circle", { cx: x + px / 2, cy: y + px / 2, r: px * 0.26, fill: on ? "#f6c945" : "none",
                       stroke: on ? "#b7791f" : "#cbd2d9", "stroke-width": 2, "stroke-dasharray": on ? "" : "4 3" }, svg);
        if (m.text) {
          const t = mk("text", { x: x + px / 2, y: y + px / 2 + 4, "text-anchor": "middle", "font-size": Math.max(10, px / 6),
                                 "font-weight": 700, fill: "#7c4a03" }, svg);
          t.textContent = m.text;
        }
      } else if (m.text) {
        const t = mk("text", { x: x + px - 4, y: y + px - 5, "text-anchor": "end", "font-size": Math.max(10, px / 6),
                               "font-weight": 700, fill: "#1b4332" }, svg);
        t.textContent = m.text;
      }
    });
    // robot
    if (agent >= 0) {
      const cx = pad + (agent % n) * px + px / 2, cy = pad + Math.floor(agent / n) * px + px / 2, R = px * 0.24;
      mk("rect", { x: cx - R, y: cy - R * 0.85, width: 2 * R, height: 1.7 * R, rx: R * 0.35, fill: "#2f4b7c",
                   stroke: "#ffffff", "stroke-width": 2 }, svg);
      mk("line", { x1: cx, y1: cy - R * 0.85, x2: cx, y2: cy - R * 1.25, stroke: "#2f4b7c", "stroke-width": 2 }, svg);
      mk("circle", { cx, cy: cy - R * 1.3, r: 3, fill: "#e3a008" }, svg);
      [-1, 1].forEach(k => mk("circle", { cx: cx + k * R * 0.42, cy: cy - R * 0.1, r: R * 0.18, fill: "#ffffff" }, svg));
    }
  }

  ["layout", "values", "qvalues", "labels", "highlight", "arrows", "agent", "fog", "path", "paths", "markers", "cmap", "title",
   "show_values", "show_q_numbers", "show_ids", "vmin", "vmax", "cell_px", "clickable"].forEach(k => model.on(`change:${k}`, draw));
  draw();

  // timer: while "playing" is true, ask Python for the next step every `interval` ms
  let timer = null;
  function setTimer() {
    if (timer) { clearInterval(timer); timer = null; }
    if (model.get("playing")) timer = setInterval(() => model.send({ type: "tick" }), model.get("interval"));
  }
  model.on("change:playing", setTimer);
  model.on("change:interval", setTimer);
  setTimer();
  return () => { if (timer) clearInterval(timer); };
}

export default { render };
