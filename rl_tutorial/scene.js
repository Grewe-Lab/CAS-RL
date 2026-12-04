// Scene player: Python sends a whole episode ({kind, ...}); the browser animates it.
// Python controls it with `playing` (start / pause) and `reset` (a counter: each increase rewinds to the start).
// When the episode is over, the browser sets `playing` back to false.
const W = 760, H = 380;

function render({ model, el }) {
  el.innerHTML = `<canvas width="${W}" height="${H}" style="display:block;width:100%;max-width:${W}px;height:auto;
    background:#fbfcfd;border:1px solid #d9dee5;border-radius:6px"></canvas>`;
  const ctx = el.querySelector("canvas").getContext("2d");
  let ep = null, idx = 0, last = null;

  const nFrames = () => (ep ? (ep.frames ? ep.frames.length : ep.n) : 0);
  model.on("change:episode", () => { ep = model.get("episode"); idx = 0; last = null; });
  model.on("change:reset", () => { idx = 0; last = null; });

  function text(t, x, y, opts = {}) {
    ctx.font = opts.font || "13px system-ui, sans-serif";
    ctx.fillStyle = opts.color || "#1f2933";
    ctx.textAlign = opts.align || "left";
    ctx.fillText(t, x, y);
  }

  // ---------------------------------------------------------------- stock trading
  function drawTrading(day) {
    const P = ep.prices, names = ep.names, cols = ep.colors, n = P.length - 1;
    const L = 52, R = 430, T = 34, B = 250;                     // price chart area
    const lo = ep.price_min, hi = ep.price_max;
    const X = t => L + (R - L) * t / n, Y = p => B - (B - T) * (p - lo) / (hi - lo);
    // axes
    ctx.strokeStyle = "#e4e7eb"; ctx.lineWidth = 1;
    const step = (hi - lo) > 150 ? 50 : 20;
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(R, Y(v)); ctx.stroke();
      text(String(v), L - 6, Y(v) + 4, { align: "right", color: "#7b8794", font: "11px system-ui" });
    }
    text("price", 8, T - 12, { color: "#52606d", font: "11px system-ui" });
    text(`day ${day} of ${n}`, R, B + 18, { align: "right", color: "#52606d", font: "12px system-ui" });
    // price lines up to today
    names.forEach((_, i) => {
      ctx.strokeStyle = cols[i]; ctx.lineWidth = 1.6; ctx.beginPath();
      for (let t = 0; t <= day; t++) t ? ctx.lineTo(X(t), Y(P[t][i])) : ctx.moveTo(X(t), Y(P[t][i]));
      ctx.stroke();
    });
    // trades up to today: filled triangle = buy, open triangle = sell
    ep.trades.forEach(([t, i, kind]) => {
      if (t > day) return;
      const x = X(t), y = Y(P[t][i]), s = t === day ? 7 : 4.5;
      ctx.beginPath();
      if (kind === "buy") { ctx.moveTo(x, y - s); ctx.lineTo(x - s, y + s); ctx.lineTo(x + s, y + s); }
      else { ctx.moveTo(x, y + s); ctx.lineTo(x - s, y - s); ctx.lineTo(x + s, y - s); }
      ctx.closePath();
      ctx.fillStyle = kind === "buy" ? cols[i] : "#ffffff"; ctx.strokeStyle = cols[i]; ctx.lineWidth = 1.5;
      ctx.fill(); ctx.stroke();
    });
    ctx.strokeStyle = "#9aa5b1"; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(X(day), T); ctx.lineTo(X(day), B); ctx.stroke(); ctx.setLineDash([]);

    // portfolio value strip
    const VT = 285, VB = 360, v = ep.value, vlo = ep.value_min, vhi = ep.value_max;
    const VY = x => VB - (VB - VT) * (x - vlo) / Math.max(vhi - vlo, 1);
    ctx.strokeStyle = "#cbd2d9"; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(L, VY(ep.start_cash)); ctx.lineTo(R, VY(ep.start_cash)); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = "#2f4b7c"; ctx.lineWidth = 2; ctx.beginPath();
    for (let t = 0; t <= day; t++) t ? ctx.lineTo(X(t), VY(v[t])) : ctx.moveTo(X(t), VY(v[t]));
    ctx.stroke();
    text("portfolio value", 8, VT - 6, { color: "#52606d", font: "11px system-ui" });

    // right panel: today's state and actions
    const x0 = 455;
    text(ep.label, x0, 24, { font: "bold 13px system-ui" });
    text("stock", x0, 50, { font: "bold 12px system-ui", color: "#52606d" });
    text("price", x0 + 165, 50, { font: "bold 12px system-ui", color: "#52606d", align: "right" });
    text("shares", x0 + 220, 50, { font: "bold 12px system-ui", color: "#52606d", align: "right" });
    text("today", x0 + 232, 50, { font: "bold 12px system-ui", color: "#52606d" });
    const todays = {};
    ep.trades.forEach(([t, i, kind]) => { if (t === day) todays[i] = kind; });
    names.forEach((name, i) => {
      const y = 74 + i * 24;
      ctx.fillStyle = cols[i]; ctx.fillRect(x0, y - 10, 10, 10);
      text(name, x0 + 16, y, { font: "12.5px system-ui" });
      text(P[day][i].toFixed(1), x0 + 165, y, { align: "right", font: "12.5px system-ui" });
      text(String(Math.round(ep.holdings[day][i])), x0 + 220, y, { align: "right", font: "12.5px system-ui" });
      const k = todays[i];
      text(k === "buy" ? "BUY 10" : k === "sell" ? "SELL 10" : "–", x0 + 232, y,
           { font: k ? "bold 12.5px system-ui" : "12.5px system-ui", color: k === "buy" ? "#2e7d32" : k === "sell" ? "#c62828" : "#9aa5b1" });
    });
    const val = v[day], gain = val - ep.start_cash;
    text(`cash: ${Math.round(ep.cash[day]).toLocaleString("en-US")}`, x0, 210);
    text(`portfolio value: ${Math.round(val).toLocaleString("en-US")}`, x0, 232, { font: "bold 13px system-ui" });
    text(`${gain >= 0 ? "+" : "−"}${Math.abs(Math.round(gain)).toLocaleString("en-US")} since day 0`, x0, 254,
         { color: gain >= 0 ? "#2e7d32" : "#c62828" });
    text("▲ buy (filled)   ▽ sell (open)", x0, 290, { color: "#52606d", font: "12px system-ui" });
    text("reward each day = change in portfolio value", x0, 310, { color: "#52606d", font: "12px system-ui" });
    if (day === n) {
      const msg = `Year over: ${gain >= 0 ? "+" : "−"}${Math.abs(Math.round(gain)).toLocaleString("en-US")}`;
      ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#9aa5b1"; ctx.lineWidth = 1;
      ctx.fillRect(L + 60, T + 70, 260, 44); ctx.strokeRect(L + 60, T + 70, 260, 44);
      text(msg, L + 190, T + 99, { align: "center", font: "bold 20px system-ui", color: gain >= 0 ? "#2e7d32" : "#c62828" });
    }
  }

  // ---------------------------------------------------------------- car
  function drawCar(f, label) {
    const c = ep.centre, i = Math.min(f.i, c.length - 1);
    const [cx, cy, ch] = c[i];
    const scale = 9;                                   // px per metre
    const nx = -Math.sin(ch), ny = Math.cos(ch);       // left normal of the road
    const carX = cx + f.e * nx, carY = cy + f.e * ny;
    ctx.save();
    ctx.translate(W * 0.34, H * 0.74);
    ctx.rotate(-(Math.PI / 2 - ch));                   // road direction points up
    ctx.scale(scale, -scale);
    ctx.translate(-carX, -carY);
    const lo = Math.max(0, i - 40), hi = Math.min(c.length - 1, i + 180);
    const road = (color, width, dash) => {
      ctx.beginPath();
      for (let k = lo; k <= hi; k++) { const [x, y] = c[k]; k === lo ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.stroke();
    };
    road("#9aa5b1", ep.half_width * 2 + 0.6);
    road("#52606d", ep.half_width * 2);
    road("#f6e05e", 0.15, [1.2, 1.2]);
    ctx.setLineDash([]);
    ctx.translate(carX, carY);
    ctx.rotate(ch + f.psi - Math.PI / 2);
    ctx.fillStyle = f.r < -40 ? "#c62828" : "#e3a008";
    ctx.fillRect(-0.9, -1.8, 1.8, 3.6);
    ctx.fillStyle = "#1f2933"; ctx.fillRect(-0.7, 0.6, 1.4, 0.8);
    ctx.restore();
    const x0 = W * 0.62;
    text(label, x0, 30, { font: "bold 14px system-ui" });
    text(`step ${Math.floor(idx) + 1} / ${nFrames()}`, x0, 54);
    const side = f.e > 0.05 ? "left of" : f.e < -0.05 ? "right of" : "on";
    text(`offset: ${Math.abs(f.e).toFixed(2)} m ${side} centre`, x0, 76);
    text(`action: steer ${["left", "straight", "right"][f.a]}`, x0, 98);
    text(`reward this step: ${f.r.toFixed(2)}`, x0, 120, { color: "#c62828" });
    const gx = x0, gy = 150, gw = 220;
    ctx.fillStyle = "#52606d"; ctx.fillRect(gx, gy, gw, 14);
    ctx.fillStyle = "#f6e05e"; ctx.fillRect(gx + gw / 2 - 1, gy, 2, 14);
    const m = Math.max(-1, Math.min(1, -f.e / ep.half_width));
    ctx.fillStyle = "#e3a008"; ctx.fillRect(gx + gw / 2 + m * gw / 2 - 4, gy - 3, 8, 20);
    text("left edge", gx, gy + 32, { color: "#52606d", font: "11px system-ui" });
    text("right edge", gx + gw, gy + 32, { color: "#52606d", font: "11px system-ui", align: "right" });
    if (f.r < -40) text("Off the road!", x0, 210, { color: "#c62828", font: "bold 16px system-ui" });
  }

  function tick(now) {
    ctx.clearRect(0, 0, W, H);
    const n = nFrames();
    if (!n) {
      text(model.get("hint") || "Press Start", W / 2, H / 2, { align: "center", color: "#52606d" });
      last = null;
    } else {
      const dt = last === null ? 0 : (now - last) / 1000; last = now;
      if (model.get("playing")) {
        idx = Math.min(n - 1, idx + dt * (ep.fps || 10) * (model.get("speed") || 1));
        if (idx >= n - 1) { model.set("playing", false); model.save_changes(); }
      }
      const k = Math.floor(idx);
      if (ep.kind === "trading") drawTrading(k);
      else drawCar(ep.frames[k], ep.label || "");
    }
    raf = requestAnimationFrame(tick);
  }
  let raf = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(raf);
}

export default { render };
