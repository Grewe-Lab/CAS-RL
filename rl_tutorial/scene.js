// Scene player: Python sends a whole episode ({kind, frames, ...}); the browser animates it.
const W = 720, H = 330;

function render({ model, el }) {
  el.innerHTML = `<canvas width="${W}" height="${H}" style="display:block;width:100%;max-width:${W}px;height:auto;
    background:#fbfcfd;border:1px solid #d9dee5;border-radius:6px"></canvas>`;
  const ctx = el.querySelector("canvas").getContext("2d");
  let ep = null, idx = 0, last = null;

  model.on("change:episode", () => { ep = model.get("episode"); idx = 0; last = null; });

  function text(t, x, y, opts = {}) {
    ctx.font = opts.font || "13px system-ui, sans-serif";
    ctx.fillStyle = opts.color || "#1f2933";
    ctx.textAlign = opts.align || "left";
    ctx.fillText(t, x, y);
  }

  // ---------------------------------------------------------------- elevator
  function person(x, y, color) {
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(x, y - 13, 4, 0, 2 * Math.PI); ctx.fill();
    ctx.fillRect(x - 3, y - 9, 6, 9);
  }

  function drawElevator(f, label) {
    const floors = ep.floors, top = 26, fh = (H - top - 18) / floors;
    const shaftX = 300, shaftW = 70;
    for (let k = 0; k < floors; k++) {
      const y = top + (floors - 1 - k) * fh;
      ctx.strokeStyle = "#cbd2d9"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(60, y + fh); ctx.lineTo(W - 40, y + fh); ctx.stroke();
      text(k === 0 ? "ground" : `floor ${k}`, 10, y + fh - 8, { color: "#52606d", font: "12px system-ui" });
      const n = f.waiting[k];
      for (let j = 0; j < Math.min(n, 18); j++) person(shaftX - 16 - j * 12, y + fh - 2, "#c05621");
      if (n > 18) text(`+${n - 18}`, shaftX - 16 - 18 * 12 - 6, y + fh - 8, { align: "right", color: "#c05621" });
    }
    ctx.fillStyle = "#eef1f5"; ctx.fillRect(shaftX, top, shaftW, floors * fh);
    const cy = top + (floors - 1 - f.floor) * fh;
    ctx.fillStyle = f.doors ? "#e3f2e7" : "#2f4b7c";
    ctx.strokeStyle = "#2f4b7c"; ctx.lineWidth = 3;
    ctx.fillRect(shaftX + 4, cy + 4, shaftW - 8, fh - 6); ctx.strokeRect(shaftX + 4, cy + 4, shaftW - 8, fh - 6);
    for (let j = 0; j < f.riders; j++) person(shaftX + 14 + (j % 3) * 18, cy + fh - 4 - Math.floor(j / 3) * 2, f.doors ? "#2f4b7c" : "#ffffff");
    const x0 = 430;
    text(label, x0, 46, { font: "bold 14px system-ui" });
    text(`step ${Math.floor(idx) + 1} / ${ep.frames.length}`, x0, 70);
    text(`waiting: ${f.waiting.reduce((a, b) => a + b, 0)}    riding: ${f.riders}`, x0, 92);
    text(`delivered so far: ${f.delivered}`, x0, 114);
    text(`reward this step: ${f.reward}`, x0, 136, { color: "#c62828" });
    text(f.doors ? "doors open" : "", x0, 158, { color: "#2e7d32" });
  }

  // ---------------------------------------------------------------- car
  function drawCar(f, label) {
    const c = ep.centre, i = Math.min(f.i, c.length - 1);
    const [cx, cy, ch] = c[i];
    const scale = 9;                                   // px per metre
    const nx = -Math.sin(ch), ny = Math.cos(ch);       // left normal of the road
    const carX = cx + f.e * nx, carY = cy + f.e * ny;
    ctx.save();
    ctx.translate(W * 0.36, H * 0.72);
    ctx.rotate(-(Math.PI / 2 - ch));                   // road direction points up
    ctx.scale(scale, -scale);
    ctx.translate(-carX, -carY);
    const lo = Math.max(0, i - 40), hi = Math.min(c.length - 1, i + 160);
    const road = (off, color, width, dash) => {
      ctx.beginPath();
      for (let k = lo; k <= hi; k++) {
        const [x, y, h] = c[k];
        const px = x - Math.sin(h) * off, py = y + Math.cos(h) * off;
        k === lo ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.stroke();
    };
    road(0, "#9aa5b1", ep.half_width * 2 + 0.6);
    road(0, "#52606d", ep.half_width * 2);
    road(0, "#f6e05e", 0.15, [1.2, 1.2]);
    ctx.setLineDash([]);
    // car (pointing along heading)
    ctx.translate(carX, carY);
    ctx.rotate(ch + f.psi - Math.PI / 2);
    ctx.fillStyle = f.r < -40 ? "#c62828" : "#e3a008";
    ctx.fillRect(-0.9, -1.8, 1.8, 3.6);
    ctx.fillStyle = "#1f2933"; ctx.fillRect(-0.7, 0.6, 1.4, 0.8);
    ctx.restore();
    // readout
    const x0 = W * 0.64;
    text(label, x0, 30, { font: "bold 14px system-ui" });
    text(`step ${Math.floor(idx) + 1} / ${ep.frames.length}`, x0, 54);
    const side = f.e > 0.05 ? "left of" : f.e < -0.05 ? "right of" : "on";
    text(`offset: ${Math.abs(f.e).toFixed(2)} m ${side} centre`, x0, 76);
    text(`action: steer ${["left", "straight", "right"][f.a]}`, x0, 98);
    text(`reward this step: ${f.r.toFixed(2)}`, x0, 120, { color: "#c62828" });
    // offset gauge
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
    if (!ep || !ep.frames || !ep.frames.length) {
      text("Press “Run one episode” to watch the agent", W / 2, H / 2, { align: "center", color: "#52606d" });
    } else {
      const dt = last === null ? 0 : (now - last) / 1000; last = now;
      idx = Math.min(ep.frames.length - 1, idx + dt * (ep.fps || 10) * (model.get("speed") || 1));
      const f = ep.frames[Math.floor(idx)];
      (ep.kind === "car" ? drawCar : drawElevator)(f, ep.label || "");
    }
    raf = requestAnimationFrame(tick);
  }
  let raf = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(raf);
}

export default { render };
