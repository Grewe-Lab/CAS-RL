// CartPole lab view: animates episodes sent from Python, draws Q-value bars and the reward curve.
const W = 720, H = 270, CH = 170, WORLD = 10.0;  // WORLD: metres visible across the scene

function render({ model, el }) {
  el.classList.add("cp-lab");
  el.innerHTML = `
    <style>
      .cp-lab { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color:#1f2933; }
      .cp-lab canvas { display:block; width:100%; max-width:720px; height:auto; background:#fbfcfd; border:1px solid #d9dee5; border-radius:6px; }
      .cp-lab .cp-cap { font-size:12px; color:#52606d; margin:6px 0 2px 2px; }
    </style>
    <canvas class="cp-scene" width="${W}" height="${H}"></canvas>
    <div class="cp-cap">Reward per episode (dots) and 10-episode average (line). 500 = pole kept up for the whole episode.</div>
    <canvas class="cp-chart" width="${W}" height="${CH}"></canvas>`;
  const scene = el.querySelector(".cp-scene").getContext("2d");
  const chart = el.querySelector(".cp-chart").getContext("2d");

  let ep = null, idx = 0, last = null, hold = 0, pending = null;

  function setBusy(b) {
    if (model.get("busy") !== b) { model.set("busy", b); model.save_changes(); }
  }

  function start(e) { ep = e; idx = 0; hold = 0; last = null; setBusy(true); }

  model.on("change:episode", () => {
    const e = model.get("episode");
    if (!e || !e.frames) return;
    if (e.replace || !ep) start(e); else pending = e;
  });
  model.on("change:rewards", drawChart);
  model.on("change:params", () => { if (!ep) drawScene(null); });

  function drawScene(frame, info) {
    const p = model.get("params");
    const s = (W - 40) / WORLD, cx = W / 2, groundY = H - 50;
    const ctx = scene;
    ctx.clearRect(0, 0, W, H);

    // track and limits
    const half = p.track_length / 2;
    ctx.fillStyle = "#e4e7eb";
    ctx.fillRect(cx - half * s - 6, groundY, 2 * half * s + 12, 6);
    ctx.fillStyle = "#c62828";
    ctx.fillRect(cx - half * s - 8, groundY - 18, 4, 24);
    ctx.fillRect(cx + half * s + 4, groundY - 18, 4, 24);

    const x = frame ? frame[0] : 0, th = frame ? frame[1] : 0;
    const cartW = 46 * Math.sqrt(p.cart_mass), cartH = 22 + 4 * Math.sqrt(p.cart_mass);
    const px = cx + x * s, py = groundY - cartH;
    // cart
    ctx.fillStyle = "#2f4b7c";
    ctx.beginPath(); ctx.roundRect(px - cartW / 2, py, cartW, cartH, 4); ctx.fill();
    ctx.fillStyle = "#1f2933";
    [-0.3, 0.3].forEach(o => { ctx.beginPath(); ctx.arc(px + o * cartW, groundY, 5, 0, 2 * Math.PI); ctx.fill(); });
    // pole
    const L = p.pole_length * s, tipX = px + L * Math.sin(th), tipY = py - L * Math.cos(th);
    const failed = info && info.end && info.outcome !== "success";
    ctx.strokeStyle = failed ? "#c62828" : "#e3a008";
    ctx.lineWidth = 4 + 30 * Math.min(p.pole_mass, 1);
    ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(tipX, tipY); ctx.stroke();
    ctx.fillStyle = "#1f2933"; ctx.beginPath(); ctx.arc(px, py, 4, 0, 2 * Math.PI); ctx.fill();

    // physics readout
    ctx.fillStyle = "#52606d"; ctx.font = "12px system-ui"; ctx.textAlign = "left";
    ctx.fillText(`pole ${p.pole_length.toFixed(2)} m, ${p.pole_mass.toFixed(2)} kg   cart ${p.cart_mass.toFixed(2)} kg   track ${p.track_length.toFixed(1)} m   g = ${p.gravity.toFixed(1)} m/s²`, 10, H - 12);

    if (!frame) {
      ctx.font = "14px system-ui"; ctx.fillStyle = "#52606d"; ctx.textAlign = "center";
      ctx.fillText("Press Train or Evaluate to start", W / 2, 30);
      return;
    }
    // episode label and step
    ctx.textAlign = "left"; ctx.font = "bold 14px system-ui"; ctx.fillStyle = "#1f2933";
    ctx.fillText(info.label, 10, 22);
    ctx.font = "13px system-ui";
    ctx.fillText(`step ${info.step}`, 10, 42);

    // Q-value bars
    const qL = frame[2], qR = frame[3], act = frame[4];
    const m = Math.max(Math.abs(qL), Math.abs(qR), 1e-6);
    const bx = W - 250, by = 12;
    ctx.font = "12px system-ui"; ctx.fillStyle = "#1f2933"; ctx.textAlign = "left";
    ctx.fillText("Q-values in this state", bx, by + 8);
    [["push left", qL, 0], ["push right", qR, 1]].forEach(([name, q, a], i) => {
      const y = by + 18 + i * 22, w = 110 * Math.abs(q) / m;
      ctx.fillStyle = act === a ? "#2f4b7c" : "#b8c2cc";
      ctx.fillRect(bx + 70, y, w, 15);
      ctx.fillStyle = "#1f2933"; ctx.fillText(name, bx, y + 12);
      ctx.fillText(q.toFixed(1), bx + 74 + w, y + 12);
    });

    if (info.end) {
      const msg = { success: "Success: balanced for 500 steps", fell: "The pole fell", "left track": "The cart left the track" }[info.outcome];
      ctx.font = "bold 18px system-ui"; ctx.textAlign = "center";
      ctx.fillStyle = info.outcome === "success" ? "#2e7d32" : "#c62828";
      ctx.fillText(msg, W / 2, 80);
    }
  }

  function drawChart() {
    const r = model.get("rewards") || [], ctx = chart;
    ctx.clearRect(0, 0, W, CH);
    const l = 40, rgt = W - 10, t = 10, b = CH - 24;
    const n = Math.max(r.length, 50), maxY = 500;
    const X = i => l + (rgt - l) * i / Math.max(n - 1, 1), Y = v => b - (b - t) * v / maxY;
    ctx.strokeStyle = "#d9dee5"; ctx.lineWidth = 1; ctx.fillStyle = "#52606d"; ctx.font = "11px system-ui";
    ctx.textAlign = "right";
    [0, 100, 200, 300, 400, 500].forEach(v => {
      ctx.beginPath(); ctx.moveTo(l, Y(v)); ctx.lineTo(rgt, Y(v)); ctx.stroke(); ctx.fillText(v, l - 4, Y(v) + 4);
    });
    ctx.textAlign = "center"; ctx.fillText("training episode", (l + rgt) / 2, CH - 6);
    ctx.textAlign = "left"; ctx.fillText(String(r.length), rgt - 20, CH - 6);
    ctx.fillStyle = "rgba(47,75,124,0.35)";
    r.forEach((v, i) => { ctx.beginPath(); ctx.arc(X(i), Y(v), 2, 0, 2 * Math.PI); ctx.fill(); });
    if (r.length > 1) {
      ctx.strokeStyle = "#e3a008"; ctx.lineWidth = 2.5; ctx.beginPath();
      r.forEach((v, i) => {
        const w = r.slice(Math.max(0, i - 9), i + 1), a = w.reduce((s, z) => s + z, 0) / w.length;
        i ? ctx.lineTo(X(i), Y(a)) : ctx.moveTo(X(i), Y(a));
      });
      ctx.stroke();
    }
  }

  function tick(now) {
    if (ep) {
      const dt = last === null ? 0 : (now - last) / 1000; last = now;
      const speed = model.get("speed") || 1;
      const n = ep.frames.length;
      if (idx < n - 1) {
        idx = Math.min(n - 1, idx + dt * speed / 0.02);
      } else {
        hold += dt;
      }
      const i = Math.floor(idx), end = i >= n - 1;
      drawScene(ep.frames[i], { label: ep.label, step: Math.min(i, n - 2) + (end ? 1 : 0), end, outcome: ep.outcome });
      if (end && hold > 1.0) {
        if (pending) { const e = pending; pending = null; start(e); }
        else { ep = null; setBusy(false); }
      }
    }
    raf = requestAnimationFrame(tick);
  }

  let raf = null;
  drawScene(null); drawChart(); setBusy(false);
  raf = requestAnimationFrame(tick);
  // Ask Python for news a few times per second. Google Colab only delivers widget updates
  // from a background thread when they are a reply to a message from the browser.
  const poll = setInterval(() => model.send({ type: "poll" }), 250);
  return () => { cancelAnimationFrame(raf); clearInterval(poll); };
}

export default { render };
