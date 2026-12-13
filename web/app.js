"use strict";
// Live dashboard. Polls /state ~25x per second and redraws four things:
// the match, the network (neurons + weights), the weight heatmaps, the training charts.

const C = { green: "#3ddc84", blue: "#4aa3ff", orange: "#ffb454", pink: "#ff6b8a", muted: "#7f8c9d",
            grid: "#243040", text: "#d9e1ec" };
const NEG = [66, 153, 225], POS = [246, 173, 85], DARK = [27, 37, 51];   // neuron colours: <0 blue, >0 orange

const app = {
  rows: [], baseline: null, stepsPerIter: 0,
  weights: null, weightsVersion: -1,
  net: "actor", heat: "w",
  frame: null, frameId: -1, trailP: [], trailB: [], lastT: 0, overlay: null, overlayUntil: 0,
  obsLabels: [], actLabels: [], showcase: { games: 0, goals: 0 },
  edgeCache: null, edgeKey: "",
};

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "n/a" : Number(v).toFixed(d);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// Make a canvas crisp on high-DPI screens; returns its 2D context in CSS pixels.
function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function mix(a, b, t) { return a.map((v, i) => Math.round(v + (b[i] - v) * t)); }
// value in -1..1 -> colour (blue for negative, dark for zero, orange for positive)
function diverge(v) {
  const t = clamp(Math.abs(v), 0, 1);
  const c = mix(DARK, v < 0 ? NEG : POS, t);
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// ------------------------------------------------------------------ the match
function pitchGeometry(w, h) {
  const m = 30, s = Math.min((w - 2 * m - 0.08 * w) / 2, (h - 2 * m) / 1.3);   // room on the right for the goal net
  return { s, X: (x) => w / 2 - 0.02 * w + x * s, Y: (y) => h / 2 - y * s };   // game y points up
}

function drawPitch() {
  const { ctx, w, h } = setup($("pitch"));
  const g = pitchGeometry(w, h), X = g.X, Y = g.Y, s = g.s;
  ctx.fillStyle = "#14391f"; ctx.fillRect(0, 0, w, h);
  for (let i = 0; i < 10; i++) {                         // mown stripes
    ctx.fillStyle = i % 2 ? "#1a4a28" : "#1d5330";
    ctx.fillRect(X(-1 + i * 0.2), Y(0.65), 0.2 * s, 1.3 * s);
  }
  ctx.strokeStyle = "rgba(255,255,255,.75)"; ctx.lineWidth = 1.5;
  ctx.strokeRect(X(-1), Y(0.65), 2 * s, 1.3 * s);
  ctx.beginPath(); ctx.moveTo(X(0), Y(0.65)); ctx.lineTo(X(0), Y(-0.65)); ctx.stroke();
  ctx.beginPath(); ctx.arc(X(0), Y(0), 0.17 * s, 0, 7); ctx.stroke();
  for (const side of [-1, 1]) {                          // penalty and goal areas
    ctx.strokeRect(side > 0 ? X(1 - 0.31) : X(-1), Y(0.385), 0.31 * s, 0.77 * s);
    ctx.strokeRect(side > 0 ? X(1 - 0.105) : X(-1), Y(0.175), 0.105 * s, 0.35 * s);
  }
  // the goal we attack (right): net behind the line, posts on it
  ctx.fillStyle = "rgba(255,255,255,.10)"; ctx.fillRect(X(1), Y(0.12), 0.07 * s, 0.24 * s);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(X(1), Y(0.12)); ctx.lineTo(X(1.07), Y(0.12)); ctx.lineTo(X(1.07), Y(-0.12));
  ctx.lineTo(X(1), Y(-0.12)); ctx.stroke();

  const f = app.frame;
  if (!f) return;
  // trails
  const trail = (pts, rgb) => {
    for (let i = 1; i < pts.length; i++) {
      ctx.strokeStyle = `rgba(${rgb},${(i / pts.length) * 0.5})`; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(X(pts[i - 1][0]), Y(pts[i - 1][1])); ctx.lineTo(X(pts[i][0]), Y(pts[i][1])); ctx.stroke();
    }
  };
  trail(app.trailP, "120,190,255"); trail(app.trailB, "255,255,255");
  const px = X(f.player[0]), py = Y(f.player[1]), bx = X(f.ball[0]), by = Y(f.ball[1]);
  // action arrows: run (green) and kick (orange, bright when the ball is really kicked)
  const arrow = (x, y, vx, vy, scale, color, width) => {
    const ex = x + vx * scale, ey = y - vy * scale;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(ex, ey); ctx.stroke();
    const a = Math.atan2(ey - y, ex - x);
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 7 * Math.cos(a - 0.4), ey - 7 * Math.sin(a - 0.4));
    ctx.lineTo(ex - 7 * Math.cos(a + 0.4), ey - 7 * Math.sin(a + 0.4)); ctx.fill();
  };
  arrow(px, py, f.run[0], f.run[1], 0.18 * s, "rgba(61,220,132,.95)", 2.5);
  arrow(px, py, f.kick[0], f.kick[1], 0.25 * s, f.kicked ? "rgba(255,180,84,1)" : "rgba(255,180,84,.25)", f.kicked ? 3 : 1.5);
  if (f.kicked) { ctx.strokeStyle = "rgba(255,180,84,.8)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(bx, by, 14, 0, 7); ctx.stroke(); }
  ctx.fillStyle = "#4aa3ff"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;               // player
  ctx.beginPath(); ctx.arc(px, py, 8, 0, 7); ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.strokeStyle = "#111"; ctx.lineWidth = 1.5;                // ball
  ctx.beginPath(); ctx.arc(bx, by, 5, 0, 7); ctx.fill(); ctx.stroke();

  if (performance.now() < app.overlayUntil && app.overlay) {
    ctx.font = "bold 40px Segoe UI"; ctx.textAlign = "center";
    ctx.fillStyle = app.overlay === "goal" ? "rgba(61,220,132,.95)" : "rgba(255,255,255,.7)";
    ctx.fillText(app.overlay === "goal" ? "GOAL!" : "time up", w / 2, h / 2 + 12);
    ctx.textAlign = "start";
  }
}

// ------------------------------------------------------------- the network view
const NET_PAD = { l: 92, r: 80, t: 24, b: 24 };

function nodePos(sizes, w, h, layer, i) {
  const x = NET_PAD.l + (w - NET_PAD.l - NET_PAD.r) * layer / (sizes.length - 1);
  const n = sizes[layer], usable = h - NET_PAD.t - NET_PAD.b;
  return [x, NET_PAD.t + usable * (i + 0.5) / n];
}

// The edges only change when the weights do, so draw them once onto a hidden canvas.
function edgeLayer(sizes, w, h) {
  const key = [app.net, app.weightsVersion, w, h].join("|");
  if (app.edgeKey === key) return app.edgeCache;
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d");
  const layers = app.weights[app.net];
  layers.forEach((L, l) => {
    let maxAbs = 1e-9;
    for (const row of L.w) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
    L.w.forEach((row, j) => row.forEach((v, i) => {
      const t = Math.abs(v) / maxAbs;
      if (t < 0.12) return;                                     // hide the faintest 12% so the structure shows
      const a = nodePos(sizes, w, h, l, i), b = nodePos(sizes, w, h, l + 1, j);
      ctx.strokeStyle = v > 0 ? `rgba(79,209,197,${0.12 + 0.55 * t})` : `rgba(245,101,101,${0.12 + 0.55 * t})`;
      ctx.lineWidth = 0.3 + 1.7 * t;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }));
  });
  app.edgeCache = cv; app.edgeKey = key;
  return cv;
}

function drawNetwork() {
  const { ctx, w, h } = setup($("network"));
  ctx.clearRect(0, 0, w, h);
  const f = app.frame;
  if (!f || !app.weights) return;
  const acts = f.acts[app.net];                // [input, hidden1, hidden2, output]
  const sizes = acts.map((a) => a.length);
  ctx.drawImage(edgeLayer(sizes, w, h), 0, 0, w, h);

  acts.forEach((layer, l) => {
    const r = l === 0 || l === sizes.length - 1 ? 8 : 5.2;
    layer.forEach((v, i) => {
      const [x, y] = nodePos(sizes, w, h, l, i);
      const scaled = l === 0 ? v / 2 : v;      // inputs are roughly -2..2; hidden are -1..1 (tanh)
      ctx.fillStyle = diverge(scaled); ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke();
    });
  });
  ctx.font = "11px Segoe UI"; ctx.fillStyle = C.muted;
  acts[0].forEach((v, i) => {                                        // input labels
    const [x, y] = nodePos(sizes, w, h, 0, i);
    ctx.textAlign = "right"; ctx.fillText(app.obsLabels[i] || "", x - 13, y + 4);
  });
  const outL = sizes.length - 1;
  acts[outL].forEach((v, i) => {                                     // output labels + numbers
    const [x, y] = nodePos(sizes, w, h, outL, i);
    ctx.textAlign = "left"; ctx.fillStyle = C.text;
    const name = app.net === "actor" ? app.actLabels[i] : "value";
    ctx.fillText(`${name} ${v >= 0 ? "+" : ""}${v.toFixed(2)}`, x + 13, y + 4);
  });
  ctx.textAlign = "center"; ctx.fillStyle = C.muted;
  ["inputs (what I sense)", "hidden layer 1", "hidden layer 2",
   app.net === "actor" ? "outputs (mean action)" : "output (expected reward)"].forEach((t, l) => {
    const [x] = nodePos(sizes, w, h, l, 0); ctx.fillText(t, x, 13);
  });
  ctx.textAlign = "start";
  $("net-sub").textContent = app.net === "actor"
    ? "the actor: observation in, action out" : "the critic: observation in, one number out";
}

// ------------------------------------------------------------------- heatmaps
function drawHeats() {
  const box = $("heats");
  if (!app.weights) return;
  const layers = app.weights[app.net];
  const names = ["inputs → hidden 1", "hidden 1 → hidden 2", app.net === "actor" ? "hidden 2 → actions" : "hidden 2 → value"];
  if (box.children.length !== layers.length) {
    box.innerHTML = layers.map(() => `<div class="heat"><canvas></canvas><div></div></div>`).join("");
  }
  layers.forEach((L, k) => {
    const m = L[app.heat], rows = m.length, cols = m[0].length;
    let maxAbs = 1e-12;
    for (const r of m) for (const v of r) maxAbs = Math.max(maxAbs, Math.abs(v));
    const cv = box.children[k].querySelector("canvas");
    cv.width = cols; cv.height = rows;
    const cell = clamp(Math.floor(Math.min(230 / cols, 230 / rows)), 4, 12);   // pixels per weight
    cv.style.width = cols * cell + "px"; cv.style.height = rows * cell + "px";
    const ctx = cv.getContext("2d"), img = ctx.createImageData(cols, rows);
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const c = mix(DARK, m[j][i] < 0 ? NEG : POS, Math.abs(m[j][i]) / maxAbs);
      const o = (j * cols + i) * 4; img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    box.children[k].lastElementChild.textContent =
      `${names[k]} · ${cols}→${rows} · max ${app.heat === "w" ? "|w|" : "|Δ|"} = ${maxAbs.toExponential(1)}`;
  });
  $("heat-sub").textContent = app.heat === "w"
    ? "each cell = one weight. rows = receiving neuron, columns = sending neuron"
    : "bright = this weight moved a lot in the last iteration (what the learning step changed)";
}

// --------------------------------------------------------------------- charts
const DW = (net, l) => ({ key: `dw_${net}_${l}`, color: net === "actor" ? [C.green, C.blue, C.orange][l / 2] : [C.pink, "#c792ea", "#82aaff"][l / 2],
                          label: `${net} layer ${l / 2 + 1}`, dash: net === "critic" });
const CHARTS = [
  { title: "Goal rate", series: [{ key: "goal_rate", color: C.green }], pct: true, baseline: true, fixed: [0, 1] },
  { title: "Reward per step", series: [{ key: "mean_reward", color: C.orange }] },
  { title: "Steps to score (lower = faster)", series: [{ key: "steps_to_goal", color: C.blue }] },
  { title: "Policy loss", series: [{ key: "policy_loss", color: C.pink }] },
  { title: "Value loss (critic error)", series: [{ key: "value_loss", color: "#c792ea" }] },
  { title: "Entropy (how random the actions are)", series: [{ key: "entropy", color: C.orange }] },
  { title: "Exploration spread (std)", series: [{ key: "std", color: C.blue }] },
  { title: "Weight change (A actor, C critic)", series: [0, 2, 4].map((l) => DW("actor", l)).concat([0, 2, 4].map((l) => DW("critic", l))), log: true },
];

function buildCharts() {
  $("charts").innerHTML = CHARTS.map((c) => `<div class="chart"><canvas></canvas></div>`).join("");
}

function drawChart(canvas, spec) {
  const { ctx, w, h } = setup(canvas);
  ctx.clearRect(0, 0, w, h);
  const padL = 44, padR = 8, padB = 18, padT = spec.series.length > 1 ? 34 : 22;
  ctx.font = "12px Segoe UI"; ctx.fillStyle = C.text; ctx.textAlign = "left"; ctx.fillText(spec.title, 4, 13);
  const n = app.rows.length;
  const tf = spec.log ? (v) => Math.log10(Math.max(v, 1e-12)) : (v) => v;
  let lo = Infinity, hi = -Infinity;
  for (const s of spec.series) for (const r of app.rows) {
    const v = r[s.key]; if (v === null || v === undefined) continue;
    lo = Math.min(lo, tf(v)); hi = Math.max(hi, tf(v));
  }
  if (spec.fixed) { lo = spec.fixed[0]; hi = spec.fixed[1]; }
  if (!isFinite(lo) || n < 2) { ctx.fillStyle = C.muted; ctx.fillText("waiting for data…", padL, h / 2); return; }
  if (hi - lo < 1e-12) { hi = lo + 1; }
  const pad = spec.fixed ? 0 : (hi - lo) * 0.08; lo -= pad; hi += pad;
  const X = (i) => padL + (w - padL - padR) * (n === 1 ? 0 : i / (n - 1));
  const Y = (v) => padT + (h - padT - padB) * (1 - (tf(v) - lo) / (hi - lo));
  const big = Math.max(Math.abs(lo), Math.abs(hi));
  const label = (t) => {
    const v = spec.log ? Math.pow(10, t) : t;
    if (spec.pct) return (v * 100).toFixed(0) + "%";
    if (spec.log || big < 0.05 || big >= 1000) return v.toExponential(0);   // same style on every tick
    return big < 10 ? v.toFixed(3) : v.toFixed(0);
  };
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.muted; ctx.textAlign = "right";
  for (let k = 0; k <= 4; k++) {
    const t = lo + (hi - lo) * k / 4, y = padT + (h - padT - padB) * (1 - k / 4);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(label(t), padL - 4, y + 4);
  }
  ctx.textAlign = "center"; ctx.fillText("iteration " + app.rows[n - 1].iter, w / 2, h - 3);
  if (spec.baseline && app.baseline !== null) {                    // what a random player scores
    const y = padT + (h - padT - padB) * (1 - (app.baseline - lo) / (hi - lo));
    ctx.strokeStyle = C.muted; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C.muted; ctx.textAlign = "right"; ctx.fillText(`random ${(app.baseline * 100).toFixed(1)}%`, w - padR, y - 4);
  }
  for (const s of spec.series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.8; ctx.setLineDash(s.dash ? [3, 3] : []); ctx.beginPath();
    let started = false;
    app.rows.forEach((r, i) => {
      const v = r[s.key]; if (v === null || v === undefined) return;
      started ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)); started = true;
    });
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (spec.series.length === 1) {
    const last = app.rows[n - 1][spec.series[0].key];
    ctx.fillStyle = spec.series[0].color; ctx.textAlign = "right";
    ctx.fillText(spec.pct && last !== null ? (last * 100).toFixed(1) + "%" : fmt(last, 4), w - padR, 13);
  } else {                                                          // legend for multi-line charts
    ctx.textAlign = "left"; let x = padL;
    ctx.font = "11px Segoe UI";
    spec.series.forEach((s) => {
      const tag = (s.label.startsWith("actor") ? "A" : "C") + s.label.slice(-1);   // A1..A3 actor, C1..C3 critic
      ctx.fillStyle = s.color; ctx.fillText(tag, x, 28); x += 30;
    });
    ctx.font = "12px Segoe UI";
  }
}

function drawCharts() {
  const canvases = $("charts").querySelectorAll("canvas");
  CHARTS.forEach((spec, i) => drawChart(canvases[i], spec));
}

// ----------------------------------------------------------------- header text
function updateStats() {
  const last = app.rows[app.rows.length - 1];
  if (last) {
    $("s-iter").textContent = last.iter;
    $("s-steps").textContent = last.total_steps.toLocaleString();
    $("s-sps").textContent = Math.round(last.steps_per_sec).toLocaleString();
    $("s-goal").textContent = last.goal_rate === null ? "n/a" : (last.goal_rate * 100).toFixed(1) + "%";
  }
  if (app.baseline !== null) $("s-base").textContent = (app.baseline * 100).toFixed(2) + "%";
  const f = app.frame;
  if (f) {
    $("r-value").textContent = (f.value >= 0 ? "+" : "") + f.value.toFixed(3);
    $("r-step").textContent = f.t;
  }
  $("r-goals").textContent = `${app.showcase.goals} / ${app.showcase.games}`;
}

// ----------------------------------------------------------------------- polling
function takeFrame(f, id) {
  if (f.t < app.lastT) { app.trailP = []; app.trailB = []; }       // a new game started
  app.lastT = f.t;
  app.trailP.push(f.player); app.trailB.push(f.ball);
  if (app.trailP.length > 40) { app.trailP.shift(); app.trailB.shift(); }
  if (f.event) { app.overlay = f.event; app.overlayUntil = performance.now() + 750; }
  app.frame = f; app.frameId = id;
}

let busy = false;
async function poll() {
  if (busy) return;
  busy = true;
  try {
    const s = await (await fetch(`/state?since=${app.rows.length}`)).json();
    app.baseline = s.baseline; app.stepsPerIter = s.steps_per_iter;
    app.obsLabels = s.obs_labels; app.actLabels = s.act_labels; app.showcase = s.showcase;
    $("det").checked = s.deterministic;
    const newRows = s.rows.length > 0;
    if (newRows) app.rows.push(...s.rows);
    if (s.weights_version !== app.weightsVersion) {
      const wj = await (await fetch("/weights")).json();
      app.weights = wj.nets; app.weightsVersion = wj.version;
      drawHeats();
    }
    if (s.frame && s.frame_id !== app.frameId) { takeFrame(s.frame, s.frame_id); drawPitch(); drawNetwork(); }
    if (newRows) { drawCharts(); }
    updateStats();
  } catch (e) {
    console.error("poll failed", e);
  } finally { busy = false; }
}

// ---------------------------------------------------------------------- controls
function seg(id, onPick) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onPick(b.dataset.v);
  });
}
seg("seg-net", (v) => { app.net = v; app.edgeKey = ""; drawNetwork(); drawHeats(); });
seg("seg-heat", (v) => { app.heat = v; drawHeats(); });
$("det").addEventListener("change", (e) => fetch(`/set?deterministic=${e.target.checked ? 1 : 0}`));
window.addEventListener("resize", () => { app.edgeKey = ""; drawPitch(); drawNetwork(); drawCharts(); });

buildCharts();
drawPitch();
setInterval(poll, 40);

// Optional starting view from the URL, e.g. http://127.0.0.1:8800/#critic,dw  (network, heatmap mode)
for (const v of location.hash.slice(1).split(",")) {
  const b = document.querySelector(`.seg button[data-v="${v}"]`);
  if (b) b.click();
}
