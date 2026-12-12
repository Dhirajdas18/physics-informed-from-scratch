// Topic 6: pre-computed Burgers solutions (exact, PINN seed 0, finite differences at 255 cells).
// A time slider draws u(x) for each and reports each method's error at that time.

const COLORS = { exact: "#a3a29c", pinn: "#2a78d6", fd: "#eb6834", grid: "#e6e5e1", text: "#52514e" };
const canvas = document.getElementById("burgers");
const ctx = canvas.getContext("2d");
const slider = document.getElementById("burgers-t");
const out = document.getElementById("burgers-result");

let data;
try {
  const res = await fetch("data/burgers.json");
  if (!res.ok) throw new Error(res.status);
  data = await res.json();
} catch {
  out.textContent = "Could not load the Burgers data. Reload the page to try again.";
  throw new Error("burgers.json failed to load");
}
slider.max = String(data.t.length - 1);

const pad = { l: 44, r: 12, t: 12, b: 32 };
const Y = [-1.15, 1.15];
const toX = (x) => pad.l + ((x + 1) / 2) * (canvas.clientWidth - pad.l - pad.r);
const toY = (u) => pad.t + ((Y[1] - u) / (Y[1] - Y[0])) * (canvas.clientHeight - pad.t - pad.b);

function draw() {
  const j = Number(slider.value);
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px Instrument Sans, system-ui, sans-serif";
  ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1; ctx.fillStyle = COLORS.text;
  for (const v of [-1, -0.5, 0, 0.5, 1]) {
    ctx.beginPath(); ctx.moveTo(pad.l, toY(v)); ctx.lineTo(w - pad.r, toY(v)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(v.toFixed(1), pad.l - 6, toY(v) + 4);
  }
  ctx.textAlign = "center";
  for (const v of [-1, -0.5, 0, 0.5, 1]) ctx.fillText(v.toFixed(1), toX(v), h - pad.b + 18);
  const line = (ys, color, width, dash) => {
    ctx.beginPath();
    ys.forEach((y, i) => (i ? ctx.lineTo(toX(data.x[i]), toY(y)) : ctx.moveTo(toX(data.x[i]), toY(y))));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineCap = "round";
    ctx.stroke(); ctx.setLineDash([]);
  };
  line(data.exact[j], COLORS.exact, 5, []);
  line(data.fd255[j], COLORS.fd, 2, [7, 5]);
  line(data.pinn[j], COLORS.pinn, 2, []);
  const t = data.t[j].toFixed(2);
  const e = (k) => data.err[k][j]; // computed in Python from full precision
  const fmt = (v) => String(Number(v.toPrecision(2)));
  slider.setAttribute("aria-valuetext", `t = ${t}`);
  document.getElementById("burgers-t-value").textContent = t;
  out.textContent = j === 0
    ? "t = 0.00: all three start from the same curve, u = −sin(πx)."
    : `t = ${t}: error relative to the size of u: physics-informed net ${fmt(e("pinn"))}, finite differences ${fmt(e("fd255"))}.`;
}

slider.addEventListener("input", draw);
new ResizeObserver(draw).observe(canvas);
