// This file contains only view logic. build.py produces all v3 data offline.
"use strict";
const byId = (id) => document.getElementById(id);
const data = JSON.parse(byId("specimen").textContent);
function bytes(encoded) {
  return Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
}
function coordinates(encoded) {
  const binary = new DataView(bytes(encoded).buffer);
  return Float32Array.from(
    { length: binary.byteLength / 2 },
    (_, i) => binary.getInt16(2 * i, true) / data.units,
  );
}
const specimen = {
  xyz: coordinates(data.points),
  labels: bytes(data.labels),
  traces: data.paths.map(coordinates),
  meta: data.metadata,
};
const palette = [
  "#f4faff",
  "#59ffd3",
  "#55ccff",
  "#ffc674",
  "#bb94ff",
  "#ff7498",
  "#70f681",
  "#718bff",
  "#fd9d6b",
  "#b4f451",
  "#5bf5f2",
];
const branchColor = (i) => palette[i === 0 ? 0 : 1 + ((i - 1) % 10)];
const ramp = [
  [194, 247, 255],
  [60, 226, 255],
  [41, 143, 255],
  [119, 126, 255],
  [190, 148, 255],
];
const shades = Array.from({ length: 256 }, (_, i) => {
  const t = (i / 255) * 4,
    k = Math.min(3, Math.floor(t));
  return (
    "rgb(" +
    ramp[k]
      .map((v, j) => Math.round(v + (t - k) * (ramp[k + 1][j] - v)))
      .join(",") +
    ")"
  );
});
const defaults = { yaw: 3.36, pitch: -0.19, zoom: 1, panX: 0, panY: 0 };
const camera = { ...defaults };
function project(view, width, height) {
  const cos = Math.cos(view.yaw),
    sin = Math.sin(view.yaw),
    a = Math.cos(view.pitch),
    b = Math.sin(view.pitch);
  const roll = -0.1,
    r = Math.cos(roll),
    t = Math.sin(roll);
  const base = Math.min(width / 191, height / 151) * view.zoom;
  return (xyz, i, point) => {
    const u = cos * xyz[i] + sin * xyz[i + 2],
      v = -sin * xyz[i] + cos * xyz[i + 2];
    const depth = a * v - b * xyz[i + 1],
      vertical = a * xyz[i + 1] + b * v;
    const zoom = base / (1 - depth / 570);
    point[0] = width * (0.5 + view.panX) + (r * u - t * vertical) * zoom;
    point[1] = height * (0.495 + view.panY) + (t * u + r * vertical) * zoom;
    point[2] = depth;
  };
}
function highlight(selection) {
  const result = new Set();
  for (let i = selection; i !== null; i = specimen.meta[i].parent)
    result.add(i);
  return result;
}
// Orbit the measured point set in three dimensions. No decorative points are added.
function drawSpecimen(ctx, width, height, view, mode, selection = null) {
  const transform = project(view, width, height),
    p = new Float64Array(3);
  const { xyz, labels, traces } = specimen;
  const chain = highlight(selection),
    ghost = mode === "skeleton",
    color = mode === "branches";
  const unit = Math.min(width / 530, height / 430) * Math.sqrt(view.zoom);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.globalCompositeOperation = color ? "source-over" : "lighter";
  for (let j = 0; j < labels.length; j++) {
    const i = 3 * j;
    transform(xyz, i, p);
    const depth = Math.max(0.18, Math.min(1, 0.68 + p[2] / 155));
    const seed = (Math.imul(j + 3, 2654435761) >>> 0) / 4294967296;
    const size = (0.38 + seed * 1.18 + depth * 0.36) * unit;
    if (color) {
      ctx.fillStyle = branchColor(labels[j]);
      ctx.globalAlpha =
        (0.42 + 0.51 * depth) *
        (selection === null || chain.has(labels[j]) ? 1 : 0.1);
    } else {
      const tint = Math.max(
        0,
        Math.min(255, (xyz[i + 1] + 57) * 1.69 - p[2] * 0.84 + seed * 25),
      );
      ctx.fillStyle = shades[tint | 0];
      ctx.globalAlpha = (0.16 + seed * 0.37) * depth * (ghost ? 0.13 : 0.62);
    }
    if (!ghost && !color && seed > 0.955) {
      const halo = 10 * unit;
      const alpha = ctx.globalAlpha;
      ctx.globalAlpha = alpha * 0.055;
      ctx.fillRect(p[0] - halo / 2, p[1] - halo / 2, halo, halo);
      ctx.globalAlpha = alpha;
    }
    ctx.fillRect(p[0] - size / 2, p[1] - size / 2, size, size);
  }
  ctx.restore();
  if (!ghost && selection === null) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const pass of ["glow", "core"]) {
    traces.forEach((curve, k) => {
      const active = chain.has(k);
      if (!ghost && !active) return;
      const fade = selection !== null && !active ? 0.16 : 1;
      ctx.strokeStyle = ctx.fillStyle = branchColor(k);
      ctx.globalAlpha = fade * (pass === "glow" ? 0.13 : 0.98);
      const sw = (k === 0 ? 2.6 : 1.7) * unit * (k === selection ? 1.6 : 1);
      ctx.lineWidth = Math.max(1.1, sw) * (pass === "glow" ? 3.8 : 1);
      ctx.beginPath();
      for (let i = 0; i < curve.length; i += 3) {
        transform(curve, i, p);
        ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
      if (pass === "glow") return;
      ctx.beginPath();
      let arc = 0;
      for (let i = 0; i < curve.length; i += 3) {
        if (i > 0)
          arc += Math.hypot(
            curve[i] - curve[i - 3],
            curve[i + 1] - curve[i - 2],
            curve[i + 2] - curve[i - 1],
          );
        if (arc < 5.4 && i !== 0 && i !== curve.length - 3) continue;
        arc = 0;
        transform(curve, i, p);
        const radius = Math.max(1.4, (k === 0 ? 3 : 2.2) * unit);
        ctx.moveTo(p[0] + radius, p[1]);
        ctx.arc(p[0], p[1], radius, 0, 2 * Math.PI);
      }
      ctx.fill();
    });
  }
  ctx.restore();
}

const canvas = byId("plant"),
  ctx = canvas.getContext("2d"),
  picker = byId("pick");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let mode = "cloud",
  selection = null,
  running = false,
  frameId = 0,
  previous = 0;
const labels = {
  cloud: [
    "CT point cloud",
    "Downsampled foreground centers. Brightness and size indicate depth in the view.",
  ],
  skeleton: [
    "Traced paths",
    "The white taproot and colored lateral paths are overlaid on the original cloud.",
  ],
  branches: [
    "Nearest trace",
    "Each point takes the color of its nearest traced vertex. Colors identify paths, not branch orders.",
  ],
};
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawSpecimen(ctx, canvas.width, canvas.height, camera, mode, selection);
}
function resize() {
  const box = canvas.getBoundingClientRect();
  const ratio = Math.min(
    2,
    devicePixelRatio || 1,
    2160 / Math.max(1, box.width),
  );
  canvas.width = Math.round(box.width * ratio);
  canvas.height = Math.round(box.height * ratio);
  draw();
}
function animate(t) {
  if (t - previous >= 33) {
    camera.yaw += Math.min(70, t - previous) * 0.00014;
    previous = t;
    draw();
  }
  frameId = requestAnimationFrame(animate);
}
function spin(value) {
  cancelAnimationFrame(frameId);
  running = value;
  byId("motion").setAttribute(
    "aria-label",
    running ? "Pause rotation" : "Play rotation",
  );
  byId("playIcon").setAttribute(
    "d",
    running ? "M8 6v12M16 6v12" : "M7 5l11 7-11 7Z",
  );
  if (running && !document.hidden) frameId = requestAnimationFrame(animate);
}
function setMode(next) {
  mode = next;
  for (const b of document.querySelectorAll("[data-mode]"))
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  byId("caption").textContent = labels[mode][0];
  byId("description").textContent = labels[mode][1];
  if (mode === "cloud") selection = null;
  picker.value = selection === null ? "" : String(selection);
  const paths = specimen.meta;
  if (selection === null) {
    byId("detail").textContent =
      mode === "cloud"
        ? specimen.labels.length.toLocaleString("en-US") + " points"
        : "1 taproot · " +
          paths.filter((p) => p.order === 2).length +
          " secondary · " +
          paths.filter((p) => p.order === 3).length +
          " tertiary";
  } else {
    const chain = [...highlight(selection)].reverse().map((i) => paths[i].name);
    byId("detail").textContent =
      chain.join(" → ") + " · " + paths[selection].length.toFixed(1) + " mm";
  }
  draw();
}
function choose(index) {
  spin(false);
  selection = index;
  setMode(index !== null && mode === "cloud" ? "skeleton" : mode);
}
function reset() {
  Object.assign(camera, defaults);
  choose(null);
}
function zoom(factor) {
  spin(false);
  camera.zoom = Math.max(0.65, Math.min(5, camera.zoom * factor));
  draw();
}
function expand() {
  const expanded = byId("viewer").classList.toggle("expanded");
  byId("expand").setAttribute(
    "aria-label",
    expanded ? "Exit expanded view" : "Expand view",
  );
  byId("expand")
    .querySelector("path")
    .setAttribute(
      "d",
      expanded
        ? "M4 9h5V4m6 0v5h5m0 6h-5v5M9 20v-5H4"
        : "M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5",
    );
  resize();
}
function pick(x, y) {
  if (mode === "cloud") return;
  const box = canvas.getBoundingClientRect(),
    projectVertex = project(camera, box.width, box.height),
    p = [0, 0, 0];
  let best = 14,
    choice = null;
  specimen.traces.forEach((arr, k) => {
    for (let i = 0; i < arr.length; i += 3) {
      projectVertex(arr, i, p);
      const d = Math.hypot(p[0] - x + box.left, p[1] - y + box.top);
      if (d < best) {
        best = d;
        choice = k;
      }
    }
  });
  choose(choice);
}
const touches = new Map();
let pinch = 0;
canvas.onpointerdown = (e) => {
  spin(false);
  canvas.setPointerCapture(e.pointerId);
  touches.set(e.pointerId, { x: e.clientX, y: e.clientY, drag: false });
  if (touches.size > 1) {
    const [a, b] = touches.values();
    a.drag = b.drag = true;
    pinch = Math.hypot(a.x - b.x, a.y - b.y);
  }
};
canvas.onpointermove = (e) => {
  const state = touches.get(e.pointerId);
  if (!state) return;
  const dx = e.clientX - state.x,
    dy = e.clientY - state.y;
  if (!state.drag && Math.hypot(dx, dy) < 3) return;
  state.x = e.clientX;
  state.y = e.clientY;
  state.drag = true;
  if (touches.size > 1) {
    const [a, b] = touches.values(),
      distance = Math.hypot(a.x - b.x, a.y - b.y);
    if (pinch) zoom(distance / pinch);
    pinch = distance;
    return;
  }
  if (e.shiftKey) {
    camera.panX += dx / canvas.clientWidth;
    camera.panY += dy / canvas.clientHeight;
  } else {
    camera.yaw += (dx * 4) / canvas.clientWidth;
    camera.pitch = Math.max(
      -1.45,
      Math.min(1.45, camera.pitch + (dy * 3) / canvas.clientHeight),
    );
  }
  draw();
};
canvas.onpointerup = (e) => {
  const state = touches.get(e.pointerId);
  touches.delete(e.pointerId);
  if (state && !state.drag) pick(e.clientX, e.clientY);
};
canvas.onpointercancel = (e) => touches.delete(e.pointerId);
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.0017));
  },
  { passive: false },
);
canvas.onkeydown = (e) => {
  const k = e.key;
  if (
    ![
      "ArrowUp",
      "ArrowDown",
      "ArrowLeft",
      "ArrowRight",
      "Home",
      " ",
      "=",
      "+",
      "-",
    ].includes(k)
  )
    return;
  e.preventDefault();
  if (k === " ") return spin(!running);
  if (k === "Home") return reset();
  if (k === "=" || k === "+" || k === "-")
    return zoom(k === "-" ? 1 / 1.15 : 1.15);
  spin(false);
  camera.yaw += (k === "ArrowRight") * 0.12 - (k === "ArrowLeft") * 0.12;
  camera.pitch = Math.max(
    -1.45,
    Math.min(
      1.45,
      camera.pitch + (k === "ArrowDown") * 0.1 - (k === "ArrowUp") * 0.1,
    ),
  );
  draw();
};
for (const b of document.querySelectorAll("[data-mode]"))
  b.onclick = () => setMode(b.dataset.mode);
specimen.meta.forEach((p, i) =>
  picker.add(new Option(p.name + " · Order " + p.order, String(i))),
);
picker.onchange = () =>
  choose(picker.value === "" ? null : Number(picker.value));
byId("motion").onclick = () => spin(!running);
byId("expand").onclick = expand;
byId("in").onclick = () => zoom(1.2);
byId("out").onclick = () => zoom(1 / 1.2);
byId("reset").onclick = reset;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (byId("viewer").classList.contains("expanded")) expand();
    else choose(null);
  }
});
document.addEventListener("visibilitychange", () => spin(running));
reduced.addEventListener("change", () => {
  if (reduced.matches) spin(false);
});
new ResizeObserver(resize).observe(canvas.parentElement);
resize();
setMode("cloud");
spin(!reduced.matches);
