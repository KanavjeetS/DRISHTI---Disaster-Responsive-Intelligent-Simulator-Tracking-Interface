"use strict";
// Token arrives in the URL fragment (never sent to the server in the page request).
const token = new URLSearchParams(location.hash.slice(1)).get("t") || "";
const PALETTE = ["#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7", "#999999"];
const SVG_NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
let items = [];
let current = 0;

async function api(path, options = {}) {
  const headers = { "X-Drishti-Token": token, ...(options.headers || {}) };
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

function visible() {
  return $("only-pending").checked ? items.filter((it) => it.status === "pending") : items;
}

function renderList() {
  const list = $("list");
  list.replaceChildren();
  for (const it of visible()) {
    const li = document.createElement("li");
    li.dataset.index = String(it.index);
    li.setAttribute("aria-current", String(it.index === current));
    const name = document.createElement("span");
    name.textContent = `${it.file} (${it.detections.length})`;
    const st = document.createElement("span");
    st.className = `st st-${it.status}`;
    st.textContent = it.status;
    li.append(name, st);
    li.addEventListener("click", () => show(it.index));
    list.append(li);
  }
  const counts = { pending: 0, accepted: 0, rejected: 0 };
  for (const it of items) counts[it.status] = (counts[it.status] || 0) + 1;
  $("counts").textContent =
    `${items.length} images: ${counts.accepted} accepted, ${counts.rejected} rejected, ${counts.pending} pending`;
}

function drawOverlay(it) {
  const minConf = Number($("conf").value);
  const svg = $("overlay");
  svg.setAttribute("viewBox", `0 0 ${it.width} ${it.height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.replaceChildren();
  const dets = $("dets");
  dets.replaceChildren();
  for (const d of it.detections) {
    if (d.confidence < minConf) continue;
    const [x1, y1, x2, y2] = d.box;
    const colour = PALETTE[d.class_id % PALETTE.length];
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", x1); rect.setAttribute("y", y1);
    rect.setAttribute("width", x2 - x1); rect.setAttribute("height", y2 - y1);
    rect.setAttribute("stroke", colour);
    const text = document.createElementNS(SVG_NS, "text");
    text.setAttribute("x", x1 + 2); text.setAttribute("y", Math.max(y1 - 4, 14));
    text.textContent = `${d.label} ${d.confidence.toFixed(2)}`;
    svg.append(rect, text);
    const li = document.createElement("li");
    li.textContent = `${d.label} ${d.confidence.toFixed(3)}`;
    dets.append(li);
  }
}

function show(index) {
  const it = items.find((x) => x.index === index);
  if (!it) return;
  current = index;
  $("file").textContent = `${it.file}: ${it.width}x${it.height}, status ${it.status}`;
  $("note").value = it.note || "";
  $("img").src = `/api/image/${it.index}?t=${encodeURIComponent(token)}`;
  $("img").alt = it.file;
  drawOverlay(it);
  renderList();
}

function step(delta) {
  const vis = visible();
  if (!vis.length) return;
  const pos = vis.findIndex((x) => x.index === current);
  const next = vis[Math.min(Math.max(pos + delta, 0), vis.length - 1)];
  show(next.index);
}

async function decide(status) {
  const it = items.find((x) => x.index === current);
  if (!it) return;
  try {
    await api(`/api/review/${it.index}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, note: $("note").value }),
    });
    it.status = status;
    it.note = $("note").value;
    $("error").textContent = "";
    if (status !== "pending") step(1); else show(it.index);
  } catch (err) {
    $("error").textContent = `Could not save: ${err.message}`;
  }
}

async function init() {
  try {
    const data = await api("/api/items");
    items = data.items;
    if (items.length) show(items[0].index); else $("file").textContent = "No images in this run.";
  } catch (err) {
    $("error").textContent = `Could not load items (is the token in the URL?): ${err.message}`;
  }
}

$("accept").addEventListener("click", () => decide("accepted"));
$("reject").addEventListener("click", () => decide("rejected"));
$("reset").addEventListener("click", () => decide("pending"));
$("conf").addEventListener("input", () => {
  $("conf-out").textContent = Number($("conf").value).toFixed(2);
  const it = items.find((x) => x.index === current);
  if (it) drawOverlay(it);
});
$("only-pending").addEventListener("change", renderList);
document.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement && e.target.type === "text") return;
  if (e.key === "a") decide("accepted");
  else if (e.key === "r") decide("rejected");
  else if (e.key === "p") decide("pending");
  else if (e.key === "j") step(1);
  else if (e.key === "k") step(-1);
});
init();
