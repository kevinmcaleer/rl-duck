// iPad mini remote for the duck. Same server and state as the skills page (app.js); see live_view.py.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { addEyes, buildDuck, duckMaterial, eyeTargets, loadDuckModel, onTap, placeOnFloor, setPose, updateEyes } from "./duck3d.js";

const $ = (id) => document.getElementById(id);
const post = (path, body = {}) => fetch(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), keepalive: true,
}).catch(() => {});
const ask = (what) => post("api/request", { what });
const COLORS = {
  walk: "#4fd18b", posture: "#6cb6ff", sit: "#c792ea", getup: "#ffb347", rollover: "#ff9f6b",
  safefall: "#ff5d5d", express: "#f78fb3", lookat: "#7fdbca", oneleg: "#ffd166", jump: "#ffe66d",
};
const NAMES = {
  walk: "Walk", posture: "Stand", sit: "Sit", getup: "Get up", rollover: "Roll over",
  safefall: "Safe fall", express: "Gesture", lookat: "Look at", oneleg: "One leg", jump: "Jump",
};
const POLL_MS = 100;
let state = null, online = false, prevQ = null, nextQ = null, gotAt = 0;

let toastTimer;
function toast(msg) {
  $("toast").textContent = msg;
  $("toast").classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").classList.remove("show"), 1800);
}

// ---------------------------------------------------------------- 3D duck
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 10);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.enablePan = false;
controls.minDistance = 0.35;
controls.maxDistance = 2.5;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, -0.6, 1.5);
scene.add(sun);
const grid = new THREE.GridHelper(2, 40, 0x3a404d, 0x262a33);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

const VIEWS = { front: [1, 0, 0.3], side: [0, 1, 0.3], quarter: [0.72, 0.55, 0.36] };
// Further back on a tall, narrow or very wide view, so the whole duck fits.
const fit = () => 1.05 * Math.max(1, 1.15 / camera.aspect, 0.75 * camera.aspect);
function setView(v) {
  controls.target.set(0, 0, 0.19);
  camera.position.fromArray(VIEWS[v]).setLength(fit()).add(controls.target);
  controls.update();
}
document.querySelectorAll("#views button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
new ResizeObserver(() => {
  const r = canvas.parentElement.getBoundingClientRect();
  if (!r.width || !r.height) return;
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
  camera.position.sub(controls.target).setLength(fit()).add(controls.target);
  placeFeed();
}).observe(canvas.parentElement);

let duck = null;
const ears = []; // {pivot, side, target}
// Hang each antenna on a pivot at its base so it can move, with a fat invisible target to tap.
function addEars() {
  const box = new THREE.Box3(), mid = new THREE.Vector3(), size = new THREE.Vector3();
  duck.root.updateMatrixWorld(true);
  for (const m of duck.meshes.filter((x) => x.userData.part === "antenna")) {
    box.setFromObject(m).getCenter(mid);
    box.getSize(size);
    const pivot = new THREE.Group();
    pivot.position.copy(m.parent.worldToLocal(new THREE.Vector3(mid.x, mid.y, box.min.z)));
    m.parent.add(pivot);
    pivot.updateMatrixWorld(true);
    pivot.attach(m);
    const target = new THREE.Mesh(new THREE.BoxGeometry(size.x + 0.024, size.y + 0.024, size.z * 0.65), new THREE.MeshBasicMaterial({ visible: false }));
    target.position.set(mid.x, mid.y, box.max.z - size.z * 0.325); // the part above the head
    scene.add(target);
    target.updateMatrixWorld(true);
    pivot.attach(target);
    ears.push({ pivot, target, side: mid.y > 0 ? "left" : "right" });
  }
}
onTap(canvas, camera, () => [...eyeTargets, ...ears.map((e) => e.target)], (hit, ev) => {
  const eye = eyeTargets.includes(hit), r = canvas.getBoundingClientRect(), f = $("tapflash");
  f.style.left = `${ev.clientX - r.left}px`;
  f.style.top = `${ev.clientY - r.top}px`;
  f.style.borderColor = eye ? "var(--eye)" : "var(--blue)";
  f.classList.remove("go");
  void f.offsetWidth;
  f.classList.add("go");
  ask(eye ? "eyes_blink" : "ears");
});

async function init3d() {
  const { model, geoms } = await loadDuckModel();
  duck = buildDuck(scene, model, geoms, duckMaterial);
  setPose(duck, model.home);
  placeOnFloor(duck, null, false);
  addEyes(duck.parts.head_assembly);
  addEars();
  setView("quarter");
  loop();
}

let last = performance.now();
function loop() {
  requestAnimationFrame(loop);
  const t = performance.now(), dt = Math.min(0.1, (t - last) / 1000);
  last = t;
  if (state && nextQ) {
    const k = Math.min(1, (t - gotAt) / POLL_MS), q = {};
    for (const n in nextQ) q[n] = prevQ ? prevQ[n] + (nextQ[n] - prevQ[n]) * k : nextQ[n];
    setPose(duck, q);
    placeOnFloor(duck, state.accel, true);
    const feet = state.feet || [0, 0];
    for (const m of duck.meshes) {
      const down = m.userData.joint === "left_ankle" ? feet[0] : m.userData.joint === "right_ankle" ? feet[1] : 0;
      m.material.emissive.set(down > 0.5 ? 0x1f8a4f : 0x000000);
    }
    // The floor slides by at the speed being asked for.
    if (state.skill === "walk" && !state.paused && state.commands && online) {
      grid.position.x = (grid.position.x - state.commands[0] * dt) % 0.05;
      grid.position.y = (grid.position.y - state.commands[1] * dt) % 0.05;
      grid.rotation.z -= state.commands[2] * dt;
    }
  }
  for (const e of ears) {
    const want = (state?.ears?.[e.side] ?? 0) * (e.side === "left" ? 1 : -1);
    e.pivot.rotation.x += (want - e.pivot.rotation.x) * Math.min(1, dt * 15);
  }
  updateEyes(state?.eyes);
  controls.update();
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- drive pad (hold to move)
const held = new Map(); // button -> [forward, sideways, turn]
let sending = false;
function release(b) {
  if (!held.delete(b)) return;
  b.classList.remove("down");
  if (!held.size) post("api/drive", { v: [0, 0, 0] });
}
const releaseAll = () => [...held.keys()].forEach(release);
document.querySelectorAll(".dbtn[data-v]").forEach((b) => {
  b.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    if (!online) return toast("Not connected to the duck");
    if (state.estop) return;
    if (state.paused) return toast("Paused: tap Go first");
    b.setPointerCapture(e.pointerId);
    held.set(b, b.dataset.v.split(",").map(Number));
    b.classList.add("down");
    if (state.skill !== "walk") {
      ask("walk");
      if (!["posture", "lookat"].includes(state.skill)) toast(`Can't walk from ${NAMES[state.skill] || state.skill}`);
    }
    sendDrive();
  });
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) b.addEventListener(ev, () => release(b));
});
document.addEventListener("contextmenu", (e) => e.preventDefault());
$("dstop").addEventListener("click", () => { releaseAll(); post("api/drive", { v: [0, 0, 0] }); });
async function sendDrive() {
  if (!held.size || sending) return; // one at a time, so slow Wi-Fi can't queue up old presses
  const v = [0, 0, 0];
  for (const h of held.values()) h.forEach((x, i) => (v[i] += x));
  sending = true;
  await post("api/drive", { v: v.map((x) => Math.max(-1, Math.min(1, x)) * ($("speed").value / 100)) });
  sending = false;
  if (!held.size) post("api/drive", { v: [0, 0, 0] }); // let go meanwhile: the stop has to come last
}
setInterval(sendDrive, 100);
window.addEventListener("blur", releaseAll);
$("speed").addEventListener("input", (e) => ($("speedv").textContent = `${e.target.value}%`));

// ---------------------------------------------------------------- body, eyes, ears
for (const [id, what] of Object.entries({
  bstand: "stand", bcrouch: "crouch", bpause: "pause", bgetup: "getup", beyes: "eyes", eyeup: "eyes_up",
  eyedn: "eyes_down", bblink: "eyes_blink", bears: "ears", bwiggle: "ears_wiggle", bnod: "nod", bshake: "shake",
})) $(id).addEventListener("click", () => ask(what));
$("estop").addEventListener("click", () => { post("api/estop", { why: "iPad" }); releaseAll(); });

// ---------------------------------------------------------------- head pad
const hpad = $("hpad"), PAD = 0.74; // the dot's travel, so it stays inside the pad
const head = { v: [0, 0, 0], touched: false, dirty: false, until: 0 };
function aim() {
  head.dirty = true;
  head.until = performance.now() + 500; // show our own value until the duck's catches up
  showHead(head.v);
}
function showHead(v) {
  $("hdot").style.left = `${50 - v[0] * PAD * 50}%`;
  $("hdot").style.top = `${50 - v[1] * PAD * 50}%`;
}
function padTo(e) {
  const r = hpad.getBoundingClientRect(), lim = (x) => Math.max(-1, Math.min(1, x));
  head.v[0] = lim((1 - (2 * (e.clientX - r.left)) / r.width) / PAD);
  head.v[1] = lim((1 - (2 * (e.clientY - r.top)) / r.height) / PAD);
  aim();
}
hpad.addEventListener("pointerdown", (e) => {
  if (state?.camera?.follow) toast("Face follow off: you have the head");
  hpad.setPointerCapture(e.pointerId);
  head.touched = true;
  padTo(e);
});
hpad.addEventListener("pointermove", (e) => { if (hpad.hasPointerCapture(e.pointerId)) padTo(e); });
hpad.addEventListener("lostpointercapture", () => { head.touched = false; head.until = performance.now() + 500; });
$("roll").addEventListener("input", (e) => { head.v[2] = e.target.value / 100; aim(); });
$("bcentre").addEventListener("click", () => { head.v = [0, 0, 0]; $("roll").value = 0; aim(); });
let headSending = false;
setInterval(async () => {
  if (!head.dirty || headSending) return;
  head.dirty = false;
  headSending = true;
  await post("api/head", { v: head.v });
  headSending = false;
}, 100);

// ---------------------------------------------------------------- camera
const feed = $("feed"), wrap = $("feedwrap");
let feedOn = false, askedAt = 0, lastSaved = null;
function startFeed(force) {
  const c = state?.camera, t = performance.now();
  if (feedOn || !c || document.hidden || (!force && (c.error || t - askedAt < 3000))) return;
  if (!c.ready) {
    askedAt = t;
    post("api/camera");
    return;
  }
  feedOn = true;
  feed.src = `http://${location.hostname}:${c.port}/stream.mjpg?${Date.now()}`;
}
function stopFeed() {
  feedOn = false;
  askedAt = performance.now();
  feed.hidden = true;
  feed.removeAttribute("src");
}
feed.addEventListener("error", () => { if (feedOn) stopFeed(); });
$("feedmsg").addEventListener("click", () => startFeed(true));

// The camera lies on its side: turn the picture, and fill the box (or show all of it when big).
let shown = null; // the turned picture's place in the box: {x, y, w, h}
function placeFeed() {
  const big = wrap.classList.contains("big");
  if (big) {
    const r = $("view").getBoundingClientRect();
    Object.assign(wrap.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
  } else wrap.removeAttribute("style");
  const c = state?.camera;
  if (!c?.size) return;
  const side = c.rotate % 180 !== 0, [w, h] = side ? [c.size[1], c.size[0]] : c.size;
  const W = wrap.clientWidth, H = wrap.clientHeight;
  const k = (big ? Math.min : Math.max)(W / w, H / h);
  shown = { x: (W - w * k) / 2, y: (H - h * k) / 2, w: w * k, h: h * k };
  feed.style.width = `${c.size[0] * k}px`;
  feed.style.height = `${c.size[1] * k}px`;
  feed.style.transform = `translate(-50%, -50%) rotate(${c.rotate}deg)`;
}
$("bbig").addEventListener("click", () => {
  $("bbig").setAttribute("aria-pressed", wrap.classList.toggle("big"));
  placeFeed();
});
$("bphoto").addEventListener("click", () => {
  ask("photo");
  $("flash").classList.remove("go");
  void $("flash").offsetWidth;
  $("flash").classList.add("go");
});
$("brec").addEventListener("click", () => ask(state?.camera?.recording != null ? "record_off" : "record_on"));
$("bfollow").addEventListener("click", () => ask(state?.camera?.follow ? "follow_off" : "follow_on"));
$("bcheck").addEventListener("click", () => ask("follow_check"));

const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
async function loadShots() {
  try {
    const list = await (await fetch("api/pictures", { cache: "no-store" })).json();
    $("shots").replaceChildren(...list.map((p) => {
      const b = document.createElement("button");
      b.className = "shot";
      b.setAttribute("aria-label", p.video ? "Play video" : "Open photo");
      if (p.thumb) {
        const img = document.createElement("img");
        img.src = `pictures/thumbs/${p.thumb}`;
        img.alt = "";
        b.append(img);
      } else b.append("photo");
      if (p.video) {
        const s = document.createElement("span");
        s.textContent = "▶";
        b.append(s);
      }
      b.addEventListener("click", () => {
        $(p.video ? "lbvid" : "lbimg").src = `pictures/${p.name}`;
        $("lbvid").hidden = !p.video;
        $("lbimg").hidden = p.video;
        $("lightbox").hidden = false;
      });
      return b;
    }));
  } catch { lastSaved = null; } // try again on the next poll
}
function closeShot() {
  $("lightbox").hidden = true;
  $("lbvid").pause();
  $("lbvid").removeAttribute("src");
  $("lbimg").removeAttribute("src");
}
$("lbclose").addEventListener("click", closeShot);
$("lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") closeShot(); });

function renderCamera() {
  const c = state.camera;
  if (!c) return;
  if (!c.ready && feedOn) stopFeed();
  startFeed(false);
  const showing = feedOn && feed.naturalWidth > 0;
  if (showing === feed.hidden) { feed.hidden = !showing; placeFeed(); }
  $("feedmsg").hidden = showing;
  $("feedmsg").textContent = c.error ? "No picture. Tap to try again." : "Starting the camera…";
  $("camstate").textContent = showing ? "live" : "";
  $("camerr").hidden = !c.error;
  $("camerr").textContent = c.error || "";
  const rec = c.recording != null;
  $("brec").setAttribute("aria-pressed", rec);
  $("brec").setAttribute("aria-label", rec ? "Stop recording" : "Record video");
  $("rec").hidden = !rec;
  if (rec) $("rectime").textContent = mmss(c.recording);
  $("bfollow").setAttribute("aria-pressed", c.follow);
  $("followstate").textContent = !c.follow ? "off" : state.head_check ? "checking directions" : c.face ? "tracking" : "looking for a face";
  $("bcheck").hidden = !c.follow || state.head_check;
  $("headcard").classList.toggle("locked", c.follow);
  hpad.classList.toggle("busy", c.follow);
  $("headnote").textContent = state.head_check ? "small moves to check directions" : c.follow ? "following · touch to take over" : "";
  $("facebox").hidden = !(c.face && showing && shown);
  if (c.face && shown) {
    const [x, y, w, h] = c.face;
    Object.assign($("facebox").style, {
      left: `${shown.x + x * shown.w}px`, top: `${shown.y + y * shown.h}px`, width: `${w * shown.w}px`, height: `${h * shown.h}px`,
    });
  }
  if (c.saved !== lastSaved) {
    if (lastSaved !== null) toast("Saved to pictures");
    lastSaved = c.saved;
    loadShots();
  }
}

// ---------------------------------------------------------------- state
function render() {
  const s = state, k = s.skill, fresh = s.age != null && s.age < 1.5;
  $("conn").textContent = fresh ? "live" : "no new data";
  $("conn").className = `pill ${fresh ? "ok" : "warn"}`;
  $("simpill").hidden = !s.sim;
  $("estopbanner").hidden = !s.estop;
  if (s.estop) releaseAll();

  const x = s.extra || {}, low = k === "posture" && (x.height_target ?? x.height) < -0.5;
  $("skillbig").textContent = s.estop ? "Stopped" : low ? "Crouch" : NAMES[k] || k || "…";
  $("skillbig").style.color = s.estop ? "#ff5d5d" : s.paused ? "#9aa1b1" : COLORS[k] || "";
  const [f, l, t] = s.commands || [0, 0, 0], going = [];
  if (k === "walk" && !s.paused) {
    if (Math.abs(f) > 0.01) going.push(f > 0 ? "forward" : "back");
    if (Math.abs(l) > 0.01) going.push(l > 0 ? "stepping left" : "stepping right");
    if (Math.abs(t) > 0.05) going.push(t > 0 ? "turning left" : "turning right");
  }
  $("skilldesc").textContent = s.estop ? "torque off" : s.paused ? "paused: tap Go" : going.join(", ")
    || (s.camera?.follow ? s.head_check ? "checking the camera: keep still" : "following a face" : k === "walk" ? "ready to walk" : "");

  const has = (n) => (s.skills || []).includes(n) && !(s.disabled || []).includes(n);
  $("bstand").disabled = $("bcrouch").disabled = !has("posture");
  $("bgetup").disabled = !has("getup");
  $("bstand").classList.toggle("on", k === "posture" && !low);
  $("bcrouch").classList.toggle("on", low);
  $("bpause").textContent = s.paused ? "Go" : "Pause";
  $("bpause").classList.toggle("go", !!s.paused && !s.estop);

  const e = s.eyes;
  $("beyes").setAttribute("aria-pressed", !!e?.on);
  $("eyestate").textContent = !e?.on ? "off" : e.dimmable ? `on · ${e.level}%` : "on";
  $("eyeup").disabled = $("eyedn").disabled = !!e && !e.dimmable;
  $("bblink").setAttribute("aria-pressed", !!e?.blink);
  $("bears").setAttribute("aria-pressed", !!s.ears?.on);
  $("earstate").textContent = s.ears?.on ? "on · moving" : "off";

  if (s.head && !head.touched && performance.now() > head.until) {
    head.v = [...s.head];
    showHead(head.v);
    $("roll").value = head.v[2] * 100;
  }
  renderCamera();
}

async function poll() {
  try {
    const r = await fetch("api/state", { cache: "no-store" });
    state = await r.json();
    online = true;
    if (state.q) {
      prevQ = nextQ;
      nextQ = Object.fromEntries(state.joint_names.map((n, i) => [n, state.q[i]]));
      gotAt = performance.now();
    }
    render();
  } catch (e) {
    online = false;
    releaseAll();
    $("conn").textContent = "skills app not running";
    $("conn").className = "pill bad";
    if (feedOn) stopFeed();
  }
  setTimeout(poll, document.hidden ? 1000 : POLL_MS);
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { releaseAll(); if (feedOn) stopFeed(); }
  else askedAt = 0;
});

init3d();
poll();
