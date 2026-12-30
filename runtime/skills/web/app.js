import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

// Same model and joint conventions as the calibration page (runtime/calibrate/web).
const DEG = 180 / Math.PI;
const COLORS = {
  walk: "#4fd18b", posture: "#6cb6ff", sit: "#c792ea", getup: "#ffb347", rollover: "#ff9f6b",
  safefall: "#ff5d5d", express: "#f78fb3", lookat: "#7fdbca", oneleg: "#ffd166", jump: "#ffe66d",
};
const NAMES = {
  walk: "Walk", posture: "Posture", sit: "Sit", getup: "Get up", rollover: "Roll over",
  safefall: "Safe fall", express: "Gesture", lookat: "Look at", oneleg: "One leg", jump: "Jump",
};
const HEAD = [["neck", "rad"], ["head pitch", "rad"], ["head yaw", "rad"], ["head roll", "rad"]];
// What the 7 command numbers mean in each skill (skills.py docstring), [label, unit or "", range]
const CMDS = {
  walk: [["forward", "m/s", 0.2], ["sideways", "m/s", 0.2], ["turn", "rad/s", 1], ...HEAD.map((h) => [...h, 1])],
  posture: [["height", "", 1], null, null, ...HEAD.map((h) => [...h, 1])],
  express: [["height", "", 1], ["sway", "", 1], ["twist", "", 1], ...HEAD.map((h) => [...h, 1])],
  lookat: [["height", "", 1], ["look left/right", "", 1], ["look up/down", "", 1]],
  oneleg: [null, ["side (+ left foot up)", "", 1], null, ...HEAD.map((h) => [...h, 1])],
  jump: [null, ["jump", "", 1]],
};

let state = null, prevQ = null, nextQ = null, gotAt = 0, lastSeq = 0;

// ---------------------------------------------------------------- 3D scene
const canvas = document.getElementById("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 10);
camera.up.set(0, 0, 1);
camera.position.set(0.85, 0.65, 0.42);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.17);
controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, -0.6, 1.5);
scene.add(sun);
const grid = new THREE.GridHelper(1, 20, 0x3a404d, 0x262a33);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

const VIEWS = { front: [1.05, 0, 0.3], back: [-1.05, 0, 0.3], side: [0, 1.05, 0.3], quarter: [0.85, 0.65, 0.42] };
document.querySelectorAll("#views button").forEach((b) => b.addEventListener("click", () => {
  camera.position.fromArray(VIEWS[b.dataset.view]);
  controls.target.set(0, 0, 0.17);
  controls.update();
}));

const mjQuat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);
const b64 = (s, T) => { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new T(b.buffer); };

function buildDuck(model, geoms, makeMaterial) {
  const root = new THREE.Group();
  const body = new THREE.Group(); // tilt goes here, root only lifts it onto the floor
  root.add(body);
  body.position.fromArray(model.base.pos);
  const baseQ = mjQuat(model.base.quat);
  body.quaternion.copy(baseQ);
  const content = [], joints = {}, meshes = [];
  model.bodies.forEach((b, i) => {
    const parent = b.parent < 0 ? body : content[b.parent];
    const g = new THREE.Group();
    g.position.fromArray(b.pos);
    g.quaternion.copy(mjQuat(b.quat));
    parent.add(g);
    let c = g;
    if (b.joint) {
      const pivot = new THREE.Group();
      pivot.position.fromArray(b.joint.pos);
      const rot = new THREE.Group();
      const inner = new THREE.Group();
      inner.position.fromArray(b.joint.pos).negate();
      g.add(pivot); pivot.add(rot); rot.add(inner);
      c = inner;
      joints[b.joint.name] = { rot, axis: new THREE.Vector3().fromArray(b.joint.axis).normalize() };
    }
    content[i] = c;
    for (const geo of b.geoms) {
      const mesh = new THREE.Mesh(geoms[geo.mesh], makeMaterial(geo));
      mesh.position.fromArray(geo.pos);
      mesh.quaternion.copy(mjQuat(geo.quat));
      mesh.userData.joint = b.joint ? b.joint.name : null;
      c.add(mesh);
      meshes.push(mesh);
    }
  });
  scene.add(root);
  const parts = {};
  model.bodies.forEach((b, i) => (parts[b.name] = content[i]));
  return { root, body, baseQ, joints, meshes, parts };
}

// ---------------------------------------------------------------- eyes
// The model (from the MuJoCo scene) has no eyes, so they're drawn here. Where they
// sit comes from the duck's own STL files (left_eye.stl, right_eye.stl) moved into
// the head's frame: 4 cm either side of the middle, on the face, looking along -z.
const EYES = [
  { side: "left", pos: [0.0103, 0.04, -0.0611], r: 0.0175 },
  { side: "right", pos: [0.0103, -0.04, -0.0611], r: 0.0175 },
];
const EYE_ON = new THREE.Color(0xfff3c4), EYE_GLOW = new THREE.Color(0xffd36b);
const eyeParts = []; // {lens, halo} per eye
const eyeTargets = []; // invisible spheres a tap or click has to hit
function addEyes(head) {
  for (const e of EYES) {
    const g = new THREE.Group();
    g.position.fromArray(e.pos);
    head.add(g);
    const rim = new THREE.Mesh(new THREE.CylinderGeometry(e.r, e.r, 0.006, 32),
      new THREE.MeshStandardMaterial({ color: 0x1b1d22, roughness: 0.4, metalness: 0.2 }));
    rim.rotation.x = Math.PI / 2; // cylinder axis y -> z, the eye's facing axis
    g.add(rim);
    const lens = new THREE.Mesh(new THREE.CircleGeometry(e.r * 0.78, 32),
      new THREE.MeshStandardMaterial({ color: 0x2a2c33, roughness: 0.25, emissive: 0x000000 }));
    lens.position.z = -0.0032; // just in front of the rim
    lens.rotation.x = Math.PI; // a circle faces +z; turn it to face out of the head
    g.add(lens);
    const halo = new THREE.Mesh(new THREE.CircleGeometry(e.r * 1.5, 32), new THREE.MeshBasicMaterial({
      color: EYE_GLOW, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    halo.position.z = -0.0036;
    halo.rotation.x = Math.PI;
    g.add(halo);
    const target = new THREE.Mesh(new THREE.SphereGeometry(e.r * 1.35, 12, 8), new THREE.MeshBasicMaterial({ visible: false }));
    g.add(target);
    eyeTargets.push(target);
    eyeParts.push({ lens, halo });
  }
}

let seenBlinks = null, blinkUntil = 0;
const BLINK_MS = 140;
function updateEyes() {
  const e = state && state.eyes;
  if (e && typeof e.blinks === "number") {
    if (seenBlinks !== null && e.blinks > seenBlinks) blinkUntil = performance.now() + BLINK_MS;
    seenBlinks = e.blinks;
  }
  const lit = !!(e && e.on) && performance.now() > blinkUntil;
  const k = lit ? (e.dimmable ? Math.max(0.15, e.level / 100) : 1) : 0;
  for (const { lens, halo } of eyeParts) {
    lens.material.emissive.copy(EYE_ON).multiplyScalar(k * 1.4);
    lens.material.color.set(lit ? 0xfff8e0 : 0x2a2c33);
    halo.material.opacity = 0.22 * k;
  }
}

// A tap or click on an eye (not a drag to turn the view) switches blinking.
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function eyeAt(ev) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  return eyeTargets.length && ray.intersectObjects(eyeTargets, false).length > 0;
}
let downAt = null;
canvas.addEventListener("pointerdown", (ev) => (downAt = { x: ev.clientX, y: ev.clientY, t: performance.now() }));
canvas.addEventListener("pointerup", (ev) => {
  const d = downAt;
  downAt = null;
  if (!d || Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 8 || performance.now() - d.t > 500) return;
  if (eyeAt(ev)) post("api/request", { what: "eyes_blink" });
});
canvas.addEventListener("pointermove", (ev) => {
  if (ev.pointerType === "mouse" && !ev.buttons) canvas.style.cursor = eyeAt(ev) ? "pointer" : "";
});

function setPose(duck, q) {
  for (const [n, j] of Object.entries(duck.joints)) j.rot.quaternion.setFromAxisAngle(j.axis, q[n] ?? 0);
}

const Z = new THREE.Vector3(0, 0, 1);
const box = new THREE.Box3();
// Tilt the body so the measured gravity points down, then sit the lowest point on the floor.
function placeOnFloor(duck, accel, useTilt) {
  const tilt = new THREE.Quaternion();
  if (useTilt && accel && Math.hypot(...accel) > 1e-3) {
    const up = new THREE.Vector3(...accel).normalize().applyQuaternion(duck.baseQ);
    tilt.setFromUnitVectors(up, Z);
  }
  duck.body.quaternion.copy(tilt).multiply(duck.baseQ);
  duck.root.position.set(0, 0, 0);
  duck.root.updateMatrixWorld(true);
  box.setFromObject(duck.body);
  duck.root.position.z = -box.min.z;
}

let real, ghost, model;
async function init3d() {
  model = await (await fetch("duck_model.json")).json();
  const geoms = {};
  for (const [name, m] of Object.entries(model.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(b64(m.verts, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(m.faces, Uint16Array), 1));
    g.computeVertexNormals();
    g.computeBoundingBox();
    geoms[name] = g;
  }
  real = buildDuck(model, geoms, (geo) => new THREE.MeshStandardMaterial({
    color: new THREE.Color(...geo.rgba.slice(0, 3)).lerp(new THREE.Color(0xd9d4c7), 0.35),
    roughness: 0.7, metalness: 0.05, flatShading: true,
  }));
  ghost = buildDuck(model, geoms, () => new THREE.MeshBasicMaterial({
    color: 0x6cb6ff, transparent: true, opacity: 0.22, depthWrite: false,
  }));
  ghost.meshes.forEach((m) => (m.renderOrder = 5));
  if (real.parts.head_assembly) addEyes(real.parts.head_assembly);
  setPose(real, model.home);
  placeOnFloor(real, null, false);
  resize();
  loop();
}

const POLL_MS = 100;
function loop() {
  requestAnimationFrame(loop);
  if (state && nextQ) {
    // Ease between the last two readings so the model moves smoothly between polls.
    const k = Math.min(1, (performance.now() - gotAt) / POLL_MS);
    const q = {};
    for (const n in nextQ) q[n] = prevQ ? prevQ[n] + (nextQ[n] - prevQ[n]) * k : nextQ[n];
    setPose(real, q);
    const useTilt = document.getElementById("tilt").checked;
    placeOnFloor(real, state.accel, useTilt);
    const showGhost = document.getElementById("ghost").checked && state.target;
    ghost.root.visible = !!showGhost;
    if (showGhost) {
      const t = {};
      state.joint_names.forEach((n, i) => (t[n] = state.target[i]));
      setPose(ghost, t);
      ghost.body.quaternion.copy(real.body.quaternion);
      ghost.root.position.copy(real.root.position);
    }
    const feet = state.feet || [0, 0];
    for (const m of real.meshes) {
      const foot = m.userData.joint === "left_ankle" ? feet[0] : m.userData.joint === "right_ankle" ? feet[1] : 0;
      m.material.emissive.set(foot > 0.5 ? 0x1f8a4f : 0x000000);
    }
  } else if (ghost) ghost.root.visible = false;
  updateEyes();
  if (document.getElementById("spin").checked) {
    const a = 0.003;
    camera.position.sub(controls.target).applyAxisAngle(Z, a).add(controls.target);
  }
  controls.update();
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------- panel
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const dur = (s) => (s < 60 ? `${s.toFixed(0)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s` : `${(s / 3600).toFixed(1)} h`);

function render() {
  const s = state;
  const stale = s.age == null || s.age > 1.5;
  const skill = s.skill;
  const col = COLORS[skill] || "#ffb347";
  const name = skill ? (NAMES[skill] || skill) : "Starting…";
  $("skill").textContent = name;
  $("skill").style.color = col;
  $("skillbig").textContent = s.paused ? `${name} (paused)` : name;
  $("skillbig").style.color = s.paused ? "#9aa1b1" : col;
  let desc = (s.info && s.info[skill]) || "";
  if (skill === "express" && s.extra?.gesture) desc = `Gesture: ${s.extra.gesture.replace("_", " ")}`;
  $("skilldesc").textContent = desc;
  const bits = [];
  if (s.estop) bits.push("EMERGENCY STOP: torque off");
  else if (s.paused) bits.push("paused (A to go on)");
  if (s.in_skill != null) bits.push(`for ${dur(s.in_skill)}`);
  if (skill === "posture" && s.extra?.height != null) bits.push(`height ${s.extra.height >= 0 ? "+" : ""}${s.extra.height.toFixed(2)}`);
  $("state").textContent = bits.join(" · ");

  const off = new Set(s.disabled || []);
  const chips = s.skills.map((k) => {
    const cls = ["chip", k === skill ? "on" : "", off.has(k) ? "off" : "", k === "walk" ? "fixed" : ""].join(" ");
    const tip = k === "walk" ? "Walk is always on" : off.has(k) ? "Off: click to turn on" : k === skill ? "Running: click to turn off (it stops safely)" : "On: click to turn off";
    return `<button class="${cls}" data-skill="${esc(k)}" title="${tip}" style="${k === skill && !off.has(k) ? `background:${COLORS[k] || "#ffb347"}` : ""}">${esc(NAMES[k] || k)}</button>`;
  }).join("");
  if (chips !== $("chips").dataset.html) { $("chips").innerHTML = chips; $("chips").dataset.html = chips; }

  const spec = CMDS[skill];
  if (!spec || !s.commands) $("cmds").innerHTML = `<tr><td class="dim">${skill ? "This skill takes no commands" : "—"}</td></tr>`;
  else {
    $("cmds").innerHTML = spec.map((c, i) => {
      if (!c) return "";
      const v = s.commands[i] ?? 0;
      const f = Math.max(-1, Math.min(1, v / c[2]));
      const left = f < 0 ? 50 + f * 50 : 50, w = Math.abs(f) * 50;
      return `<tr><td>${esc(c[0])}</td><td class="v">${v.toFixed(2)}</td><td class="bar"><i><u></u><b style="left:${left}%;width:${w}%;background:${col}"></b></i></td></tr>`;
    }).join("");
  }

  if (s.accel) {
    const [x, y, z] = s.accel;
    const pitch = Math.atan2(-x, Math.hypot(y, z)) * DEG, roll = Math.atan2(y, z) * DEG;
    const up = s.upright ?? 1;
    const how = up > 0.95 ? "upright" : up > 0.4 ? "leaning" : x / Math.hypot(x, y, z) > 0.7 ? "on its back" : "fallen over";
    $("tiltinfo").innerHTML = `${how}<br><span class="dim">pitch ${pitch.toFixed(0)}°, roll ${roll.toFixed(0)}°</span>`;
  } else $("tiltinfo").textContent = "—";
  const f = s.feet || [];
  $("feet").innerHTML = s.feet ? `<span class="foot${f[0] > 0.5 ? " on" : ""}">L</span><span class="foot${f[1] > 0.5 ? " on" : ""}">R</span>` : "—";
  $("loop").innerHTML = s.loop_hz ? `${s.loop_hz.toFixed(0)} steps/s` + (s.overruns ? `<br><span class="dim">${s.overruns} slow steps</span>` : "") : (s.paused ? "paused" : "—");
  $("uptime").textContent = dur(s.uptime || 0);

  const ev = $("events");
  const atBottom = ev.scrollTop + ev.clientHeight >= ev.scrollHeight - 4;
  ev.innerHTML = s.events.map((e) => {
    const t = new Date(e.t * 1000).toLocaleTimeString();
    return `<div class="${e.seq > lastSeq ? "new" : ""}"><span>${t}</span>${esc(e.text)}</div>`;
  }).join("");
  if (atBottom) ev.scrollTop = ev.scrollHeight;
  if (s.events.length) lastSeq = s.events[s.events.length - 1].seq;

  $("estopbanner").hidden = !s.estop;
  if (s.estop && driveOn) setDrive(false);
  const c = $("conn");
  if (stale) { c.textContent = s.age == null ? "waiting for the control loop" : "no new data"; c.className = "pill warn"; }
  else { c.textContent = "live"; c.className = "pill ok"; }
}

// ---------------------------------------------------------------- tilt over time
// Roll: + when the duck's left side is up (leaning to its right). Pitch: + nose down.
function renderTilt() {
  const st = state.tilt_stats, cv = $("tiltplot");
  const g = cv.getContext("2d"), W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  if (!st) { $("tiltstats").textContent = "—"; return; }
  const span = Math.max(10, ...st.trace.map((t) => Math.max(Math.abs(t[0]), Math.abs(t[1])))) * 1.1;
  const y = (v) => H / 2 - (v / span) * (H / 2);
  g.strokeStyle = "#333"; g.beginPath(); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke();
  [[0, "#ff8c69"], [1, "#6cb6ff"]].forEach(([k, c]) => {
    g.strokeStyle = c; g.lineWidth = 1.5; g.beginPath();
    st.trace.forEach((t, i) => { const x = (i / Math.max(1, st.trace.length - 1)) * W; i ? g.lineTo(x, y(t[k])) : g.moveTo(x, y(t[k])); });
    g.stroke();
  });
  g.fillStyle = "#666"; g.font = "10px system-ui"; g.fillText(`±${span.toFixed(0)}°`, 4, 11);
  const f = (a) => `avg <b>${a[0] >= 0 ? "+" : ""}${a[0].toFixed(1)}°</b>, ${a[1].toFixed(0)}° to ${a[2].toFixed(0)}°`;
  $("tiltstats").innerHTML = `<span class="r">roll</span> ${f(st.roll)}<br><span class="p">pitch</span> ${f(st.pitch)}` +
    `<br><span class="dim">Swinging around 0 is the stepping sway; an average far from 0 is a real lean.</span>`;
}

// ---------------------------------------------------------------- joints table
const SIDE = (n) => n.replace("left_", "L ").replace("right_", "R ").replace(/_/g, " ");
function renderJoints() {
  if (!state.q || !model) return;
  const rows = state.joint_names.map((n, i) => {
    const q = state.q[i], h = model.home[n] ?? 0, d = (q - h) * DEG;
    const cls = Math.abs(d) > 15 ? "bad" : Math.abs(d) > 8 ? "off" : "";
    return `<tr class="${cls}"><td>${esc(SIDE(n))}</td><td class="v">${(q * DEG).toFixed(0)}°</td><td class="v">${(h * DEG).toFixed(0)}°</td><td class="v">${d >= 0 ? "+" : ""}${d.toFixed(0)}°</td></tr>`;
  });
  $("joints").innerHTML = `<tr><th>joint</th><th>servo</th><th>pose</th><th>diff</th></tr>` + rows.join("") +
    `<tr><td colspan="4" class="dim small">Compare while it stands still: walking moves the legs. Red (over 15°) while standing usually means a wrong zero.</td></tr>`;
}

// ---------------------------------------------------------------- driving (WASD)
const held = new Set();
const KEYS = { w: [0, 1], s: [0, -1], a: [2, 1], d: [2, -1], q: [1, 1], e: [1, -1] };
let driveOn = false, shift = false;
const post = (path, body) => fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), keepalive: true });

function driveVector() {
  const v = [0, 0, 0];
  for (const k of held) if (KEYS[k]) v[KEYS[k][0]] += KEYS[k][1];
  const sp = shift ? 1 : parseFloat($("speed").value);
  return v.map((x) => Math.max(-1, Math.min(1, x)) * sp);
}
function showKeys() {
  document.querySelectorAll("kbd[data-k]").forEach((el) => el.classList.toggle("down", held.has(el.dataset.k)));
}
function setDrive(on) {
  driveOn = on;
  $("drive").checked = on;
  $("driveon").hidden = !on;
  $("driveoff").hidden = on;
  $("drivecard").classList.toggle("on", on);
  held.clear();
  showKeys();
  if (!on) post("api/drive", { v: [0, 0, 0] }); // last word is "stand still"; then it times out
}
// Take focus off clicked controls, so space doesn't also press them.
document.querySelectorAll("#drivecard input, #drivecard button").forEach((el) => el.addEventListener("click", () => setTimeout(() => el.blur(), 0)));
$("drive").addEventListener("change", (e) => setDrive(e.target.checked));
$("speed").addEventListener("input", (e) => ($("speedv").textContent = Math.round(e.target.value * 100) + "%"));
$("bpause").addEventListener("click", () => post("api/request", { what: "pause" }));
$("bswitch").addEventListener("click", () => post("api/request", { what: "switch" }));
$("bgetup").addEventListener("click", () => post("api/request", { what: "getup" }));
document.querySelectorAll("button[data-req]").forEach((b) => b.addEventListener("click", () => post("api/request", { what: b.dataset.req })));
// Skill chips turn skills on and off.
$("chips").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-skill]");
  if (!b || b.dataset.skill === "walk" || !state) return;
  const on = (state.disabled || []).includes(b.dataset.skill);
  post("api/skill", { skill: b.dataset.skill, on });
  setTimeout(() => b.blur(), 0);
});
const enabled = (k) => state.skills.includes(k) && !(state.disabled || []).includes(k);
// Stand / crouch / sit need their policies loaded: grey the button out and say which flag.
const FLAG = { posture: "--posture ~/policies/posture_m2.onnx", sit: "--sit ~/policies/sit_m3.onnx", getup: "--getup ~/policies/getup_m4b.onnx" };
function renderPoseButtons() {
  if (!state?.skills) return;
  const missing = new Set();
  document.querySelectorAll("button[data-req]").forEach((b) => {
    const need = b.dataset.need.split(",").filter((k) => !enabled(k));
    need.forEach((k) => missing.add(k));
    b.disabled = need.length > 0;
    b.title = need.length ? need.map((k) => state.skills.includes(k) ? `${k} is turned off (click it under Skills loaded)` : `Not loaded: start skills.py with ${FLAG[k]}`).join("; ") : "";
  });
  $("bgetup").disabled = !enabled("getup");
  const notLoaded = [...missing].filter((k) => !state.skills.includes(k)), turnedOff = [...missing].filter((k) => state.skills.includes(k));
  $("posenote").textContent = [notLoaded.length ? `Not loaded: add ${notLoaded.map((k) => FLAG[k]).join(" ")} to the skills.py command.` : "",
    turnedOff.length ? `Turned off: ${turnedOff.join(", ")}.` : ""].filter(Boolean).join(" ");
}
document.querySelectorAll("kbd[data-k]").forEach((el) => {
  el.addEventListener("pointerdown", (e) => { e.preventDefault(); held.add(el.dataset.k); showKeys(); });
  for (const ev of ["pointerup", "pointerleave", "pointercancel"]) el.addEventListener(ev, () => { held.delete(el.dataset.k); showKeys(); });
});
function estop() {
  setDrive(false);
  post("api/estop", { why: "button" });
}
$("estop").addEventListener("click", estop);
$("beyes").addEventListener("click", () => post("api/request", { what: "eyes" }));
$("beyeup").addEventListener("click", () => post("api/request", { what: "eyes_up" }));
$("beyedown").addEventListener("click", () => post("api/request", { what: "eyes_down" }));
$("beyeblink").addEventListener("click", () => post("api/request", { what: "eyes_blink" }));
document.querySelectorAll("#eyecard button").forEach((el) => el.addEventListener("click", () => setTimeout(() => el.blur(), 0)));
document.querySelectorAll("button[data-sim]").forEach((b) => b.addEventListener("click", () => {
  post("api/request", { what: b.dataset.sim });
  setTimeout(() => b.blur(), 0);
}));
function renderEyes() {
  const e = state.eyes, el = $("eyelevel");
  el.textContent = !e ? "not used yet" : !e.on ? "off" : e.dimmable ? `on, ${e.level}%` : "on";
  $("beyeblink").classList.toggle("active", !!e?.blink);
  $("beyeblink").firstChild.textContent = e?.blink ? "Blinking " : "Blink ";
  el.classList.toggle("on", !!e?.on);
  $("beyeup").disabled = $("beyedown").disabled = !!e && !e.dimmable;
}
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { estop(); e.preventDefault(); return; }
  // Eye keys work whether or not driving is ticked: they don't move the duck.
  if (!e.repeat && (e.key === "+" || e.key === "=")) { post("api/request", { what: "eyes_up" }); return; }
  if (!e.repeat && (e.key === "-" || e.key === "_")) { post("api/request", { what: "eyes_down" }); return; }
  if (!e.repeat && e.key.toLowerCase() === "l") { post("api/request", { what: "eyes" }); return; }
  if (!e.repeat && e.key.toLowerCase() === "b") { post("api/request", { what: "eyes_blink" }); return; }
  if (!driveOn || e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  const k = e.key.toLowerCase();
  shift = e.shiftKey;
  if (KEYS[k]) { held.add(k); showKeys(); e.preventDefault(); return; }
  if (e.repeat) return;
  if (k === " ") { post("api/request", { what: "pause" }); e.preventDefault(); }
  else if (k === "r") post("api/request", { what: "switch" });
  else if (k === "g") post("api/request", { what: "getup" });
  else if (k === "1" || k === "2" || k === "3") post("api/request", { what: { 1: "stand", 2: "crouch", 3: "sit" }[k] });
});
window.addEventListener("keyup", (e) => { shift = e.shiftKey; held.delete(e.key.toLowerCase()); showKeys(); });
// Leaving the page stops the duck.
window.addEventListener("blur", () => { if (driveOn) setDrive(false); });
document.addEventListener("visibilitychange", () => { if (document.hidden && driveOn) setDrive(false); });
setInterval(() => {
  if (!driveOn) return;
  post("api/drive", { v: driveVector() }).catch(() => {});
  const msg = !state ? "" : state.skill !== "walk" ? `W A S D only walk in the walk skill (now: ${NAMES[state.skill] || state.skill}). R switches.`
    : state.paused ? "Paused: space to go." : "";
  $("drivemsg").textContent = msg;
}, 100);

async function poll() {
  try {
    const r = await fetch("api/state", { cache: "no-store" });
    state = await r.json();
    if (state.q) {
      const q = {};
      state.joint_names.forEach((n, i) => (q[n] = state.q[i]));
      prevQ = nextQ; nextQ = q; gotAt = performance.now();
    }
    render();
    renderJoints();
    renderTilt();
    renderPoseButtons();
    renderEyes();
    $("simpill").hidden = $("simcard").hidden = !state.sim;
  } catch (e) {
    $("conn").textContent = "skills app not running";
    $("conn").className = "pill bad";
  }
  setTimeout(poll, POLL_MS);
}

init3d();
poll();
