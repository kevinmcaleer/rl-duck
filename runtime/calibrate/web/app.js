import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const GROUPS = [
  ["Head", ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]],
  ["Left leg (duck's left)", ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle"]],
  ["Right leg (duck's right)", ["right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]],
];
const DEG = 180 / Math.PI;
const fmt = (r, d = 1) => (r == null ? "—" : (r * DEG).toFixed(d) + "°");
const nice = (n) => n.replace(/_/g, " ");

let state = null;
let selected = localStorage.getItem("duckcal.sel") || "neck_pitch";
let lastOk = 0;

// ---------------------------------------------------------------- 3D scene
const canvas = document.getElementById("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 10);
camera.up.set(0, 0, 1);
camera.position.set(0.7, 0.55, 0.45);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0, 0.2);
controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(1, -0.6, 1.5);
scene.add(sun);
const grid = new THREE.GridHelper(1, 20, 0x3a404d, 0x262a33);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

// Quad view: three fixed orthographic views and the orbit camera.
const TARGET = new THREE.Vector3(0, 0, 0.2);
function ortho(dir, up) {
  const c = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 10);
  c.up.fromArray(up);
  c.position.copy(TARGET).add(new THREE.Vector3(...dir));
  c.lookAt(TARGET);
  c.userData.half = 0.3;
  return c;
}
const CELLS = [
  { label: "Front", cam: ortho([1, 0, 0], [0, 0, 1]) },
  { label: "Side (duck's left)", cam: ortho([0, 1, 0], [0, 0, 1]) },
  { label: "Top (front is up)", cam: ortho([0, 0, 1], [1, 0, 0]) },
  { label: "Quarter (drag to orbit)", cam: camera, orbit: true },
];
let quad = localStorage.getItem("duckcal.quad") !== "0";
const labels = CELLS.map((c) => {
  const el = document.createElement("div");
  el.className = "cell-label";
  el.textContent = c.label;
  document.getElementById("view").append(el);
  return el;
});

function layout() {
  const r = canvas.getBoundingClientRect();
  const w = r.width, h = r.height;
  if (!quad) return [{ ...CELLS[3], x: 0, y: 0, w, h }];
  const hw = Math.floor(w / 2), hh = Math.floor(h / 2);
  return CELLS.map((c, i) => ({ ...c, x: (i % 2) * hw, y: Math.floor(i / 2) * hh, w: i % 2 ? w - hw : hw, h: i < 2 ? hh : h - hh }));
}

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  for (const c of layout()) {
    const a = c.w / c.h;
    if (c.cam.isOrthographicCamera) {
      const hh = c.cam.userData.half;
      Object.assign(c.cam, { left: -hh * a, right: hh * a, top: hh, bottom: -hh });
    } else c.cam.aspect = a;
    c.cam.updateProjectionMatrix();
  }
  const cells = layout();
  labels.forEach((el, i) => {
    const c = cells.find((x) => x.label === CELLS[i].label);
    el.hidden = !quad || !c;
    if (c) Object.assign(el.style, { left: c.x + 8 + "px", top: c.y + 6 + "px" });
  });
  document.getElementById("view").classList.toggle("quad", quad);
}
window.addEventListener("resize", resize);

function cellAt(e) {
  const r = canvas.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  return layout().find((c) => x >= c.x && x < c.x + c.w && y >= c.y && y < c.y + c.h);
}
// Only the quarter view orbits; the wheel zooms the fixed views.
canvas.addEventListener("pointermove", (e) => { if (!e.buttons) controls.enabled = !!cellAt(e)?.orbit; });
canvas.addEventListener("pointerdown", (e) => { controls.enabled = !!cellAt(e)?.orbit; }, true);
canvas.addEventListener("wheel", (e) => {
  const c = cellAt(e);
  if (!c || c.orbit) return;
  e.preventDefault();
  c.cam.userData.half = Math.min(0.8, Math.max(0.06, c.cam.userData.half * (e.deltaY > 0 ? 1.1 : 0.9)));
  resize();
}, { passive: false });

const Z = new THREE.Vector3(0, 0, 1);
const mjQuat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);
const b64 = (s, T) => { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new T(b.buffer); };

function buildDuck(model, geoms, makeMaterial) {
  const root = new THREE.Group();
  root.position.fromArray(model.base.pos);
  root.quaternion.copy(mjQuat(model.base.quat));
  const content = [], joints = {}, meshes = [], chains = [];
  model.bodies.forEach((b, i) => {
    const parent = b.parent < 0 ? root : content[b.parent];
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
      joints[b.joint.name] = { pivot, rot, axis: new THREE.Vector3().fromArray(b.joint.axis).normalize(), meshes: [] };
    }
    content[i] = c;
    // joints between the trunk and this body: the parts a joint moves are those with it in their chain
    chains[i] = (b.parent < 0 ? [] : chains[b.parent]).concat(b.joint ? [b.joint.name] : []);
    for (const geo of b.geoms) {
      const mesh = new THREE.Mesh(geoms[geo.mesh], makeMaterial(geo));
      mesh.position.fromArray(geo.pos);
      mesh.quaternion.copy(mjQuat(geo.quat));
      mesh.userData.joint = b.joint ? b.joint.name : null;
      mesh.userData.chain = chains[i];
      c.add(mesh);
      meshes.push(mesh);
      if (b.joint) joints[b.joint.name].meshes.push(mesh);
    }
  });
  scene.add(root);
  return { root, joints, meshes };
}

function setPose(duck, q) {
  for (const [n, j] of Object.entries(duck.joints)) {
    j.rot.quaternion.setFromAxisAngle(j.axis, q[n] ?? 0);
  }
}

let real, ghost, model;
const arc = { group: new THREE.Group(), key: "" };
arc.group.renderOrder = 10;

function arcMaterial(color, opacity) {
  return new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthTest: false });
}

function rebuildArc(j) {
  const key = [selected, ...j.limits, ...j.model_range, j.stops.min, j.stops.max, j.hw_limits?.join()].join();
  if (key === arc.key) return;
  arc.key = key;
  arc.group.clear();
  arc.group.parent?.remove(arc.group);
  arc.pointer?.parent?.remove(arc.pointer);
  const jr = real.joints[selected];
  if (!jr) return;
  const align = new THREE.Quaternion().setFromUnitVectors(Z, jr.axis);
  const R0 = 0.04, R1 = 0.058;
  const add = (lo, hi, r0, r1, mat) => {
    const m = new THREE.Mesh(new THREE.RingGeometry(r0, r1, 48, 1, lo, Math.max(hi - lo, 0.002)), mat);
    m.renderOrder = 10;
    arc.group.add(m);
  };
  add(j.model_range[0], j.model_range[1], R0, R0 + 0.004, arcMaterial(0x888888, 0.5));
  add(j.limits[0], j.limits[1], R0 + 0.004, R1, arcMaterial(0x4fd18b, 0.55));
  for (const w of ["min", "max"]) {
    if (j.stops[w] != null) add(j.stops[w] - 0.01, j.stops[w] + 0.01, R0 - 0.004, R1 + 0.008, arcMaterial(0xff5d5d, 0.95));
  }
  add(-0.004, 0.004, R0 - 0.006, R1 + 0.004, arcMaterial(0x6cb6ff, 0.9)); // zero mark
  arc.group.quaternion.copy(align);
  jr.pivot.add(arc.group);
  // pointer turns with the joint
  const ptr = new THREE.Mesh(new THREE.RingGeometry(0.004, R1 + 0.012, 1, 1, -0.012, 0.024), arcMaterial(0xffffff, 1));
  ptr.renderOrder = 11;
  ptr.quaternion.copy(align);
  jr.rot.add(ptr);
  arc.pointer = ptr;
}

async function init3d() {
  model = await (await fetch("duck_model.json")).json();
  const geoms = {};
  for (const [name, m] of Object.entries(model.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(b64(m.verts, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(m.faces, Uint16Array), 1));
    g.computeVertexNormals();
    geoms[name] = g;
  }
  real = buildDuck(model, geoms, (geo) => new THREE.MeshStandardMaterial({
    color: new THREE.Color(...geo.rgba.slice(0, 3)).lerp(new THREE.Color(0xd9d4c7), 0.35),
    roughness: 0.7, metalness: 0.05, flatShading: true,
  }));
  real.meshes.forEach((m) => (m.userData.baseColor = m.material.color.clone()));
  ghost = buildDuck(model, geoms, () => new THREE.MeshBasicMaterial({
    color: 0x6cb6ff, transparent: true, opacity: 0.22, depthWrite: false,
  }));
  ghost.meshes.forEach((m) => (m.renderOrder = 5));
  resize();
  loop();
}

function loop() {
  requestAnimationFrame(loop);
  if (state) {
    const q = {}, gq = {};
    for (const j of state.joints) q[j.name] = j.q ?? 0;
    const mode = document.getElementById("ghost").value;
    for (const j of state.joints) {
      if (mode === "joint") gq[j.name] = j.name === selected ? (j.held && j.goal != null ? j.goal : 0) : q[j.name];
      else if (mode === "zero") gq[j.name] = 0;
      else if (mode === "home") gq[j.name] = model.home[j.name] ?? 0;
    }
    setPose(real, q);
    setPose(ghost, gq);
    ghost.root.visible = mode !== "off";
    // With one joint at zero, only show the ghost of the parts that joint moves.
    for (const m of ghost.meshes) m.visible = mode !== "joint" || m.userData.chain.includes(selected);
    const sel = state.joints.find((j) => j.name === selected);
    const showArcs = document.getElementById("arcs").checked;
    if (sel && showArcs) rebuildArc(sel);
    arc.group.visible = showArcs;
    if (arc.pointer) arc.pointer.visible = showArcs;
    // The selected joint's parts glow magenta and pulse; everything else fades back.
    const pulse = 0.55 + 0.45 * Math.sin(performance.now() / 180);
    const focus = document.getElementById("focus").checked;
    for (const m of real.meshes) {
      const isSel = m.userData.joint === selected;
      const st = m.userData.joint && state.joints.find((x) => x.name === m.userData.joint);
      const bad = st && (st.q == null || st.q < st.limits[0] || st.q > st.limits[1]);
      if (isSel) {
        m.material.color.setHex(0xff2fb0);
        m.material.emissive.setRGB(0.6 * pulse, 0.05 * pulse, 0.35 * pulse);
      } else {
        m.material.color.copy(m.userData.baseColor);
        m.material.emissive.setHex(bad ? 0x6a0000 : 0x000000);
      }
      const faded = focus && !isSel;
      if (m.material.transparent !== faded) m.material.needsUpdate = true;
      m.material.transparent = faded;
      m.material.opacity = faded ? 0.28 : 1;
      m.material.depthWrite = !faded;
      m.renderOrder = isSel ? 3 : 0;
    }
  }
  controls.update();
  const H = canvas.getBoundingClientRect().height;
  renderer.setScissorTest(true);
  for (const c of layout()) {
    renderer.setViewport(c.x, H - c.y - c.h, c.w, c.h);
    renderer.setScissor(c.x, H - c.y - c.h, c.w, c.h);
    renderer.render(scene, c.cam);
  }
  placeTags();
}

// click a part to select its joint
const ray = new THREE.Raycaster();
let downAt = null;
canvas.addEventListener("pointerdown", (e) => (downAt = [e.clientX, e.clientY]));
canvas.addEventListener("pointerup", (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4 || !real) return;
  const r = canvas.getBoundingClientRect();
  const c = cellAt(e);
  if (!c) return;
  const x = e.clientX - r.left - c.x, y = e.clientY - r.top - c.y;
  ray.setFromCamera(new THREE.Vector2((x / c.w) * 2 - 1, -(y / c.h) * 2 + 1), c.cam);
  const hit = ray.intersectObjects(real.meshes, false).find((h) => h.object.userData.joint);
  if (hit) select(hit.object.userData.joint);
});

const VIEWS = { front: [1, 0, 0.25], back: [-1, 0, 0.25], side: [0, 1, 0.25], top: [0.001, 0, 1.1] };
document.querySelectorAll("#views button").forEach((b) =>
  b.addEventListener("click", () => {
    if (b.dataset.view === "quad") {
      quad = !quad;
      localStorage.setItem("duckcal.quad", quad ? "1" : "0");
      b.textContent = quad ? "Single view" : "Quad view";
      resize();
      return;
    }
    camera.position.fromArray(VIEWS[b.dataset.view]);
    controls.target.set(0, 0, 0.2);
    controls.update();
  }));

// ---------------------------------------------------------------- API
async function api(action, body = {}) {
  const r = await fetch("api/" + action, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({ error: "bad reply" }));
  if (j.error) toast(j.error);
  return j;
}
function toast(msg) {
  let t = document.getElementById("toast");
  if (!t) { t = document.createElement("div"); t.id = "toast"; document.body.append(t); }
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.hidden = true), 5000);
}

async function poll() {
  try {
    const r = await fetch("api/state", { cache: "no-store" });
    state = await r.json();
    lastOk = Date.now();
    render();
  } catch (e) { /* shown by the pill below */ }
  const pill = document.getElementById("conn");
  const missing = state ? state.joints.filter((j) => !j.status).length : 14;
  if (Date.now() - lastOk > 1500) { pill.textContent = "no connection to the Pi"; pill.className = "pill bad"; }
  else if (missing) { pill.textContent = `${missing} servo(s) not answering`; pill.className = "pill bad"; }
  else { pill.textContent = "14 servos live"; pill.className = "pill ok"; }
  setTimeout(poll, 100);
}

// ---------------------------------------------------------------- panel
function bar(j) {
  const [a, b] = [Math.min(j.model_range[0], j.limits[0], j.q ?? 0) - 0.1, Math.max(j.model_range[1], j.limits[1], j.q ?? 0) + 0.1];
  const x = (v) => (((v - a) / (b - a)) * 100).toFixed(1) + "%";
  let h = `<div class="bar"><div class="safe" style="left:${x(j.limits[0])};right:calc(100% - ${x(j.limits[1])})"></div>`;
  h += `<div class="zero" style="left:${x(0)}"></div>`;
  for (const w of ["min", "max"]) if (j.stops[w] != null) h += `<div class="stop" style="left:${x(j.stops[w])}"></div>`;
  if (j.q != null) h += `<div class="pos" style="left:calc(${x(j.q)} - 1px)"></div>`;
  return h + "</div>";
}

function rowClass(j) {
  if (!j.status) return "missing";
  if (j.q < j.limits[0] || j.q > j.limits[1]) return "out";
  if (j.q < j.limits[0] + 0.05 || j.q > j.limits[1] - 0.05) return "near";
  return "";
}

function render() {
  document.getElementById("dirty").hidden = !state.dirty;
  renderTools();
  const by = Object.fromEntries(state.joints.map((j) => [j.name, j]));
  const list = document.getElementById("list");
  if (!list.dataset.built) {
    // Built once and then updated in place, so a click is never lost to a redraw.
    list.dataset.built = "1";
    list.innerHTML = GROUPS.map(([g, names]) => `<div class="group">${g}</div>` + names.map((n) =>
      `<div class="joint" data-j="${n}"><span class="id">${by[n].id}</span>
        <div><span class="name">${nice(n)}</span><span class="held"></span><div class="barbox"></div></div>
        <span class="deg"></span>
        <button class="tq" title="Torque on (hold here) / off (limp)"><i></i><span></span></button>
        <span class="zbtns"><button class="z-set" title="SET ZERO: call where this servo is now 0° (limp only, can be undone)">set 0</button><button class="z-undo" title="Undo: put back the saved zero">undo</button><button class="z-go" title="GO TO 0°: torque on and move slowly to 0°">→ 0°</button></span></div>`).join("")).join("");
    list.addEventListener("pointerdown", (e) => {
      const zb = e.target.closest(".z-set, .z-undo, .z-go");
      if (zb) {
        e.stopPropagation();
        const n = zb.closest(".joint").dataset.j;
        api(zb.classList.contains("z-set") ? "zero" : zb.classList.contains("z-undo") ? "revert" : "goto_zero", { joint: n });
        return;
      }
      const tq = e.target.closest(".tq");
      if (tq) {
        e.stopPropagation();
        const n = tq.closest(".joint").dataset.j;
        api(state.joints.find((x) => x.name === n).held ? "release" : "hold", { joint: n });
        return;
      }
      const row = e.target.closest(".joint");
      if (row) select(row.dataset.j);
    });
  }
  for (const row of list.querySelectorAll(".joint")) {
    const j = by[row.dataset.j];
    row.className = `joint ${rowClass(j)} ${j.name === selected ? "sel" : ""}`;
    row.querySelector(".held").textContent = "";
    row.querySelector(".tq").classList.toggle("on", j.held);
    row.querySelector(".tq span").textContent = j.held ? "ON" : "off";
    row.querySelector(".z-set").disabled = j.held || !j.status;
    row.querySelector(".z-undo").hidden = j.offset === j.saved_offset;
    row.querySelector(".z-go").disabled = !j.status;
    row.querySelector(".barbox").innerHTML = bar(j);
    row.querySelector(".deg").textContent = j.status ? fmt(j.q) : "no reply";
  }
  renderBanner(by[selected]);
  renderDetail(by[selected]);
  document.getElementById("events").innerHTML = state.events.slice().reverse()
    .map((e) => `<div>${new Date(e.t * 1000).toLocaleTimeString()} &middot; ${e.msg}</div>`).join("");
}

let detailFor = null, dragging = false, lastMove = 0;
function renderDetail(j) {
  const d = document.getElementById("detail");
  if (detailFor !== j.name + j.held) {
    detailFor = j.name + j.held;
    d.innerHTML = `
      <h3>${nice(j.name)} <span class="id">· servo ID ${j.id}</span></h3>
      <div class="kv" id="kv"></div>
      <div class="step"><b>0 · Check direction</b>
        <p>The joint is limp. Move it a little by hand: the same joint on the 3D duck should move the same way.
        If it moves the other way, or another joint moves, stop: the servo ID or its wiring is wrong.</p></div>
      <div class="step"><b>1 · Line it up (set zero)</b>
        <p>Move the joint by hand until it matches the blue ghost, then press Set zero here.
        Nudge to fine-tune until the 3D model and the real duck look the same.</p>
        <div class="row">
          <button class="primary" data-a="zero" ${j.held ? "disabled" : ""}>Set zero here</button>
          <button data-n="-0.0175">−1°</button><button data-n="-0.0035">−0.2°</button>
          <button data-n="0.0035">+0.2°</button><button data-n="0.0175">+1°</button>
          <button data-a="revert">Undo</button>
        </div></div>
      <div class="step limits"><b>2 · Set MIN and MAX limits</b>
        <p>With the joint limp, move it by hand to the furthest it should ever go one way and press <b>Set MIN here</b>,
        then the other way and press <b>Set MAX here</b>. Then press <b>Lock into servo</b>: the servo itself will refuse
        to go past them, whatever program drives it.</p>
        <div class="minmax">
          <div><span>MIN</span><b id="vmin">—</b><button class="primary" data-s="min" ${j.held ? "disabled" : ""}>Set MIN here</button></div>
          <div><span>now</span><b id="vnow">—</b></div>
          <div><span>MAX</span><b id="vmax">—</b><button class="primary" data-s="max" ${j.held ? "disabled" : ""}>Set MAX here</button></div>
        </div>
        <div class="row">
          <button class="lock" data-a="lock_joint" ${j.held ? "disabled" : ""}>Lock into servo</button>
          <button data-a="clear_stops">Clear MIN/MAX</button>
          <span id="lockstate"></span>
        </div>
        <p style="margin-top:6px">Extra cushion inside MIN/MAX:
        <input id="margin" type="number" min="0" max="20" step="1" style="width:46px" value="${state.margin_deg.toFixed(0)}">° (all joints).</p></div>
      <div class="step"><b>3 · Test it with torque on</b>
        <p>Torque on powers this joint only, at the torque level above and slow speed, and lets go if it pushes
        against something. The slider cannot go past MIN or MAX.</p>
        <div class="row">
          ${j.held ? '<button data-a="release">Torque off</button><button id="go0">Go to 0°</button>'
                   : '<button class="primary" data-a="hold">Torque on</button>'}
          <span id="goal"></span>
        </div>
        <input id="slider" type="range" step="0.005" ${j.held ? "" : "disabled"}></div>`;
    d.querySelectorAll("[data-a]").forEach((b) => b.addEventListener("click", () => api(b.dataset.a, { joint: selected })));
    d.querySelectorAll("[data-n]").forEach((b) => b.addEventListener("click", () => api("nudge", { joint: selected, delta: +b.dataset.n })));
    d.querySelectorAll("[data-s]").forEach((b) => b.addEventListener("click", () => api("stop", { joint: selected, which: b.dataset.s })));
    d.querySelector("#margin").addEventListener("change", (e) => api("margin", { deg: +e.target.value }));
    const s = d.querySelector("#slider");
    s.addEventListener("pointerdown", () => (dragging = true));
    s.addEventListener("pointerup", () => (dragging = false));
    s.addEventListener("input", () => {
      const now = Date.now();
      if (now - lastMove > 80) { lastMove = now; api("move", { joint: selected, target: +s.value }); }
    });
    s.addEventListener("change", () => api("move", { joint: selected, target: +s.value }));
    d.querySelector("#go0")?.addEventListener("click", () => api("move", { joint: selected, target: 0 }));
  }
  const s = d.querySelector("#slider");
  s.min = j.limits[0]; s.max = j.limits[1];
  if (!dragging) s.value = j.held && j.goal != null ? j.goal : j.q ?? 0;
  d.querySelector("#goal").textContent = j.held ? `goal ${fmt(j.goal)}` : "";
  d.querySelector("#vmin").textContent = fmt(j.limits[0]);
  d.querySelector("#vmax").textContent = fmt(j.limits[1]);
  d.querySelector("#vnow").textContent = fmt(j.q);
  const locked = j.hw_raw && j.hw_raw[0] === j.hw_planned[0] && j.hw_raw[1] === j.hw_planned[1] && j.offset === j.saved_offset;
  d.querySelector("#lockstate").innerHTML = j.hw_raw && j.hw_raw[0] === 0 && j.hw_raw[1] === 4095
    ? '<span class="tag bad">servo not locked</span>' : locked ? '<span class="tag ok">locked in servo</span>' : '<span class="tag warn">servo has different limits</span>';
  const st = j.status;
  const off = j.offset === j.saved_offset ? `${j.offset.toFixed(4)} rad` : `<b>${j.offset.toFixed(4)}</b> rad (saved ${j.saved_offset.toFixed(4)})`;
  const hw = j.hw_raw ? (j.hw_raw[0] === 0 && j.hw_raw[1] === 4095 ? "none (full range)" : `${fmt(j.hw_limits[0])} … ${fmt(j.hw_limits[1])}`) : "unknown";
  d.querySelector("#kv").innerHTML = `
    <span>Position</span><span>${st ? fmt(j.q) + ` (raw ${st.raw})` : "no reply: " + j.error}</span>
    <span>Offset</span><span>${off}</span>
    <span>Allowed (MIN … MAX)</span><span>${fmt(j.limits[0])} … ${fmt(j.limits[1])}</span>
    <span>Where you set them</span><span>${fmt(j.stops.min)} … ${fmt(j.stops.max)}</span>
    <span>Model range</span><span>${fmt(j.model_range[0])} … ${fmt(j.model_range[1])}</span>
    <span>Servo's own limits</span><span>${hw}</span>
    <span>Load · temp · volts</span><span>${st ? `${st.load.toFixed(0)}% · ${st.temp}°C · ${st.volt.toFixed(1)} V` : "—"}</span>`;
}

// A name tag pointing at the selected joint in every view.
const tags = CELLS.map(() => {
  const el = document.createElement("div");
  el.className = "joint-tag";
  document.getElementById("view").append(el);
  return el;
});
const _v = new THREE.Vector3();
function placeTags() {
  const cells = layout();
  const j = real?.joints[selected];
  const st = state?.joints.find((x) => x.name === selected);
  tags.forEach((el, i) => {
    const c = cells[i];
    if (!c || !j || !st) { el.hidden = true; return; }
    j.pivot.getWorldPosition(_v).project(c.cam);
    el.hidden = Math.abs(_v.x) > 1 || Math.abs(_v.y) > 1;
    el.style.left = c.x + ((_v.x + 1) / 2) * c.w + "px";
    el.style.top = c.y + ((1 - _v.y) / 2) * c.h + "px";
    el.textContent = `${st.id} · ${nice(selected)}`;
  });
}

const ORDER = GROUPS.flatMap((g) => g[1]);
function step(d) {
  select(ORDER[(ORDER.indexOf(selected) + d + ORDER.length) % ORDER.length]);
}
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "ArrowDown" || e.key === "]") { e.preventDefault(); step(1); }
  if (e.key === "ArrowUp" || e.key === "[") { e.preventDefault(); step(-1); }
});

function renderBanner(j) {
  const b = document.getElementById("banner");
  if (b.dataset.for !== j.name) {
    b.dataset.for = j.name;
    b.innerHTML = `<span class="bid">${j.id}</span>
      <span class="bname">${nice(j.name)}</span><span class="bdeg" id="bdeg"></span>
      <span class="bsub" id="bsub"></span>
      <div class="bnav"><button id="bprev">▲ previous servo</button><button id="bnext">▼ next servo</button></div>`;
    b.querySelector("#bprev").addEventListener("click", () => step(-1));
    b.querySelector("#bnext").addEventListener("click", () => step(1));
  }
  b.querySelector("#bdeg").textContent = j.status ? fmt(j.q) : "no reply";
  const out = j.status && (j.q < j.limits[0] || j.q > j.limits[1]);
  b.querySelector("#bsub").innerHTML = `servo ID ${j.id} · selected, every button below acts on this servo`
    + (j.held ? '<span class="bstate">TORQUE ON</span>' : '<span class="bstate">limp</span>')
    + (out ? '<span class="bstate">OUTSIDE MIN/MAX</span>' : "");
}

function select(n) {
  selected = n;
  localStorage.setItem("duckcal.sel", n);
  detailFor = null;
  if (state) render();
  document.querySelector(".joint.sel")?.scrollIntoView({ block: "nearest" });
}

// ---------------------------------------------------------------- top bar
const ghostSel = document.createElement("select");
ghostSel.id = "ghost";
ghostSel.innerHTML = `<option value="joint">ghost: selected joint at 0°</option><option value="zero">ghost: whole duck at 0°</option>
  <option value="home">ghost: standing pose</option><option value="off">ghost: off</option>`;
document.getElementById("ghost").parentElement.replaceWith(ghostSel);
// Emergency stop: sent straight away, keepalive so it still goes if the page is closing.
function estop() {
  fetch("api/estop", { method: "POST", keepalive: true, headers: { "Content-Type": "application/json" }, body: '{"why":"button"}' });
  document.body.classList.remove("stopped"); void document.body.offsetWidth; document.body.classList.add("stopped");
}
document.getElementById("estop").addEventListener("pointerdown", estop);
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" || (e.key === " " && !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName))) {
    e.preventDefault();
    estop();
  }
});
document.getElementById("torqueon").addEventListener("click", async () => {
  const r = await api("hold_all");
  if (r.ok && r.result && r.result.length) toast("Torque not turned on for: " + r.result.join("; "));
});
document.getElementById("torqueoff").addEventListener("click", () => api("release_all"));
document.getElementById("tpct").addEventListener("change", (e) => api("torque_level", { pct: +e.target.value }));
document.getElementById("pspeed").addEventListener("change", (e) => api("pose_speed", { deg: +e.target.value }));
document.getElementById("posego").addEventListener("click", () => api("pose", { name: document.getElementById("pose").value }));
document.getElementById("posestop").addEventListener("click", () => api("stop_motion"));
document.getElementById("posesave").addEventListener("click", () => {
  const name = prompt("Name for the current pose");
  if (name) api("save_pose", { name });
});
let toolsKey = "";
function renderTools() {
  const key = [state.poses, state.user_poses, state.torque_pct, state.pose_speed].join("|");
  if (key !== toolsKey) {
    toolsKey = key;
    const opt = (v, t, sel) => `<option value="${v}" ${sel ? "selected" : ""}>${t}</option>`;
    const keep = document.getElementById("pose").value;
    document.getElementById("pose").innerHTML = state.poses.map((p) => opt(p, p, p === keep)).join("")
      + (state.user_poses.length ? '<optgroup label="Your poses">' + state.user_poses.map((p) => opt(p, p, p === keep)).join("") + "</optgroup>" : "");
    document.getElementById("tpct").innerHTML = state.torque_levels.map((p) => opt(p, p + "%", p === state.torque_pct)).join("");
    document.getElementById("pspeed").innerHTML = state.pose_speeds.map((p) => opt(p, p + "°/s", p === state.pose_speed)).join("");
  }
  const held = state.joints.filter((j) => j.held).length;
  document.getElementById("torqueon").textContent = held ? `Torque ON (${held}/14)` : "Torque ON (all joints)";
  document.getElementById("moving").textContent = state.moving_to ? `moving to ${state.moving_to}…` : "";
}
document.getElementById("save").addEventListener("click", () => api("save"));
const dlg = document.getElementById("hwdlg");
document.getElementById("hw").addEventListener("click", () => {
  const rows = state.joints.map((j) => `<tr><td>${j.id}</td><td>${nice(j.name)}</td><td>${fmt(j.limits[0])} … ${fmt(j.limits[1])}</td>
    <td>raw ${j.hw_planned[0]} … ${j.hw_planned[1]}</td><td>now ${j.hw_raw ? j.hw_raw.join(" … ") : "?"}</td></tr>`).join("");
  document.getElementById("hwtable").innerHTML = `<tr><th>ID</th><th>Joint</th><th>Safe range</th><th>Will write</th><th>Servo has</th></tr>${rows}`;
  dlg.showModal();
});
document.getElementById("hwgo").addEventListener("click", async () => { const r = await api("write_hw_limits"); if (r.ok) dlg.close(); });
document.getElementById("hwclear").addEventListener("click", async () => { const r = await api("write_hw_limits", { clear: true }); if (r.ok) dlg.close(); });
document.getElementById("hwcancel").addEventListener("click", () => dlg.close());

document.querySelector('[data-view="quad"]').textContent = quad ? "Single view" : "Quad view";
init3d();
poll();
