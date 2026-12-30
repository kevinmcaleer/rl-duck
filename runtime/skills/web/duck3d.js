// The 3D duck, shared by the skills page (app.js) and the iPad remote (ipad.js).
import * as THREE from "three";

const mjQuat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);
const b64 = (s, T) => { const b = Uint8Array.from(atob(s), (c) => c.charCodeAt(0)); return new T(b.buffer); };

export async function loadDuckModel() {
  const model = await (await fetch("duck_model.json")).json();
  const geoms = {};
  for (const [name, m] of Object.entries(model.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(b64(m.verts, Float32Array), 3));
    g.setIndex(new THREE.BufferAttribute(b64(m.faces, Uint16Array), 1));
    g.computeVertexNormals();
    g.computeBoundingBox();
    geoms[name] = g;
  }
  return { model, geoms };
}

export const duckMaterial = (geo) => new THREE.MeshStandardMaterial({
  color: new THREE.Color(...geo.rgba.slice(0, 3)).lerp(new THREE.Color(0xd9d4c7), 0.35),
  roughness: 0.7, metalness: 0.05, flatShading: true,
});

export function buildDuck(scene, model, geoms, makeMaterial) {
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
      mesh.userData.part = geo.mesh;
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
export const eyeTargets = []; // invisible spheres a tap or click has to hit
export function addEyes(head) {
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

let seenBlinks = null, seenFlashes = null, blinkUntil = 0, flashUntil = 0;
const BLINK_MS = 140, FLASH_MS = 250;
// e is the state's "eyes": lights, dims, blinks and flashes the drawn eyes with the real ones.
export function updateEyes(e) {
  if (e && typeof e.blinks === "number") {
    if (seenBlinks !== null && e.blinks > seenBlinks) blinkUntil = performance.now() + BLINK_MS;
    seenBlinks = e.blinks;
  }
  if (e && typeof e.flashes === "number") {
    if (seenFlashes !== null && e.flashes > seenFlashes) flashUntil = performance.now() + FLASH_MS;
    seenFlashes = e.flashes;
  }
  const flash = performance.now() < flashUntil;
  const lit = flash || (!!(e && e.on) && performance.now() > blinkUntil);
  const k = flash ? 1 : lit ? (e.dimmable ? Math.max(0.15, e.level / 100) : 1) : 0;
  for (const { lens, halo } of eyeParts) {
    lens.material.emissive.copy(EYE_ON).multiplyScalar(k * 1.4);
    lens.material.color.set(lit ? 0xfff8e0 : 0x2a2c33);
    halo.material.opacity = 0.22 * k;
  }
}

// Calls hit(target) when one of targets() is tapped or clicked (not dragged across to turn the view).
export function onTap(canvas, camera, targets, hit) {
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const at = (ev) => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects(targets(), false)[0]?.object;
  };
  let downAt = null;
  canvas.addEventListener("pointerdown", (ev) => (downAt = { x: ev.clientX, y: ev.clientY, t: performance.now() }));
  canvas.addEventListener("pointerup", (ev) => {
    const d = downAt;
    downAt = null;
    if (!d || Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 8 || performance.now() - d.t > 500) return;
    const o = at(ev);
    if (o) hit(o, ev);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (ev.pointerType === "mouse" && !ev.buttons) canvas.style.cursor = at(ev) ? "pointer" : "";
  });
}

export function setPose(duck, q) {
  for (const [n, j] of Object.entries(duck.joints)) j.rot.quaternion.setFromAxisAngle(j.axis, q[n] ?? 0);
}

export const Z = new THREE.Vector3(0, 0, 1);
const box = new THREE.Box3();
// Tilt the body so the measured gravity points down, then sit the lowest point on the floor.
export function placeOnFloor(duck, accel, useTilt) {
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
