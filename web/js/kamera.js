// kamera.js — förstapersonskameran: mus och WASD, gå på marken eller flyg.
//
// Klicka i bilden för att låsa musen (Esc släpper). W A S D framåt, vänster,
// bakåt, höger; mellanslag och C upp och ned i flygläget; skift springer;
// hjulet ändrar farten; G växlar mellan att gå och att flyga. Världen är en
// torus, så positionen tas modulo världens mått.
//
// `set` ställer kameran utifrån, för en fast kamera i prov (`webbprov.py`).

import * as THREE from "three";

const EYE_M = 1.7;

export class Kamera {
  constructor(dom, aspect) {
    this.cam = new THREE.PerspectiveCamera(70, aspect, 0.3, 40000);
    this.cam.rotation.order = "YXZ";
    this.pos = new THREE.Vector3(0, 300, 0);
    this.yaw = 0;          // radianer; 0 tittar mot −z
    this.pitch = -0.3;
    this.fly = true;
    this.speed = 40;       // m/s
    this.extent = [1, 1];
    this.ground = () => 0; // marken i meter under (x, z); sätts av terrängen
    this.keys = new Set();
    this.dom = dom;
    dom.addEventListener("click", () => dom.requestPointerLock && dom.requestPointerLock());
    document.addEventListener("mousemove", (e) => {
      if (document.pointerLockElement !== dom) return;
      this.yaw -= e.movementX * 0.0022;
      this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch - e.movementY * 0.0022));
    });
    document.addEventListener("keydown", (e) => {
      this.keys.add(e.code);
      if (e.code === "KeyG") this.fly = !this.fly;
    });
    document.addEventListener("keyup", (e) => this.keys.delete(e.code));
    dom.addEventListener("wheel", (e) => {
      this.speed = Math.max(1, Math.min(2000, this.speed * (e.deltaY > 0 ? 0.8 : 1.25)));
      e.preventDefault();
    }, { passive: false });
  }

  // Torusen viker positionen; den öppna regionen (P10) gör det inte.
  setExtent(wM, hM, torus = true) { this.extent = [wM, hM]; this.torus = torus; }

  set({ x, z, y, yaw, pitch, fly }) {
    if (x !== undefined) this.pos.x = x;
    if (z !== undefined) this.pos.z = z;
    if (y !== undefined) this.pos.y = y;
    if (yaw !== undefined) this.yaw = yaw;
    if (pitch !== undefined) this.pitch = pitch;
    if (fly !== undefined) this.fly = fly;
    this.update(0);
  }

  update(dt) {
    const k = this.keys, run = k.has("ShiftLeft") || k.has("ShiftRight") ? 4 : 1;
    const v = (this.fly ? this.speed : Math.min(this.speed, 6)) * run * dt;
    const fx = -Math.sin(this.yaw), fz = -Math.cos(this.yaw);
    let dx = 0, dz = 0, dy = 0;
    if (k.has("KeyW")) { dx += fx; dz += fz; }
    if (k.has("KeyS")) { dx -= fx; dz -= fz; }
    if (k.has("KeyA")) { dx += fz; dz -= fx; }
    if (k.has("KeyD")) { dx -= fz; dz += fx; }
    if (this.fly && k.has("Space")) dy += 1;
    if (this.fly && k.has("KeyC")) dy -= 1;
    const n = Math.hypot(dx, dz) || 1;
    this.pos.x += (dx / n) * v;
    this.pos.z += (dz / n) * v;
    this.pos.y += dy * v;
    if (this.torus !== false) {
      const [W, H] = this.extent;
      this.pos.x = ((this.pos.x % W) + W) % W;
      this.pos.z = ((this.pos.z % H) + H) % H;
    }
    const g = this.ground(this.pos.x, this.pos.z);
    if (!this.fly) this.pos.y = g + EYE_M;
    else this.pos.y = Math.max(this.pos.y, g + EYE_M);
    this.cam.position.copy(this.pos);
    this.cam.rotation.set(this.pitch, this.yaw, 0);
  }

  get state() {
    return { x: this.pos.x, y: this.pos.y, z: this.pos.z, yaw: this.yaw,
             pitch: this.pitch, fly: this.fly, speed: this.speed };
  }
}
