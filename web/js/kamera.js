// kamera.js — förstapersonskameran: mus och WASD, gå på marken eller flyg.
//
// Klicka i bilden för att låsa musen (Esc släpper). W A S D framåt, vänster,
// bakåt, höger; mellanslag och C upp och ned i flygläget; skift springer;
// hjulet ändrar farten; G växlar mellan att gå och att flyga. Världen är en
// torus, så positionen tas modulo världens mått.
//
// `set` ställer kameran utifrån, för en fast kamera i prov (`webbprov.py`).
//
// Djurets ögon (0415): `folj(id)` sätter kameran i ögat hos ett djur, som
// `oga()` ger varje bild (djur.js). `slapp()` lämnar huvudkameran där ögat
// var, med samma blickriktning, i flygläget (0419; före 0419 gick den
// tillbaka dit den var före valet). Ögat sitter centimeter över marken, så
// flygningens golv sänks till ögats höjd och det närmaste planet till 5 cm,
// tills kameran flugits upp över den vanliga ögonhöjden eller G trycks.
// Kameran följer djurets kurs med blicken strax under
// horisonten, och musen vrider blicken inom ±150° åt sidorna och ±60° upp
// och ned, ungefär en växtätares synfält (konvention). Bildvinkeln är 90°
// lodrätt, mot huvudkamerans 70°, och det närmaste planet 5 cm. WASD gör
// ingenting medan kameran följer.
//
// Planeten (0526): medan rymdvyn visas vilar kameran (`vilande`), och musen,
// hjulet och tangenterna går till planet.js.

import * as THREE from "three";

const EYE_M = 1.7;
const FOV = 70, NEAR = 0.3;
const FOLJ_FOV = 90, FOLJ_NEAR = 0.05;
const FOLJ_BLICK = -0.1;                  // radianer under horisonten
const FOLJ_SIDA = 150 * Math.PI / 180, FOLJ_UPP = 60 * Math.PI / 180;

export class Kamera {
  constructor(dom, aspect) {
    this.cam = new THREE.PerspectiveCamera(FOV, aspect, NEAR, 40000);
    this.foljer = null;    // {id, yaw, pitch}: djuret kameran sitter i, och blickens vridning
    this.oga = () => null; // ögats {x, y, z, rikt}; sätts av sidan
    this.klick = null;     // (e) → sant om klicket användes; annars låses musen
    this.cam.rotation.order = "YXZ";
    this.pos = new THREE.Vector3(0, 300, 0);
    this.yaw = 0;          // radianer; 0 tittar mot −z
    this.pitch = -0.3;
    this.fly = true;
    this.golvM = EYE_M;    // flygningens lägsta höjd över marken (0419)
    this.speed = 40;       // m/s
    this.extent = [1, 1];
    this.ground = () => 0; // marken i meter under (x, z); sätts av terrängen
    this.keys = new Set();
    this.vilande = false;  // planeten visas (0526): musen, hjulet och tangenterna är dess
    this.dom = dom;
    dom.addEventListener("click", (e) => {
      if (this.vilande) return;
      if (this.klick && this.klick(e)) return;
      if (document.pointerLockElement !== dom && dom.requestPointerLock) dom.requestPointerLock();
    });
    document.addEventListener("mousemove", (e) => {
      if (document.pointerLockElement !== dom) return;
      const f = this.foljer;
      if (f) {
        f.yaw = Math.max(-FOLJ_SIDA, Math.min(FOLJ_SIDA, f.yaw - e.movementX * 0.0022));
        f.pitch = Math.max(-FOLJ_UPP, Math.min(FOLJ_UPP, f.pitch - e.movementY * 0.0022));
        return;
      }
      this.yaw -= e.movementX * 0.0022;
      this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch - e.movementY * 0.0022));
    });
    document.addEventListener("keydown", (e) => {
      if (this.vilande) return;
      this.keys.add(e.code);
      if (e.code === "KeyG") { this.fly = !this.fly; this._golvAter(); }
    });
    document.addEventListener("keyup", (e) => this.keys.delete(e.code));
    dom.addEventListener("wheel", (e) => {
      if (this.vilande) return;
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

  // Kameran i djurets ögon; huvudkamerans läge sparas för det fall att
  // ögat aldrig hann ritas.
  folj(id) {
    if (!this.foljer) this._huvud = this.state;
    this.foljer = { id, yaw: 0, pitch: 0, saknas: 0, blick: null };
    this.golvM = EYE_M;
    this.cam.fov = FOLJ_FOV; this.cam.near = FOLJ_NEAR;
    this.cam.updateProjectionMatrix();
  }

  // Tillbaka till huvudkameran, i ögats plats och blickriktning (0419).
  slapp() {
    if (!this.foljer) return;
    const blick = this.foljer.blick;
    this.foljer = null;
    const h = this._huvud;
    this.cam.fov = FOV; this.cam.near = NEAR;
    this.cam.updateProjectionMatrix();
    if (h) this.speed = h.speed;
    if (blick) {
      const ovan = this.pos.y - this.ground(this.pos.x, this.pos.z);
      if (ovan < EYE_M) {
        this.golvM = Math.max(0.01, ovan);
        this.cam.near = FOLJ_NEAR; this.cam.updateProjectionMatrix();
      }
      this.set({ x: this.pos.x, z: this.pos.z, y: this.pos.y,
                 yaw: blick.yaw, pitch: Math.max(-1.55, Math.min(1.55, blick.pitch)), fly: true });
    } else if (h) this.set(h);
  }

  // Det vanliga golvet och planet tillbaka.
  _golvAter() {
    if (this.golvM === EYE_M) return;
    this.golvM = EYE_M;
    this.cam.near = NEAR; this.cam.updateProjectionMatrix();
  }

  update(dt) {
    if (this.foljer) return;   // följekameran ställs av foljSteg, efter djuren
    this._fri(dt);
  }

  // Följekameran i ögat (0420): anropas efter att djuren ställts i bilden,
  // så att ögat är samma bilds. Före 0420 ställdes kameran före djuren och
  // låg en bild efter, upp till flera meter när djuret flyttade sig.
  // Saknas ögat i 30 bilder i följd finns djuret inte längre.
  foljSteg() {
    if (this.foljer) {
      const o = this.oga();
      if (!o) { if (++this.foljer.saknas > 30) this.slapp(); return; }
      this.foljer.saknas = 0;
      // Djurets kurs (x framåt = cos, z = sin) i kamerans yaw (0 mot −z).
      this.pos.set(o.x, o.y, o.z);
      const yaw = -o.rikt - Math.PI / 2 + this.foljer.yaw;
      const pitch = FOLJ_BLICK + this.foljer.pitch;
      this.foljer.blick = { yaw, pitch };
      this.cam.position.copy(this.pos);
      this.cam.rotation.set(pitch, yaw, 0);
    }
  }

  _fri(dt) {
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
    if (this.golvM < EYE_M && this.pos.y - g >= EYE_M) this._golvAter();
    if (!this.fly) this.pos.y = g + EYE_M;
    else this.pos.y = Math.max(this.pos.y, g + this.golvM);
    this.cam.position.copy(this.pos);
    this.cam.rotation.set(this.pitch, this.yaw, 0);
  }

  get state() {
    return { x: this.pos.x, y: this.pos.y, z: this.pos.z, yaw: this.yaw,
             pitch: this.pitch, fly: this.fly, speed: this.speed };
  }
}
