// sol.js — solens riktning ur bildrutans tal (protokoll 13, P9 A7).
//
// Servern skickar latituden och solens deklination ur `klimat.py`; här räknas
// bara geometrin för en tid på dygnet, som är en konvention: modellens minsta
// steg är dygnet. Höjden över horisonten och riktningen följer av
//   sin h = sin φ sin δ + cos φ cos δ cos ω,   ω = 15° · (klockan − 12),
// i soltid. Världen har ingen väderstreckskonvention i modellen; här är norr
// −z och öster +x, också en konvention.
//
// Ljuset själv räknas ur atmosfären (atmosfar.js) under en klar himmel.
// Solskenskvoten n/N följer med för HUD:en men används inte: molnen
// modelleras inte.

import * as THREE from "three";

export function solen(scalars, klocka) {
  const phi = (scalars.sol_latitud_deg * Math.PI) / 180;
  const d = scalars.sol_deklination;
  const w = ((klocka - 12) * 15 * Math.PI) / 180;
  const upp = Math.sin(phi) * Math.sin(d) + Math.cos(phi) * Math.cos(d) * Math.cos(w);
  const ost = -Math.cos(d) * Math.sin(w);
  const norr = Math.sin(d) * Math.cos(phi) - Math.cos(d) * Math.cos(w) * Math.sin(phi);
  const riktning = new THREE.Vector3(ost, upp, -norr).normalize();
  const hojd = Math.asin(Math.max(-1, Math.min(1, upp)));
  const nN = scalars.solskenskvot ?? 0.5;
  return { riktning, hojd, nN,
           dagslangd: (24 * scalars.sol_ws) / Math.PI };
}
