// sol.js — solens riktning ur bildrutans tal (protokoll 13, P9 A7).
//
// Servern skickar latituden och solens deklination ur `klimat.py`; här räknas
// bara geometrin för en tid på dygnet, som är en konvention: modellens minsta
// steg är dygnet. Höjden över horisonten och riktningen följer av
//   sin h = sin φ sin δ + cos φ cos δ cos ω,   ω = 15° · (klockan − 12),
// i soltid. Världen har ingen väderstreckskonvention i modellen; här är norr
// −z och öster +x, också en konvention.
//
// Ljusets delning i direkt och diffust tas ur solskenskvoten n/N: en
// mulen dag har inget direkt ljus. Talen är ritkonventioner tills himlen i B4
// räknar ljuset ur atmosfären.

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
  // Över horisonten: direkt ljus i proportion till solskenet. Under: skymning
  // som avtar till sex grader under horisonten (borgerlig skymning).
  const dag = Math.max(0, Math.min(1, (hojd + 0.105) / 0.105));
  const direkt = hojd > 0 ? 1.7 * nN : 0;
  const diffus = (0.30 + 0.30 * (1 - nN)) * dag + 0.02;
  return { riktning, hojd, direkt, diffus, nN,
           dagslangd: (24 * scalars.sol_ws) / Math.PI };
}
